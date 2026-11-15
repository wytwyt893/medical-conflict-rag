#!/usr/bin/env python3
"""Windows Python 3.10+离线检查/上传/检索。仅标准库；check绝不联网。"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.parse import quote, urlsplit
import uuid


TEXT_DATASETS = {'healthcontradict': (1840, 12905, 81), 'medevidence': (329, 2709, 284)}


def full_scope_spec(manifest):
    if manifest.get('schema') == 'text_evidence_partner_export_v1':
        dataset = manifest.get('dataset')
        if dataset not in TEXT_DATASETS:
            raise ValueError('未知文本Benchmark')
        return dataset, TEXT_DATASETS[dataset]
    return 'tempomed', (557, 35906, 721)


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append(path, row):
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def check_package(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') not in ('tempomed_partner_export_v2', 'text_evidence_partner_export_v1'):
        raise ValueError('不是本适配器的数据版本')
    full_scope_spec(manifest)
    if set(manifest['files']) != {'chunks.jsonl', 'queries.jsonl'} or manifest['file_count'] != 3:
        raise ValueError('导出文件清单不符')
    for name, expected in manifest['files'].items():
        if fingerprint(directory / name) != expected:
            raise ValueError('文件校验失败：' + name)
    chunks, queries = rows(directory / 'chunks.jsonl'), rows(directory / 'queries.jsonl')
    lookup = {}
    for c in chunks:
        if (set(c) != {'chunk_id', 'document_id', 'section_path', 'char_ranges', 'content', 'embedding_text'} or
                not isinstance(c['chunk_id'], str) or not c['chunk_id'].strip() or
                not isinstance(c['content'], str) or not c['content'].strip() or
                not isinstance(c['document_id'], str) or not c['document_id'].strip() or
                not isinstance(c['section_path'], str) or c['char_ranges'] != []):
            raise ValueError('chunk字段不符')
        if c['chunk_id'] in lookup:
            raise ValueError('重复chunk_id')
        if c.get('embedding_text', c['content']) != c['content']:
            raise ValueError('首版编码文本必须与正文一致')
        lookup[c['chunk_id']] = c
    qids = set()
    for q in queries:
        if (set(q) != {'query_id', 'Question', 'time_constraint'} or
                not isinstance(q['query_id'], str) or not q['query_id'].strip() or
                not isinstance(q['Question'], str) or not q['Question'].strip() or
                q['query_id'] in qids or q['time_constraint'] is not None):
            raise ValueError('Query字段不符；首版不新增时间过滤条件')
        qids.add(q['query_id'])
    if len(chunks) != manifest['chunk_count'] or len(queries) != manifest['query_count']:
        raise ValueError('文段/问题数量不符')
    return manifest, lookup, queries


def retrieve_payload(query, collection, topk=20):
    if not 1 <= topk <= 20:
        raise ValueError('SetR候选预算至多20')
    return {'queries': [query['Question']], 'collection': collection, 'topk': topk,
            'retrieve_top_k': topk, 'rerank_top_k': topk, 'return_scores': True,
            'enable_bm25': False, 'enable_rerank': False, 'enable_query_fusion': False,
            'enable_sub_question': False, 'window_radius': 0, 'debug': True,
            'source_name': []}


def normalize(response, query, lookup, topk=20):
    """按OpenAPI读取result[][]，按ID/原文核对，不依赖debug候选顺序。"""
    if (not isinstance(response, dict) or response.get('queries') != [query['Question']]):
        raise ValueError('返回Query与请求不一致')
    results, debug_list = response.get('result'), response.get('debug')
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], list):
        raise ValueError('单Query必须返回一组result候选')
    if not isinstance(debug_list, list) or len(debug_list) != 1:
        raise ValueError('单Query需要一条debug')
    debug = debug_list[0]
    if not isinstance(debug, dict) or not isinstance(debug.get('candidates'), list):
        raise ValueError('缺少debug.candidates，不能恢复稳定ID')
    if debug.get('reranked') is not False:
        raise ValueError('服务实际启用了rerank，与本次设置不符')
    if debug.get('mode') != 'dense':
        raise ValueError('服务返回非dense检索模式，需要先确认服务设置')
    if debug.get('planned_queries') and debug['planned_queries'] != [query['Question']]:
        raise ValueError('服务实际改写/拆解了Query，与关闭开关不符')
    debug_ids = set()
    for item in debug['candidates']:
        if not isinstance(item, dict):
            raise ValueError('debug候选不是对象')
        cid = item.get('chunk_id')
        if not isinstance(cid, str) or cid not in lookup or cid in debug_ids:
            raise ValueError('debug候选ID未知或重复')
        if item.get('window_source') not in (None, ''):
            raise ValueError('出现窗口扩展，不符合radius=0')
        for field in ['text', 'content']:
            if field in item and item[field] != lookup[cid]['content']:
                raise ValueError('debug候选ID和原文不一致')
        debug_ids.add(cid)
    chunks = results[0]
    if not isinstance(chunks, list) or not chunks or len(chunks) > topk:
        raise ValueError('最终chunks为空或超出候选预算')
    text_to_ids = {}
    for cid in debug_ids:
        text_to_ids.setdefault(lookup[cid]['content'], set()).add(cid)
    hits, seen = [], set()
    for rank, item in enumerate(chunks, 1):
        if not isinstance(item, dict) or not isinstance(item.get('document'), dict):
            raise ValueError('最终候选缺少document')
        document = item['document']
        text, returned_id = document.get('contents'), document.get('id')
        if not isinstance(text, str) or not isinstance(returned_id, str):
            raise ValueError('document必须提供字符串id和contents')
        metadata = document.get('metadata') or {}
        if not isinstance(metadata, dict):
            raise ValueError('chunk.metadata不是对象')
        declared = [metadata[k] for k in ['chunk_id', 'external_chunk_id'] if metadata.get(k) is not None]
        if returned_id in lookup:
            declared.append(returned_id)
        if declared:
            if len(set(declared)) != 1 or declared[0] not in debug_ids:
                raise ValueError('最终chunk声明的ID与debug不一致')
            cid = declared[0]
            match = 'explicit_id_and_exact_text'
        else:
            matches = text_to_ids.get(text, set())
            if metadata.get('document_id'):
                matches = {c for c in matches if lookup[c]['document_id'] == metadata['document_id']}
            if len(matches) != 1:
                raise ValueError('最终文本不能唯一关联chunk_id；需要合作方返回明确ID')
            cid = next(iter(matches))
            match = 'unique_exact_text_in_debug_ids'
        if lookup[cid]['content'] != text or cid in seen:
            raise ValueError('最终chunk原文不符或ID重复')
        if metadata.get('document_id') and metadata['document_id'] != lookup[cid]['document_id']:
            raise ValueError('最终文章ID与本地来源不同')
        if metadata.get('section_path') and metadata['section_path'] != lookup[cid]['section_path']:
            raise ValueError('最终章节与本地来源不同')
        if (metadata.get('window_source') not in (None, '') or metadata.get('window_offset', 0) != 0):
            raise ValueError('最终文段发生窗口扩展')
        returned_ranges = metadata.get('char_ranges')
        if isinstance(returned_ranges, str):
            try:
                returned_ranges = json.loads(returned_ranges)
            except json.JSONDecodeError as error:
                raise ValueError('服务返回的char_ranges不是有效数组JSON') from error
        if returned_ranges not in (None, []):
            raise ValueError('服务返回了非空原文偏移，需要人工查看，不替换本地XML位置')
        score = item.get('score')
        if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)):
            raise ValueError('score必须是有限数值或null')
        seen.add(cid)
        hits.append({'rank': rank, 'chunk_id': cid, 'content': text, 'score': score,
                     'document_id': lookup[cid]['document_id'],
                     'section_path': lookup[cid]['section_path'], 'char_ranges': [],
                     'returned_document_id': returned_id, 'id_text_mapping': match})
    return {'query_id': query['query_id'], 'status': 'ok', 'candidates': hits,
            'candidate_pool_ids': [x['chunk_id'] for x in debug['candidates']]}


class Transport:
    def __init__(self, base_url, log, timeout=120, api_key_env=None):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username or
                parsed.password or parsed.query or parsed.fragment):
            raise ValueError('base-url应为http/https服务地址，不能包含凭据或查询参数')
        self.url, self.log, self.timeout = parsed, Path(log), timeout
        self.headers = {}
        if api_key_env:
            token = os.environ.get(api_key_env)
            if not token:
                raise ValueError('指定的认证环境变量为空')
            self.headers['Authorization'] = 'Bearer ' + token

    def request(self, method, path, payload=None, file=None, fields=None, expected_status=200):
        started = time.monotonic()
        conn_type = http.client.HTTPSConnection if self.url.scheme == 'https' else http.client.HTTPConnection
        conn = conn_type(self.url.hostname, self.url.port, timeout=self.timeout)
        request_path = self.url.path.rstrip('/') + path
        headers = dict(self.headers)
        if file is None:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
            if body is not None:
                headers['Content-Type'] = 'application/json'
        else:
            boundary = '----MedicalRag' + uuid.uuid4().hex
            prefix = b''
            for key, value in fields.items():
                if '\r' in value or '\n' in value:
                    raise ValueError('表单值含非法换行')
                prefix += (f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode()
            prefix += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="chunks.jsonl"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()
            suffix = f'\r\n--{boundary}--\r\n'.encode()
            headers['Content-Type'] = 'multipart/form-data; boundary=' + boundary
            headers['Content-Length'] = str(len(prefix) + file.stat().st_size + len(suffix))
        try:
            if file is None:
                conn.request(method, request_path, body=body, headers=headers)
            else:
                conn.putrequest(method, request_path)
                for key, value in headers.items():
                    conn.putheader(key, value)
                conn.endheaders()
                conn.send(prefix)
                with file.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        conn.send(block)
                conn.send(suffix)
            response = conn.getresponse()
            text = response.read().decode('utf-8')
            append(self.log, {'method': method, 'path': request_path, 'request_json': payload,
                              'http_status': response.status, 'response_text': text,
                              'elapsed_sec': time.monotonic() - started})
            if response.status != expected_status:
                raise RuntimeError(f'HTTP {response.status}；完整响应已保存，不自动重试')
            return json.loads(text)
        finally:
            conn.close()


def require_smoke_scope(manifest, collection):
    if (manifest.get('package') != 'smoke' or manifest.get('live_upload_allowed') is not True or
            manifest.get('uncertain_license_documents') != 0):
        raise ValueError('这里只允许已确认范围的Smoke；Full须使用单独确认记录')
    if (not isinstance(collection, str) or len(collection) > 128 or
            not re.fullmatch(r'smk_tempomed_[a-zA-Z0-9_-]+_test', collection)):
        raise ValueError('必须使用smk_tempomed_开头、_test结尾的独立新集合')


def check_full_package_scope(manifest, collection):
    """本地格式范围，不代表已获实际上传/检索批准。"""
    dataset, counts = full_scope_spec(manifest)
    if (manifest.get('package') != 'full'
            or (manifest.get('document_count'), manifest['chunk_count'], manifest['query_count']) != counts
            or not isinstance(collection, str) or len(collection) > 128
            or not re.fullmatch(r'smk_' + dataset + r'_full_[a-zA-Z0-9_-]+_test', collection)):
        raise ValueError('Full数量或独立测试Collection不符合该Benchmark')


def require_scope(manifest, collection, approval=None):
    """历史包不改；Full须另有用户填写且绑定数据/集合的确认记录。"""
    if manifest.get('package') == 'smoke':
        return require_smoke_scope(manifest, collection)
    if manifest.get('package') != 'full' or not isinstance(approval, dict):
        raise ValueError('Full仍锁定；须先完成外部确认并提供单独的approval-file')
    check_full_package_scope(manifest, collection)
    schema = approval.get('schema')
    generic = manifest.get('schema') == 'text_evidence_partner_export_v1'
    if generic:
        ready = (schema == 'text_evidence_partner_execution_approval_v1'
                 and approval.get('dataset') == manifest.get('dataset')
                 and approval.get('approved') is True and approval.get('data_transfer_approved') is True)
    elif schema == 'tempomed_partner_full_approval_v1':
        required = ['approved', 'corpus_use_confirmed', 'partner_processing_confirmed',
                    'retention_deletion_confirmed', 'capacity_model_confirmed']
        ready = all(approval.get(k) is True for k in required)
    elif schema == 'tempomed_partner_execution_approval_v2':
        # 用户暂挂许可讨论；只登记本批操作批准，绝不伪称许可证已确认。
        ready = approval.get('approved') is True and approval.get('license_review_status') == 'deferred_by_user'
    else:
        ready = False
    if (not ready or
            any(not isinstance(approval.get(k), str) or not approval[k].strip()
                for k in ['approved_by', 'decision_reference'])):
        raise ValueError('Full本批执行确认未完成；不自动将许可待确认状态改成已确认')
    if approval.get('collection') != collection:
        raise ValueError('Full须使用确认记录指定的独立测试集合')
    for key, name in [('chunks_sha256', 'chunks.jsonl'), ('queries_sha256', 'queries.jsonl')]:
        if approval.get(key) != manifest['files'][name]['sha256']:
            raise ValueError('确认记录不属于本Full数据包')


def require_operation(manifest, collection, base_url, embedding_model, operation, approval=None):
    require_scope(manifest, collection, approval)
    if manifest['package'] == 'full' and (
            approval.get('base_url') != base_url.rstrip('/') or
            approval.get('embedding_model') != embedding_model or
            not isinstance(approval.get('approved_operations'), list) or
            operation not in approval['approved_operations']):
        raise ValueError('服务地址、模型或操作不属于这份Full确认记录')


def require_completed_import(log, manifest, collection, base_url, embedding_model):
    """Full检索前复用同目录原始日志，确认本包/本集合已完整入库。"""
    if not Path(log).is_file():
        raise ValueError('缺少原始导入日志；先完成import或status，不检索未完成集合')
    records = rows(Path(log))
    tasks, complete, imported, active = set(), False, False, False
    for record in records:
        if record.get('event') == 'client_run':
            active = (record.get('command') in {'import', 'status'}
                and record.get('collection') == collection and record.get('base_url') == base_url.rstrip('/')
                and record.get('embedding_model_requested') == embedding_model
                and record.get('package_files') == manifest['files'])
            imported |= active and record.get('command') == 'import'
        if not active:
            continue
        if record.get('http_status') != 200 or not isinstance(record.get('response_text'), str):
            continue
        value = json.loads(record['response_text'])
        if not isinstance(value, dict): continue
        task_id = value.get('task_id')
        if not isinstance(task_id, str) or not task_id: continue
        if (record.get('method') == 'POST' and
                record.get('path', '').endswith('/v1/medical-retrieval/import-chunks')):
            tasks.add(task_id)
        if (record.get('method') == 'GET' and task_id in tasks and
                record.get('path', '').endswith('/v1/medical-retrieval/import-chunks/' + quote(task_id, safe=''))
                and value.get('collection') == collection and value.get('status') == 'succeeded'
                and all(type(value.get(k)) is int for k in ['total', 'inserted', 'skipped'])
                and value.get('total') == value.get('inserted') == manifest['chunk_count']
                and value.get('skipped') == 0):
            complete = True
    if not imported or not complete:
        raise ValueError('未找到本包/本集合35906条完整成功记录；先status续查，不重传或查询半成品')


def wait_for_import(transport, manifest, collection, task_id, wait_seconds=1800, poll_seconds=3):
    """只轮询既有任务；超时不重新上传，也不删除集合。"""
    if not isinstance(task_id, str) or not task_id or min(wait_seconds, poll_seconds) <= 0:
        raise ValueError('需要非空task-id及正数轮询时间')
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        state = transport.request('GET', '/v1/medical-retrieval/import-chunks/' + quote(task_id, safe=''))
        if state.get('task_id') != task_id or state.get('collection') != collection:
            raise ValueError('导入任务ID或Collection不一致')
        print('导入状态：', state.get('status'), '；已插入', state.get('inserted'), '/', state.get('total'), flush=True)
        if state.get('status') == 'succeeded':
            if (state.get('total') != manifest['chunk_count'] or
                    not all(type(state.get(k)) is int and state[k] >= 0 for k in ['total', 'inserted', 'skipped']) or
                    state['inserted'] + state['skipped'] != state['total'] or state['skipped'] != 0):
                raise ValueError('导入数量或跳过数量不符；保留响应，不自动补传')
            return state
        if state.get('status') not in {'pending', 'running'}:
            raise ValueError('导入任务失败或状态未知；查看原始响应')
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))
    raise TimeoutError('轮询超时；服务任务可能仍在运行，使用status继续查询，勿重新上传')


def import_collection(transport, directory, collection, embedding_model, wait_seconds=1800,
                      poll_seconds=3, approval=None):
    manifest, _, _ = check_package(directory)
    require_scope(manifest, collection, approval)
    # 先验证集合不存在（404），避免写入已建的生产/开发/旧测试集合。
    dataset, _ = full_scope_spec(manifest)
    probe = retrieve_payload({'Question': '__' + dataset + '_new_collection_probe__'}, collection, 1)
    transport.request('POST', '/retrieve', payload=probe, expected_status=404)
    result = transport.request('POST', '/v1/medical-retrieval/import-chunks',
        file=Path(directory) / 'chunks.jsonl', fields={'collection': collection, 'embedding_model': embedding_model})
    task_id = result.get('task_id')
    if not isinstance(task_id, str) or not task_id:
        raise ValueError('上传响应缺少task_id；查看原始响应，勿重复上传')
    print('已提交导入任务：', task_id, '；正在等待完成。', flush=True)
    return wait_for_import(transport, manifest, collection, task_id, wait_seconds, poll_seconds)


def retrieve(transport, directory, collection, output, topk=20, approval=None):
    manifest, lookup, queries = check_package(directory)
    require_scope(manifest, collection, approval)
    if manifest.get('schema') == 'text_evidence_partner_export_v1':
        selected = approval.get('approved_query_ids')
        by_id = {q['query_id']: q for q in queries}
        if (not isinstance(selected, list) or not selected or len(selected) != len(set(selected))
                or not set(selected) <= set(by_id) or approval.get('max_retrieve_requests') != len(selected)):
            raise ValueError('文本Benchmark只执行本批明确批准的无重复Query，不自动扩展到全量')
        queries = [by_id[qid] for qid in selected]
    path = Path(output) / 'retrieval_results.jsonl'
    if path.exists():
        raise FileExistsError('已有检索结果，请使用新的输出目录，不覆盖/自动续跑')
    path.touch(exist_ok=False)
    failed = 0
    for i, query in enumerate(queries, 1):
        payload = retrieve_payload(query, collection, topk)
        response = transport.request('POST', '/retrieve', payload=payload)
        try:
            normalized = normalize(response, query, lookup, topk)
        except ValueError as error:
            normalized = {'query_id': query['query_id'], 'status': 'mapping_error',
                          'error': str(error), 'candidates': []}
            failed += 1
        normalized.update({'collection': collection, 'package_chunks_sha256': manifest['files']['chunks.jsonl']['sha256'],
                           'package_queries_sha256': manifest['files']['queries.jsonl']['sha256'],
                           'request': payload})
        append(path, normalized)
        print(f'{i}/{len(queries)}：{normalized["status"]}')
    if failed:
        raise ValueError(f'{failed}题ID/文本检查未通过；已保留原始响应，不可当作有效SetR输入')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'import', 'status', 'retrieve'])
    parser.add_argument('--data', type=Path, required=True, help='smoke或full目录')
    parser.add_argument('--base-url', default=os.environ.get('PARTNER_RAG_BASE_URL'),
                        help='合作方完整检索服务地址；也可设PARTNER_RAG_BASE_URL，不是Embedding地址')
    parser.add_argument('--collection', help='使用独立新集合，避免污染已有集合')
    parser.add_argument('--embedding-model', default='qwen3-embedding-0.6B')
    parser.add_argument('--output', type=Path, default=Path('partner_results'))
    parser.add_argument('--api-key-env', help='认证Token所在环境变量名；不填则不添加认证')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--wait-seconds', type=float, default=1800)
    parser.add_argument('--poll-seconds', type=float, default=3)
    parser.add_argument('--topk', type=int, default=20)
    parser.add_argument('--task-id', help='status只轮询已有任务，不重复上传')
    parser.add_argument('--approval-file', type=Path, help='Full外部条件及本批手动确认记录；不改原manifest')
    parser.add_argument('--execute', action='store_true', help='明确执行网络操作；未提供时只检查本地格式')
    args = parser.parse_args()
    manifest, _, _ = check_package(args.data)
    print(f'本地检查通过：{manifest["chunk_count"]}块，{manifest["query_count"]}个Query。')
    if args.command == 'check' or not args.execute:
        print('未联网。实际上传仍需确认导入格式和原文传输范围。')
        return
    if (not args.base_url or not args.collection or
            not re.fullmatch(r'[a-zA-Z0-9_-]{1,128}', args.collection)):
        raise ValueError('网络操作需要base-url与合法collection')
    approval = None
    if args.approval_file:
        approval = json.loads(args.approval_file.read_text(encoding='utf-8-sig'))
    require_operation(manifest, args.collection, args.base_url, args.embedding_model, args.command, approval)
    if args.command == 'status' and not args.task_id:
        raise ValueError('status需要已有task-id；不会重新上传')
    if manifest['package'] == 'full' and args.topk != 20:
        raise ValueError('Full固定Top-K=20，不改变对照预算')
    if args.timeout <= 0 or args.wait_seconds <= 0 or args.poll_seconds <= 0:
        raise ValueError('时间参数必须为正数')
    if args.output.resolve().is_relative_to(args.data.resolve()):
        raise ValueError('运行结果不能写进只读导出数据目录')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'retrieve' and (args.output / 'retrieval_results.jsonl').exists():
        raise FileExistsError('已有检索结果，请换输出目录')
    if args.command == 'retrieve' and manifest['package'] == 'full':
        require_completed_import(args.output / 'raw_responses.jsonl', manifest, args.collection,
                                 args.base_url, args.embedding_model)
    transport = Transport(args.base_url, args.output / 'raw_responses.jsonl', args.timeout, args.api_key_env)
    append(args.output / 'raw_responses.jsonl', {'event': 'client_run', 'command': args.command,
        'collection': args.collection, 'base_url': args.base_url.rstrip('/'),
        'embedding_model_requested': args.embedding_model,
        'client': fingerprint(Path(__file__)), 'package_files': manifest['files'],
        'approval_file': fingerprint(args.approval_file) if args.approval_file else None,
        'retrieval_controls': retrieve_payload({'Question': '__controls_only__'}, args.collection, args.topk)})
    if args.command == 'import':
        import_collection(transport, args.data, args.collection, args.embedding_model,
                          args.wait_seconds, args.poll_seconds, approval)
    elif args.command == 'status':
        wait_for_import(transport, manifest, args.collection, args.task_id, args.wait_seconds, args.poll_seconds)
    else:
        retrieve(transport, args.data, args.collection, args.output, args.topk, approval)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, http.client.HTTPException) as error:
        # 不输出异常对象中的URL/认证信息；服务响应保留在本地原始日志。
        print('停止：', type(error).__name__, '；请检查参数、本地文件和raw_responses.jsonl。')
        raise SystemExit(1)
