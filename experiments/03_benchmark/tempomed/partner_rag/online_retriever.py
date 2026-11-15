#!/usr/bin/env python3
"""已有Smoke集合的实时Retriever；只查询，不导入、不加载模型、不自动重试。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE))

import windows_client as client
from export import read_rows
from medical_conflict_rag.adapters import build_query, build_setr_messages
from medical_conflict_rag.contracts import Candidate, GapItem, IdentityError, RetrievalHit, SourceRef
from medical_conflict_rag.model_ports import ModelPorts


def load_catalog(bundle, collection, scope='smoke'):
    """只读原始来源；保留XML节点位置，不把服务返回字段写回本地语料。"""
    bundle = Path(bundle).resolve()
    if scope not in {'smoke', 'full'}:
        raise ValueError('未知语料范围')
    manifest, chunks, _ = client.check_package(bundle / 'windows' / scope)
    if scope == 'smoke': client.require_smoke_scope(manifest, collection)
    else: client.check_full_package_scope(manifest, collection)
    mapping = (bundle / manifest['linux_source_map']['relative_to_bundle']).resolve()
    if not mapping.is_relative_to(bundle / 'linux_only'):
        raise IdentityError('来源映射必须在本包linux_only目录')
    expected = {k: manifest['linux_source_map'][k] for k in ('bytes', 'sha256')}
    if client.fingerprint(mapping) != expected:
        raise IdentityError('Linux来源映射变化')
    catalog = {}
    for row in read_rows(mapping):
        cid = row['chunk_id']
        if cid not in chunks:
            continue
        if cid in catalog:
            raise IdentityError('本地来源映射ID重复')
        chunk = chunks[cid]
        source = dict(row['source'])
        if (source['document_id'] != chunk['document_id'] or
                ' > '.join(source['section_path']) != chunk['section_path'] or
                hashlib.sha256(chunk['content'].encode()).hexdigest() != row['content_sha256']):
            raise IdentityError('本地文段与来源映射不一致')
        source['section_path'] = tuple(source['section_path'])
        catalog[cid] = Candidate(cid, chunk['content'], SourceRef(**source), row['structure_refs'])
    if set(catalog) != set(chunks):
        raise IdentityError('部分文段缺失原始来源')
    return manifest, chunks, catalog


class PartnerRetriever:
    """接口与DenseRetriever相同：retrieve(query, turn) → 有序RetrievalHit。

    Query由主循环负责构造，这里原样发送；每轮均真实请求API，不缓存、不重写。
    Smoke直接检查既有范围；Full还须确认记录及完整入库凭据。初始化不发请求。
    """
    def __init__(self, bundle, collection, output, *, base_url_env='PARTNER_RAG_BASE_URL',
                 topk=20, timeout_seconds=30, max_requests=3, transport=None, scope='smoke',
                 approval_file=None, import_log=None, embedding_model=None):
        if (type(topk) is not int or not 1 <= topk <= 20 or
                type(max_requests) is not int or max_requests < 1 or timeout_seconds <= 0):
            raise ValueError('候选、请求数量与超时必须显式且有效')
        self.manifest, self.chunks, self.catalog = load_catalog(bundle, collection, scope)
        self.collection, self.topk, self.max_requests = collection, topk, max_requests
        self.output, self.calls = Path(output), 0
        self.question_context = None
        self.last_turn = 0
        self.base_url = os.environ.get(base_url_env, '').strip().rstrip('/')
        if scope == 'full':
            if not approval_file or not import_log or not embedding_model:
                raise ValueError('Full在线检索须提供单独批准记录和完整入库日志')
            approval = json.loads(Path(approval_file).read_text(encoding='utf-8-sig'))
            client.require_operation(self.manifest, collection, self.base_url, embedding_model, 'retrieve', approval)
            client.require_completed_import(Path(import_log), self.manifest, collection, self.base_url, embedding_model)
        if transport is None and not self.base_url:
            raise ValueError('请先设置' + base_url_env + '；不回退到服务器直连地址')
        self.transport = transport or client.Transport(
            self.base_url, self.output / 'raw_responses.jsonl', timeout_seconds)
        self.output.mkdir(parents=True, exist_ok=False)
        client.append(self.output / 'raw_responses.jsonl', {
            'event': 'online_client_run', 'collection': collection, 'base_url': self.base_url,
            'package_files': self.manifest['files'], 'source_map': self.manifest['linux_source_map'],
            'client': client.fingerprint(HERE / 'windows_client.py'),
            'adapter': client.fingerprint(Path(__file__)), 'topk': topk,
            'max_requests': max_requests, 'runtime_scope': 'retriever_only',
            'scope': scope, 'embedding_model_requested': embedding_model,
            'model_weights_loaded': False, 'gpu_used': False})

    def begin_question(self, question_id, question):
        if not all(isinstance(s, str) and s.strip() for s in (question_id, question)):
            raise IdentityError('实时多轮检索需要稳定的问题ID和原问题')
        self.question_context = {'question_id': question_id, 'original_question': question}
        self.last_turn = 0

    def retrieve(self, query, turn):
        if not isinstance(query, str) or not query.strip() or type(turn) is not int or turn < 1:
            raise IdentityError('检索需要有效Query和正整数轮次')
        if self.calls >= self.max_requests:
            raise RuntimeError('达到本批API请求上限，不自动续跑')
        if self.question_context:
            if turn != self.last_turn + 1 or (turn == 1 and query != self.question_context['original_question']):
                raise IdentityError('实时多轮Query的原问题或相邻轮次不一致')
            self.last_turn = turn
        self.calls += 1  # 失败也占用一次；不自动重试。
        query_id = f'online:{self.calls}'
        q = {'query_id': query_id, 'Question': query}
        payload = client.retrieve_payload(q, self.collection, self.topk)
        row = {'query_id': query_id, 'question_id': query_id, 'question': query, 'turn': turn,
               'collection': self.collection, 'mode': 'online_retriever_only',
               'request': payload, 'runtime_scope': 'retriever_only',
               'model_weights_loaded': False, 'gpu_used': False,
               **(self.question_context or {})}
        try:
            response = self.transport.request('POST', '/retrieve', payload=payload)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
            row.update(status='request_error', error_type=type(error).__name__, retrieval_hits=[])
            client.append(self.output / 'retrieval_results.jsonl', row)
            raise
        try:
            normalized = client.normalize(response, q, self.chunks, self.topk)
        except ValueError as error:
            row.update(status='mapping_error', error=str(error), retrieval_hits=[])
            client.append(self.output / 'retrieval_results.jsonl', row)
            raise IdentityError('API候选映射失败；原响应保留，不使用其他检索器替代') from error
        hits = tuple(RetrievalHit(self.catalog[h['chunk_id']], h['rank'], h['score'])
                     for h in normalized['candidates'])
        row.update(status='ok', candidate_pool_ids=normalized['candidate_pool_ids'],
                   retrieval_hits=[asdict(h) for h in hits])
        client.append(self.output / 'retrieval_results.jsonl', row)
        return hits


class OnlinePartnerPorts(ModelPorts):
    """准备给原SetR/Qwen调用器使用；本类不会自行加载权重或启动循环。"""
    def __init__(self, retriever, selector, roles):
        if (not isinstance(retriever, PartnerRetriever) or
                getattr(selector.backend, 'model_weights_loaded', False) is not True or
                getattr(roles.backend, 'model_weights_loaded', False) is not True):
            raise ValueError('实际QA须另行提供已获批准并加载的真实SetR和Qwen后端')
        self.retriever, self.selector, self.roles = retriever, selector, roles
        self.runtime = {'model_weights_loaded': True, 'gpu_used': True}


def smoke_queries(config):
    gap = GapItem('attribute', 'insulin therapy', 'indications_and_thresholds', config['gap_description'])
    return ((config['question'], 1),
            (build_query(config['question'], [gap], mode='full_gap_v1'), 2),
            (config['other_question'], 1))


def service_checks(transport, raw_log):
    health = transport.request('GET', '/healthz')
    if health.get('ready') is not True:
        raise RuntimeError('服务未ready；不继续检索')
    try:
        return transport.request('GET', '/v1/medical-retrieval/config')
    except RuntimeError:
        # 指纹路由可能需要额外权限；不重试、不猜配置，仅记录明确的401/403。
        records = client.rows(raw_log)
        last = records[-1] if records else {}
        if (last.get('method') != 'GET' or last.get('path') != '/v1/medical-retrieval/config'
                or last.get('http_status') not in {401, 403}):
            raise
        client.append(raw_log, {'event': 'service_fingerprint_unavailable',
                               'http_status': last['http_status'], 'actual_model_revision': None})
        print('服务配置需要认证，暂无法读取版本；只继续本次已批准范围的检索。', flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=HERE / 'online_smoke.toml')
    p.add_argument('--output', type=Path, help='新的artifacts/runs目录；不得覆盖已有结果')
    p.add_argument('--execute', action='store_true', help='只查询已有Smoke集合，最多3次')
    args = p.parse_args()
    config = tomllib.loads(args.config.read_text())
    bundle = ROOT / config['bundle']
    collection = os.environ.get(config['collection_env'], '')
    # 缺环境变量时也能做离线包检查；不会联网或假定生产集合。
    offline_collection = collection or 'smk_tempomed_offline_check_test'
    _, chunks, catalog = load_catalog(bundle, offline_collection)
    queries = smoke_queries(config)
    if config['max_requests'] != 3 or len(queries) != 3:
        raise ValueError('当前授权仅3次Smoke检索，不运行Full或真实多轮QA')
    print(f'本地检查通过：{len(chunks)}块；3个测试Query；原始来源全部可恢复。', flush=True)
    if not args.execute:
        print('未联网、未加载模型。')
        return
    base_url = os.environ.get(config['base_url_env'], '').strip().rstrip('/')
    if base_url != config['expected_base_url'] or base_url != 'http://127.0.0.1:18191':
        raise ValueError('本次只允许经127.0.0.1:18191现有隧道连接')
    if not collection or not args.output:
        raise ValueError('执行需要明确Smoke集合和新输出目录')
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / 'artifacts/runs'):
        raise ValueError('输出只能写到本工程artifacts/runs的新目录')
    r = PartnerRetriever(bundle, collection, output, base_url_env=config['base_url_env'],
                         topk=config['topk'], timeout_seconds=config['timeout_seconds'],
                         max_requests=config['max_requests'])
    client.append(output / 'raw_responses.jsonl', {
        'event': 'smoke_scope', 'config': client.fingerprint(args.config),
        'config_values': config, 'gap_source': 'scripted_fixture_not_model_judge',
        'queries': [{'query': q, 'turn': turn} for q, turn in queries]})
    service_checks(r.transport, output / 'raw_responses.jsonl')
    for query, turn in queries:
        hits = r.retrieve(query, turn)
        messages = build_setr_messages(query, [h.candidate for h in hits])
        if len(messages) != 2 or any(h.candidate != catalog[h.candidate.candidate_id] for h in hits):
            raise IdentityError('SetR消息或来源恢复不一致')
        print(f'请求{r.calls}，turn={turn}：{len(hits)}候选，ID/正文/来源/SetR消息检查通过。', flush=True)
    print('在线Smoke完成；未运行SetR/Qwen/GPU，不代表检索质量或QA成绩。', flush=True)


if __name__ == '__main__':
    main()
