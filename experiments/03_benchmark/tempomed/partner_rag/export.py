#!/usr/bin/env python3
"""TempoMed合作方离线导出：复用正文切块，不读取标准答案或Explanation。"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEFAULT_OUTPUT = 'artifacts/data/exports/partner_rag/tempomed/v2'
CHUNK_FIELDS = {'chunk_id', 'document_id', 'section_path', 'char_ranges', 'content', 'embedding_text'}


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def spread(rows, count):
    if count > len(rows) or count < 1:
        raise ValueError('抽取数量不合法')
    if count == 1:
        return rows[:1]
    return [rows[i * (len(rows) - 1) // (count - 1)] for i in range(count)]


def partner_chunk(row):
    """仅转换展示字段；绝不把节点坐标冒充整篇文章坐标。"""
    return {'chunk_id': row['candidate_id'], 'document_id': row['source']['document_id'],
            'section_path': ' > '.join(row['source']['section_path']), 'char_ranges': [],
            'content': row['text'], 'embedding_text': row['embedding_text']}


def local_source(row):
    return {'chunk_id': row['candidate_id'],
            'content_sha256': hashlib.sha256(row['text'].encode('utf-8')).hexdigest(),
            'source': row['source'], 'structure_refs': row['structure_refs']}


def reference_identity(root):
    directory = root / 'references/partner_rag'
    sample = directory / 'chunks_v1_noref_dedup_full.jsonl'
    api = directory / 'partner_rag_openapi.json'
    shape = Counter()
    for row in read_rows(sample):
        if set(row) != CHUNK_FIELDS:
            raise ValueError('合作方样例字段发生变化')
        for key in ['chunk_id', 'document_id', 'section_path', 'content', 'embedding_text']:
            if not isinstance(row[key], str):
                raise ValueError('合作方样例字符串字段类型不符')
        if not isinstance(row['char_ranges'], list):
            raise ValueError('合作方样例char_ranges不是数组')
        shape['rows'] += 1
    schema = json.loads(api.read_text())
    response = schema['components']['schemas']['RetrieveResponse']['properties']
    if set(response) != {'result', 'queries', 'debug'}:
        raise ValueError('合作方返回协议变化，需要先对齐')
    return {'openapi': fingerprint(api), 'chunk_sample': fingerprint(sample),
            'sample_rows': shape['rows'], 'sample_fields': sorted(CHUNK_FIELDS),
            'empty_char_ranges_accepted_by_service': 'not_yet_tested'}


def export(output=DEFAULT_OUTPUT, root=ROOT):
    output = (root / output).resolve()
    if not output.is_relative_to((root / 'artifacts/data/exports').resolve()):
        raise ValueError('只能写入artifacts/data/exports下的新版本')
    if output.exists():
        raise FileExistsError('不覆盖已有导出，请指定新版本目录')
    references = reference_identity(root)
    prepared = root / 'artifacts/data/derived/tempomed/mcq_v1'
    context = root / 'artifacts/data/derived/tempomed/context_v2'
    catalog = root / 'artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl'
    corpus_file = context / 'inputs/corpus.jsonl'
    question_file = prepared / 'inputs/questions.jsonl'
    corpus = list(read_rows(corpus_file))
    documents = list(read_rows(catalog))
    by_doc = {d['document_id']: d for d in documents}
    if len(documents) != 557 or len(by_doc) != 557 or len(corpus) != 35906:
        raise ValueError('TempoMed来源/切块数量变化，请明确新的数据版本')
    for document in documents:
        path = resolve_data_path(document['source_path'], root)
        if not path.is_relative_to((root / 'artifacts/data/raw').resolve()):
            raise ValueError('原文路径超出raw目录')
        if fingerprint(path)['sha256'] != document['source_sha256']:
            raise ValueError('原文校验失败：' + document['document_id'])
    expected = json.loads((context / 'manifest.json').read_text())['outputs']['inputs/corpus.jsonl']
    if fingerprint(corpus_file) != expected:
        raise ValueError('切块内容与原版本记录不同')
    question_manifest = json.loads((prepared / 'manifest.json').read_text())
    if fingerprint(question_file) != question_manifest['outputs']['inputs/questions.jsonl']:
        raise ValueError('题面内容与原版本记录不同')
    ids = set()
    for c in corpus:
        cid = c['candidate_id']
        if cid in ids or not c['text'].strip() or c['embedding_text'] != c['text']:
            raise ValueError('重复ID、空正文或编码文本与正文不一致')
        ids.add(cid)
        document = by_doc[c['source']['document_id']]
        if c['structure_refs']['source_sha256'] != document['source_sha256']:
            raise ValueError('文段和原文来源不同')
    # 与冻结BGE版本保持相同可见题面，包括选项，不含哪项正确。
    queries = [{'query_id': q['question_id'], 'Question': q['question'], 'time_constraint': None}
               for q in read_rows(question_file) if q['question_id'].endswith(':view:shuffle_1')]
    if len(queries) != 721 or len({q['query_id'] for q in queries}) != 721:
        raise ValueError('需要721个稳定shuffle_1题目ID')
    smoke_pool = [c for c in corpus if by_doc[c['source']['document_id']]['license_as_released'] in {'CC BY', 'CC0'}]
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.tempomed_export_', dir=output.parent))
    try:
        portable = staging / 'windows'
        private = staging / 'linux_only'
        portable.mkdir(); private.mkdir()
        write_rows(private / 'chunk_sources.jsonl', (local_source(row) for row in corpus))
        restored_map = read_rows(private / 'chunk_sources.jsonl')
        for original in corpus:
            if next(restored_map) != local_source(original):
                raise ValueError('本地来源映射未完整保留')
        if next(restored_map, None) is not None:
            raise ValueError('本地来源映射存在额外记录')
        with (private / 'upload_review.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            fields = ['document_id', 'pmid', 'title', 'license_as_released', 'upload_review']
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for doc in documents:
                writer.writerow({**{k: doc[k] for k in fields[:-1]}, 'upload_review':
                    'CC_BY_or_CC0_smoke_candidate' if doc['license_as_released'] in {'CC BY', 'CC0'}
                    else 'needs_confirmation_before_transfer'})
        mapping = fingerprint(private / 'chunk_sources.jsonl')
        for name, selected, selected_queries in [
                ('smoke', spread(smoke_pool, 20), spread(queries, 5)), ('full', corpus, queries)]:
            directory = portable / name
            directory.mkdir()
            chunks = [partner_chunk(c) for c in selected]
            write_rows(directory / 'chunks.jsonl', chunks)
            write_rows(directory / 'queries.jsonl', selected_queries)
            doc_ids = {c['source']['document_id'] for c in selected}
            sources = [{k: d.get(k) for k in ['document_id', 'pmid', 'title',
                       'publication_year_as_released', 'guideline_year', 'version_relationship',
                       'license_as_released', 'source_sha256']} for d in documents if d['document_id'] in doc_ids]
            manifest = {
                'schema': 'tempomed_partner_export_v2', 'dataset_revision': REVISION,
                'variant': 'shuffle_1', 'package': name, 'file_count': 3,
                'chunk_count': len(chunks), 'query_count': len(selected_queries),
                'document_count': len(sources),
                'files': {n: fingerprint(directory / n) for n in ['chunks.jsonl', 'queries.jsonl']},
                'import_schema': {'sample_fields': sorted(CHUNK_FIELDS),
                                  'char_ranges_policy': 'empty_array; original_node_offsets_kept_on_linux',
                                  'empty_array_service_test': 'pending_windows_smoke'},
                'references': references,
                'linux_source_map': {'relative_to_bundle': 'linux_only/chunk_sources.jsonl', **mapping},
                'linux_license_review': {'relative_to_bundle': 'linux_only/upload_review.csv',
                                         **fingerprint(private / 'upload_review.csv')},
                'local_source_map_roundtrip_verified': True,
                'deduplication': 'unique_stable_id_required; preserve_equal_text_across_documents_and_versions',
                'chunking': 'reuse_context_v2; sentence_section_table_context_v1; max_512_BGE_tokens',
                'selection': 'smoke_spread_in_file_order_CC_BY_or_CC0_no_question_source_matching' if name == 'smoke' else 'all_557_documents_no_time_filter',
                'query_policy': 'frozen_shuffle_1_visible_question_and_options_unchanged; no_gold_or_explanation',
                'time_policy': 'no_added_cutoff; question_time_text_unchanged; unknown_constraints_null',
                'sources': sources, 'license_counts_as_released': dict(Counter(s['license_as_released'] for s in sources)),
                'live_upload_allowed': name == 'smoke',
                'transfer_review': 'smoke_manual_execution_only_CC_BY_or_CC0' if name == 'smoke'
                    else 'blocked_pending_license_review_and_empty_range_behavior_confirmation',
                'uncertain_license_documents': sum(s['license_as_released'] not in {'CC BY', 'CC0'} for s in sources),
                'smoke_is_quality_evaluation': False,
                'linux_provenance': {str(p.relative_to(root)): fingerprint(p)
                                     for p in [corpus_file, question_file, catalog]},
                'raw_responses_required': True, 'network_called': False, 'gpu_used': False,
                'exporter': fingerprint(HERE / 'export.py'),
                'windows_client': fingerprint(HERE / 'windows_client.py'),
            }
            (directory / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in ['windows_client.py', 'README.md']:
            shutil.copyfile(HERE / name, portable / name)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return output


def restore(bundle, retrieval_results, output, scope='smoke'):
    """只恢复SetR输入，不加载模型，不重新检索，不改候选顺序。"""
    from windows_client import check_package, rows
    from medical_conflict_rag.contracts import Candidate, SourceRef
    bundle = Path(bundle).resolve()
    manifest, chunks, queries = check_package(bundle / 'windows' / scope)
    mapping_file = (bundle / manifest['linux_source_map']['relative_to_bundle']).resolve()
    if not mapping_file.is_relative_to(bundle / 'linux_only'):
        raise ValueError('来源映射必须位于本包linux_only目录')
    expected = {k: manifest['linux_source_map'][k] for k in ['bytes', 'sha256']}
    if fingerprint(mapping_file) != expected:
        raise ValueError('Linux来源映射变化')
    source_map = {}
    for row in read_rows(mapping_file):
        if row['chunk_id'] in source_map:
            raise ValueError('本地来源映射ID重复')
        source_map[row['chunk_id']] = row
    incoming = rows(Path(retrieval_results))
    predictions = {}
    known = {q['query_id'] for q in queries}
    for row in incoming:
        if row.get('status') not in {'ok', 'mapping_error', 'missing'}:
            raise ValueError('未知检索状态')
        if row['query_id'] not in known or row['query_id'] in predictions:
            raise ValueError('检索结果包含未知或重复问题ID')
        for key, name in [('package_chunks_sha256', 'chunks.jsonl'), ('package_queries_sha256', 'queries.jsonl')]:
            if row.get(key) != manifest['files'][name]['sha256']:
                raise ValueError('结果不属于本数据包')
        predictions[row['query_id']] = row
    restored = []
    for query in queries:
        row = predictions.get(query['query_id'], {'status': 'missing', 'candidates': []})
        hits, seen = [], set()
        if row['status'] == 'ok':
            if not 1 <= len(row['candidates']) <= 20:
                raise ValueError('有效结果的候选数量应在1—20之间')
            for rank, hit in enumerate(row['candidates'], 1):
                cid = hit['chunk_id']
                if type(hit['rank']) is not int or hit['rank'] != rank or cid in seen or cid not in chunks or cid not in source_map:
                    raise ValueError('候选编号、范围或顺序不符')
                local = source_map[cid]
                if local['source']['document_id'] != chunks[cid]['document_id']:
                    raise ValueError('来源映射与文章ID不同')
                text = hit['content']
                if (text != chunks[cid]['content'] or
                        hashlib.sha256(text.encode('utf-8')).hexdigest() != local['content_sha256']):
                    raise ValueError('返回正文与Linux原文不一致')
                candidate = {'candidate_id': cid, 'text': text, 'source': local['source'],
                             'structure_refs': local['structure_refs']}
                source = dict(local['source']); source['section_path'] = tuple(source['section_path'])
                Candidate(cid, text, SourceRef(**source), local['structure_refs'])
                hits.append({'rank': rank, 'score': hit['score'], 'candidate': candidate})
                seen.add(cid)
        elif row.get('candidates'):
            raise ValueError('无效结果不能混入候选')
        restored.append({'question_id': query['query_id'], 'question': query['Question'],
                         'status': row['status'], 'retrieval_hits': hits,
                         'mode': 'offline_single_round', 'models_loaded': False})
    output = (ROOT / output).resolve()
    if not output.is_relative_to(ROOT / 'artifacts'):
        raise ValueError('恢复文件只能写在本工程artifacts下')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output, restored)
    return output


def check_export(bundle=DEFAULT_OUTPUT):
    """重查现有完整包与冻结数据；不重新导出、读答案或请求服务。"""
    from windows_client import check_package
    bundle = (ROOT / bundle).resolve()
    full, chunks, queries = check_package(bundle / 'windows/full')
    check_package(bundle / 'windows/smoke')
    if (full.get('document_count'), len(chunks), len(queries)) != (557, 35906, 721):
        raise ValueError('Full数量不符')
    for relative, expected in full['linux_provenance'].items():
        if fingerprint(resolve_data_path(relative, ROOT)) != expected:
            raise ValueError('导出依赖变化：' + relative)
    map_file = bundle / 'linux_only/chunk_sources.jsonl'
    if fingerprint(map_file) != {k: full['linux_source_map'][k] for k in ['bytes', 'sha256']}:
        raise ValueError('Linux来源映射变化')
    corpus = ROOT / 'artifacts/data/derived/tempomed/context_v2/inputs/corpus.jsonl'
    count = 0
    for original, remote, local in zip_longest(read_rows(corpus),
            read_rows(bundle / 'windows/full/chunks.jsonl'), read_rows(map_file)):
        if (original is None or remote is None or local is None or
                partner_chunk(original) != remote or local_source(original) != local):
            raise ValueError('完整语料/ID/正文/顺序/来源映射不一致')
        count += 1
    question_file = ROOT / 'artifacts/data/derived/tempomed/mcq_v1/inputs/questions.jsonl'
    expected_queries = [{'query_id': q['question_id'], 'Question': q['question'], 'time_constraint': None}
        for q in read_rows(question_file) if q['question_id'].endswith(':view:shuffle_1')]
    if queries != expected_queries:
        raise ValueError('Query与冻结shuffle_1题面/选项不一致')
    frozen = json.loads((ROOT / 'artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01/manifest.json').read_text())
    if ([q['query_id'] for q in queries] != frozen['question_ids'] or
            fingerprint(corpus) != frozen['data_outputs']['inputs/corpus.jsonl'] or
            fingerprint(question_file) != frozen['data_outputs']['inputs/questions.jsonl'] or
            frozen['config']['retrieval']['top_k'] != 20):
        raise ValueError('原BGE冻结数据或题号不一致')
    docs = list(read_rows(ROOT / 'artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl'))
    if {c['document_id'] for c in chunks.values()} != {d['document_id'] for d in docs}:
        raise ValueError('未覆盖全部557篇原文')
    for doc in docs:
        if fingerprint(resolve_data_path(doc['source_path'], ROOT))['sha256'] != doc['source_sha256']:
            raise ValueError('原文身份变化：' + doc['document_id'])
    return {'documents': len(docs), 'chunks': count, 'queries': len(queries),
            'query_matches_bge': True, 'full_upload_approved': False, 'gpu_used': False}


class OfflineSingleRoundRetriever:
    """每题只消费一次已检查的候选；禁止跨题或拿旧候选伪装多轮检索。"""
    def __init__(self, row):
        from medical_conflict_rag.contracts import Candidate, RetrievalHit, SourceRef
        if (row.get('mode') != 'offline_single_round' or row.get('status') != 'ok' or
                not isinstance(row.get('question_id'), str) or not row['question_id'] or
                not isinstance(row.get('question'), str) or not row['question'].strip() or
                not 1 <= len(row['retrieval_hits']) <= 20):
            raise ValueError('只接受同题、有效、1—20候选的离线单轮记录；异常题另存，不回退BGE')
        self.question_id, self.question, self.used = row['question_id'], row['question'], False
        hits, ids = [], set()
        for position, hit in enumerate(row['retrieval_hits'], 1):
            data = hit['candidate']; source = dict(data['source'])
            source['section_path'] = tuple(source['section_path'])
            candidate = Candidate(data['candidate_id'], data['text'], SourceRef(**source), data['structure_refs'])
            if type(hit['rank']) is not int or hit['rank'] != position or candidate.candidate_id in ids:
                raise ValueError('候选顺序或身份重复')
            ids.add(candidate.candidate_id)
            hits.append(RetrievalHit(candidate, position, hit['score']))
        self.hits = tuple(hits)

    def retrieve(self, query, turn):
        from medical_conflict_rag.contracts import IdentityError
        if type(turn) is not int or turn != 1 or query != self.question or self.used:
            raise IdentityError('Windows离线结果只可用于同题首轮；不能用它执行Gap补检索')
        self.used = True
        return self.hits


from medical_conflict_rag.model_ports import ModelPorts


class OfflineSingleRoundPorts(ModelPorts):
    """复用ModelPorts全部下游方法；调用者另获批准后提供已加载的真实后端。"""
    def __init__(self, row, selector, roles):
        if (getattr(selector.backend, 'model_weights_loaded', False) is not True or
                getattr(roles.backend, 'model_weights_loaded', False) is not True):
            raise ValueError('实际运行须显式提供已加载的真实SetR和Qwen；本适配器不加载模型')
        self.retriever = OfflineSingleRoundRetriever(row)
        self.selector, self.roles = selector, roles
        self.runtime = {'model_weights_loaded': True, 'gpu_used': True}


REVISION = '74b6f2246dd44df0612e3e1b24d56f6837d6428c'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default=DEFAULT_OUTPUT)
    p.add_argument('--restore', type=Path, help='回传的retrieval_results.jsonl；只恢复输入，不跑模型')
    p.add_argument('--check', action='store_true', help='只检查现有包与原文/冻结数据，不写文件或联网')
    p.add_argument('--bundle', default=DEFAULT_OUTPUT)
    p.add_argument('--scope', choices=['smoke', 'full'], default='smoke')
    args = p.parse_args()
    if args.check:
        if args.restore:
            p.error('--check不能与--restore同时使用')
        result = check_export(args.bundle)
        print('本地Full检查通过：', result['documents'], '篇 /', result['chunks'],
              '块 /', result['queries'], '题；原文、顺序、来源与冻结数据一致；未联网或用GPU。')
        raise SystemExit(0)
    if args.restore:
        if args.output == DEFAULT_OUTPUT:
            p.error('--restore时必须指定新的--output文件路径')
        target = restore(args.bundle, args.restore, args.output, args.scope)
    else:
        target = export(args.output)
    print('本地准备完成：', target.relative_to(ROOT), '；未调用服务或模型。')
