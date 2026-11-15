#!/usr/bin/env python3
"""合作方/BGE → SetR/Qwen；Smoke及Full独立配置，默认只做CPU检查。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
import re
from pathlib import Path
import sys
import tarfile
import time
import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import online_retriever as online
from medical_conflict_rag.adapters import parse_response
from medical_conflict_rag.contracts import IdentityError, LoopConfig, RawOutput
from medical_conflict_rag.data import CorpusItem, Question, fingerprint, read_rows
from medical_conflict_rag.generation import TransformersChatBackend, generation_configs
from medical_conflict_rag.model_ports import SetRSelector
from medical_conflict_rag.model_ports import ModelPorts
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever, _items_identity
from source_context import SourceCatalog, SourceContextBackend
import run_gap_selection as gap

BASE = gap.BASE
DEFAULT_CONFIG = 'experiments/03_benchmark/tempomed/partner_rag/online_pipeline_smoke.toml'
ORDINARY_ERRORS = (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, NotImplementedError)
OUTPUT_MODES = ('original', 'numeric_concise_v1')
EMPTY_POLICIES = ('strict', 'explicit_empty_v1')
MULTITURN_PROTOCOL = 'frozen_r2_multiturn'
OUTPUT_NOTE = """PASSAGE SELECTION OUTPUT RULES:
Select only the NUMERIC passage identifiers [1] through [{count}] shown in the context.
The letters A-E are answer options, NOT passage identifiers. Do not answer the
multiple-choice question or substitute an answer option for a passage identifier.
Keep Steps 1 and 2 concise, within 300 words in total. Review the candidates once;
do not repeatedly list the answer options or restart the same relevance discussion.
The number and order of selected passages remain your decision; no fixed number is required.
Finish Step 3 with the existing format, for example: ### Final Selection: {example}.
Use only available numeric identifiers. End immediately after the final selection.
"""


def check_config(cfg):
    reference = tomllib.loads((ROOT / cfg['downstream_reference']).read_text())
    scope, backend = cfg.get('scope', 'smoke'), cfg.get('backend', 'partner')
    if scope not in {'smoke', 'full'} or backend not in {'partner', 'bge'}:
        raise ValueError('未知数据范围或检索后端')
    multiturn = cfg.get('evaluation_protocol') == MULTITURN_PROTOCOL
    if cfg.get('evaluation_protocol') not in (None, MULTITURN_PROTOCOL):
        raise ValueError('未知评测协议')
    full_smoke = scope == 'full' and cfg.get('run_kind') == 'smoke' and not multiturn
    if cfg.get('run_kind') not in (None, 'benchmark', 'smoke'):
        raise ValueError('未知运行用途')
    if cfg.get('empty_selection_policy', 'strict') not in EMPTY_POLICIES:
        raise ValueError('未知空集合处理策略')
    keys = ('loop', 'generation', 'source_metadata_mode', 'setr_gap_mode', 'extractor_gap_mode')
    expected = {k: deepcopy(reference[k]) for k in keys}
    if scope == 'full' and not multiturn: expected['loop']['max_turns'] = 1
    purpose = ('partner_online_engineering_smoke_not_benchmark_score' if scope == 'smoke'
               else 'retriever_single_round_benchmark_preparation')
    if full_smoke:
        purpose = 'partner_full_single_round_engineering_smoke_not_benchmark_score'
    if multiturn:
        purpose = 'retriever_multiturn_benchmark_preparation'
        if (scope != 'full' or cfg.get('run_kind') != 'benchmark'
                or cfg.get('setr_output_mode') != 'original'
                or cfg.get('empty_selection_policy') != 'strict'):
            raise ValueError('多轮对照沿用r2原SetR提示和严格解析，不加入Smoke输出整理')
    if (cfg['purpose'] != purpose
            or cfg.get('setr_output_mode', 'original') not in OUTPUT_MODES
            or cfg['physical_gpu'] not in (0, 1)
            or cfg['generation_batch_size'] != 1 or cfg['compute_dtype'] != 'bfloat16'
            or cfg['device'] != 'cuda:0' or any(cfg[k] != expected[k] for k in keys)
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('保持冻结版下游预算、单卡batch1，不训练或重试')
    if scope == 'smoke' and (backend != 'partner' or cfg['question_indices'] != [0, 1, 2]):
        raise ValueError('Smoke固定原3题和合作方后端')
    if full_smoke and (backend != 'partner' or cfg.get('question_count') != 5
                       or cfg.get('question_source') != 'existing_smoke_queries'
                       or cfg.get('question_indices') != [0, 1, 2, 3, 4]):
        raise ValueError('Full工程Smoke固定原5题，查询完整库，不从标签选题')
    if scope == 'full' and not full_smoke and (cfg.get('question_count') != 721 or cfg.get('question_indices') is not None):
        raise ValueError('Full固定全部721道shuffle_1题；分卡/测速只能显式登记执行子集')
    selection = cfg.get('execution_question_ids')
    if selection is not None and (not multiturn or not isinstance(selection, list) or not selection
            or len(selection) > 721 or any(not isinstance(q, str) or not q for q in selection)
            or len(set(selection)) != len(selection)):
        raise ValueError('执行子集须为多轮协议下无重复的稳定题目ID')
    r = cfg['retriever']
    if r['topk'] != 20:
        raise ValueError('SetR候选固定至多20')
    if backend == 'partner':
        request_questions = len(selection) if selection is not None else (3 if scope == 'smoke' else cfg['question_count'])
        if (r['expected_base_url'] != 'http://127.0.0.1:18191'
                or r['max_requests'] != request_questions * cfg['loop']['max_turns']):
            raise ValueError('只经现有loopback隧道，严格限制本批API调用次数')
        if scope == 'smoke':
            if r['expected_collection'] != 'smk_tempomed_v2_20261109_131956_test' or r['timeout_seconds'] != 30:
                raise ValueError('Smoke只能查询既有20块集合')
        elif r['timeout_seconds'] != 120 or not re.fullmatch(r'smk_tempomed_full_[a-zA-Z0-9_-]+_test', r['expected_collection']):
            raise ValueError('Full只能查询独立Full集合，超时120秒')
    elif (r['index_output'] != reference['index_output'] or r['batch_size'] != 8 or r['max_length'] != 8192):
        raise ValueError('BGE仅复用原索引和编码设置，不重建索引')
    if scope == 'full':
        other = tomllib.loads(BASE.task.local(cfg['comparison_config']).read_text())
        comparison_keys = ('scope', 'bundle', 'source_catalog', 'question_count', 'generation_batch_size',
                           'compute_dtype', 'loop', 'generation', 'source_metadata_mode', 'setr_gap_mode',
                           'extractor_gap_mode', 'setr_output_mode', 'empty_selection_policy', 'evaluation_labels')
        expected_count = 721 if full_smoke else cfg['question_count']
        if (other.get('backend') == backend or {other.get('backend'), backend} != {'partner', 'bge'}
                or other.get('evaluation_protocol') != cfg.get('evaluation_protocol')
                or other['question_count'] != expected_count
                or any(other[k] != cfg[k] for k in comparison_keys if k != 'question_count')):
            raise IdentityError('BGE和合作方单轮对照的数据、下游和空选处理必须完全相同')
    generation_configs(cfg['generation'])
    LoopConfig(**cfg['loop'])


def select_query_rows(cfg, queries, smoke_queries=None):
    """原5题只缩小问答数量；全文库及题面/选项保持Full原样。"""
    if cfg.get('evaluation_protocol') == MULTITURN_PROTOCOL:
        ids = cfg.get('execution_question_ids')
        if ids is None:
            return queries
        lookup = {q['query_id']: q for q in queries}
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(lookup):
            raise IdentityError('分卡/测速子集含未知或重复题号')
        return [lookup[qid] for qid in ids]
    if cfg.get('scope', 'smoke') == 'smoke':
        return [queries[i] for i in cfg['question_indices']]
    if cfg.get('run_kind') != 'smoke':
        return queries
    if not isinstance(smoke_queries, list) or len(smoke_queries) != 5:
        raise IdentityError('缺少原5题Smoke查询，不能用Full前5题替代')
    full = {q['query_id']: q for q in queries}
    ids = [q['query_id'] for q in smoke_queries]
    if len(set(ids)) != 5 or any(full.get(q['query_id']) != q for q in smoke_queries):
        raise IdentityError('原5题的稳定ID、题面或选项与Full不一致')
    return [smoke_queries[i] for i in cfg['question_indices']]


def prepare(config):
    path = BASE.task.local(config)
    cfg = tomllib.loads(path.read_text()); check_config(cfg)
    bundle = BASE.task.local(cfg['bundle'])
    scope, backend = cfg.get('scope', 'smoke'), cfg.get('backend', 'partner')
    collection = cfg['retriever'].get('expected_collection', 'smk_tempomed_full_bge_local_check_test')
    manifest, chunks, candidates = online.load_catalog(bundle, collection, scope)
    if len(candidates) != (20 if scope == 'smoke' else 35906):
        raise IdentityError('固定语料数量变化')
    _, _, queries = online.client.check_package(bundle / 'windows' / scope)
    if len(queries) != (5 if scope == 'smoke' else 721):
        raise IdentityError('固定题目数量变化')
    full_smoke = (scope == 'full' and cfg.get('run_kind') == 'smoke'
                  and cfg.get('evaluation_protocol') != MULTITURN_PROTOCOL)
    smoke_queries = None
    if full_smoke:
        _, _, smoke_queries = online.client.check_package(bundle / 'windows/smoke')
    selected = select_query_rows(cfg, queries, smoke_queries)
    questions = tuple(Question(q['query_id'], q['Question'], 'en') for q in selected)
    source_root = BASE.task.local(cfg['source_catalog'])
    registry = source_root / 'sources/documents.jsonl'
    old = json.loads((source_root / 'manifest.json').read_text())
    if fingerprint(registry) != old['outputs']['sources/documents.jsonl']:
        raise IdentityError('原来源清单变化')
    catalog = SourceCatalog(read_rows(registry))
    for document_id in {c.source.document_id for c in candidates.values()}:
        catalog.metadata(document_id)
    catalog.verify()
    files = [path, ROOT / cfg['downstream_reference'], registry, source_root / 'manifest.json',
             bundle / 'windows' / scope / 'manifest.json', bundle / 'windows' / scope / 'chunks.jsonl',
             bundle / 'windows' / scope / 'queries.jsonl',
             bundle / manifest['linux_source_map']['relative_to_bundle']]
    if full_smoke:
        files.extend(bundle / 'windows/smoke' / name for name in ('manifest.json', 'chunks.jsonl', 'queries.jsonl'))
    if scope == 'full' and backend == 'partner':
        files.extend(BASE.task.local(cfg['retriever'][key]) for key in ('approval_file', 'import_log'))
        online.client.require_completed_import(BASE.task.local(cfg['retriever']['import_log']), manifest,
            collection, cfg['retriever']['expected_base_url'], cfg['retriever']['embedding_model'])
    inputs = {str(p.relative_to(ROOT)): fingerprint(p) for p in files}
    inputs.update(catalog.files)
    if scope == 'smoke' and cfg.get('setr_output_mode', 'original') != 'original':
        reference = BASE.task.local(cfg['reference_run'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
        previous = json.loads((reference / 'manifest.json').read_text())
        if (json.loads((reference / 'status.json').read_text())['state'] != 'completed_needs_review'
                or previous['question_ids'] != [q.question_id for q in questions]
                or previous['config']['retriever'] != cfg['retriever']
                or any(previous['config'][key] != cfg[key] for key in
                       ('loop', 'generation', 'source_metadata_mode', 'setr_gap_mode', 'extractor_gap_mode'))):
            raise IdentityError('输出约束对照必须保持原3题、集合、检索和下游预算')
        inputs.update({str(p.relative_to(ROOT)): fingerprint(p)
                       for p in reference.rglob('*') if p.is_file()})
    corpus = {cid: CorpusItem(c, c.text) for cid, c in candidates.items()}
    if scope == 'full':
        files = [BASE.task.local(cfg['comparison_config']), BASE.task.local(cfg['evaluation_labels'])]
        inputs.update({str(p.relative_to(ROOT)): fingerprint(p) for p in files})
        # 与冻结BGE同一语料顺序/原文身份；仅检查索引文件，不加载Embedding模型。
        base_cfg = tomllib.loads((ROOT / cfg['downstream_reference']).read_text())
        index = BASE.task.local(base_cfg['index_output'], ROOT / 'artifacts/indexes')
        index_manifest = json.loads((index / 'manifest.json').read_text())
        if (index_manifest['candidate_ids'] != list(corpus)
                or index_manifest['corpus_sha256'] != _items_identity(tuple(corpus.values()))
                or index_manifest['encoding']['simulation']):
            raise IdentityError('Full导出与冻结BGE语料/顺序不一致')
        for name in ('manifest.json', 'vectors.npy'):
            value = fingerprint(index / name)
            if name == 'vectors.npy' and value != index_manifest['vector_file']:
                raise IdentityError('原BGE索引向量变化')
            inputs[str((index / name).relative_to(ROOT))] = value
    return cfg, questions, corpus, catalog, inputs


def output_messages(messages, count, mode):
    """只在原SetR消息末尾附加输出要求；不改题面、候选、Gap或解析器。"""
    if mode not in OUTPUT_MODES or type(count) is not int or not 1 <= count <= 20:
        raise ValueError('未知输出模式或候选数量')
    result = deepcopy(messages)
    if mode != 'original':
        if not result or result[-1]['role'] != 'user':
            raise IdentityError('SetR输出要求只能附在原user消息之后')
        example = '[1]' if count == 1 else f'[{min(3, count)}] [1]'
        result[-1]['content'] += '\n\n' + OUTPUT_NOTE.format(count=count, example=example).strip()
    return result


def review_selection(raw, count, policy='strict'):
    """仅整理自然结束且末句明确空选的裸标题；不猜编号、不修复截断。"""
    if policy not in EMPTY_POLICIES:
        raise ValueError('未知空集合处理策略')
    audit = parse_response(raw.text, count, raw.finish_reason)
    review = {'policy': policy, 'applied': False, 'original_errors': audit['errors']}
    if policy == 'strict' or audit['strict_usable']:
        return raw, review
    final = re.search(r'(?m)^[ \t]*### Final Selection:[ \t]*(?:\r?\n[ \t]*)*\Z', raw.text)
    if (raw.finish_reason != 'stop' or set(audit['errors']) != {'malformed_final_selection'}
            or len(audit['final_selection_occurrences']) != 1
            or audit['ignored_quoted_or_fenced_headers'] or final is None):
        return raw, review
    before = raw.text[:final.start()].rstrip()
    # 只读最后一个完整句子，排除条件句、引文、猜测“应该为空”等歧义。
    last_line = before.split('\n')[-1]
    if last_line.lstrip().startswith(('>', '"', "'", '`')):
        return raw, review
    statement = re.search(r'(?:^|[.!?][ \t]+)(I will (?:output|return) an empty (?:selection|list)\.)\s*\Z',
                          last_line, re.I)
    if statement is None:
        return raw, review
    normalized = RawOutput(raw.text[:final.start()] + '### Final Selection: []', raw.finish_reason)
    if not parse_response(normalized.text, count, normalized.finish_reason)['valid_empty']:
        raise IdentityError('空集合格式整理未产生唯一合法空选')
    review.update(applied=True, reason='explicit_empty_statement_and_bare_final_heading',
                  action='append_empty_brackets_only', explicit_statement=statement[1])
    return normalized, review


class SetrOutputPorts(gap.ExtractorGapPorts):
    """独立工程对照；复用Gap状态，只替换本轮SetR实际消息的末尾要求。"""
    def __init__(self, base, output_mode='numeric_concise_v1', empty_policy='strict'):
        super().__init__(base)
        self.output_mode, self.empty_policy = output_mode, empty_policy

    def reset(self, question_id, question):
        super().reset(question_id, question)
        self.original_selection = self.parser_selection = self.selection_review = None

    def retrieve(self, query, turn):
        self.original_selection = self.parser_selection = self.selection_review = None
        return super().retrieve(query, turn)

    def select(self, question, candidates):
        if question != self.question.question or self.turn < 1 or self.messages is not None:
            raise IdentityError('SetR原问题或调用轮次不一致')
        self.candidate_ids = [c.candidate_id for c in candidates]
        original = gap.ADAPTER.build_selection_preview(self.question, candidates, self.context)
        self.messages = output_messages(original, len(candidates), self.output_mode)
        selector = self.base.selector
        self.original_selection = selector.backend.generate(self.messages, role='setr', config=selector.config)
        self.parser_selection, self.selection_review = review_selection(
            self.original_selection, len(candidates), self.empty_policy)
        return self.parser_selection

    def accept_trace(self, trace):
        trace['setr_output_mode'] = self.output_mode
        if self.original_selection is not None:
            trace['setr_raw'] = asdict(self.original_selection)
            trace['setr_output_review'] = deepcopy(self.selection_review)
            if self.selection_review['applied']:
                trace['setr_parser_raw'] = asdict(self.parser_selection)
        super().accept_trace(trace)


def wrap_ports(ports, corpus, catalog, *, setr_output_mode='original', empty_policy='strict'):
    if setr_output_mode not in OUTPUT_MODES or empty_policy not in EMPTY_POLICIES:
        raise ValueError('未知SetR输出模式')
    ports.roles.backend = SourceContextBackend(ports.roles.backend,
                                               {cid: item.candidate for cid, item in corpus.items()}, catalog)
    return (SetrOutputPorts(ports, setr_output_mode, empty_policy)
            if setr_output_mode != 'original' or empty_policy != 'strict'
            else gap.ExtractorGapPorts(ports))


def run(config, run_dir, *, pre_model_gpu_check=None):
    cfg_path = BASE.task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    run_path = BASE.task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    relative_run, relative_config = str(run_path.relative_to(ROOT)), str(cfg_path.relative_to(ROOT))
    BASE.shared.require_gpu_approval(cfg['runtime'], relative_run, relative_config)
    if relative_run != cfg['runtime']['planned_run']:
        raise ValueError('运行目录不属于本批计划')
    cfg, questions, corpus, catalog, inputs = prepare(config)
    scope, backend = cfg.get('scope', 'smoke'), cfg.get('backend', 'partner')
    r_cfg = cfg['retriever']
    if backend == 'partner' and (
            os.environ.get(r_cfg['base_url_env'], '').rstrip('/') != r_cfg['expected_base_url'] or
            os.environ.get(r_cfg['collection_env']) != r_cfg['expected_collection']):
        raise IdentityError('环境变量必须明确指向本机隧道和本配置指定的已导入集合')
    # 独立排队入口可在模型加载前继续等卡；原入口保持占用即停。
    gpu_check = pre_model_gpu_check or BASE.probe_gpu
    gpu_check(cfg['physical_gpu'])
    run_path.mkdir(parents=True, exist_ok=True)
    lock = (run_path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_path / 'status.json').exists():
        raise FileExistsError('已有实验记录，不自动重启')
    status = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
              'started_at': datetime.now(timezone.utc).isoformat(), 'questions_completed': 0,
              'questions_total': len(questions), 'gpu_used': False, 'training': False, 'automatic_retry': False}
    def stage(name):
        status['stage'] = name; BASE.write_json(run_path / 'status.json', status)
        print('[stage]', name, flush=True)
    stage('preflight')
    current = {'question_id': None}; counts = Counter(); results = []
    try:
        retriever, service_config = None, None
        if backend == 'partner':
            full_args = {}
            if scope == 'full':
                full_args = {'scope': 'full', 'approval_file': BASE.task.local(r_cfg['approval_file']),
                             'import_log': BASE.task.local(r_cfg['import_log']),
                             'embedding_model': r_cfg['embedding_model']}
                for key in ('approval_file', 'import_log'):
                    path = BASE.task.local(r_cfg[key])
                    inputs[str(path.relative_to(ROOT))] = fingerprint(path)
            retriever = online.PartnerRetriever(BASE.task.local(cfg['bundle']), r_cfg['expected_collection'],
                run_path / 'retrieval', base_url_env=r_cfg['base_url_env'], topk=20,
                timeout_seconds=r_cfg['timeout_seconds'], max_requests=r_cfg['max_requests'], **full_args)
            service_config = online.service_checks(retriever.transport, run_path / 'retrieval/raw_responses.jsonl')
        stage('model_identity_check')
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        qwen_path, setr_path, certificate, setr_files = BASE.verify_assets(local, assets)
        code = list(dict.fromkeys([*BASE.source_paths(cfg_path), Path(__file__).resolve(),
             HERE / 'online_retriever.py', HERE / 'windows_client.py', HERE / 'export.py',
             HERE.parent / 'source_context.py', HERE.parent / 'run_gap_selection.py', gap.ADAPTER_PATH]))
        manifest = {'mode': cfg['purpose'], 'config': cfg, 'backend': backend,
            'inputs': inputs, 'question_ids': [q.question_id for q in questions],
            'models': {'setr_round3_epoch1': str(setr_path), 'qwen3_4b_instruct_2507': str(qwen_path)},
            'qwen_identity': certificate, 'setr_files': setr_files,
            'source_sha256': {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code},
            'service_config': service_config,
            'config_route_status': (200 if service_config is not None else '401_or_403_recorded_in_raw_log')
                                   if backend == 'partner' else 'not_applicable',
            'port_access': 'loopback_only; same_host_user_isolation_not_verified',
            'gold_labels_read': False, 'training': False, 'full_upload': False,
            'local_bge_loaded': False, 's2g_judge': 'original_prompt_only_qwen'}
        BASE.write_json(run_path / 'manifest.json', manifest)
        with tarfile.open(run_path / 'source_snapshot.tar.gz', 'x:gz') as archive:
            for path in code: archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        budgets = generation_configs(cfg['generation'])
        gpu_check(cfg['physical_gpu'])
        if backend == 'bge':
            stage('bge_load_reuse_index')
            status['gpu_used'] = True
            encoder = BgeM3Encoder.from_local(BASE.shared.model_path(local, 'bge_m3'),
                expected_revision=assets['bge_m3']['revision'], device=cfg['device'],
                compute_dtype=cfg['compute_dtype'], batch_size=r_cfg['batch_size'], max_length=r_cfg['max_length'])
            index = DenseIndex.load(BASE.task.local(r_cfg['index_output']), tuple(corpus.values()), encoder.spec)
            retriever = DenseRetriever(index, encoder, top_k=20)
            manifest.update(local_bge_loaded=True, bge_encoding=asdict(encoder.spec))
            manifest['models']['bge_m3'] = str(BASE.shared.model_path(local, 'bge_m3'))
            BASE.write_json(run_path / 'manifest.json', manifest)
        with ExitStack() as stack:
            calls = stack.enter_context((run_path / 'model_calls.jsonl').open('x'))
            traces = stack.enter_context((run_path / 'traces.jsonl').open('x'))
            predictions = stack.enter_context((run_path / 'predictions.jsonl').open('x'))
            def call_sink(row):
                counts[row['role']] += 1
                calls.write(json.dumps({'question_id': current['question_id'], **row}, ensure_ascii=False) + '\n')
                calls.flush()
            source_cache = {}
            def trace_sink(row): BASE.save_trace(row, corpus, source_cache, traces)
            stage('setr_load'); status['gpu_used'] = True
            setr = TransformersChatBackend.from_local(setr_path, asset_id='setr_round3_epoch1',
                model_type='llama', device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            stage('qwen_load')
            qwen = TransformersChatBackend.from_local(qwen_path, asset_id='qwen3_4b_instruct_2507',
                model_type='qwen3', device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            roles = BASE.task.McqRoles(qwen, {k: budgets[k] for k in ('extractor', 'judge', 'reasoner')},
                citation_id_mode=cfg['generation']['citation_id_mode'],
                document_order_mode=cfg['generation']['document_order_mode'])
            base_ports = (online.OnlinePartnerPorts if backend == 'partner' else ModelPorts)(
                retriever, SetRSelector(setr, budgets['setr']), roles)
            ports = wrap_ports(base_ports, corpus, catalog, setr_output_mode=cfg.get('setr_output_mode', 'original'),
                               empty_policy=cfg.get('empty_selection_policy', 'strict'))
            for number, question in enumerate(questions, 1):
                if (run_path / 'STOP').exists() or (cfg.get('parent_run') and
                        (BASE.task.local(cfg['parent_run']) / 'STOP').exists()):
                    raise RuntimeError('本批STOP，不继续下一题或自动重启')
                current['question_id'] = question.question_id
                if backend == 'partner': retriever.begin_question(question.question_id, question.question)
                before, api_before = counts.copy(), getattr(retriever, 'calls', 0)
                stage(f'question_{number}_of_{len(questions)}'); started = time.monotonic()
                print('[question]', question.question_id, flush=True)
                try:
                    state = gap.ADAPTER.run_gap_pipeline(question.question_id, question.question,
                        LoopConfig(**cfg['loop']), ports, trace_sink=trace_sink)
                    row = {'question_id': question.question_id, 'question': question.question,
                           'answer': state.final_answer, 'stop_reason': state.stop_reason, 'turns': len(state.traces),
                           'final_evidence': [asdict(e) for e in state.memory.view()],
                           'format_review_count': sum(t.get('setr_output_review', {}).get('applied', False)
                                                      for t in state.traces)}
                except ORDINARY_ERRORS as exc:
                    row = {'question_id': question.question_id, 'question': question.question, 'answer': None,
                           'stop_reason': 'sample_processing_error', 'error': {'type': type(exc).__name__, 'message': str(exc)}}
                actual = dict(counts - before)
                missing = [role for role in ('setr', 'extractor', 'judge', 'reasoner') if not actual.get(role)]
                row.update(model_calls=actual, api_requests=getattr(retriever, 'calls', 0) - api_before,
                    elapsed_seconds=time.monotonic() - started, missing_model_roles=missing,
                    needs_review=bool(missing or not row['answer']), clinical_support_verified=False,
                    mode=cfg['purpose'], gpu_used=True)
                predictions.write(json.dumps(row, ensure_ascii=False) + '\n'); predictions.flush()
                results.append(row); status['questions_completed'] = number
                BASE.write_json(run_path / 'status.json', status)
                print('[done]', number, '/', len(questions), row['stop_reason'], actual, flush=True)
        for rel, expected in inputs.items():
            if fingerprint(ROOT / rel) != expected: raise IdentityError('运行期间输入变化：' + rel)
        catalog.verify()
        if any(fingerprint(ROOT / rel)['sha256'] != sha for rel, sha in manifest['source_sha256'].items()):
            raise IdentityError('运行期间代码变化')
        status.update(state='completed_needs_review' if any(r['needs_review'] for r in results) else 'completed',
                      stage='finished', api_requests=getattr(retriever, 'calls', 0), model_calls=dict(counts),
                      question_seconds=sum(r['elapsed_seconds'] for r in results))
        if scope == 'full' and not cfg.get('defer_scoring_to_parent', False):
            # 所有预测关闭后才读标准答案；评分不进入模型、检索或自动重试。
            labels = [r for r in read_rows(BASE.task.local(cfg['evaluation_labels']))
                      if r['question_id'] in {q.question_id for q in questions}]
            score = BASE.task.score_rows(labels, results)
            label_path = BASE.task.local(cfg['evaluation_labels'])
            if fingerprint(label_path) != inputs[str(label_path.relative_to(ROOT))]:
                raise IdentityError('评分期间原标签文件变化')
            status['evaluation'] = {k: v for k, v in score.items() if k != 'details'}
            print('[score]', score['counts'], 'ACC=', round(score['accuracy'] * 100, 2), flush=True)
        print('[finished]', status['state'], len(questions), '题；保留全部原始记录。', flush=True)
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status['finished_at'] = datetime.now(timezone.utc).isoformat()
        BASE.write_json(run_path / 'status.json', status)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        if not args.run_dir: parser.error('执行需要本批独立--run-dir和明确用卡批准')
        run(args.config, args.run_dir)
    else:
        cfg, questions, corpus, _, _ = prepare(args.config)
        print('CPU准备通过：', len(questions), '题 /', len(corpus), '块；后端', cfg.get('backend', 'partner'),
              '轮数', cfg['loop']['max_turns'], '空选处理', cfg.get('empty_selection_policy', 'strict'))
        for q in questions[:3]: print(q.question_id)
        print('未联网、未加载模型或使用GPU；实际运行仍须本批批准。')
