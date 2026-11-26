#!/usr/bin/env python3
"""分类QA共用运行器：Smoke/全量复用冻结v2；--check仅CPU，用卡逐批批准。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/tempomed'))
sys.path.insert(0, str(ROOT / 'src'))
import classification_qa as task
import run_smoke as baseline
from medical_conflict_rag.contracts import IdentityError, LoopConfig, RawOutput, RetrievalHit
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.paths import resolve_data_path, verify_recorded_input
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend, generation_configs
from medical_conflict_rag.model_ports import ModelPorts, QwenRoles, SetRSelector
from medical_conflict_rag.pipeline import make_sentences, run_simulation
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever

FULL_COUNTS = {'medevidence': 284, 'healthcontradict': 81}
DOCUMENT_WISE_FULL = 'document_wise_single_full_v1'
SOURCE_PATCH = {
    'name': 'pysbd_repeated_punctuation_offsets_v1',
    'path': 'src/medical_conflict_rag/model_ports.py',
    'before': 'f8647e6f5d63ee273d521c414a4caf4e56138ac81fae3f1d4e7294f76d6fb4f7',
    'after': '96c52feff2d4cfadeef4135bc665a2592f758fda96523f39c22da71f0a5570a5',
}


def local(value, parent=ROOT):
    path = resolve_data_path(value, ROOT)
    path.relative_to(parent.resolve())
    return path


def load_config(config):
    path = local(config)
    cfg = tomllib.loads(path.read_text())
    dataset = cfg['dataset']
    if dataset not in task.CLASSES:
        raise ValueError('未知Benchmark')
    config_root = ROOT / 'experiments/03_benchmark' / dataset
    if path.parent != config_root:
        # 新合作方队列的逐卡配置放本批结果内；须由父manifest逐文件登记。
        if cfg.get('retrieval_backend') != 'partner' or not cfg.get('parent_run'):
            raise ValueError('专用配置须放在对应Benchmark目录')
        parent = local(cfg['parent_run'], ROOT / 'artifacts/runs/03_benchmark' / dataset)
        parent_manifest = json.loads((parent / 'manifest.json').read_text())
        if (not path.is_relative_to(parent) or (parent/'STOP').exists()
                or parent_manifest['worker_configs'].get(str(path.relative_to(ROOT))) != fingerprint(path)):
            raise IdentityError('合作方逐卡配置未登记或已停止')
    evaluation = tomllib.loads((config_root / 'evaluation.toml').read_text())
    frozen = tomllib.loads(local(cfg['pipeline_config']).read_text())
    original = json.loads(local('artifacts/runs/03_benchmark/tempomed/'
        'frozen_shuffle_A_20261108_01/manifest.json').read_text())['config']
    fields = ['baseline_version', 'compute_dtype', 'device', 'retrieval', 'loop', 'generation',
              'setr_gap_mode', 'extractor_gap_mode', 'source_metadata_mode']
    if any(frozen[k] != original[k] for k in fields):
        raise IdentityError('v2配置偏离已完成批次；不能静默改变循环/预算')
    scope = (cfg['purpose'], cfg['question_selection'], cfg['question_count'])
    if (type(cfg['question_count']) is not int or scope not in (
            ('performance_smoke', 'evenly_spaced_input_order', 10),
            ('benchmark_baseline', 'all_input_order', FULL_COUNTS[dataset]))
            or cfg['generation_batch_size'] != 1 or type(cfg['physical_gpu']) is not int
            or cfg['physical_gpu'] not in (0, 1)
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']
            or evaluation['dataset'] != dataset or evaluation['protocol'] != 'retrieved'
            or not evaluation['hide_publisher_annotations'] or type(cfg['reuse_index']) is not bool):
        raise ValueError('仅允许全库盲检索、固定10题Smoke或明确全量、每卡batch1；不训练/重试')
    local(cfg['index_output'], ROOT / 'artifacts/indexes' / dataset)
    local(cfg['runtime']['planned_run'], ROOT / 'artifacts/runs/03_benchmark' / dataset)
    if 'physical_gpus' in cfg and (cfg['physical_gpus'] != [0, 1] or not cfg['reuse_index']
                                 or not cfg.get('single_gpu_reference')):
        raise ValueError('双卡固定GPU0/1、复用索引和单卡参考')
    if cfg['purpose'] == 'benchmark_baseline':
        profile = 'health_48k_32k' if dataset == 'healthcontradict' else 'frozen_v2'
        independent_ab = (
            cfg.get('extractor_ab_protocol') == 'independent_full_ab_v1'
            and cfg.get('physical_gpus') is None
            and cfg['dataset'] == 'healthcontradict'
            and cfg['question_count'] == 81
            and cfg['reuse_index'] is True
            and cfg.get('extractor_mode') in {'joint', 'document_wise'}
            and cfg['physical_gpu'] == (
                0 if cfg.get('extractor_mode') == 'joint' else 1
            )
        )
        document_wise_full = (
            cfg.get('extractor_ab_protocol') == DOCUMENT_WISE_FULL
            and dataset == 'medevidence' and cfg.get('physical_gpus') is None
            and cfg.get('extractor_mode') == 'document_wise' and cfg['reuse_index'] is True
            and cfg.get('retrieval_backend', 'bge') == 'bge'
            and not cfg.get('resume_from')
            and cfg.get('length_profile') == 'document_wise_reference_48k_32k'
        )
        if document_wise_full:
            profile = 'document_wise_reference_48k_32k'
        if ((cfg.get('physical_gpus') != [0, 1] and not independent_ab and not document_wise_full)
                or cfg.get('length_profile', 'frozen_v2') != profile):
            raise ValueError('全量双卡配置或显式独立A/B协议不匹配')
    if cfg.get('source_patch') is not None:
        if (cfg['source_patch'] != SOURCE_PATCH['name']
                or fingerprint(local(SOURCE_PATCH['path']))['sha256'] != SOURCE_PATCH['after']):
            raise IdentityError('仅允许明确登记且指纹匹配的分句位置修复')
    if cfg.get('resume_from') and cfg['purpose'] != 'benchmark_baseline':
        raise ValueError('只为正式全量准备完整题目续跑，不复用Smoke答案')
    if cfg.get('retrieval_backend', 'bge') not in ('bge', 'partner'):
        raise ValueError('未知检索后端')
    if cfg.get('retrieval_backend') == 'partner':
        if cfg.get('resume_from'):
            raise ValueError('合作方失败批次续跑须另行准备，不复用本地BGE续跑入口')
        if cfg['purpose'] == 'performance_smoke':
            if 'physical_gpus' in cfg or not cfg.get('parent_run') or not cfg.get('execution_question_ids'):
                raise ValueError('合作方Smoke须由已登记队列分配题号')
        elif (cfg['question_count'] != FULL_COUNTS[dataset]
              or cfg.get('physical_gpus') != [0, 1] or cfg.get('execution_question_ids')):
            raise ValueError('合作方全量须保留该Benchmark全部原题、双卡每卡batch1')
    role_budgets(cfg, frozen)
    return cfg, evaluation, frozen


def role_budgets(cfg, frozen):
    """原v2保持原值；Health显式长度对照只增大指定输入/上下文，输出不变。"""
    budgets = generation_configs(frozen['generation'])
    profile = cfg.get('length_profile', 'frozen_v2')
    overrides = cfg.get('generation_overrides', {})
    if profile == 'frozen_v2':
        if overrides: raise ValueError('原v2不能附加未命名长度修改')
    elif profile in {'health_48k_32k', 'document_wise_reference_48k_32k'}:
        expected = {r: {'input_limit': 49152, 'context_limit': 53248} for r in ['extractor', 'judge']}
        expected['reasoner'] = {'input_limit': 32768, 'context_limit': 36864}
        reference_profile = (profile == 'document_wise_reference_48k_32k'
            and cfg['dataset'] == 'medevidence'
            and cfg.get('extractor_ab_protocol') == DOCUMENT_WISE_FULL
            and cfg.get('extractor_mode') == 'document_wise')
        if ((cfg['dataset'] != 'healthcontradict' and not reference_profile)
                or overrides != expected or cfg.get('reuse_index') is not True):
            raise ValueError('本长度对照仅Health：提取/Judge48K、回答32K，复用固定索引')
        for role, limits in overrides.items():
            budgets[role] = GenerationConfig(**limits, max_new_tokens=budgets[role].max_new_tokens)
    else:
        raise ValueError('未知长度配置，不静默覆盖v2')
    return budgets


def check_reference(cfg, questions, budgets):
    """同题重测只读原题单/输入/索引身份，不按正确答案选题。"""
    if cfg.get('length_profile', 'frozen_v2') == 'frozen_v2': return None
    reference_dataset = ('healthcontradict' if cfg.get('extractor_ab_protocol') == DOCUMENT_WISE_FULL
                         else cfg['dataset'])
    reference = local(cfg['reference_run'], ROOT / 'artifacts/runs/03_benchmark' / reference_dataset)
    manifest = json.loads((reference / 'manifest.json').read_text())
    status = json.loads((reference / 'status.json').read_text())
    if cfg.get('extractor_ab_protocol') == DOCUMENT_WISE_FULL:
        if (status['state'] != 'completed' or status['questions_completed'] != 81
                or manifest['config']['dataset'] != 'healthcontradict'
                or manifest.get('extractor_mode') != 'document_wise'
                or manifest['effective_generation'] != {r: asdict(b) for r, b in budgets.items()}):
            raise IdentityError('MedEvidence B须严格复用已完成Health B的逐角色预算')
        files = {str((reference / n).relative_to(ROOT)): fingerprint(reference / n)
                 for n in ['manifest.json', 'status.json', 'source_snapshot.tar.gz']}
        return {'run': cfg['reference_run'], 'reference_files': files,
                'changed_budgets': {}, 'reference_is_read_only': True,
                'note': 'Health B budgets retained; Med historical frozen budgets differ.'}
    if (status['state'] != 'completed' or not reference_questions_match(cfg, questions, manifest['question_ids'])
            or manifest['config']['dataset'] != cfg['dataset']
            or manifest['config']['index_output'] != cfg['index_output']):
        raise IdentityError('长度参考须对应固定10题及同一完整数据/索引，全量不得改变题目身份')
    changed = {r: {'before': asdict(generation_configs(manifest['v2_profile']['generation'])[r]),
                   'after': asdict(budgets[r])} for r in ['extractor', 'judge', 'reasoner']}
    for name, expected in manifest['index_files'].items():
        if fingerprint(local(cfg['index_output']) / name) != expected:
            raise IdentityError('长度重测的索引与参考批次不同')
    for rel, expected in manifest['input_files'].items():
        if fingerprint(local(rel)) != expected: raise IdentityError('参考数据改变')
    files = {str((reference / n).relative_to(ROOT)): fingerprint(reference / n) for n in
             ['manifest.json', 'status.json', 'source_snapshot.tar.gz', 'predictions.jsonl',
              'traces.jsonl', 'model_calls.jsonl']}
    return {'run': cfg['reference_run'], 'reference_files': files,
            'changed_budgets': changed, 'reference_is_read_only': True}


def partner_full_files(cfg, evaluation, questions, *, allow_pending_approval=False):
    """全量在线检索的CPU范围检查；只读已入库语料及本批批准，不发送API。"""
    sys.path.insert(0, str(ROOT/'experiments/03_benchmark/tempomed/partner_rag'))
    import online_retriever as online
    settings = cfg['partner']
    bundle = local(settings['bundle'])
    manifest, _, catalog = online.load_catalog(bundle, settings['collection'], 'full')
    corpus, _ = task.runtime_inputs(local(evaluation['runtime_data']))
    if (manifest.get('dataset') != cfg['dataset'] or set(corpus) != set(catalog)
            or any(corpus[k].candidate != catalog[k] for k in corpus)):
        raise IdentityError('合作方全量包与原BGE文段、来源或Benchmark身份不同')
    approval = json.loads(local(settings['approval_file']).read_text())
    ids = [q.question_id for q in questions]
    if (approval.get('approved_query_ids') != ids
            or approval.get('max_retrieve_requests') != len(ids)*4):
        raise IdentityError('全量API批准题单或请求上限与实际范围不一致')
    if allow_pending_approval and approval.get('approved') is False:
        # 仅CPU准备允许检查待批准模板；不更改批准状态，也不执行API。
        online.client.check_full_package_scope(manifest, settings['collection'])
        if (approval.get('schema') != 'text_evidence_partner_execution_approval_v1'
                or approval.get('dataset') != cfg['dataset'] or approval.get('data_transfer_approved') is not True
                or approval.get('collection') != settings['collection']
                or approval.get('base_url') != 'http://127.0.0.1:18191'
                or approval.get('embedding_model') != 'qwen3-embedding-0.6B'
                or approval.get('approved_operations') != ['retrieve']
                or approval.get('chunks_sha256') != manifest['files']['chunks.jsonl']['sha256']
                or approval.get('queries_sha256') != manifest['files']['queries.jsonl']['sha256']):
            raise IdentityError('待批准API模板的数据、地址、集合或操作不一致')
    else:
        online.client.require_operation(manifest, settings['collection'], 'http://127.0.0.1:18191',
            'qwen3-embedding-0.6B', 'retrieve', approval)
    online.client.require_completed_import(local(settings['import_log']), manifest, settings['collection'],
        'http://127.0.0.1:18191', 'qwen3-embedding-0.6B')
    paths = [bundle/'windows/full'/n for n in ('manifest.json','chunks.jsonl','queries.jsonl')]
    paths += [bundle/'linux_only/chunk_sources.jsonl', local(settings['approval_file']),local(settings['import_log'])]
    paths += [Path(online.__file__).parent/n for n in ('online_retriever.py','windows_client.py','export.py')]
    return {str(p.relative_to(ROOT)):fingerprint(p) for p in paths}


def select_questions(questions, count):
    """只按输入文件位置均匀取样，含首尾；不读标签/历史错题。"""
    if type(count) is not int or not 2 <= count <= len(questions):
        raise ValueError('题量无效')
    positions = [i * (len(questions) - 1) // (count - 1) for i in range(count)]
    return tuple(questions[i] for i in positions)


def run_questions(questions, cfg):
    """只按固定输入顺序选题；全量包括Smoke题，全部重新推理，不读取旧预测。"""
    if len({q.question_id for q in questions}) != len(questions):
        raise IdentityError('固定输入含重复问题ID')
    if cfg['purpose'] == 'performance_smoke':
        return select_questions(questions, cfg['question_count'])
    if (cfg['purpose'] != 'benchmark_baseline' or cfg['question_selection'] != 'all_input_order'
            or cfg['question_count'] != FULL_COUNTS[cfg['dataset']] or len(questions) != cfg['question_count']):
        raise IdentityError('全量题数与固定数据不一致，不静默抽题或漏题')
    return tuple(questions)


def reference_questions_match(cfg, questions, reference_ids):
    expected = select_questions(questions, 10) if cfg['purpose'] == 'benchmark_baseline' else questions
    return reference_ids == [q.question_id for q in expected]


def question_shard(questions, shard, expected_count=10):
    if (type(shard) is not int or shard not in (0, 1) or type(expected_count) is not int
            or not 0 <= expected_count <= max(FULL_COUNTS.values()) or len(questions) != expected_count):
        raise ValueError('分卡数量须与明确题单一致，奇偶位置各处理一次')
    return tuple(questions[shard::2])


def check_source_file(cfg, rel, expected):
    actual = fingerprint(local(rel))
    if actual == expected:
        return
    if (cfg.get('source_patch') == SOURCE_PATCH['name'] and rel == SOURCE_PATCH['path']
            and expected['sha256'] == SOURCE_PATCH['before'] and actual['sha256'] == SOURCE_PATCH['after']):
        return
    verify_recorded_input(rel, expected, ROOT)


def resume_predictions(cfg, evaluation, questions):
    """只复用失败全量里已完整落盘的题；保留普通异常，不恢复半道题的上下文。"""
    if not cfg.get('resume_from'):
        return [], None
    source = local(cfg['resume_from'], ROOT / 'artifacts/runs/03_benchmark' / cfg['dataset'])
    old = json.loads((source / 'manifest.json').read_text())
    status = json.loads((source / 'status.json').read_text())
    known = {q.question_id:q for q in questions}
    if status['state'] != 'failed' or old['question_ids'] != list(known):
        raise IdentityError('续跑只接受同题单的已停止失败全量')
    ignored = {'runtime', 'resume_from', 'source_patch'}
    if any(old['config'].get(k) != cfg.get(k) for k in (set(old['config']) | set(cfg)) - ignored):
        raise IdentityError('续跑不能改变Baseline题单、模型/预算或循环设置')
    orchestration = {'experiments/03_benchmark/common/run_classification.py',
                     'experiments/03_benchmark/common/run_dual_classification.py'}
    old_config = old['config']['runtime']['approved_config']
    for rel, expected in old['watched_files'].items():
        if rel in orchestration:
            continue  # 只允许当前显式续跑调度；原实现保存在旧批逐卡源码归档。
        if rel == old_config:
            current = tomllib.loads(local(rel).read_text())
            if {k:v for k,v in current.items() if k != 'runtime'} != {k:v for k,v in old['config'].items() if k != 'runtime'}:
                raise IdentityError('旧配置除授权登记以外发生变化')
        else:
            check_source_file(cfg, rel, expected)
    models = tomllib.loads((ROOT/'configs/local.toml').read_text())['models']
    frozen = tomllib.loads(local(cfg['pipeline_config']).read_text())
    budgets = {r:asdict(b) for r,b in role_budgets(cfg, frozen).items()}
    rows, files, seen = [], {}, set()
    for gpu in old['config']['physical_gpus']:
        folder = source / f'gpu{gpu}'
        manifest = json.loads((folder/'manifest.json').read_text())
        worker_status = json.loads((folder/'status.json').read_text())
        if (manifest['config']['dataset'] != cfg['dataset'] or manifest['effective_generation'] != budgets
                or any(models.get(k) != v for k,v in manifest['models'].items())):
            raise IdentityError('旧批模型身份或生成预算与续跑不一致')
        for rel, expected in manifest['input_files'].items():
            if fingerprint(local(rel)) != expected:raise IdentityError('旧批固定输入改变')
        for name, expected in manifest['index_files'].items():
            if fingerprint(local(cfg['index_output'])/name) != expected:raise IdentityError('旧批索引改变')
        part = read_rows(folder/'predictions.jsonl')
        if (len(part) != worker_status['questions_completed']
                or [r['question_id'] for r in part] != manifest['question_ids'][:len(part)]):
            raise IdentityError('旧批预测不是已登记题单的完整前缀')
        for row in part:
            qid = row['question_id']
            if (qid not in known or qid in seen or row['question'] != known[qid].question
                    or row['classification_valid'] != (task.parse_answer(cfg['dataset'], row['raw_output']) is not None)):
                raise IdentityError('旧题身份或预测字段不一致；不能修改或挑选复用结果')
            seen.add(qid); rows.append(row)
        for name in ['manifest.json','status.json','source_snapshot.tar.gz','predictions.jsonl',
                     'traces.jsonl','model_calls.jsonl','run.log']:
            p=folder/name; files[str(p.relative_to(ROOT))]=fingerprint(p)
    if not rows or len(rows) >= len(questions):
        raise IdentityError('续跑应保留部分完整题目，并有剩余题目')
    for name in ['manifest.json','status.json']:
        p=source/name; files[str(p.relative_to(ROOT))]=fingerprint(p)
    rows.sort(key=lambda r:list(known).index(r['question_id']))
    return rows, {'source_run':cfg['resume_from'], 'files':files,
                  'reused_count':len(rows), 'partial_questions_restart_from_turn_one':True}


class ClassificationRoles(QwenRoles):
    def __init__(self, dataset, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.answer_system_prompt += (
            '\nThis is a fixed-category medical QA task. Use an exact category string in answer: '
            + json.dumps(task.CLASSES[dataset]) + '. Also include a short explanation field '
            'and keep citation_ids. The explanation is not an answer category. '
            'Do not invent missing evidence; an unrecognized answer is recorded as invalid.')


class TextCatalog:
    """只读取已固定语料内的原生标题/日期；不碰答案、立场或题目文献名单。"""
    def __init__(self, corpus):
        self.documents = {}
        for item in corpus.values():
            s = item.candidate.source
            date = s.date
            year = date[:4] if isinstance(date, str) and re.match(r'^(19|20)\d{2}(?:\D|$)', date) else None
            row = {'document_id': s.document_id,
                'title': s.section_path[0] if s.section_path else None,
                'publication_date_as_released': date, 'publication_year_as_released': year,
                'confirmed_guideline_version': s.version, 'effective_date': None,
                'version_relationship': None}
            if s.document_id in self.documents and self.documents[s.document_id] != row:
                raise IdentityError('同一来源的原生标题/日期不一致')
            self.documents[s.document_id] = row

    def metadata(self, document_id):
        return dict(self.documents[document_id])


def real_ports(retriever, selector, roles, backend='bge'):
    """本地端口验证encoder身份；在线端口验证远程Retriever，不能混用。"""
    if backend == 'partner':
        sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/tempomed/partner_rag'))
        from online_retriever import OnlinePartnerPorts
        return OnlinePartnerPorts(retriever, selector, roles)
    if backend != 'bge':
        raise ValueError('未知真实检索后端')
    return ModelPorts(retriever, selector, roles)


def evidence_locations(evidence, corpus):
    """证据→chunk位置→原title/content位置；格式拼接符不冒充原文字符。"""
    item = corpus[evidence['candidate_id']].candidate
    a, z = evidence['start'], evidence['end']
    if not 0 <= a < z <= len(item.text) or item.text[a:z] != evidence['text']:
        raise IdentityError('证据与原块不一致')
    result = []
    for span in item.structure_refs['source_map']:
        x, y = max(a, span['render_start']), min(z, span['render_end'])
        if x >= y or span['origin'] is None:
            continue
        origin = span['origin']
        start = origin['char_start'] + x - span['render_start']
        result.append({'field': origin['field'], 'char_start': start, 'char_end': start + y - x,
            'evidence_char_start': x - a, 'evidence_char_end': y - a,
            'source_locator': item.structure_refs['source_locator']})
    return result


def save_trace(trace, corpus, stream):
    """提取失败时extracted_evidence原样为null；保存原失败原因，不再触发次生异常。"""
    def write():
        stream.write(json.dumps(trace, ensure_ascii=False) + '\n'); stream.flush()
    try:
        extracted = trace.get('extracted_evidence')
        if extracted is not None and type(extracted) is not list:
            raise IdentityError('提取记录类型不一致')
        trace['extracted_evidence_locations'] = {e['evidence_id']: evidence_locations(e, corpus)
                                                for e in (extracted or [])}
    except Exception as exc:
        trace['source_mapping_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        write()
        raise
    write()


class FixtureBackend:
    """预设两轮返回，只检验数据传递；不产生模型预测或医学判断。"""
    model_weights_loaded = False
    gpu_used = False

    def __init__(self, dataset):
        self.dataset, self.turn, self.calls = dataset, 0, []

    def generate(self, messages, *, role, config):
        payload = json.loads(messages[1]['content']) if role != 'setr' else None
        if role == 'setr':
            self.turn += 1
            value = '### Final Selection: [1]'
        elif role == 'extractor':
            value = json.dumps({'evidence_global_ids': [s['id'] for s in payload['SENTENCES'][:1]]})
        elif role == 'judge':
            value = json.dumps({'sufficient': self.turn % 2 == 0, 'gap_items': [] if self.turn % 2 == 0 else
                [{'category': 'attribute', 'target': 'CPU fixture', 'slot': 'definition',
                  'description': 'Find detailed applicability conditions; CPU branch check only.'}]})
        else:
            value = json.dumps({'answer': task.CLASSES[self.dataset][0],
                'explanation': 'CPU fixture only; not a clinical prediction.',
                'citation_ids': [r['evidence_id'] for r in payload['EVIDENCE'][:1]]})
        self.calls.append({'role': role, 'messages': messages})
        return RawOutput(value)


def cpu_check(config):
    from unittest.mock import patch
    from run_gap_selection import ADAPTER
    cfg, evaluation, frozen = load_config(config)
    corpus, all_questions = task.runtime_inputs(local(evaluation['runtime_data']))
    selected = run_questions(all_questions, cfg)
    questions = select_questions(selected, 10) if cfg['purpose'] == 'benchmark_baseline' else selected
    backend = FixtureBackend(cfg['dataset'])
    budgets = role_budgets(cfg, frozen)
    reference = check_reference(cfg, selected, budgets)
    roles = ClassificationRoles(cfg['dataset'], backend, {k: v for k, v in budgets.items() if k != 'setr'},
        citation_id_mode='call_local', document_order_mode='per_turn')
    candidates = [r.candidate for r in list(corpus.values())[:20]]

    class Ports:
        simulation = True
        runtime = {'gpu_used': False, 'model_weights_loaded': False}
        selector = SetRSelector(backend, budgets['setr'])
        document_order_mode = 'per_turn'
        def retrieve(self, query, turn):
            return tuple(RetrievalHit(c, i, 1. / i) for i, c in enumerate(candidates, 1))
        def split(self, c): return roles.split(c)
        def judge(self, *args): return roles.judge(*args)
        def answer(self, *args, **kwargs): return roles.answer(*args, **kwargs)
        def answer_citation_id_map(self, evidence): return roles.answer_citation_id_map(evidence)

    base = Ports(); base.roles = roles
    ports, pipeline = baseline.assemble_pipeline(frozen, base, corpus, TextCatalog(corpus))
    ports.extractor_mode = cfg.get('extractor_mode', 'joint')
    for q in questions:
        with patch.object(ADAPTER, 'run_pipeline', run_simulation):
            state = pipeline(q.question_id, q.question, LoopConfig(**frozen['loop']), ports)
        if state.stop_reason != 'sufficient' or len(state.traces) != 2:
            raise IdentityError('CPU两轮接口分支未通过')
        for trace in state.traces:
            for e in trace.get('extracted_evidence', []): evidence_locations(e, corpus)
        if state.traces[1]['extractor_gap_context']['gap_items'] != state.traces[0]['gap_items']:
            raise IdentityError('完整Gap未到达下一轮提取器')
    print(f'[CPU] {cfg["dataset"]}: 名单{len(selected)}题，{len(questions)}题×预设2轮；分类/Gap/来源/引用通过；'
          '没有加载模型、计算向量或使用GPU。')
    print('[questions] ' + json.dumps([q.question_id for q in questions]))
    if reference:
        print('[length] ' + json.dumps(reference['changed_budgets']))


def cpu_check_sentences(config):
    """全库原文位置检查；续跑另逐轮比对已完成题目的原分句和句子编号。"""
    cfg, evaluation, frozen = load_config(config)
    corpus, all_questions = task.runtime_inputs(local(evaluation['runtime_data']))
    questions = run_questions(all_questions, cfg)
    budgets = role_budgets(cfg, frozen)
    roles = ClassificationRoles(cfg['dataset'], FixtureBackend(cfg['dataset']),
        {k:v for k,v in budgets.items() if k != 'setr'})
    failures, sentences = [], 0
    for n, item in enumerate(corpus.values(), 1):
        try:
            sentences += len(roles.split(item.candidate))
        except IdentityError as exc:
            failures.append((item.candidate.candidate_id, str(exc)))
        if n % 2000 == 0:
            print(f'[CPU split] {cfg["dataset"]} {n}/{len(corpus)}', flush=True)
    if failures:
        raise IdentityError(f'分句位置检查失败{len(failures)}块；示例={failures[:3]}')
    old_maps = 0
    reused, provenance = resume_predictions(cfg, evaluation, questions)
    if provenance:
        done = {r['question_id'] for r in reused}
        source = local(provenance['source_run'])
        for gpu in [0, 1]:
            for trace in read_rows(source/f'gpu{gpu}/traces.jsonl'):
                if trace['question_id'] in done and 'sentence_map' in trace:
                    selected = [corpus[k].candidate for k in trace['setr_selected_ids']]
                    if [asdict(s) for s in make_sentences(selected, roles)] != trace['sentence_map']:
                        raise IdentityError('已完成题目的句子文本、编号或来源位置改变')
                    old_maps += 1
    print(f'[CPU split passed] {cfg["dataset"]}: chunks={len(corpus)} sentences={sentences}; '
          f'reused_questions={len(reused)} unchanged_historical_sentence_maps={old_maps}; '
          '未加载模型/编码/使用GPU', flush=True)


def run(config, run_dir, shard=None, *, extractor_mode="joint"):
    cfg, evaluation, frozen = load_config(config)
    if cfg.get('extractor_ab_protocol') in {'independent_full_ab_v1', DOCUMENT_WISE_FULL}:
        if (shard is not None
                or extractor_mode != cfg.get('extractor_mode')):
            raise ValueError('独立A/B配置与Extractor模式或分片不匹配')
    baseline.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if run_dir != cfg['runtime']['planned_run']:
        raise IdentityError('与本批预定目录不一致')
    path = local(run_dir, ROOT / 'artifacts/runs/03_benchmark' / cfg['dataset'])
    if shard is not None:
        if cfg.get('physical_gpus') != [0, 1]: raise ValueError('分卡必须有显式双卡配置')
        question_shard(tuple(range(cfg['question_count'])), shard, cfg['question_count'])
        parent_manifest = json.loads((path / 'manifest.json').read_text())
        for rel, expected in parent_manifest['watched_files'].items():
            if fingerprint(local(rel)) != expected: raise IdentityError('双卡启动前输入/代码改变')
        cfg = {**cfg, 'physical_gpu': cfg['physical_gpus'][shard]}
        path = path / ('gpu' + str(cfg['physical_gpu']))
    elif 'physical_gpus' in cfg:
        raise ValueError('双卡配置须通过run_dual_classification.py启动')
    path.mkdir(parents=True, exist_ok=True)
    lock = (path / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (path / 'status.json').exists():
        raise FileExistsError('已有运行状态，不重启/覆盖')
    started = time.monotonic()
    status = {'state': 'running', 'pid': os.getpid(), 'questions_completed': 0,
        'started_at': datetime.now(timezone.utc).isoformat(), 'gpu_used': False,
        'training': False, 'automatic_retry': False}
    outputs, question_times = [], []
    def stage(name):
        status['stage'] = name; baseline.write_json(path / 'status.json', status)
        print('[stage] ' + name, flush=True)
    try:
        stage('preflight'); probe = baseline.probe_gpu(cfg['physical_gpu'])
        version = local(evaluation['runtime_data'])
        corpus, questions = task.runtime_inputs(version)
        questions = run_questions(questions, cfg)
        budgets = role_budgets(cfg, frozen)
        reference = check_reference(cfg, questions, budgets)
        if cfg.get('retrieval_backend') == 'partner' and cfg['purpose'] == 'performance_smoke':
            requested = cfg['execution_question_ids']
            if (len(requested) != len(set(requested)) or not requested
                    or not set(requested) <= {q.question_id for q in questions}):
                raise IdentityError('合作方Smoke分片题号超出固定10题')
            questions = tuple(q for q in questions if q.question_id in requested)
        if shard is not None:
            if parent_manifest['question_ids'] != [q.question_id for q in questions]:
                raise IdentityError('父子进程完整题单不一致')
            reused_ids = set(parent_manifest.get('reused_question_ids', []))
            pending = tuple(q for q in questions if q.question_id not in reused_ids)
            questions = question_shard(pending, shard, len(pending))
            if parent_manifest['shards'][str(shard)] != [q.question_id for q in questions]:
                raise IdentityError('父子进程剩余题单或分卡不一致')
        local_cfg = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        stage('model_file_checks')
        qwen_path, setr_path, _, setr_files = baseline.verify_assets(local_cfg, assets)
        paths = list(dict.fromkeys([Path(__file__).resolve(), Path(task.__file__).resolve(), local(config),
            local(cfg['pipeline_config']), *baseline.source_paths(local(cfg['pipeline_config'])),
            *list((ROOT / 'experiments/02_research/07_gap_selection').glob('*.py')),
            local('experiments/03_benchmark/' + cfg['dataset'] + '/evaluation.toml')]))
        if shard is not None: paths.append(Path(__file__).with_name('run_dual_classification.py'))
        if cfg.get('retrieval_backend') == 'partner':
            partner_dir = ROOT / 'experiments/03_benchmark/tempomed/partner_rag'
            paths += [partner_dir / n for n in ['online_retriever.py', 'windows_client.py', 'export.py']]
        watched = {str(p.relative_to(ROOT)): fingerprint(p) for p in paths}
        inputs = {str(p.relative_to(ROOT)): fingerprint(p) for p in
            [version / 'manifest.json', version / 'inputs/questions.jsonl', version / 'inputs/corpus.jsonl']}
        data_manifest = json.loads((version / 'manifest.json').read_text())
        if data_manifest['dataset'] != cfg['dataset']:
            raise IdentityError('配置与固定数据版本的Benchmark身份不一致')
        manifest = {'mode': 'real_model_' + cfg['purpose'], 'config': cfg, 'v2_profile': frozen,
            'source_patch': SOURCE_PATCH if cfg.get('source_patch') else None,
            'effective_generation': {r: asdict(b) for r, b in budgets.items()},
            'length_comparison': reference,
            'question_ids': [q.question_id for q in questions], 'source_files': watched,
            'input_files': inputs, 'initial_gpu_probe': probe, 'setr_files': setr_files,
            'models': {k: local_cfg['models'][k] for k in ['bge_m3', 'setr_round3_epoch1', 'qwen3_4b_instruct_2507']},
            'model_labels_visible': False, 'question_document_filter': False,
            'official_protocol_reproduction': False, 'training': False, 'smoke_predictions_reused': False}
        baseline.write_json(path / 'manifest.json', manifest)
        with tarfile.open(path / 'source_snapshot.tar.gz', 'x:gz') as archive:
            for p in paths: archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        baseline.probe_gpu(cfg['physical_gpu'])
        if cfg.get('retrieval_backend') == 'partner':
            stage('partner_retriever_checks')
            sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/tempomed/partner_rag'))
            from online_retriever import PartnerRetriever
            settings = cfg['partner']
            retriever = PartnerRetriever(local(settings['bundle']), settings['collection'], path/'retrieval',
                scope='full', topk=20, timeout_seconds=120, max_requests=len(questions)*4,
                approval_file=local(settings['approval_file']), import_log=local(settings['import_log']),
                embedding_model='qwen3-embedding-0.6B')
            if (set(retriever.catalog) != set(corpus) or any(
                    retriever.catalog[k] != corpus[k].candidate for k in corpus)):
                raise IdentityError('合作方语料正文/ID/来源与冻结BGE语料不一致')
            approval = json.loads(local(settings['approval_file']).read_text())
            if (retriever.base_url != 'http://127.0.0.1:18191'
                    or not {q.question_id for q in questions} <= set(approval['approved_query_ids'])):
                raise IdentityError('合作方地址或题号超出批准范围')
            encoding = {'backend': 'partner', 'embedding_model_requested': 'qwen3-embedding-0.6B',
                        'actual_revision': None, 'collection': settings['collection']}
            status['index_seconds'] = 0
            manifest['index_files'] = {}
            manifest['models'].pop('bge_m3')
        else:
            stage('bge_load_and_index')
            encoder = BgeM3Encoder.from_local(baseline.shared.model_path(local_cfg, 'bge_m3'),
                expected_revision=assets['bge_m3']['revision'], device='cuda:0', compute_dtype='bfloat16',
                batch_size=frozen['retrieval']['batch_size'], max_length=frozen['retrieval']['max_length'])
            status['gpu_used'] = True
            index_path = local(cfg['index_output'], ROOT / 'artifacts/indexes' / cfg['dataset'])
            t = time.monotonic()
            if cfg['reuse_index']:
                index = DenseIndex.load(index_path, tuple(corpus.values()), encoder.spec)
            else:
                if index_path.exists(): raise FileExistsError('已有索引，不覆盖或静默复用')
                index = DenseIndex.build(tuple(corpus.values()), encoder); index.save(index_path)
            status['index_seconds'] = time.monotonic() - t
            manifest['index_files'] = {n: fingerprint(index_path / n) for n in ['manifest.json', 'vectors.npy']}
            retriever = DenseRetriever(index, encoder, top_k=20)
            encoding = asdict(encoder.spec)
        baseline.write_json(path / 'manifest.json', manifest)
        current = {'question_id': None}
        with ExitStack() as stack:
            streams = {n: stack.enter_context((path / (n + '.jsonl')).open('x'))
                       for n in ['model_calls', 'traces', 'predictions']}
            def emit(name, row):
                streams[name].write(json.dumps(row, ensure_ascii=False) + '\n'); streams[name].flush()
            def call_sink(row): emit('model_calls', {'question_id': current['question_id'], **row})
            def trace_sink(row):
                save_trace(row, corpus, streams['traces'])
            stage('setr_and_qwen_load')
            status['gpu_used'] = True
            setr = TransformersChatBackend.from_local(setr_path, asset_id='setr_round3_epoch1',
                model_type='llama', device='cuda:0', compute_dtype='bfloat16', call_sink=call_sink)
            qwen = TransformersChatBackend.from_local(qwen_path, asset_id='qwen3_4b_instruct_2507',
                model_type='qwen3', device='cuda:0', compute_dtype='bfloat16', call_sink=call_sink)
            roles = ClassificationRoles(cfg['dataset'], qwen, {k: v for k, v in budgets.items() if k != 'setr'},
                citation_id_mode='call_local', document_order_mode='per_turn')
            ports, pipeline = baseline.assemble_pipeline(frozen,
                real_ports(retriever, SetRSelector(setr, budgets['setr']), roles,
                           cfg.get('retrieval_backend', 'bge')), corpus, TextCatalog(corpus))

            if extractor_mode not in {"joint", "document_wise"}:
                raise ValueError("Invalid extractor_mode")

            ports.extractor_mode = extractor_mode
            if getattr(ports, "extractor_mode", None) != extractor_mode:
                raise RuntimeError("Extractor mode was not installed")

            manifest["extractor_mode"] = extractor_mode
            import torch
            import transformers
            manifest['environment'] = {'python': sys.version, 'torch': torch.__version__,
                'transformers': transformers.__version__, 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0), 'encoding': encoding,
                'answer_system_prompt': roles.answer_system_prompt}
            baseline.write_json(path / 'manifest.json', manifest)
            for number, q in enumerate(questions, 1):
                if (path / 'STOP').exists() or (shard is not None and (path.parent / 'STOP').exists()):
                    raise RuntimeError('本批收到STOP，停止且不重试')
                stage('question_' + str(number)); current['question_id'] = q.question_id
                if cfg.get('retrieval_backend') == 'partner':
                    retriever.begin_question(q.question_id, q.question)
                t = time.monotonic(); sample_error = None
                try:
                    state = pipeline(q.question_id, q.question, LoopConfig(**frozen['loop']), ports, trace_sink=trace_sink)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, NotImplementedError) as exc:
                    sample_error = {'type': type(exc).__name__, 'message': str(exc)}; state = None
                elapsed = time.monotonic() - t; question_times.append(elapsed)
                raw = next((r.get('reasoner_raw', {}).get('text') for r in reversed(state.traces)
                            if r.get('reasoner_raw')), None) if state else None
                answer = state.final_answer if state else None
                # 引用/格式没有通过主循环时，不凭raw中的答案字段给分；原始调用另存。
                row = {'question_id': q.question_id, 'question': q.question,
                    'raw_output': raw if answer else None, 'reasoner_raw_output': raw,
                    'answer': answer, 'sample_error': sample_error,
                    'stop_reason': state.stop_reason if state else 'sample_processing_error',
                    'turns': len(state.traces) if state else None, 'elapsed_seconds': elapsed,
                    'final_evidence': [asdict(e) for e in state.memory.view()] if state else [],
                    'document_selection_history': state.document_selection_history if state else []}
                row['classification_valid'] = task.parse_answer(cfg['dataset'], row['raw_output']) is not None
                row['needs_review'] = ([] if row['classification_valid'] else ['invalid_or_missing_answer'])
                if answer and state.memory.view() and not answer['citation_ids']:
                    row['needs_review'].append('answer_without_citations')
                emit('predictions', row); outputs.append(row)
                status['questions_completed'] = number
                baseline.write_json(path / 'status.json', status)
                print(f'[question] {number}/{len(questions)} {q.question_id} {elapsed:.1f}s '
                      f'turns={row["turns"]} stop={row["stop_reason"]}', flush=True)
            status['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
            status['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
        for rel, expected in {**watched, **inputs}.items():
            if fingerprint(ROOT / rel) != expected: raise IdentityError('运行期间代码/配置/数据改变：' + rel)
        for n, expected in manifest['index_files'].items():
            if fingerprint(index_path / n) != expected: raise IdentityError('运行期间索引改变')
        if reference:
            for rel, expected in reference['reference_files'].items():
                if fingerprint(local(rel)) != expected: raise IdentityError('运行期间参考批次改变')
        # 模型调用全部结束、预测已关盘后才读取标签。只聊天/日志汇报，不新建结果总结JSON。
        if fingerprint(version / 'evaluation/labels.jsonl') != data_manifest['outputs']['evaluation/labels.jsonl']:
            raise IdentityError('评分标签与固定版本不一致')
        ids = {q.question_id for q in questions}
        labels = [r for r in read_rows(version / 'evaluation/labels.jsonl') if r['question_id'] in ids]
        score = task.score_answers(cfg['dataset'], labels, outputs)
        print('[score] ' + json.dumps(score), flush=True)
        print(f'[timing] mean={statistics.mean(question_times):.1f}s median={statistics.median(question_times):.1f}s '
              f'max={max(question_times):.1f}s; index={status["index_seconds"]:.1f}s; '
              + ('Smoke不是正式成绩；全量估时需同时看轮数/长输入/异常率。'
                 if cfg['purpose'] == 'performance_smoke' else '全量分卡结果，最终成绩由父进程合并全部题目。'), flush=True)
        complete = [r['elapsed_seconds'] for r in outputs if r['classification_valid']]
        print(f'[timing_valid] n={len(complete)}/{len(questions)} '
              f'mean_seconds={statistics.mean(complete) if complete else None}; '
              f'turns={[r["turns"] for r in outputs]}; '
              f'peak_allocated_GiB={status["peak_allocated_bytes"] / 2**30:.2f}', flush=True)
        status.update(state='completed', stage='finished')
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc)); raise
    finally:
        status.update(finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        baseline.write_json(path / 'status.json', status); lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--check-sentences', action='store_true')
    parser.add_argument('--shard', type=int)
    parser.add_argument('--extractor-mode', choices=['joint', 'document_wise'], default='joint')
    args = parser.parse_args()
    if args.check_sentences: cpu_check_sentences(args.config)
    elif args.check: cpu_check(args.config)
    elif args.run_dir: run(args.config, args.run_dir, args.shard, extractor_mode=args.extractor_mode)
    else: parser.error('真实运行需要--run-dir及本批批准；CPU准备使用--check')
