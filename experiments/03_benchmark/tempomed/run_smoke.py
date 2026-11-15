#!/usr/bin/env python3
"""TempoMed真实推理：10题Smoke或双卡分题；每题独立状态，预测冻结后计分。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as task
from prepare_tempomed_context import FormattingOnlyEvidence
from medical_conflict_rag.contracts import IdentityError, LoopConfig
from medical_conflict_rag.data import Question, fingerprint, load_inputs, read_rows
from medical_conflict_rag.generation import TransformersChatBackend, generation_configs
from medical_conflict_rag.model_ports import (EXTRACTOR_SYSTEM_PROMPT, SUFF_SYSTEM_PROMPT,
    S2G_COMMIT, ModelPorts, SetRSelector)
from medical_conflict_rag.pipeline import run_pipeline
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever

# 复用既有逐批授权门控、资产路径和原子写入；不调用旧cpgQA入口。
SHARED_PATH = ROOT / 'experiments/01_baseline/04_pipeline_qa/run_smoke.py'
SPEC = importlib.util.spec_from_file_location('shared_smoke', SHARED_PATH)
shared = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shared)
write_json = shared.write_json


def select_questions(questions, smoke, count):
    if type(count) is not int or count != 10:
        raise ValueError('本批仅允许先1题再累计10题')
    ids = smoke['smoke_ids']
    if (len(ids) != count or len(set(ids)) != count or smoke['pilot_ids'] != ids[:1]
            or smoke['variant'] != 'shuffle_1'):
        raise IdentityError('Smoke名单或排列不一致')
    expected = [q.question_id for q in questions if q.question_id.endswith(':view:shuffle_1')][:count]
    if ids != expected:
        raise IdentityError('名单必须保持原文件顺序，不能按答案选择')
    by_id = {q.question_id: q for q in questions}
    return tuple(by_id[qid] for qid in ids)


def baseline_questions(questions, variants, count):
    """按输入原序取完整721题排列；只看输入ID，不打开标签。"""
    if (not variants or len(set(variants)) != len(variants) or
            any(v not in task.VARIANTS for v in variants) or
            type(count) is not int or count != 721 * len(variants)):
        raise ValueError('每种排列必须包含全部721题，不能按答案挑题')
    selected = tuple(q for q in questions if q.question_id.rsplit(':view:', 1)[-1] in variants)
    if len(selected) != count or len({q.question_id for q in selected}) != count:
        raise IdentityError('题目丢失或ID重复')
    original_ids = None
    for variant in variants:
        group = [q.question_id.rsplit(':view:', 1)[0] for q in selected
                 if q.question_id.endswith(':view:' + variant)]
        # 官方发布题号0—730中有空缺，共721题；保留题号，不能重编成0—720。
        indices = [int(qid.rsplit(':idx:', 1)[-1]) for qid in group]
        if (len(group) != 721 or indices != sorted(set(indices)) or indices[0] < 0
                or (original_ids is not None and group != original_ids)):
            raise IdentityError('必须保留原始问题身份、完整数量和文件顺序')
        original_ids = group
    return selected


def question_shard(questions, rank, workers):
    if type(rank) is not int or type(workers) is not int or not 0 <= rank < workers:
        raise ValueError('分卡编号无效')
    return tuple(questions[rank::workers])


def merge_predictions(expected, parts):
    """合并不同GPU的预测；缺题/重复/越界均停止，不重新推理或覆盖。"""
    ids = [q.question_id for q in expected]
    found = {}
    for rows in parts:
        for row in rows:
            qid = row['question_id']
            if qid in found or qid not in ids:
                raise IdentityError('分卡结果重复或包含额外题目')
            found[qid] = row
    if set(found) != set(ids):
        raise IdentityError('分卡结果未覆盖全部预定问题')
    return [found[qid] for qid in ids]


def verify_assets(local, assets):
    qwen = shared.model_path(local, 'qwen3_4b_instruct_2507')
    certificate = json.loads((ROOT / assets['qwen3_4b_instruct_2507']['identity_certificate']).read_text())
    if (certificate['status'] != 'hf_runtime_identity_verified'
            or certificate['revision'] != assets['qwen3_4b_instruct_2507']['revision']):
        raise IdentityError('Qwen固定版本未确认')
    for row in certificate['checks']:
        path = (qwen / row['path']).resolve()
        if not path.is_relative_to(qwen) or fingerprint(path) != {k: row[k] for k in ('bytes', 'sha256')}:
            raise IdentityError('Qwen文件已变化')
    setr = shared.model_path(local, 'setr_round3_epoch1')
    inventory = ROOT / 'artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/checksums.jsonl'
    files = [r for r in read_rows(inventory) if r['scope'] == 'setr_round3_engineering_baseline']
    if len(files) != 8:
        raise IdentityError('SetR完整文件清单缺失')
    for row in files:
        if Path(row['path']).parent != setr or fingerprint(Path(row['path'])) != {k: row[k] for k in ('bytes', 'sha256')}:
            raise IdentityError('SetR权重或配置已变化')
    return qwen, setr, certificate, files


class GpuBusyError(RuntimeError):
    pass


def probe_gpu(physical_gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(physical_gpu):
        raise IdentityError('必须显式绑定本次批准的物理GPU')
    output = subprocess.run(['nvidia-smi', '--id=' + str(physical_gpu),
        '--query-gpu=index,name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader'],
        check=True, text=True, capture_output=True).stdout.strip()
    fields = [v.strip() for v in output.split(',')]
    if int(fields[3].split()[0]) != 0 or int(fields[4].split()[0]) != 0:
        raise GpuBusyError('指定GPU已有占用，停止且不操作其他进程；实际状态：' + output)
    return output


def wait_for_gpu_release(physical_gpu, timeout=10.):
    """仅两组正常交接时等待读数归零；发现计算进程立即停止，不重试模型任务。"""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return probe_gpu(physical_gpu)
        except GpuBusyError as exc:
            processes = subprocess.run(['nvidia-smi', '--id=' + str(physical_gpu),
                '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                check=True, text=True, capture_output=True).stdout.strip()
            if processes or time.monotonic() >= deadline:
                raise GpuBusyError(f'{exc}；计算进程PID={processes or "无"}') from exc
            print(f'[resource] 前一组已退出，等待读数恢复空闲：{exc}', flush=True)
            time.sleep(min(.5, max(0., deadline - time.monotonic())))


def attach_sources(trace, corpus, cache):
    # 解析失败时extracted_evidence可能仍为None；也必须保留失败轮，不能掩盖原错误。
    trace['evidence_source_fragments'] = []
    for evidence in trace.get('extracted_evidence') or []:
        candidate = corpus[evidence['candidate_id']].candidate
        if candidate.text[evidence['start']:evidence['end']] != evidence['text']:
            raise IdentityError('Evidence text differs from its recorded candidate slice')
        try:
            mapping = task.evidence_sources(candidate, evidence, cache)
            mapping['source_mapping_status'] = 'mapped'
        except FormattingOnlyEvidence as exc:
            # 不伪造原文位置，不删除/改写模型已选内容；仅明确标记没有原文的展示格式。
            mapping = {'source_mapping_status': 'formatting_only_not_source_evidence',
                'source_fragments': [], 'formatting_fragments': exc.formatting_fragments,
                'multi_span': False, 'clinical_support_verified': False}
            trace.setdefault('source_mapping_warnings', []).append({
                'type': 'formatting_only_not_source_evidence', 'evidence_id': evidence['evidence_id'],
                'candidate_id': evidence['candidate_id'], 'text': evidence['text']})
        trace['evidence_source_fragments'].append({'evidence_id': evidence['evidence_id'], **mapping})
    return trace


def save_trace(trace, corpus, cache, stream):
    try:
        attach_sources(trace, corpus, cache)
    except Exception as exc:
        # 来源映射出错仍保存原始轮次，再停止；不能因补充字段失败丢掉整轮记录。
        trace['source_mapping_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        stream.write(json.dumps(trace, ensure_ascii=False) + '\n'); stream.flush()
        raise
    stream.write(json.dumps(trace, ensure_ascii=False) + '\n'); stream.flush()


def source_paths(cfg_path):
    paths = [*sorted((ROOT / 'src/medical_conflict_rag').glob('*.py')),
        *sorted(Path(__file__).resolve().parent.glob('*.py')), SHARED_PATH, cfg_path,
        ROOT / 'experiments/03_benchmark/common/audit_evidence_benchmarks.py', ROOT / 'configs/assets.toml']
    reference = Path(__file__).resolve().parent / 'smoke.toml'
    if tomllib.loads(cfg_path.read_text()).get('baseline_version') == 'bge_frozen_v2':
        paths += [ROOT / 'experiments/02_research/07_gap_selection/preview_inputs.py',
                  Path(__file__).with_name('gap_extraction_32k.toml')]
    return list(dict.fromkeys([*paths, reference]))


def config_value(cfg, key):
    # 旧记录与新配置可用不同入口表达同一份数据，其他实验参数仍严格比较。
    return task.local(cfg[key]) if key in {'prepared_data', 'source_catalog'} else cfg[key]


def check_baseline_config(cfg):
    if 'baseline_version' in cfg:
        return check_frozen_config(cfg)
    frozen = tomllib.loads((Path(__file__).resolve().parent / 'smoke.toml').read_text())
    keys = ('prepared_data', 'index_output', 'device', 'compute_dtype', 'retrieval', 'loop', 'generation')
    if (cfg['purpose'] != 'benchmark_baseline' or any(config_value(cfg, k) != config_value(frozen, k) for k in keys) or cfg['physical_gpus'] != [0, 1]
            or cfg['generation_batch_size'] != 1 or cfg['reuse_index'] is not True
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('当前只准备双卡分题、每卡batch1、原Baseline参数；不能训练或重试')


def check_frozen_config(cfg):
    reference = tomllib.loads(Path(__file__).with_name('gap_extraction_32k.toml').read_text())
    fields = ('prepared_data', 'index_output', 'device', 'compute_dtype', 'retrieval', 'generation')
    if (cfg.get('baseline_version') != 'bge_frozen_v2' or cfg['purpose'] != 'benchmark_baseline'
            or any(config_value(cfg, k) != config_value(reference, k) for k in fields)
            or cfg['loop'] != {**reference['loop'], 'query_mode': 'full_gap_v1'}
            or cfg.get('setr_gap_mode') != 'full_gap_v1'
            or cfg.get('extractor_gap_mode') != 'full_gap_v1'
            or cfg.get('input_budget_profile') != 'extractor_judge_32k'
            or cfg.get('source_metadata_mode') not in {'none', 'source_metadata_v1'}
            or cfg['variants'] != ['shuffle_1'] or cfg['question_count'] != 721
            or cfg['physical_gpus'] != [0, 1] or cfg['generation_batch_size'] != 1
            or cfg['reuse_index'] is not True or cfg.get('resume_from')
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('冻结版固定721道shuffle_1、双卡batch1、第四组完整Gap和32K预算；来源模式需明确')
    if task.local(cfg.get('source_catalog', '')) != ROOT / 'artifacts/data/derived/tempomed/preparation_v2':
        raise ValueError('来源只能来自已检查的BioC登记表')


def frozen_catalog(cfg):
    """CPU检查来源和原文指纹；无标签、无权重、无联网。"""
    if cfg.get('source_metadata_mode') != 'source_metadata_v1':
        return None, {}
    from source_context import SourceCatalog
    base = task.local(cfg['source_catalog'], ROOT / 'artifacts/data/derived')
    registry = base / 'sources/documents.jsonl'
    catalog = SourceCatalog(read_rows(registry))
    if len(catalog.documents) != 557:
        raise IdentityError('固定来源库应有557篇原文')
    for document_id in catalog.documents:
        catalog.metadata(document_id)
    catalog.verify()
    return catalog, {str(registry.relative_to(ROOT)): fingerprint(registry), **catalog.files}


def assemble_pipeline(cfg, ports, corpus, catalog):
    """复用已测的完整Gap适配器和来源字段，主状态机/权重不变。"""
    if cfg.get('baseline_version') != 'bge_frozen_v2':
        return ports, run_pipeline
    from run_gap_selection import ExtractorGapPorts, ADAPTER
    if cfg['source_metadata_mode'] == 'source_metadata_v1':
        from source_context import SourceContextBackend
        if catalog is None:
            raise IdentityError('缺少本批检查过的来源表')
        ports.roles.backend = SourceContextBackend(ports.roles.backend,
            {key: value.candidate for key, value in corpus.items()}, catalog)
    return ExtractorGapPorts(ports), ADAPTER.run_gap_pipeline


GAP_QUERY_MODES = ('legacy_keywords', 'full_gap_v1')


def check_gap_comparison_config(cfg):
    """固定前10原题，两组只改变Gap→Query；长度、Prompt和候选预算不变。"""
    frozen = tomllib.loads((Path(__file__).resolve().parent / 'smoke.toml').read_text())
    same = ('prepared_data', 'index_output', 'device', 'compute_dtype', 'retrieval', 'loop', 'generation')
    if (cfg['purpose'] != 'gap_query_comparison' or any(config_value(cfg, k) != config_value(frozen, k) for k in same)
            or cfg['question_count'] != 10 or type(cfg['question_count']) is not int
            or cfg['physical_gpu'] != 0 or cfg['variants'] != ['original']
            or cfg['query_modes'] != list(GAP_QUERY_MODES) or cfg['generation_batch_size'] != 1
            or cfg['reuse_index'] is not True
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('Gap对照固定前10原题/单卡batch1/旧新两组，只改查询方式；不训练或自动重试')


def gap_comparison_questions(questions):
    """按文件顺序取原题，不按答案、错误类型或PMID挑题。"""
    selected = tuple(q for q in questions if q.question_id.endswith(':view:original'))[:10]
    if len(selected) != 10 or len({q.question_id for q in selected}) != 10:
        raise IdentityError('前10原题不足或身份重复')
    return selected


def read_gap_comparison_questions(cfg):
    rows = read_rows(task.local(cfg['prepared_data']) / 'inputs/questions.jsonl')
    if any(set(row) != {'question_id', 'question', 'language'} for row in rows):
        raise IdentityError('问题输入包含未约定字段')
    return gap_comparison_questions(tuple(Question(**row) for row in rows))


def resume_gap_control(cfg, questions):
    """只读复用失败批次中完整的旧组；新批只跑尚未启动的完整Gap组。"""
    if not cfg.get('resume_from'):
        return None
    source = task.local(cfg['resume_from'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
    control = source / 'legacy_keywords'
    status = json.loads((source / 'status.json').read_text())
    old = json.loads((source / 'manifest.json').read_text())
    done = json.loads((control / 'status.json').read_text())
    pending = json.loads((source / 'full_gap_v1/status.json').read_text())
    if (status['state'] != 'failed' or status['stage'] != 'full_gap_v1'
            or done['state'] != 'completed' or done['questions_completed'] != len(questions)
            or pending['state'] != 'failed' or pending['questions_completed'] != 0
            or pending['gpu_used'] is not False
            or old['mode'] != 'gap_query_comparison'
            or old['question_ids'] != [q.question_id for q in questions]):
        raise IdentityError('只能复用已完成的旧组，完整Gap组必须尚未启动推理')
    old_cfg = old['config']
    check_gap_comparison_config(old_cfg)
    keys = set(old_cfg) | set(cfg)
    if any(old_cfg.get(k) != cfg.get(k) for k in keys - {'runtime', 'resume_from'}):
        raise IdentityError('续跑不能改变科学参数或题目范围')
    version = task.local(cfg['prepared_data'])
    if fingerprint(version / 'manifest.json') != old['data_manifest']:
        raise IdentityError('续跑数据版本变化')
    for name, expected in old['index_files'].items():
        if fingerprint(task.local(cfg['index_output']) / name) != expected:
            raise IdentityError('续跑索引变化')
    runner = str(Path(__file__).resolve().relative_to(ROOT))
    # 仅允许更新运行器与本次授权配置；所有模型接口、提示词、数据实现必须相同。
    changed_allowed = {runner, old_cfg['runtime']['approved_config']}
    with tarfile.open(source / 'source_snapshot.tar.gz', 'r:gz') as archive:
        for rel, expected in old['source_sha256'].items():
            archived = archive.extractfile(rel)
            if archived is None or hashlib.sha256(archived.read()).hexdigest() != expected:
                raise IdentityError('旧批源码快照与记录不一致')
            if rel not in changed_allowed and fingerprint(ROOT / rel)['sha256'] != expected:
                raise IdentityError('续跑核心接口或提示词变化：' + rel)
    worker = json.loads((control / 'manifest.json').read_text())
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    if any(worker['models'][k] != local['models'][k] for k in worker['models']):
        raise IdentityError('续跑模型路径变化')
    predictions = merge_predictions(questions, [read_rows(control / 'predictions.jsonl')])
    states = merge_predictions(questions, [read_rows(control / 'states.jsonl')])
    for q, prediction, state in zip(questions, predictions, states):
        if (prediction['question'] != q.question or state['question'] != q.question
                or prediction['answer'] != state['final_answer']
                or prediction['stop_reason'] != state['stop_reason']):
            raise IdentityError('旧组完整预测、问题和状态不一致')
    files = [source / name for name in ('manifest.json', 'status.json', 'source_snapshot.tar.gz')]
    files += [control / name for name in ('manifest.json', 'status.json', 'predictions.jsonl',
                                        'states.jsonl', 'traces.jsonl', 'model_calls.jsonl')]
    return {'path': str(control.relative_to(ROOT)), 'question_ids': old['question_ids'],
            'files': {str(p.relative_to(ROOT)): fingerprint(p) for p in files}}


def summarize_gap_traces(traces):
    """统计稳定ID对应的新信息和重复；不把再次提取同一句当作新证据。"""
    counts, previous, seen_hits, seen_evidence = Counter(), {}, {}, {}
    for t in traces:
        qid = t['question_id']
        hits = [r['candidate']['candidate_id'] for r in t.get('retrieval_hits', [])]
        evidence = t.get('judge_evidence_view') or []
        evidence_ids = {r['evidence_id'] for r in evidence}
        signature = (t['retrieval_query'], hits, t.get('setr_selected_ids'), evidence, t.get('gap_items'))
        counts['turns'] += 1
        if qid in previous:
            new_evidence = evidence_ids - seen_evidence[qid]
            counts['additional_turns'] += 1
            counts['new_candidates'] += len(set(hits) - seen_hits[qid])
            counts['new_evidence'] += len(new_evidence)
            counts['no_new_evidence_turns'] += not new_evidence
            counts['repeated_turns'] += signature == previous[qid]
        seen_hits.setdefault(qid, set()).update(hits)
        seen_evidence.setdefault(qid, set()).update(evidence_ids)
        previous[qid] = signature
    return counts


def gap_comparison_parent(cfg, cfg_path, config, run_dir):
    """顺序运行两组，复用真实worker；两组预测冻结后统一计分，只打印总结。"""
    check_gap_comparison_config(cfg)
    path = task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    path.mkdir(parents=True, exist_ok=True)
    lock = (path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (path / 'status.json').exists(): raise FileExistsError('已有Gap对照记录，不自动重启')
    status = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
        'started_at': datetime.now(timezone.utc).isoformat(), 'questions_completed': 0,
        'questions_total': 20, 'training': False, 'automatic_retry': False}
    write_json(path / 'status.json', status)
    child = None
    try:
        version = task.local(cfg['prepared_data']); task.verify_files(version)
        questions = read_gap_comparison_questions(cfg)
        reused = resume_gap_control(cfg, questions)
        arm_paths = {arm: path / arm for arm in GAP_QUERY_MODES}
        active_modes = GAP_QUERY_MODES
        if reused:
            arm_paths['legacy_keywords'] = task.local(reused['path'])
            active_modes = ('full_gap_v1',)
            status.update(questions_completed=len(questions), reused_questions=len(questions),
                          new_questions_total=len(questions))
            write_json(path / 'status.json', status)
            print(f'[resume] 旧组{len(questions)}题只读复用；本批只运行完整Gap组{len(questions)}题', flush=True)
        index = task.local(cfg['index_output'], ROOT / 'artifacts/indexes')
        code = source_paths(cfg_path)
        manifest = {'mode': 'gap_query_comparison', 'config': cfg,
            'question_ids': [q.question_id for q in questions], 'selection_uses_gold': False,
            'data_manifest': fingerprint(version / 'manifest.json'),
            'index_files': {name: fingerprint(index / name) for name in ('manifest.json', 'vectors.npy')},
            'source_sha256': {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code},
            'raw_labels_visible_to_models': False, 'training': False,
            'reused_control': reused}
        write_json(path / 'manifest.json', manifest)
        with tarfile.open(path / 'source_snapshot.tar.gz', 'x:gz') as archive:
            for p in code: archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg['physical_gpu']), HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HOME=str(ROOT / 'artifacts/cache/huggingface'))
        for position, arm in enumerate(active_modes):
            if position:
                wait_for_gpu_release(cfg['physical_gpu'])
            status.update(stage=arm); write_json(path / 'status.json', status)
            output = path / arm; output.mkdir()
            with (output / 'run.log').open('x') as log:
                child = subprocess.Popen([sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()),
                    '--config', config, '--run-dir', run_dir, '--comparison-arm', arm],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                status['worker_pid'] = child.pid; write_json(path / 'status.json', status)
                if child.wait() != 0: raise RuntimeError('对照子任务关键错误，整批停止，不重试')
            if json.loads((output / 'status.json').read_text())['state'] != 'completed':
                raise IdentityError('子任务未正常完成')
            status['questions_completed'] += len(questions)
            write_json(path / 'status.json', status)
        for rel, expected in manifest['source_sha256'].items():
            if fingerprint(ROOT / rel)['sha256'] != expected: raise IdentityError('运行期间源码或配置变化')
        task.verify_files(version)
        if reused and any(fingerprint(ROOT / rel) != expected for rel, expected in reused['files'].items()):
            raise IdentityError('运行期间旧组记录变化')
        files = [arm_paths[arm] / name for arm in GAP_QUERY_MODES
                 for name in ('predictions.jsonl', 'traces.jsonl', 'model_calls.jsonl')]
        frozen = {p: fingerprint(p) for p in files}
        ids = {q.question_id for q in questions}
        labels = [r for r in read_rows(version / 'evaluation/labels.jsonl') if r['question_id'] in ids]
        first_rounds = {}
        for arm in GAP_QUERY_MODES:
            predictions = merge_predictions(questions, [read_rows(arm_paths[arm] / 'predictions.jsonl')])
            score = task.score_rows(labels, predictions)
            traces = read_rows(arm_paths[arm] / 'traces.jsonl')
            summary = summarize_gap_traces(traces)
            first_rounds[arm] = {r['question_id']: r for r in traces if r['turn'] == 1}
            print(f"[score] {arm}: {score['counts']}, ACC={score['accuracy']:.2%}, n={score['denominator']}", flush=True)
            print(f"[cost] {arm}: turns={len(traces)}, question_seconds="
                  f"{sum(p['elapsed_seconds'] for p in predictions):.1f}", flush=True)
            print(f"[loop] {arm}: additional_turns={summary['additional_turns']}, "
                  f"new_candidate_ids={summary['new_candidates']}, new_evidence_ids={summary['new_evidence']}, "
                  f"no_new_evidence_turns={summary['no_new_evidence_turns']}, repeated_turns={summary['repeated_turns']}", flush=True)
        # 首轮没有Gap，两组首轮应是同一输入；输出差异留作对照解释，不据此改答案。
        fields = ('retrieval_hits', 'candidate_pool', 'setr_selected_ids', 'setr_raw',
                  'extractor_raw', 'judge_raw', 'judge_evidence_view', 'gap_items')
        drift = []
        for q in questions:
            a, b = (first_rounds[arm].get(q.question_id) for arm in GAP_QUERY_MODES)
            if a is None or b is None:
                drift.append(q.question_id); continue  # 普通异常可能只留下部分Trace，不能悄悄丢题。
            if a['retrieval_query'] != q.question or b['retrieval_query'] != q.question:
                raise IdentityError('首轮原问题查询发生变化')
            if any(a.get(key) != b.get(key) for key in fields): drift.append(q.question_id)
        print(f'[control] first_round_differences={drift}; inspect before attributing later differences', flush=True)
        if any(fingerprint(p) != before for p, before in frozen.items()):
            raise IdentityError('计分期间原始记录变化')
        status.update(state='completed', stage='finished', first_round_difference_ids=drift)
    except BaseException as exc:
        (path / 'STOP').touch()
        if child is not None and child.poll() is None:
            child.terminate(); child.wait()
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(path / 'status.json', status)
        lock.close()


def read_baseline_questions(cfg):
    rows = read_rows(task.local(cfg['prepared_data']) / 'inputs/questions.jsonl')
    if any(set(row) != {'question_id', 'question', 'language'} for row in rows):
        raise IdentityError('问题输入包含未约定字段')
    return baseline_questions(tuple(Question(**r) for r in rows), cfg['variants'], cfg['question_count'])


def resume_predictions(cfg, questions):
    """只复用已落盘的完整题目（包括格式异常），不挑正确题、不恢复半道题的模型上下文。"""
    if not cfg.get('resume_from'):
        return [], None
    source = task.local(cfg['resume_from'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
    status = json.loads((source / 'status.json').read_text())
    old = json.loads((source / 'manifest.json').read_text())
    if status['state'] != 'failed' or old['question_ids'] != [q.question_id for q in questions]:
        raise IdentityError('只能从同一题单的已停止失败批次续接')
    fields = ('purpose', 'prepared_data', 'index_output', 'question_count', 'variants', 'physical_gpus',
              'generation_batch_size', 'reuse_index', 'device', 'compute_dtype', 'retrieval', 'loop', 'generation')
    if any(config_value(old['config'], k) != config_value(cfg, k) for k in fields):
        raise IdentityError('续接不能更换Baseline设置或题单')
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    if any(local['models'][k] != value for k, value in old['models'].items()):
        raise IdentityError('续接模型路径改变')
    if fingerprint(task.local(cfg['prepared_data']) / 'manifest.json') != old['data_manifest']:
        raise IdentityError('续接数据版本改变')
    for name, expected in old['index_files'].items():
        if fingerprint(task.local(cfg['index_output']) / name) != expected:
            raise IdentityError('续接检索索引改变')
    # 仅允许本次来源记录修复及运行配置变化；模型Prompt/循环/评分等源码必须保持原指纹。
    recording_only = {'experiments/03_benchmark/tempomed/run_smoke.py',
        'experiments/03_benchmark/tempomed/prepare_tempomed_context.py',
        'experiments/03_benchmark/tempomed/original.toml'}
    for rel, expected in old['source_sha256'].items():
        if rel not in recording_only and fingerprint(ROOT / rel)['sha256'] != expected:
            raise IdentityError('非记录层源码改变，不能混用已完成题目：' + rel)
    known = {q.question_id: q for q in questions}
    rows, files, ids = [], {}, set()
    for gpu in old['config']['physical_gpus']:
        pred_path, state_path = (source / f'gpu{gpu}' / name for name in ('predictions.jsonl', 'states.jsonl'))
        predictions, states = read_rows(pred_path), read_rows(state_path)
        if len(predictions) != len(states):
            raise IdentityError('旧预测和状态行数不一致，停止而不是猜测恢复')
        for row, state in zip(predictions, states, strict=True):
            qid = row['question_id']
            if (qid not in known or qid in ids or state['question_id'] != qid
                    or row['question'] != known[qid].question or state['question'] != row['question']
                    or state['final_answer'] != row['answer'] or state['stop_reason'] != row['stop_reason']
                    or row['mode'] != 'real_model_benchmark_baseline'):
                raise IdentityError('旧题目身份、预测或状态不一致')
            ids.add(qid); rows.append(row)
        for name in ('predictions.jsonl', 'states.jsonl', 'traces.jsonl', 'model_calls.jsonl'):
            p = source / f'gpu{gpu}' / name
            files[str(p.relative_to(ROOT))] = fingerprint(p)
    rows.sort(key=lambda r: list(known).index(r['question_id']))
    files[str((source / 'manifest.json').relative_to(ROOT))] = fingerprint(source / 'manifest.json')
    return rows, {'source_run': str(source.relative_to(ROOT)), 'files': files,
                  'recording_only_changes_allowed': sorted(recording_only)}


def baseline_parent(cfg, cfg_path, config, run_dir):
    """每卡一进程、每题新状态。只合并预测，评分结果打印到运行日志。"""
    check_baseline_config(cfg)
    path = task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    path.mkdir(parents=True, exist_ok=True)
    lock = (path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (path / 'status.json').exists():
        raise FileExistsError('已有本批状态，不能自动重启')
    started = time.monotonic()
    status = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
        'started_at': datetime.now(timezone.utc).isoformat(), 'questions_completed': 0,
        'questions_total': cfg['question_count'], 'training': False, 'automatic_retry': False}
    children, logs = [], []
    write_json(path / 'status.json', status)
    try:
        version = task.local(cfg['prepared_data'])
        prepared = task.verify_files(version)
        _, source_metadata_files = frozen_catalog(cfg)
        questions = read_baseline_questions(cfg)
        reused, resume = resume_predictions(cfg, questions)
        reused_ids = {r['question_id'] for r in reused}
        pending = tuple(q for q in questions if q.question_id not in reused_ids)
        if not pending:
            raise ValueError('没有待运行问题，无需加载模型')
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        verify_assets(local, assets)
        index = task.local(cfg['index_output'], ROOT / 'artifacts/indexes')
        code = source_paths(cfg_path)
        manifest = {'mode': 'real_model_benchmark_baseline', 'config': cfg,
            'question_ids': [q.question_id for q in questions], 'selection_uses_gold': False,
            'data_manifest': fingerprint(version / 'manifest.json'), 'data_outputs': prepared['outputs'],
            'index_files': {name: fingerprint(index / name) for name in ('manifest.json', 'vectors.npy')},
            'source_sha256': {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code},
            'source_metadata_files': source_metadata_files,
            'models': {k: local['models'][k] for k in ('bge_m3', 'setr_round3_epoch1', 'qwen3_4b_instruct_2507')},
            'shards': {str(i): [q.question_id for q in question_shard(pending, i, 2)] for i in range(2)},
            'reused_question_ids': [r['question_id'] for r in reused], 'resume': resume,
            'raw_labels_visible_to_models': False, 'official_paper_reproduction': False,
            'qwen_identity_certificate': assets['qwen3_4b_instruct_2507']['identity_certificate'],
            's2g_reference_commit': S2G_COMMIT, 'official_finetuned_s2g_judge': False,
            'training': False, 'automatic_retry': False}
        write_json(path / 'manifest.json', manifest)
        # 只存一个代码归档，不为每张卡/每题复制一套源码。
        with tarfile.open(path / 'source_snapshot.tar.gz', 'w:gz') as archive:
            for p in code:
                archive.add(p, arcname=str(p.relative_to(ROOT)))
        probe = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
            '--format=csv,noheader'], check=True, text=True, capture_output=True).stdout
        print('[gpu before load]\n' + probe, flush=True)
        for gpu in cfg['physical_gpus']:
            fields = next(line.split(',') for line in probe.splitlines() if int(line.split(',')[0]) == gpu)
            if int(fields[3].split()[0]) != 0 or int(fields[4].split()[0]) != 0:
                raise RuntimeError('批准的GPU已有占用，停止且不操作其他进程')
        for rank, gpu in enumerate(cfg['physical_gpus']):
            out = path / f'gpu{gpu}'; out.mkdir()
            log = (out / 'run.log').open('x'); logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HOME=str(ROOT / 'artifacts/cache/huggingface'))
            children.append(subprocess.Popen([sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()),
                '--config', config, '--run-dir', run_dir, '--shard', str(rank)], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT))
        status.update(stage='questions_running', worker_pids=[p.pid for p in children],
                      questions_completed=len(reused), reused_questions_completed=len(reused),
                      new_questions_total=len(pending))
        write_json(path / 'status.json', status)
        print(f'[started] {len(pending)} new questions + {len(reused)} saved / 2 GPUs / generation batch1', flush=True)
        while any(p.poll() is None for p in children):
            if (path / 'STOP').exists() or any(p.poll() not in (None, 0) for p in children):
                raise RuntimeError('子任务关键错误，全批停止；不重试，请看各gpu*/run.log')
            progress = len(reused) + sum(json.loads(p.read_text())['questions_completed']
                for gpu in cfg['physical_gpus'] if (p := path / f'gpu{gpu}/status.json').exists())
            if progress != status['questions_completed']:
                status['questions_completed'] = progress
                write_json(path / 'status.json', status)
                print(f'[progress] {progress}/{len(questions)}', flush=True)
            time.sleep(2)
        if any(p.returncode != 0 for p in children):
            raise RuntimeError('子任务失败，不自动重试')
        status['stage'] = 'score_frozen_predictions'; write_json(path / 'status.json', status)
        files = [path / f'gpu{gpu}/predictions.jsonl' for gpu in cfg['physical_gpus']]
        before = {str(p): fingerprint(p) for p in files}
        new_predictions = merge_predictions(pending, [read_rows(p) for p in files])
        predictions = merge_predictions(questions, [reused, new_predictions])
        task._write_rows(path / 'predictions.jsonl', predictions)
        for rel, expected in manifest['source_sha256'].items():
            if fingerprint(ROOT / rel)['sha256'] != expected:
                raise IdentityError('运行期间源码或配置变化')
        task.verify_files(version)
        if any(fingerprint(ROOT / rel) != expected for rel, expected in source_metadata_files.items()):
            raise IdentityError('运行期间来源登记或BioC原文变化')
        if resume and any(fingerprint(ROOT / p) != expected for p, expected in resume['files'].items()):
            raise IdentityError('续接期间旧结果变化，停止评分')
        ids = {q.question_id for q in questions}
        # 两卡预测全部冻结之后，只有父进程读取标准答案；不反向重试或改输入。
        metrics = task.score_rows([r for r in read_rows(version / 'evaluation/labels.jsonl')
                                  if r['question_id'] in ids], predictions)
        if any(fingerprint(Path(p)) != expected for p, expected in before.items()):
            raise IdentityError('评分期间原预测变化')
        for variant, result in metrics['per_variant'].items():
            print(f"[score] {variant}: ACC={result['accuracy']:.6f}, "
                  f"n={result['denominator']}, counts={result['counts']}", flush=True)
        print(f"[finished] {len(predictions)} predictions; elapsed={time.monotonic() - started:.1f}s", flush=True)
        status.update(state='completed', stage='finished', questions_completed=len(predictions))
    except BaseException as exc:
        (path / 'STOP').touch()
        for child in children:
            if child.poll() is None: child.send_signal(signal.SIGTERM)
        for child in children: child.wait()
        for gpu in cfg['physical_gpus']:
            state_path = path / f'gpu{gpu}/status.json'
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state['state'] == 'running':
                    state.update(state='stopped_by_parent', reason='本批关键错误')
                    write_json(state_path, state)
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        print(f'[STOP] {type(exc).__name__}: {exc}', flush=True)
        raise
    finally:
        status.update(finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        write_json(path / 'status.json', status)
        for log in logs: log.close()
        lock.close()


def run(config, run_dir, shard=None, comparison_arm=None):
    cfg_path = task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    baseline = cfg['purpose'] == 'benchmark_baseline'
    comparison = cfg['purpose'] == 'gap_query_comparison'
    if comparison:
        check_gap_comparison_config(cfg)
        if shard is not None: raise ValueError('Gap对照固定单卡，不能使用分卡参数')
        if comparison_arm is None: return gap_comparison_parent(cfg, cfg_path, config, run_dir)
        if comparison_arm not in GAP_QUERY_MODES: raise ValueError('未知对照组')
        cfg['loop'] = {**cfg['loop'], 'query_mode': comparison_arm}
    elif comparison_arm is not None:
        raise ValueError('只有Gap对照允许指定组别')
    if baseline:
        check_baseline_config(cfg)
        if shard is None:
            return baseline_parent(cfg, cfg_path, config, run_dir)
        if shard not in (0, 1):
            raise ValueError('无效分卡编号')
        cfg['physical_gpu'] = cfg['physical_gpus'][shard]
    elif shard is not None:
        raise ValueError('Smoke不支持新增分卡参数')
    if cfg['runtime']['training'] or cfg['purpose'] not in {
            'engineering_integration_not_research_comparison', 'benchmark_baseline', 'gap_query_comparison'}:
        raise ValueError('未批准训练或科研比较')
    run_path = task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    parent_path = run_path
    if baseline or comparison:
        manifest = json.loads((parent_path / 'manifest.json').read_text())
        for rel, expected in manifest['source_sha256'].items():
            if fingerprint(ROOT / rel)['sha256'] != expected:
                raise IdentityError('启动前源码或配置变化')
        run_path = parent_path / (comparison_arm if comparison else f'gpu{cfg["physical_gpu"]}')
    run_path.mkdir(parents=True, exist_ok=True)
    lock = (run_path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_path / 'status.json').exists():
        raise FileExistsError('已有本批状态，不自动重启')
    started = time.monotonic()
    status = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
        'started_at': datetime.now(timezone.utc).isoformat(), 'questions_completed': 0,
        'gpu_used': False, 'training': False, 'automatic_retry': False}
    results, call_counts, role_seconds = [], Counter(), Counter()

    def stage(name):
        status.update(stage=name, updated_at=datetime.now(timezone.utc).isoformat())
        write_json(run_path / 'status.json', status)
        print('[stage] ' + name, flush=True)

    stage('preflight')
    try:
        gpu_probe = probe_gpu(cfg['physical_gpu'])
        if cfg['device'] != 'cuda:0' or cfg['compute_dtype'] != 'bfloat16':
            raise ValueError('本批仅允许单卡BF16')
        version = task.local(cfg['prepared_data'])
        prepared = task.verify_files(version)  # 指纹检查不解释标签，模型不接触evaluation。
        catalog, source_metadata_files = frozen_catalog(cfg)
        if baseline and source_metadata_files != manifest.get('source_metadata_files', {}):
            raise IdentityError('来源文件与父任务不一致')
        if prepared['schema'] != 'tempomed_mcq_v1':
            raise IdentityError('错误的TempoMed输入版本')
        corpus, all_questions = load_inputs(version / 'inputs')
        if baseline:
            selected = baseline_questions(all_questions, cfg['variants'], cfg['question_count'])
            selected = tuple(q for q in selected if q.question_id not in set(manifest.get('reused_question_ids', [])))
            questions = question_shard(selected, shard, len(cfg['physical_gpus']))
            if [q.question_id for q in questions] != manifest['shards'][str(shard)]:
                raise IdentityError('分卡名单与父任务不一致')
        elif comparison:
            questions = gap_comparison_questions(all_questions)
            if [q.question_id for q in questions] != manifest['question_ids']:
                raise IdentityError('对照组题单与父任务不一致')
        else:
            questions = select_questions(all_questions, json.loads((version / 'evaluation/smoke.json').read_text()), cfg['question_count'])
        if len(corpus) != 35906 or len({c.candidate.source.document_id for c in corpus.values()}) != 557:
            raise IdentityError('固定检索库数量改变')
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        stage('verify_model_files')
        qwen_path, setr_path, certificate, setr_files = verify_assets(local, assets)
        loop = LoopConfig(**cfg['loop'])
        if (loop.strategy != 'A' or loop.candidate_limit != 20 or loop.max_turns != 4
                or cfg['retrieval']['top_k'] != 20):
            raise ValueError('本批固定A策略/20候选/4轮')
        gen = cfg['generation']
        budgets = generation_configs(gen)
        index_path = task.local(cfg['index_output'], ROOT / 'artifacts/indexes')
        reuse_index = cfg.get('reuse_index', False)
        if type(reuse_index) is not bool:
            raise ValueError('reuse_index须显式为布尔值')
        if index_path.exists() and not reuse_index:
            raise FileExistsError('本批不覆盖或静默复用已有索引')
        if reuse_index and not index_path.is_dir():
            raise FileNotFoundError('要求复用的固定索引不存在')
        code_paths = source_paths(cfg_path)
        worker_manifest = {'mode': 'real_model_gap_query_comparison' if comparison else 'real_model_engineering_smoke', 'config': cfg,
            'question_ids': [q.question_id for q in questions], 'selection_uses_gold': False,
            'data_manifest': fingerprint(version / 'manifest.json'), 'data_outputs': prepared['outputs'],
            'source_sha256': {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code_paths},
            'models': {k: local['models'][k] for k in ['bge_m3', 'setr_round3_epoch1', 'qwen3_4b_instruct_2507']},
            'qwen_identity_certificate': assets['qwen3_4b_instruct_2507']['identity_certificate'],
            'qwen_distribution_metadata_differences': certificate['distribution_metadata_differences'],
            'setr_files': setr_files, 's2g_reference_commit': S2G_COMMIT,
            'official_finetuned_s2g_judge': False, 'initial_gpu_probe': gpu_probe,
            'index_reused': reuse_index,
            'raw_labels_visible_to_models': False, 'training': False, 'automatic_retry': False,
            'prompts': {'extractor': EXTRACTOR_SYSTEM_PROMPT, 'judge': SUFF_SYSTEM_PROMPT}}
        if comparison:
            write_json(run_path / 'manifest.json', worker_manifest)
            for name, expected in manifest['index_files'].items():
                if fingerprint(index_path / name) != expected: raise IdentityError('对照固定索引变化')
        elif not baseline:
            manifest = worker_manifest
            write_json(run_path / 'manifest.json', manifest)
            for path in code_paths:
                dest = run_path / 'source_snapshot' / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(path.read_bytes())
            task._write_rows(run_path / 'questions.jsonl', (asdict(q) for q in questions))
        else:
            for name, expected in manifest['index_files'].items():
                if fingerprint(index_path / name) != expected:
                    raise IdentityError('固定索引与父任务不一致')
        probe_gpu(cfg['physical_gpu'])  # 文件检查耗时后，再检查一次空闲情况。
        stage('bge_load_and_index')
        encoder = BgeM3Encoder.from_local(shared.model_path(local, 'bge_m3'),
            expected_revision=assets['bge_m3']['revision'], device=cfg['device'],
            compute_dtype=cfg['compute_dtype'], batch_size=cfg['retrieval']['batch_size'],
            max_length=cfg['retrieval']['max_length'])
        status['gpu_used'] = True
        stage('bge_verify_and_reuse_index' if reuse_index else 'bge_document_encoding_35906_chunks')
        index_started = time.monotonic()
        if reuse_index:
            index = DenseIndex.load(index_path, tuple(corpus.values()), encoder.spec)
        else:
            index = DenseIndex.build(tuple(corpus.values()), encoder)
            index.save(index_path)
        status['index_seconds'] = time.monotonic() - index_started
        retriever = DenseRetriever(index, encoder, top_k=20)
        current, source_cache = {'question_id': None}, {}
        with ExitStack() as stack:
            calls = stack.enter_context((run_path / 'model_calls.jsonl').open('x'))
            traces = stack.enter_context((run_path / 'traces.jsonl').open('x'))
            predictions = stack.enter_context((run_path / 'predictions.jsonl').open('x'))
            states = stack.enter_context((run_path / 'states.jsonl').open('x')) if baseline or comparison else None
            reviews = None if baseline or comparison else stack.enter_context((run_path / 'medical_review.jsonl').open('x'))
            def call_sink(row):
                call_counts[row['role']] += 1; role_seconds[row['role']] += row['elapsed_seconds']
                calls.write(json.dumps({'question_id': current['question_id'], **row}, ensure_ascii=False) + '\n'); calls.flush()

            def trace_sink(row):
                save_trace(row, corpus, source_cache, traces)
                current['source_mapping_warnings'].extend(row.get('source_mapping_warnings', []))

            stage('setr_load')
            setr = TransformersChatBackend.from_local(setr_path, asset_id='setr_round3_epoch1', model_type='llama',
                device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            stage('qwen_load')
            qwen = TransformersChatBackend.from_local(qwen_path, asset_id='qwen3_4b_instruct_2507', model_type='qwen3',
                device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            roles = task.McqRoles(qwen, {k: budgets[k] for k in ['extractor', 'judge', 'reasoner']},
                citation_id_mode=gen['citation_id_mode'], document_order_mode=gen['document_order_mode'])
            ports = ModelPorts(retriever, SetRSelector(setr, budgets['setr']), roles)
            ports, pipeline = assemble_pipeline(cfg, ports, corpus, catalog)
            import torch
            import transformers
            write_json(run_path / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
                'transformers': transformers.__version__, 'cuda': torch.version.cuda,
                'physical_gpu': cfg['physical_gpu'], 'device': cfg['device'],
                'device_name': torch.cuda.get_device_name(cfg['device']), 'bge_encoding': asdict(encoder.spec),
                'reasoner_prompt': roles.answer_system_prompt, 'model_weights_loaded': True})
            for number, question in enumerate(questions, 1):
                if (baseline or comparison) and (parent_path / 'STOP').exists():
                    raise RuntimeError('父任务要求停止本批')
                current['question_id'] = question.question_id
                current['source_mapping_warnings'] = []
                stage('pilot_question' if number == 1 else 'remaining_questions')
                print(f'[question] {number}/{len(questions)} {question.question_id}', flush=True)
                case_started = time.monotonic()
                sample_error = None
                try:
                    state = pipeline(question.question_id, question.question, loop, ports, trace_sink=trace_sink)
                except (ValueError, TypeError, KeyError, IndexError, AttributeError,
                        RecursionError, NotImplementedError) as exc:
                    # 普通逐题处理问题保留原始调用/Trace；不生成替代答案，不重试。
                    # OOM/MemoryError、OSError、IdentityError和引擎RuntimeError不在此列，仍整批停止。
                    sample_error = {'type': type(exc).__name__, 'message': str(exc)}
                    state = None
                stop_reason = state.stop_reason if state is not None else 'sample_processing_error'
                answer = state.final_answer if state is not None else None
                snapshot = state.snapshot() if state is not None else {
                    'question_id': question.question_id, 'question': question.question,
                    'stop_reason': stop_reason, 'final_answer': None, 'sample_error': sample_error,
                    'state_snapshot_unavailable': True}
                if baseline or comparison:
                    states.write(json.dumps(snapshot, ensure_ascii=False) + '\n'); states.flush()
                else:
                    write_json(run_path / (question.question_id.replace(':', '_') + '_state.json'), snapshot)
                reasons = [] if stop_reason == 'sufficient' else [stop_reason]
                if not answer or answer['answer'].strip() not in task.LETTERS:
                    reasons.append('missing_or_invalid_displayed_option')
                if answer and state is not None and state.memory.view() and not answer['citation_ids']:
                    reasons.append('answer_without_citations')
                if current['source_mapping_warnings']:
                    reasons.append('formatting_only_extracted_span')
                row = {'question_id': question.question_id, 'question': question.question,
                    'stop_reason': stop_reason, 'turns': len(state.traces) if state is not None else None, 'answer': answer,
                    'history_count': len(state.history.ids) if state is not None else None,
                    'final_working_set': list(state.working.candidate_ids) if state is not None else None,
                    'final_evidence': [asdict(e) for e in state.memory.view()] if state is not None else None,
                    'elapsed_seconds': time.monotonic() - case_started, 'needs_review': reasons,
                    'mode': ('real_model_benchmark_baseline' if baseline else 'real_model_gap_query_comparison'
                             if comparison else 'real_model_engineering_smoke'), 'gpu_used': True}
                if current['source_mapping_warnings']:
                    row['source_mapping_warnings'] = current['source_mapping_warnings']
                if sample_error is not None:
                    row['sample_error'] = sample_error
                if baseline or comparison:
                    row['medical_review'] = {'reviewer': None, 'clinical_support': None,
                                            'conflict_handling': None, 'notes': None}
                predictions.write(json.dumps(row, ensure_ascii=False) + '\n'); predictions.flush()
                if reviews is not None:
                    reviews.write(json.dumps({'question_id': question.question_id, 'reviewer': None,
                        'clinical_support': None, 'conflict_handling': None, 'notes': None,
                        'engineering_flags': reasons}) + '\n'); reviews.flush()
                results.append(row); status['questions_completed'] = len(results)
                if number == 1 and not baseline and not comparison:
                    write_json(run_path / 'pilot_result.json', row)
                    if not answer or answer['answer'].strip() not in task.LETTERS:
                        raise RuntimeError('首题未完成有效选择题回答；停止扩展，不自动重试')
                stage('question_completed')
                print(f'[done] {number}/{len(questions)} stop={stop_reason} review={reasons}', flush=True)
        for rel, expected in manifest['source_sha256'].items():
            if fingerprint(ROOT / rel)['sha256'] != expected:
                raise IdentityError('运行期间源码或配置变化')
        task.verify_files(version)
        if catalog is not None:
            catalog.verify()
        if baseline or comparison:
            status.update(state='completed', stage='predictions_frozen')
            print(f'[finished] {len(results)} questions; predictions frozen; scoring by parent only', flush=True)
            return
        # 预测已关闭、冻结后才读gold，评分不可反向影响模型输入或重试。
        stage('score_frozen_predictions')
        before = fingerprint(run_path / 'predictions.jsonl')
        ids = {q.question_id for q in questions}
        metrics = task.score_rows([r for r in read_rows(version / 'evaluation/labels.jsonl') if r['question_id'] in ids],
                                  read_rows(run_path / 'predictions.jsonl'))
        if fingerprint(run_path / 'predictions.jsonl') != before:
            raise IdentityError('评分期间预测变化')
        metrics['predictions_fingerprint'] = before
        write_json(run_path / 'metrics.json', metrics)
        result = {'status': 'completed_needs_review' if any(r['needs_review'] for r in results) else 'passed_engineering_smoke',
            'questions': len(results), 'valid_answer_records': sum(r['answer'] is not None for r in results),
            'stop_reasons': dict(Counter(r['stop_reason'] for r in results)),
            'questions_with_multiple_turns': sum((r['turns'] or 0) > 1 for r in results),
            'questions_needing_review': sum(bool(r['needs_review']) for r in results),
            'model_calls_by_role': dict(call_counts), 'model_seconds_by_role': dict(role_seconds),
            'corpus_embeddings': len(corpus), 'index': cfg['index_output'], 'index_seconds': status['index_seconds'],
            'index_reused': reuse_index, 'corpus_embeddings_computed_this_run': 0 if reuse_index else len(corpus),
            'smoke_accuracy': metrics['accuracy'], 'gpu_used': True, 'training': False,
            'official_paper_reproduction': False, 'research_superiority_evaluated': False,
            'elapsed_seconds': time.monotonic() - started}
        write_json(run_path / 'result.json', result)
        status.update(state='completed', stage='finished', result_status=result['status'])
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        if baseline or comparison:
            (parent_path / 'STOP').touch()
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        print(f'[STOP] {type(exc).__name__}: {exc}', flush=True)
        raise
    finally:
        status['finished_at'] = datetime.now(timezone.utc).isoformat()
        status['elapsed_seconds'] = time.monotonic() - started
        write_json(run_path / 'status.json', status)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='experiments/03_benchmark/tempomed/smoke.toml')
    parser.add_argument('--run-dir', help='GPU运行必需；--check时不需要')
    parser.add_argument('--shard', type=int, choices=[0, 1], help=argparse.SUPPRESS)
    parser.add_argument('--comparison-arm', choices=GAP_QUERY_MODES, help=argparse.SUPPRESS)
    parser.add_argument('--check', action='store_true', help='只检查正式配置与分卡名单，不加载模型、不创建结果文件')
    args = parser.parse_args()
    if args.check:
        cfg = tomllib.loads(task.local(args.config).read_text())
        if cfg['purpose'] == 'gap_query_comparison':
            check_gap_comparison_config(cfg)
            task.verify_files(task.local(cfg['prepared_data']))
            questions = read_gap_comparison_questions(cfg)
            reused = resume_gap_control(cfg, questions)
            print('CPU准备通过：' + ('只读复用旧组10题，本批运行完整Gap组10题' if reused
                                 else '同10原题，两组共20次完整QA') + '；题目顺序：')
            for q in questions: print(q.question_id)
            modes = ['full_gap_v1'] if reused else cfg['query_modes']
            print(f'GPU{cfg["physical_gpu"]}: sequential {modes}; same models/prompts/limits/index')
            print('未加载模型、未启动GPU、未创建运行结果；实际运行会检查本批明确授权。')
            raise SystemExit(0)
        check_baseline_config(cfg)
        task.verify_files(task.local(cfg['prepared_data']))
        _, metadata_files = frozen_catalog(cfg)
        questions = read_baseline_questions(cfg)
        reused, _ = resume_predictions(cfg, questions)
        reused_ids = {r['question_id'] for r in reused}
        questions = tuple(q for q in questions if q.question_id not in reused_ids)
        print(f'复用已完成记录{len(reused)}题，待运行{len(questions)}题。')
        for rank, gpu in enumerate(cfg['physical_gpus']):
            group = question_shard(questions, rank, len(cfg['physical_gpus']))
            print(f'GPU{gpu}: {len(group)} questions; first={group[0].question_id}; last={group[-1].question_id}')
        if cfg.get('baseline_version'):
            print('冻结版：完整Gap→BGE/SetR/Extractor；提取器/Judge输入32K；来源模式=' + cfg['source_metadata_mode'])
            print(f'来源文件检查{len(metadata_files)}份；保留原始证据ID、位置、引用和逐轮文档顺序。')
        print('CPU检查完成；未加载模型、未启动GPU、未创建运行结果。')
    else:
        if not args.run_dir:
            parser.error('GPU运行需要--run-dir')
        run(args.config, args.run_dir, args.shard, args.comparison_arm)
