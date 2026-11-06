#!/usr/bin/env python3
"""TempoMed真实Smoke：整库编码 → 首1题 → 共10题；标签仅在预测冻结后计分。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as task
from medical_conflict_rag.contracts import IdentityError, LoopConfig
from medical_conflict_rag.data import fingerprint, load_inputs, read_rows
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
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


def probe_gpu(physical_gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(physical_gpu):
        raise IdentityError('必须显式绑定本次批准的物理GPU')
    output = subprocess.run(['nvidia-smi', '--id=' + str(physical_gpu),
        '--query-gpu=index,name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader'],
        check=True, text=True, capture_output=True).stdout.strip()
    fields = [v.strip() for v in output.split(',')]
    if int(fields[3].split()[0]) != 0 or int(fields[4].split()[0]) != 0:
        raise RuntimeError('指定GPU已有占用，停止且不操作其他进程')
    return output


def attach_sources(trace, corpus, cache):
    # 解析失败时extracted_evidence可能仍为None；也必须保留失败轮，不能掩盖原错误。
    trace['evidence_source_fragments'] = [
        {'evidence_id': e['evidence_id'], **task.evidence_sources(corpus[e['candidate_id']].candidate, e, cache)}
        for e in (trace.get('extracted_evidence') or [])]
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


def run(config, run_dir):
    cfg_path = task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if cfg['runtime']['training'] or cfg['purpose'] != 'engineering_integration_not_research_comparison':
        raise ValueError('未批准训练或科研比较')
    run_path = task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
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
        if prepared['schema'] != 'tempomed_mcq_v1':
            raise IdentityError('错误的TempoMed输入版本')
        corpus, all_questions = load_inputs(version / 'inputs')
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
        budgets = {r: GenerationConfig(gen['input_limit'], gen['context_limit'], gen[r + '_max_new_tokens'])
                   for r in ['setr', 'extractor', 'judge', 'reasoner']}
        index_path = task.local(cfg['index_output'], ROOT / 'artifacts/indexes')
        reuse_index = cfg.get('reuse_index', False)
        if type(reuse_index) is not bool:
            raise ValueError('reuse_index须显式为布尔值')
        if index_path.exists() and not reuse_index:
            raise FileExistsError('本批不覆盖或静默复用已有索引')
        if reuse_index and not index_path.is_dir():
            raise FileNotFoundError('要求复用的固定索引不存在')
        code_paths = [*sorted((ROOT / 'src/medical_conflict_rag').glob('*.py')),
            *sorted(Path(__file__).resolve().parent.glob('*.py')), SHARED_PATH, cfg_path,
            ROOT / 'experiments/03_benchmark/common/audit_evidence_benchmarks.py', ROOT / 'configs/assets.toml']
        manifest = {'mode': 'real_model_engineering_smoke', 'config': cfg,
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
        write_json(run_path / 'manifest.json', manifest)
        for path in code_paths:
            dest = run_path / 'source_snapshot' / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(path.read_bytes())
        task._write_rows(run_path / 'questions.jsonl', (asdict(q) for q in questions))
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
        with (run_path / 'model_calls.jsonl').open('x') as calls, (run_path / 'traces.jsonl').open('x') as traces, \
             (run_path / 'predictions.jsonl').open('x') as predictions, (run_path / 'medical_review.jsonl').open('x') as reviews:
            def call_sink(row):
                call_counts[row['role']] += 1; role_seconds[row['role']] += row['elapsed_seconds']
                calls.write(json.dumps({'question_id': current['question_id'], **row}, ensure_ascii=False) + '\n'); calls.flush()

            def trace_sink(row):
                save_trace(row, corpus, source_cache, traces)

            stage('setr_load')
            setr = TransformersChatBackend.from_local(setr_path, asset_id='setr_round3_epoch1', model_type='llama',
                device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            stage('qwen_load')
            qwen = TransformersChatBackend.from_local(qwen_path, asset_id='qwen3_4b_instruct_2507', model_type='qwen3',
                device=cfg['device'], compute_dtype=cfg['compute_dtype'], call_sink=call_sink)
            roles = task.McqRoles(qwen, {k: budgets[k] for k in ['extractor', 'judge', 'reasoner']},
                citation_id_mode=gen['citation_id_mode'], document_order_mode=gen['document_order_mode'])
            ports = ModelPorts(retriever, SetRSelector(setr, budgets['setr']), roles)
            import torch
            import transformers
            write_json(run_path / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
                'transformers': transformers.__version__, 'cuda': torch.version.cuda,
                'physical_gpu': cfg['physical_gpu'], 'device': cfg['device'],
                'device_name': torch.cuda.get_device_name(cfg['device']), 'bge_encoding': asdict(encoder.spec),
                'reasoner_prompt': roles.answer_system_prompt, 'model_weights_loaded': True})
            for number, question in enumerate(questions, 1):
                current['question_id'] = question.question_id
                stage('pilot_question' if number == 1 else 'remaining_questions')
                print(f'[question] {number}/{len(questions)} {question.question_id}', flush=True)
                case_started = time.monotonic()
                state = run_pipeline(question.question_id, question.question, loop, ports, trace_sink=trace_sink)
                write_json(run_path / (question.question_id.replace(':', '_') + '_state.json'), state.snapshot())
                reasons = [] if state.stop_reason == 'sufficient' else [state.stop_reason]
                answer = state.final_answer
                if not answer or answer['answer'].strip() not in task.LETTERS:
                    reasons.append('missing_or_invalid_displayed_option')
                if answer and state.memory.view() and not answer['citation_ids']:
                    reasons.append('answer_without_citations')
                row = {'question_id': question.question_id, 'question': question.question,
                    'stop_reason': state.stop_reason, 'turns': len(state.traces), 'answer': answer,
                    'history_count': len(state.history.ids), 'final_working_set': list(state.working.candidate_ids),
                    'final_evidence': [asdict(e) for e in state.memory.view()],
                    'elapsed_seconds': time.monotonic() - case_started, 'needs_review': reasons,
                    'mode': 'real_model_engineering_smoke', 'gpu_used': True}
                predictions.write(json.dumps(row, ensure_ascii=False) + '\n'); predictions.flush()
                reviews.write(json.dumps({'question_id': question.question_id, 'reviewer': None,
                    'clinical_support': None, 'conflict_handling': None, 'notes': None,
                    'engineering_flags': reasons}) + '\n'); reviews.flush()
                results.append(row); status['questions_completed'] = len(results)
                if number == 1:
                    write_json(run_path / 'pilot_result.json', row)
                    if not answer or answer['answer'].strip() not in task.LETTERS:
                        raise RuntimeError('首题未完成有效选择题回答；停止扩展，不自动重试')
                stage('question_completed')
                print(f'[done] {number}/{len(questions)} stop={state.stop_reason} review={reasons}', flush=True)
        for rel, expected in manifest['source_sha256'].items():
            if fingerprint(ROOT / rel)['sha256'] != expected:
                raise IdentityError('运行期间源码或配置变化')
        task.verify_files(version)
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
            'questions_with_multiple_turns': sum(r['turns'] > 1 for r in results),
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
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    run(args.config, args.run_dir)
