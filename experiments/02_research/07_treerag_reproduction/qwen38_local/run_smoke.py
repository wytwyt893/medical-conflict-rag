"""Prepare/execute the same four frozen T3-Lite Units with the native 27B backend."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from asset import identity
from backend import TreeQwen38Backend, check_approval, render
from medical_conflict_rag.generation import GenerationConfig

OLD = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/tree04_parallel_20261121_02/route_b_t3_lite'
R = importlib.import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.route_b')
C = importlib.import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def write(path, value):
    with Path(path).open('x') as stream: json.dump(value, stream, ensure_ascii=False, indent=2)


def rows(path):
    with Path(path).open() as stream: return [json.loads(line) for line in stream]


def code_files():
    return sorted(set(Path(__file__).resolve().parents[1].rglob('*.py')) |
                  set((ROOT / 'src/medical_conflict_rag').glob('*.py')) | {ROOT / 'scripts/watch_gpu.py'})


def prepare(run, receipt_path):
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'full_cpu_verified': raise ValueError('Full asset validation must finish first')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(receipt['source_directory'], local_files_only=True, trust_remote_code=False)
    sources = {r['unit_id']: r for r in rows(OLD / 'unit_sources.jsonl')}
    jobs = rows(OLD / 'model_jobs.jsonl')
    if len(jobs) != 4 or len(sources) != 4: raise ValueError('Fixed four historical Units required')
    output_jobs = []
    for job in jobs:
        source = sources[job['unit_id']]
        if job['messages'] != R.messages(source['unit'], source['spans']):
            raise ValueError('Frozen Prompt/source/Schema changed')
        prompt = render(tokenizer, job['messages'], thinking=False)
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False, truncation=False))
        if tokens > 8192: raise ValueError('CPU input exceeds proposed budget')
        output_jobs.append({'job_id': job['job_id'], 'unit_id': job['unit_id'], 'messages': job['messages'],
            'input_tokens': tokens, 'input_limit': 8192, 'context_limit': 10240, 'max_new_tokens': 512})
    run.mkdir(parents=True, exist_ok=False)
    with (run / 'jobs.jsonl').open('x') as stream:
        for job in output_jobs: stream.write(json.dumps(job, ensure_ascii=False) + '\n')
    plan = {'schema': 'tree_qwen38_four_unit_v1', 'model_repo': receipt['repo'], 'model_revision': receipt['revision'],
        'asset_receipt': str(receipt_path.resolve()), 'asset_receipt_identity': identity(receipt_path),
        'jobs': identity(run / 'jobs.jsonl'), 'unit_sources': identity(OLD / 'unit_sources.jsonl'),
        'old_jobs': identity(OLD / 'model_jobs.jsonl'), 'unit_ids': [j['unit_id'] for j in output_jobs],
        'thinking': False, 'thinking_policy': 'non-thinking proposed for the first controlled comparison',
        'lora': None, 'calls': 4, 'units_per_call': 1, 'batch_size': 1, 'dtype': 'bfloat16', 'attention': 'sdpa',
        'decoding': 'greedy', 'total_output_tokens': 2048, 'hard_limit_seconds': 1200, 'per_call_seconds': 180,
        'gpu_policy': 'one strictly idle A100 80GB from GPU0/1; two checks 30 seconds apart',
        'code': {str(p): identity(p) for p in code_files()},
        'api_calls': 0, 'embedding_calls': 0, 'qa_pipeline': False, 'medical_accuracy': None}
    write(run / 'manifest.json', plan)
    write(run / 'gpu_approval.json', {'schema': 'tree_qwen38_gpu_smoke_v1', 'approved': False,
        'closed': False, 'manifest': identity(run / 'manifest.json'), 'model_repo': receipt['repo'],
        'model_revision': receipt['revision'], 'lora': None, 'thinking': False})
    print('CPU plan ready: four unchanged Units; native tokens=', [j['input_tokens'] for j in output_jobs])


def execute(run):
    manifest = json.loads((run / 'manifest.json').read_text())
    approval = json.loads((run / 'gpu_approval.json').read_text())
    receipt_path = Path(manifest['asset_receipt'])
    receipt = json.loads(receipt_path.read_text())
    check_approval(receipt, approval, identity(run / 'manifest.json'))
    for path, expected in manifest['code'].items():
        if identity(Path(path)) != expected: raise ValueError('Approved source changed')
    for path, expected in [(run / 'jobs.jsonl', manifest['jobs']), (receipt_path, manifest['asset_receipt_identity']),
            (OLD / 'unit_sources.jsonl', manifest['unit_sources']), (OLD / 'model_jobs.jsonl', manifest['old_jobs'])]:
        if identity(path) != expected: raise ValueError('Approved source/input identity changed')
    jobs = rows(run / 'jobs.jsonl'); sources = {r['unit_id']: r for r in rows(OLD / 'unit_sources.jsonl')}
    if len(jobs) != 4 or [j['unit_id'] for j in jobs] != manifest['unit_ids'] or manifest['thinking'] is not False:
        raise ValueError('Only the fixed four-Unit non-thinking proposal may run')
    output = run / 'gpu_run_01'; output.mkdir(exist_ok=False)
    backend = None; lock = None; torch = None; started = time.monotonic(); records = []; results = []
    def sink(record):
        record.update(job_id=jobs[len(records)]['job_id'], unit_id=jobs[len(records)]['unit_id'])
        records.append(record)
        with (output / 'model_calls.jsonl').open('a') as stream: stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    def timeout(*_): raise TimeoutError('Tree27B per-call or whole-batch time limit reached')
    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        physical, lock, checks = C.reserve_idle()
        write(output / 'idle_checks.json', checks)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(physical)
        deadline = time.monotonic() + 1200; signal.alarm(1200)
        backend = TreeQwen38Backend.from_approved(receipt_path, approval=approval,
            manifest_identity=identity(run / 'manifest.json'), device='cuda:0', thinking=False, sink=sink)
        import torch as torch_module
        torch = torch_module
        for job in jobs:
            remaining = math.floor(deadline - time.monotonic())
            if remaining <= 0: raise TimeoutError('Whole batch exhausted')
            signal.alarm(min(180, remaining)); torch.cuda.reset_peak_memory_stats('cuda:0')
            raw = backend.generate(job['messages'], role='tree_semantic_unit', config=GenerationConfig(8192, 10240, 512))
            source = sources[job['unit_id']]
            try:
                payload, validation = R.parse(raw, source['unit'], source['spans'])
            except ValueError as error:
                payload = None; validation = {'schema_valid': False, 'accepted_by_source_gate': False,
                    'errors': [{'category': 'protocol', 'detail': str(error)}]}
            result = {'unit_id': job['unit_id'], 'payload': payload, 'validation': validation, 'human_verified': False}
            results.append(result)
            with (output / 'per_unit_results.jsonl').open('a') as stream: stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            if raw.finish_reason != 'stop': raise RuntimeError('Output truncated; no additional calls')
            if any(e['category'] == 'identity' for e in validation['errors']):
                raise RuntimeError('Source identity failure; no additional calls')
        write(output / 'completion.json', {'status': 'completed', 'calls': len(records),
            'source_gate_passed': sum(r['validation']['accepted_by_source_gate'] for r in results),
            'medical_accuracy': None, 'physical_gpu': physical, 'elapsed_seconds': time.monotonic() - started})
    except BaseException as error:
        write(output / 'failure.json', {'error_type': type(error).__name__, 'error': str(error), 'calls': len(records)})
        raise
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, previous)
        if backend is not None: del backend.model
        if torch is not None: torch.cuda.empty_cache()
        if lock is not None: lock.close()
        approval.update(approved=False, closed=True)
        (run / 'gpu_approval.json').write_text(json.dumps(approval, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--asset-receipt', type=Path)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.run.resolve().is_relative_to(ROOT / 'artifacts/runs'): raise ValueError('Use independent artifacts/runs')
    if a.execute: execute(a.run.resolve())
    else:
        if a.asset_receipt is None: p.error('--asset-receipt is required for CPU preparation')
        prepare(a.run.resolve(), a.asset_receipt.resolve())
