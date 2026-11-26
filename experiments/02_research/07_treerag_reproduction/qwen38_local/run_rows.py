"""CPU plan and separately approved execution of the remaining 102 frozen T2 rows.

Reuse the four completed 27B results; never rerun them or alter the T3-Lite
Prompt/Schema/Validator. No embedding, retrieval, QA, training, or API calls.
"""
from collections import Counter
from datetime import datetime
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3])]
# Other experiments also have a run_smoke.py; do not reuse that module's cache.
S = importlib.import_module('experiments.02_research.07_treerag_reproduction.qwen38_local.run_smoke')

ROOT, C, R = S.ROOT, S.C, S.R
BASE = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction'
REUSE = BASE / 'qwen38_repair_20261124_01/smoke_plan'
LIMITS = dict(input_limit=8192, context_limit=10240, max_new_tokens=512)
CALLS, ROWS, HARD_SECONDS, PER_CALL = 102, 106, 3600, 180


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def emit(event, **fields):
    print(json.dumps(dict(time=stamp(), event=event, **fields), ensure_ascii=False), flush=True)


def split_units(units, reused_ids):
    ids = [u['unit_id'] for u in units]
    if (len(ids) != ROWS or len(set(ids)) != ROWS or len(reused_ids) != 4
            or len(set(reused_ids)) != 4 or not set(reused_ids).issubset(ids)
            or any(u['kind'] != 'table_recommendation' or u['extraction_status'] != 'supported' for u in units)):
        raise ValueError('Exactly 106 frozen supported recommendation rows and four distinct reused IDs required')
    return [u for u in units if u['unit_id'] not in reused_ids]


def validate_plan(plan):
    """Do not accept an old four-call approval, a changed budget, or a larger job."""
    expected = dict(schema='tree_qwen38_remaining_rows_v1', total_rows=106, calls=102,
                    reused_rows=4, units_per_call=1, batch_size=1, thinking=False,
                    dtype='bfloat16', attention='sdpa', decoding='greedy', lora=None,
                    total_output_tokens=52224, hard_limit_seconds=3600, per_call_seconds=180,
                    api_calls=0, embedding_calls=0, qa_pipeline=False, **LIMITS)
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Remaining-row scope, model settings, or budget changed')
    ids, reused = plan['unit_ids'], plan['reused_unit_ids']
    if (len(ids) != 102 or len(set(ids)) != 102 or len(reused) != 4 or len(set(reused)) != 4
            or set(ids) & set(reused) or set(ids + reused) != set(plan['all_unit_ids'])
            or len(plan['all_unit_ids']) != 106 or len(set(plan['all_unit_ids'])) != 106):
        raise ValueError('Pending and reused IDs do not partition the frozen 106 rows')


def validate_reused(source_rows, jobs, old_sources, old_jobs, calls, results, completion, approval):
    if (completion.get('status') != 'completed' or completion.get('calls') != 4
            or completion.get('source_gate_passed') != 4 or approval.get('approved') is not False
            or approval.get('closed') is not True or len(calls) != 4 or len(results) != 4):
        raise ValueError('Only the four completed and closed 27B calls can be reused')
    expected = [j['unit_id'] for j in old_jobs]
    if any([r['unit_id'] for r in group] != expected for group in [calls, results, old_sources]):
        raise ValueError('Reused call/result/source identity mismatch')
    job_lookup = {j['unit_id']: j for j in jobs}
    for old_job, old_source, call, result in zip(old_jobs, old_sources, calls, results):
        uid = old_job['unit_id']; current = source_rows[uid]
        if (current != old_source or job_lookup[uid]['messages'] != old_job['messages']
                or call['messages'] != old_job['messages'] or call.get('model_repo') != 'Qwen/Qwen3.8-27B'
                or call.get('thinking') is not False or call.get('lora') is not None
                or call['config'] != LIMITS or call['raw']['finish_reason'] != 'stop'):
            raise ValueError('Reused source, Prompt, model, or generation settings differ')
        payload, validation = R.parse(SimpleNamespace(**call['raw']), current['unit'], current['spans'])
        if payload != result['payload'] or validation != result['validation'] or not validation['accepted_by_source_gate']:
            raise ValueError('Reused source-gate result did not reproduce')


def classify(raw, source):
    """Keep ordinary format, unsupported-label, and length failures; never repair them."""
    try:
        payload, validation = R.parse(raw, source['unit'], source['spans'])
    except ValueError as error:
        payload = None
        validation = dict(schema_valid=False, accepted_by_source_gate=False,
                          errors=[dict(category='protocol', detail=str(error))])
    truncated = raw.finish_reason != 'stop'
    accepted = not truncated and validation.get('accepted_by_source_gate') is True
    return dict(unit_id=source['unit_id'], payload=payload, validation=validation,
                status='truncated' if truncated else 'source_gate_passed' if accepted else 'rejected',
                accepted_by_source_gate=accepted, human_verified=False,
                medical_accuracy=None, medical_recall=None)


def ledger(plan, generated, reused):
    by_id = {r['unit_id']: r for r in generated}
    if len(by_id) != len(generated) or not set(by_id).issubset(plan['unit_ids']):
        raise ValueError('Duplicate or unexpected generated Unit ID')
    if {r['unit_id'] for r in reused} != set(plan['reused_unit_ids']):
        raise ValueError('Reused ledger IDs changed')
    all_results = {r['unit_id']: dict(r, status='reused_source_gate_passed',
                    accepted_by_source_gate=True, human_verified=False,
                    reused_from=str(REUSE / 'gpu_run_01/per_unit_results.jsonl')) for r in reused}
    all_results.update(by_id)
    return [all_results.get(uid, dict(unit_id=uid, status='not_executed',
                accepted_by_source_gate=False, human_verified=False)) for uid in plan['all_unit_ids']]


def write_rows(path, values):
    with path.open('x') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')


def prepare(run, receipt_path):
    started = time.monotonic()
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'full_cpu_verified' or receipt.get('repo') != 'Qwen/Qwen3.8-27B':
        raise ValueError('Use the existing fully checked 27B asset receipt')
    protected = C.freeze()
    candidates, all_units, _ = C.inputs()
    units = [u for u in all_units if u['kind'] == 'table_recommendation']
    original_jobs = S.rows(REUSE / 'jobs.jsonl')
    reused_ids = [j['unit_id'] for j in original_jobs]
    pending = split_units(units, reused_ids)
    registry = C.U.SpanRegistry(candidates)
    by_chunk = {c.candidate_id: c for c in candidates}
    sources = {u['unit_id']: dict(unit_id=u['unit_id'], unit=u,
                spans=C.source_context(u, registry, by_chunk)) for u in units}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(receipt['source_directory'], local_files_only=True, trust_remote_code=False)
    jobs = []
    for i, u in enumerate(units, 1):
        source = sources[u['unit_id']]
        messages = R.messages(u, source['spans'])
        count = len(tokenizer.encode(S.render(tokenizer, messages, thinking=False),
                                     add_special_tokens=False, truncation=False))
        if count > LIMITS['input_limit'] or count + 512 > LIMITS['context_limit']:
            raise ValueError('A complete row exceeds input budget; do not truncate it')
        jobs.append(dict(job_id=f'row_{i:03}', unit_id=u['unit_id'], messages=messages,
                         input_tokens=count, **LIMITS))
    previous_sources = S.rows(S.OLD / 'unit_sources.jsonl')
    calls = S.rows(REUSE / 'gpu_run_01/model_calls.jsonl')
    results = S.rows(REUSE / 'gpu_run_01/per_unit_results.jsonl')
    completion = json.loads((REUSE / 'gpu_run_01/completion.json').read_text())
    old_approval = json.loads((REUSE / 'gpu_approval.json').read_text())
    validate_reused(sources, jobs, previous_sources, original_jobs, calls, results, completion, old_approval)
    new_jobs = [j for j in jobs if j['unit_id'] not in reused_ids]
    assert len(new_jobs) == len(pending) == 102
    run.mkdir(parents=True, exist_ok=False)
    write_rows(run / 'jobs.jsonl', new_jobs)
    write_rows(run / 'unit_sources.jsonl', list(sources.values()))
    write_rows(run / 'initial_ledger.jsonl', ledger(dict(all_unit_ids=list(sources),
        unit_ids=[j['unit_id'] for j in new_jobs], reused_unit_ids=reused_ids), [], results))
    reuse_paths = [REUSE / name for name in ['manifest.json', 'jobs.jsonl', 'gpu_approval.json',
        'gpu_run_01/model_calls.jsonl', 'gpu_run_01/per_unit_results.jsonl', 'gpu_run_01/completion.json']]
    reuse_paths += [S.OLD / 'unit_sources.jsonl', S.OLD / 'model_jobs.jsonl']
    files = {str(p): S.identity(p) for p in reuse_paths + [receipt_path, run / 'jobs.jsonl',
        run / 'unit_sources.jsonl', run / 'initial_ledger.jsonl']}
    counts = [j['input_tokens'] for j in new_jobs]
    plan = dict(schema='tree_qwen38_remaining_rows_v1', prepared_at=stamp(),
        total_rows=106, reused_rows=4, calls=102, units_per_call=1, batch_size=1,
        all_unit_ids=list(sources), unit_ids=[j['unit_id'] for j in new_jobs], reused_unit_ids=reused_ids,
        model_repo=receipt['repo'], model_revision=receipt['revision'], asset_receipt=str(receipt_path),
        thinking=False, lora=None, dtype='bfloat16', attention='sdpa', decoding='greedy',
        total_output_tokens=52224, hard_limit_seconds=HARD_SECONDS, per_call_seconds=PER_CALL, **LIMITS,
        code={str(p): S.identity(p) for p in S.code_files()}, files=files,
        protected_history=protected, code_git_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        input_tokens_total=sum(counts), input_tokens_max=max(counts), input_tokens_min=min(counts),
        documents=dict(Counter(u['document_id'] for u in units)),
        equivalence_groups=len({u['equivalence_id'] for u in units}),
        deduplication='none: all 106 distinct original positions retained, including equivalent rows',
        chunks=56, navigation_rows_excluded=4, original_chunk_fragments_checked=registry.checked_fragments,
        original_context_spans_checked=sum(len(s['source_spans']) for row in sources.values() for s in row['spans'].values()),
        estimated_minutes=[20, 40], observed_four_call_generation_seconds=sum(c['elapsed_seconds'] for c in calls),
        observed_peak_reserved_gib=max(c['peak_reserved_bytes'] for c in calls) / 2**30,
        estimate_caveat='Four treatment rows only; different topics may take longer. Loading and hash checks included in batch hard limit.',
        gpu_policy='one A100 80GB from GPU0/1; 0MiB/0%/no processes twice, 30s apart; project lock',
        ordinary_failures='format, unsupported labels, and truncation retained per Unit; continue without retry',
        critical_failures='OOM, timeout, device, source/model identity, or I/O failure: stop; no automatic retry',
        api_calls=0, embedding_calls=0, qa_pipeline=False, training=False,
        constrained_decoding=False, medical_accuracy=None, medical_recall=None,
        cpu_preparation_seconds=time.monotonic() - started)
    validate_plan(plan)
    C.P.verify(protected)
    S.write(run / 'manifest.json', plan)
    S.write(run / 'gpu_approval.json', dict(schema='tree_qwen38_gpu_smoke_v1', approved=False, closed=False,
        manifest=S.identity(run / 'manifest.json'), model_repo=receipt['repo'], model_revision=receipt['revision'],
        lora=None, thinking=False, scope='remaining_102_single_unit', call_limit=102,
        whole_batch_seconds=HARD_SECONDS, per_call_seconds=PER_CALL))
    emit('cpu_ready_gpu_not_approved', run=str(run), new_calls=102, reused=4,
         input_tokens_total=sum(counts), longest_input=max(counts), protected_files=len(protected))


def validate(run, *, approved=False):
    plan = json.loads((run / 'manifest.json').read_text())
    validate_plan(plan)
    approval = json.loads((run / 'gpu_approval.json').read_text())
    receipt = json.loads(Path(plan['asset_receipt']).read_text())
    if plan['model_repo'] != receipt['repo'] or plan['model_revision'] != receipt['revision']:
        raise ValueError('Manifest model identity differs from the fixed asset receipt')
    if approved:
        S.check_approval(receipt, approval, S.identity(run / 'manifest.json'))
        if (approval.get('scope') != 'remaining_102_single_unit' or approval.get('call_limit') != CALLS
                or approval.get('whole_batch_seconds') != HARD_SECONDS or approval.get('per_call_seconds') != PER_CALL):
            raise ValueError('Approve the exact new 102-call budget separately')
    for path, expected in {**plan['code'], **plan['files']}.items():
        if S.identity(Path(path)) != expected:
            raise ValueError('Frozen code/input/reused result changed: ' + path)
    C.P.verify(plan['protected_history'])
    jobs = S.rows(run / 'jobs.jsonl'); sources = {s['unit_id']: s for s in S.rows(run / 'unit_sources.jsonl')}
    if [j['unit_id'] for j in jobs] != plan['unit_ids'] or list(sources) != plan['all_unit_ids']:
        raise ValueError('Job/source ordering changed')
    for job in jobs:
        source = sources[job['unit_id']]
        if (job['messages'] != R.messages(source['unit'], source['spans'])
                or any(job.get(k) != v for k, v in LIMITS.items()) or job['input_tokens'] > 8192):
            raise ValueError('Prompt or length policy changed')
    return plan, approval, jobs, sources


def execute(run):
    plan, approval, jobs, sources = validate(run, approved=True)  # Before CUDA/model imports or output creation.
    reused = S.rows(REUSE / 'gpu_run_01/per_unit_results.jsonl')
    output = run / 'gpu_run_01'; output.mkdir(exist_ok=False)
    records, results = [], []
    backend = lock = torch = None
    started = time.monotonic()
    previous = signal.getsignal(signal.SIGALRM)

    def sink(record):
        job = jobs[len(records)]
        record.update(job_id=job['job_id'], unit_id=job['unit_id'])
        records.append(record)
        with (output / 'model_calls.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')

    def timed_out(*_):
        raise TimeoutError('Tree27B row extraction time limit reached')

    def progress(stage):
        value = dict(updated_at=stamp(), stage=stage, completed_new_rows=len(results),
                     new_calls=len(records), total_new_rows=102, reused_rows=4,
                     accepted_new=sum(r['accepted_by_source_gate'] for r in results))
        temporary = output / 'progress.tmp'
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(output / 'progress.json')
        emit(stage, **{k: v for k, v in value.items() if k not in ['stage', 'updated_at']})

    try:
        signal.signal(signal.SIGALRM, timed_out)
        progress('checking_idle_gpu')
        physical, lock, checks = C.reserve_idle()
        S.write(output / 'idle_checks.json', checks)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(physical)
        deadline = time.monotonic() + HARD_SECONDS
        signal.alarm(HARD_SECONDS)
        progress('verifying_assets_and_loading')
        backend = S.TreeQwen38Backend.from_approved(Path(plan['asset_receipt']), approval=approval,
            manifest_identity=S.identity(run / 'manifest.json'), device='cuda:0', thinking=False, sink=sink)
        import torch as torch_module
        torch = torch_module
        progress('model_ready')
        for job in jobs:
            remaining = math.floor(deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError('Whole approved batch budget exhausted')
            signal.alarm(min(PER_CALL, remaining))
            torch.cuda.reset_peak_memory_stats('cuda:0')
            emit('generating', row=len(results) + 1, total=102, unit_id=job['unit_id'])
            raw = backend.generate(job['messages'], role='tree_semantic_unit', config=S.GenerationConfig(**LIMITS))
            signal.alarm(max(1, math.floor(deadline - time.monotonic())))
            result = classify(raw, sources[job['unit_id']])
            result.update(call=len(records), job_id=job['job_id'])
            results.append(result)
            with (output / 'per_unit_results.jsonl').open('a') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            emit('row_finished', row=len(results), unit_id=job['unit_id'], status=result['status'],
                 output_tokens=records[-1].get('output_tokens'), seconds=records[-1]['elapsed_seconds'],
                 errors=result['validation']['errors'])
            progress('running')
            if any(e['category'] == 'identity' for e in result['validation']['errors']):
                raise RuntimeError('Unit/source identity error; stop without retry')
        validate(run)  # Original inputs, code, and reused records must still match.
        S.write(output / 'completion.json', dict(status='completed', calls=len(records), reused_rows=4,
            statuses=dict(Counter(r['status'] for r in results)), physical_gpu=physical,
            elapsed_seconds=time.monotonic() - started, medical_accuracy=None))
        progress('completed')
    except BaseException as error:
        if len(records) > len(results):
            # A failed attempt is different from a Unit that was never executed.
            job = jobs[len(results)]
            result = dict(unit_id=job['unit_id'], job_id=job['job_id'], call=len(records),
                status='critical_error', payload=None, accepted_by_source_gate=False,
                human_verified=False, validation=dict(accepted_by_source_gate=False,
                    errors=[dict(category='critical', error_type=type(error).__name__, detail=str(error))]))
            results.append(result)
            with (output / 'per_unit_results.jsonl').open('a') as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
        S.write(output / 'failure.json', dict(error_type=type(error).__name__, error=str(error),
            calls=len(records), completed_new_rows=len(results), elapsed_seconds=time.monotonic() - started))
        emit('stopped_no_retry', error_type=type(error).__name__, detail=str(error), completed_new_rows=len(results))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        try:
            if backend is not None:
                del backend.model
            if torch is not None:
                torch.cuda.empty_cache()
        finally:
            if lock is not None:
                lock.close()
            approval.update(approved=False, closed=True)
            (run / 'gpu_approval.json').write_text(json.dumps(approval, indent=2) + '\n')
        write_rows(output / 'final_ledger_106.jsonl', ledger(plan, results, reused))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--asset-receipt', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--check', action='store_true', help='CPU identity/plan checks only')
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(BASE):
        parser.error('Use a new independent Tree run directory')
    if args.execute:
        execute(run)
    elif args.check:
        validate(run)
        emit('cpu_check_passed_no_gpu', run=str(run))
    elif args.asset_receipt is None:
        parser.error('--asset-receipt is required for CPU preparation')
    else:
        prepare(run, args.asset_receipt.resolve())
