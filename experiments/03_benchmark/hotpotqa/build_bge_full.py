"""Streaming Hotpot BGE index builder. Preparation never starts a GPU job.

Manual --execute starts one bounded GPU1 build attempt. --resume requires an
explicit command; incomplete shards are preserved, never accepted as complete.
No QA, API, downloads, query encoding, or automatic retries.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bge_index_smoke as shared
from medical_conflict_rag.data import fingerprint

ROOT = shared.ROOT
RUN = ROOT / 'artifacts/runs/03_benchmark/hotpotqa/bge_full_gpu1_20261130_01'
INDEX = ROOT / 'artifacts/indexes/hotpotqa/fullwiki_bge_m3_bf16_20261130_01'
SHARD_ROWS = 8192
BATCH = 64
read, write = shared.read, shared.write


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
    sync_dir(path.parent)


def event(path, value):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'time': stamp(), **value}, ensure_ascii=False, allow_nan=False) + '\n')


def prepare(run, index):
    if run.exists() or index.exists():
        raise FileExistsError('Preparation refuses to reuse or overwrite a run/index')
    # Reuse the completed calibration's frozen model/data identity, not its vectors.
    smoke = ROOT / 'artifacts/runs/03_benchmark/hotpotqa/bge_index_smoke_gpu1_20261130_01'
    old = read(smoke / 'manifest.json')
    if read(smoke / 'execution/completion.json')['arms'] != 20:
        raise ValueError('Expected completed batch calibration')
    files = shared.model_files()
    dependencies = [Path(__file__), Path(shared.__file__), Path(__file__).with_name('launch_bge_full.sh'),
        ROOT / 'scripts/watch_gpu.py',
        ROOT / 'src/medical_conflict_rag/retrieval.py', ROOT / 'src/medical_conflict_rag/data.py',
        ROOT / 'src/medical_conflict_rag/contracts.py',
        ROOT / 'experiments/03_benchmark/common/prepare_s2g_partner.py',
        shared.DATA / 'corpus.jsonl', shared.DATA / 'manifest.json',
        shared.BUNDLE / 'catalog.sqlite', shared.BUNDLE / 'manifest.json', shared.MODEL / 'DOWNLOAD.json']
    files.update({str(p.resolve()): fingerprint(p) for p in dependencies})
    for path in (shared.DATA / 'corpus.jsonl', shared.BUNDLE / 'catalog.sqlite'):
        if files[str(path)] != old['files'][str(path)]:
            raise ValueError('Source differs from the calibrated corpus')
    catalog = shared.DiskCatalog(shared.BUNDLE)
    try:
        count, first, last = catalog.db.execute('SELECT COUNT(*),MIN(ordinal),MAX(ordinal) FROM chunks').fetchone()
        if (count, first, last) != (shared.TOTAL, 0, shared.TOTAL - 1):
            raise ValueError('Non-contiguous source catalog')
    finally:
        catalog.close()
    if shutil.disk_usage(ROOT).free < 40 * 2**30:
        raise RuntimeError('Reserve at least 40 GiB free disk before preparation')
    run.mkdir(parents=True, exist_ok=False)
    plan = {'schema': 'hotpot_sharded_bge_build_v1', 'prepared_at': stamp(),
        'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'index_path': str(index), 'corpus_path': str(shared.DATA / 'corpus.jsonl'),
        'catalog_path': str(shared.BUNDLE / 'catalog.sqlite'), 'files': files,
        'runtime_versions': old['runtime_versions'], 'rows': shared.TOTAL,
        'batch_size': BATCH, 'shard_rows': SHARD_ROWS, 'shards': math.ceil(shared.TOTAL / SHARD_ROWS),
        'max_forward_calls': math.ceil(shared.TOTAL / BATCH),
        'physical_gpu': 1, 'gpu_uuid': shared.GPU_UUID, 'CUDA_VISIBLE_DEVICES': '1', 'device': 'cuda:0',
        'model': str(shared.MODEL), 'revision': shared.REVISION, 'compute_dtype': 'bfloat16',
        'dimension': 1024, 'storage_dtype': 'float32', 'pooling': 'cls', 'normalization': 'l2',
        'max_length': 8192, 'truncation': False, 'rendering': 'original_title + LF + original_body',
        'per_batch_timeout_seconds': 120, 'attempt_hard_seconds': 12 * 3600,
        'estimated_hours': [2.5, 3.0], 'estimate_is_not_deadline': True,
        'vector_bytes': shared.TOTAL * 1024 * 4, 'reserve_disk_GiB': 40,
        'retry_automatically': False, 'run_QA_after_build': False, 'API_allowed': False,
        'resume_policy': 'Verify committed shard prefix; preserve partial shard; explicit --resume --review-partial to redo only uncommitted shard.'}
    write(run / 'manifest.json', plan)
    (run / 'attempts').mkdir()
    atomic(run / 'status.json', {'state': 'prepared_not_started', 'committed_rows': 0,
                                'total_rows': shared.TOTAL, 'GPU_calls': 0, 'time': stamp()})
    print(json.dumps({'state': 'prepared_not_started', 'run': str(run), 'index': str(index),
                      'rows': plan['rows'], 'shards': plan['shards'], 'batch': BATCH,
                      'max_forward_calls': plan['max_forward_calls']}), flush=True)


def check_plan(run):
    p = read(run / 'manifest.json')
    if (p['physical_gpu'], p['gpu_uuid'], p['batch_size'], p['rows'], p['revision']) != (
            1, shared.GPU_UUID, BATCH, shared.TOTAL, shared.REVISION):
        raise ValueError('Build scope changed')
    for key, expected in {'shard_rows': SHARD_ROWS, 'dimension': 1024,
            'storage_dtype': 'float32', 'compute_dtype': 'bfloat16', 'max_length': 8192,
            'truncation': False, 'API_allowed': False, 'run_QA_after_build': False,
            'per_batch_timeout_seconds': 120, 'attempt_hard_seconds': 43200}.items():
        if p[key] != expected:
            raise ValueError('Frozen build setting changed: ' + key)
    for path, expected in p['files'].items():
        if fingerprint(Path(path)) != expected:
            raise ValueError('Frozen file changed: ' + path)
    for name, expected in p['runtime_versions'].items():
        if shared.importlib.metadata.version(name) != expected:
            raise ValueError('Runtime version changed: ' + name)
    return p, fingerprint(run / 'manifest.json')['sha256']


def source_block(catalog, source, start, stop):
    texts, mappings = [], []
    source_rows = catalog.db.execute('SELECT * FROM chunks WHERE ordinal>=? AND ordinal<? ORDER BY ordinal', (start, stop))
    for expected, rec in zip(range(start, stop), source_rows, strict=True):
        if rec['ordinal'] != expected:
            raise ValueError('Source ordinal discontinuity')
        source.seek(rec['source_offset'])
        raw = source.read(rec['source_length'])
        original = json.loads(raw)
        chunk, body_start = shared.render_chunk(original)
        digest = hashlib.sha256(chunk['content'].encode()).hexdigest()
        if (chunk['chunk_id'] != rec['chunk_id'] or body_start != rec['body_start'] or
                len(original['text']) != rec['body_length'] or digest != rec['content_sha256']):
            raise ValueError('Original corpus/catalog mapping mismatch')
        texts.append(chunk['content'])
        mappings.append({key: rec[key] for key in ('ordinal', 'chunk_id', 'source_line',
            'source_offset', 'source_length', 'body_start', 'body_length', 'content_sha256')})
    return texts, mappings


def validate_matrix(matrix, row_count, dimension):
    import numpy as np
    if matrix.dtype != np.float32 or matrix.shape != (row_count, dimension):
        raise ValueError('Invalid vector shape/dtype')
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4, rtol=0):
        raise ValueError('Non-finite or non-unit vectors')


def commit_shard(index, ordinal, start, mappings, matrix, plan_sha, encoding_sha):
    import numpy as np
    work = index / 'partial' / f'{ordinal:05d}'
    destination = index / 'shards' / f'{ordinal:05d}'
    if work.exists() or destination.exists():
        raise FileExistsError('Existing partial/committed shard requires explicit review')
    if ([m['ordinal'] for m in mappings] != list(range(start, start + len(mappings))) or
            len({m['chunk_id'] for m in mappings}) != len(mappings)):
        raise ValueError('Invalid row identity/order')
    validate_matrix(matrix, len(mappings), matrix.shape[1])
    work.mkdir()
    with (work / 'vectors.npy').open('xb') as stream:
        np.save(stream, matrix, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    with (work / 'rows.jsonl').open('x') as stream:
        for row in mappings:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    receipt = {'ordinal': ordinal, 'start': start, 'stop': start + len(mappings),
        'rows': len(mappings), 'plan_sha256': plan_sha, 'encoding_sha256': encoding_sha,
        'files': {name: fingerprint(work / name) for name in ('vectors.npy', 'rows.jsonl')}}
    atomic(work / 'commit.json', receipt)
    sync_dir(work)
    if destination.exists():
        raise FileExistsError('Committed shard appeared during save')
    work.rename(destination)
    sync_dir(index / 'shards'); sync_dir(index / 'partial')
    return receipt


def committed_prefix(index, plan, plan_sha, catalog=None):
    import numpy as np
    if not index.exists():
        return []
    if read(index / 'build_identity.json') != {'plan_sha256': plan_sha}:
        raise ValueError('Index belongs to a different frozen plan')
    completed, expected_start = [], 0
    for number, directory in enumerate(sorted((index / 'shards').iterdir())):
        if directory.name != f'{number:05d}' or not directory.is_dir():
            raise ValueError('Missing/unexpected shard; refuse to skip')
        receipt = read(directory / 'commit.json')
        stop = min(expected_start + plan['shard_rows'], plan['rows'])
        if (expected_start >= plan['rows'] or
                (receipt['ordinal'], receipt['start'], receipt['stop'], receipt['rows'], receipt['plan_sha256']) !=
                (number, expected_start, stop, stop - expected_start, plan_sha)):
            raise ValueError('Shard count/identity/continuity mismatch')
        if receipt['encoding_sha256'] != fingerprint(index / 'encoding.json')['sha256']:
            raise ValueError('Shard encoder identity mismatch')
        for name in ('vectors.npy', 'rows.jsonl'):
            if fingerprint(directory / name) != receipt['files'][name]:
                raise ValueError('Committed file hash mismatch')
        mapping = shared.rows(directory / 'rows.jsonl')
        if ([r['ordinal'] for r in mapping] != list(range(expected_start, stop)) or
                len({r['chunk_id'] for r in mapping}) != len(mapping)):
            raise ValueError('Committed ID order/uniqueness mismatch')
        if catalog is not None:
            records = catalog.db.execute('SELECT * FROM chunks WHERE ordinal>=? AND ordinal<? ORDER BY ordinal', (expected_start, stop))
            for row, original in zip(mapping, records, strict=True):
                if any(original[k] != value for k, value in row.items()):
                    raise ValueError('Committed row no longer maps to its original corpus')
        matrix = np.load(directory / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        validate_matrix(matrix, stop - expected_start, plan['dimension'])
        completed.append(receipt); expected_start = stop
        del matrix
    return completed


def prepare_attempt_storage(index, attempt, plan_sha, review_partial):
    if not index.exists():
        index.mkdir(parents=True, exist_ok=False)
        (index / 'shards').mkdir(); (index / 'partial').mkdir()
        atomic(index / 'build_identity.json', {'plan_sha256': plan_sha})
    partial = list((index / 'partial').iterdir())
    if partial:
        if not review_partial:
            raise RuntimeError('Uncommitted shard exists; inspect it, then explicitly use --resume --review-partial')
        archive = attempt / 'preserved_partial'
        archive.mkdir()
        for item in partial:
            item.rename(archive / item.name)
        sync_dir(archive); sync_dir(index / 'partial')


def verify_visible_device(torch):
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA device is required')
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    if actual != shared.GPU_UUID.lower().removeprefix('gpu-'):
        raise RuntimeError('Visible cuda:0 is not the approved physical GPU1; stop before loading weights')


def worker(run, attempt):
    plan, plan_sha = check_plan(run)
    approval = read(attempt / 'authorization.json')
    if (not approval['approved'] or approval['plan_sha256'] != plan_sha or
            os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or os.getppid() != approval['parent_pid']):
        raise PermissionError('Only an explicitly started GPU1 parent may launch this worker')
    index = Path(plan['index_path'])
    catalog = shared.DiskCatalog(shared.BUNDLE)
    try:
        completed = committed_prefix(index, plan, plan_sha, catalog)
        initial = completed[-1]['stop'] if completed else 0
        if initial == plan['rows']:
            raise RuntimeError('All shards already exist; finalize on CPU, do not load a model')
        shared.strict_gpu()
        from medical_conflict_rag.retrieval import BgeM3Encoder
        import numpy as np
        import torch
        verify_visible_device(torch)
        print(f'[{stamp()}] loading BGE on physical GPU1, batch64; committed={initial}/{plan["rows"]}', flush=True)
        tick = time.monotonic()
        encoder = BgeM3Encoder.from_local(shared.MODEL, expected_revision=shared.REVISION,
            device='cuda:0', compute_dtype='bfloat16', batch_size=BATCH, max_length=8192)
        torch = encoder._torch
        encoding = asdict(encoder.spec)
        if (index / 'encoding.json').exists():
            if read(index / 'encoding.json') != encoding:
                raise ValueError('Encoder changed since earlier shards')
        else:
            atomic(index / 'encoding.json', encoding)
        encoding_sha = fingerprint(index / 'encoding.json')['sha256']
        event(attempt / 'events.jsonl', {'stage': 'loaded', 'seconds': time.monotonic() - tick,
            'attention_implementation': encoder._model.config._attn_implementation, 'encoding': encoding})
        torch.cuda.reset_peak_memory_stats()
        active = time.monotonic(); calls = token_count = 0
        with (shared.DATA / 'corpus.jsonl').open('rb') as source:
            for start in range(initial, plan['rows'], SHARD_ROWS):
                stop = min(start + SHARD_ROWS, plan['rows'])
                number = start // SHARD_ROWS
                texts, mappings = source_block(catalog, source, start, stop)
                vectors = []
                for offset in range(0, len(texts), BATCH):
                    part = texts[offset:offset + BATCH]
                    calls += 1
                    if calls > math.ceil((plan['rows'] - initial) / BATCH):
                        raise RuntimeError('Forward budget exceeded')
                    event(attempt / 'batch_calls.jsonl', {'event': 'start', 'start': start + offset,
                        'rows': len(part), 'attempt_call': calls})
                    before = time.monotonic()
                    with shared.deadline(plan['per_batch_timeout_seconds']):
                        tokens = encoder._tokenizer(part, truncation=False, padding=False)['input_ids']
                        lengths = [len(x) for x in tokens]
                        if max(lengths) > 8192:
                            raise ValueError('Input exceeds 8192; stop without truncation or batch changes')
                        matrix = encoder.encode(part)
                        torch.cuda.synchronize()
                    vectors.append(matrix); token_count += sum(lengths)
                    event(attempt / 'batch_calls.jsonl', {'event': 'complete', 'start': start + offset,
                        'rows': len(part), 'attempt_call': calls, 'tokens': sum(lengths), 'max_tokens': max(lengths),
                        'seconds': time.monotonic() - before})
                matrix = np.concatenate(vectors)
                receipt = commit_shard(index, number, start, mappings, matrix, plan_sha, encoding_sha)
                completed.append(receipt)
                elapsed = time.monotonic() - active
                rate = (stop - initial) / elapsed
                status = {'state': 'building', 'time': stamp(), 'attempt': str(attempt), 'worker_pid': os.getpid(),
                    'physical_gpu': 1, 'batch': BATCH, 'committed_rows': stop, 'total_rows': plan['rows'],
                    'completed_shards': len(completed), 'total_shards': plan['shards'],
                    'percent': 100 * stop / plan['rows'], 'attempt_rows_per_second': rate,
                    'attempt_elapsed_seconds': elapsed, 'eta_seconds': (plan['rows'] - stop) / rate,
                    'attempt_calls': calls, 'attempt_input_tokens': token_count,
                    'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
                    'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30}
                atomic(run / 'status.json', status)
                print(f'[{stamp()}] [progress] {stop:,}/{plan["rows"]:,} ({status["percent"]:.2f}%) '
                      f'shards={len(completed)}/{plan["shards"]} speed={rate:.1f} rows/s '
                      f'ETA={status["eta_seconds"]/3600:.2f}h allocated={status["peak_allocated_GiB"]:.2f}GiB', flush=True)
                del matrix, vectors, texts, mappings
        atomic(attempt / 'worker_complete.json', {'rows_encoded': plan['rows'] - initial, 'forward_calls': calls,
            'input_tokens': token_count, 'elapsed_seconds': time.monotonic() - active,
            'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30})
    finally:
        catalog.close()


def finalize(run, plan, plan_sha):
    index = Path(plan['index_path'])
    catalog = shared.DiskCatalog(shared.BUNDLE)
    try:
        receipts = committed_prefix(index, plan, plan_sha, catalog)
    finally:
        catalog.close()
    if not receipts or receipts[-1]['stop'] != plan['rows'] or list((index / 'partial').iterdir()):
        raise ValueError('Incomplete index cannot be published')
    final = {'schema': 'sharded_dense_index_v1', 'plan_sha256': plan_sha, 'rows': plan['rows'],
        'dimension': 1024, 'storage_dtype': 'float32', 'encoding': read(index / 'encoding.json'),
        'corpus': {'path': plan['corpus_path'], **plan['files'][plan['corpus_path']]},
        'catalog': {'path': plan['catalog_path'], **plan['files'][plan['catalog_path']]},
        'score': 'dot_product_of_l2_normalized_vectors', 'tie_break': 'original_corpus_order',
        'mapping': 'Each vectors.npy row matches rows.jsonl; ordinal preserves frozen corpus order.',
        'shards': receipts, 'QA_started': False}
    if (index / 'manifest.json').exists():
        if read(index / 'manifest.json') != final:
            raise ValueError('Existing final manifest differs')
    else:
        atomic(index / 'manifest.json', final)
    prior = read(run / 'status.json')
    atomic(run / 'status.json', {**prior, 'state': 'completed', 'time': stamp(),
        'committed_rows': plan['rows'], 'completed_shards': len(receipts), 'percent': 100,
        'eta_seconds': 0, 'final_manifest': str(index / 'manifest.json'), 'QA_started': False})
    print(f'[{stamp()}] [complete] {plan["rows"]:,} vectors verified; index={index}; no QA scheduled', flush=True)


def execute(run, resume=False, review_partial=False):
    # This is only called by an explicit manual start command, never by prepare/check.
    with (run / 'run.lock').open('a+') as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, plan_sha = check_plan(run)
        index = Path(plan['index_path'])
        old_attempts = list((run / 'attempts').iterdir())
        if old_attempts and not resume:
            raise RuntimeError('Prior attempt exists: use explicit --resume after inspecting its logs')
        catalog = shared.DiskCatalog(shared.BUNDLE)
        try:
            done = committed_prefix(index, plan, plan_sha, catalog)
        finally:
            catalog.close()
        if done and done[-1]['stop'] == plan['rows']:
            finalize(run, plan, plan_sha)
            return
        if review_partial and not resume:
            raise ValueError('--review-partial requires --resume')
        if index.exists() and list((index / 'partial').iterdir()) and not review_partial:
            raise RuntimeError('Uncommitted partial shard requires --resume --review-partial; nothing deleted')
        remaining = plan['rows'] - (done[-1]['stop'] if done else 0)
        if shutil.disk_usage(ROOT).free < remaining * 1024 * 4 + 10 * 2**30:
            raise RuntimeError('Insufficient free disk for remaining vectors plus 10 GiB reserve')
        attempt = run / 'attempts' / f'{len(old_attempts) + 1:04d}'
        attempt.mkdir(exist_ok=False)
        approval = {'approved': True, 'closed': False, 'plan_sha256': plan_sha,
            'source': 'Explicit manual --execute/--resume command; preparation did not start GPU.',
            'parent_pid': os.getpid(), 'time': stamp(), 'physical_gpu': 1,
            'max_new_rows': remaining, 'max_forward_calls': math.ceil(remaining / BATCH)}
        atomic(attempt / 'authorization.json', approval)
        try:
            prepare_attempt_storage(index, attempt, plan_sha, review_partial)
            locks = ROOT / 'artifacts/tmux/tree04_parallel_gpu_locks'
            locks.mkdir(parents=True, exist_ok=True)
            with (locks / 'gpu1.lock').open('a+') as gpu_lock:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                snapshots = [shared.strict_gpu()]
                atomic(run / 'status.json', {'state': 'checking_gpu_idle', 'time': stamp(),
                    'parent_pid': os.getpid(), 'committed_rows': plan['rows'] - remaining,
                    'total_rows': plan['rows'], 'attempt': str(attempt)})
                print(f'[{stamp()}] GPU1 idle check 1 passed; checking again in 30s', flush=True)
                time.sleep(30)
                snapshots.append(shared.strict_gpu())
                write(attempt / 'idle_checks.json', snapshots)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                    OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
                with (attempt / 'worker.log').open('x') as log:
                    child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                        '--run', str(run), '--worker', str(attempt)], cwd=ROOT, env=env,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    atomic(attempt / 'worker_pid.json', {'pid': child.pid})
                    print(f'[{stamp()}] worker PID={child.pid}; detailed log={attempt / "worker.log"}', flush=True)
                    try:
                        code = child.wait(timeout=plan['attempt_hard_seconds'])
                    except BaseException:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL); child.wait()
                        raise
                    if code:
                        raise RuntimeError(f'Worker exited {code}; stopped, no automatic retry; inspect {attempt / "worker.log"}')
            finalize(run, plan, plan_sha)
        except BaseException as exc:
            failure = {'state': 'stopped_error', 'time': stamp(), 'error_type': type(exc).__name__,
                       'error': str(exc), 'attempt': str(attempt)}
            atomic(attempt / 'failure.json', failure)
            atomic(run / 'status.json', {**read(run / 'status.json'), **failure})
            print(f'[{stamp()}] [STOP] {type(exc).__name__}: {exc}', flush=True)
            raise
        finally:
            atomic(attempt / 'authorization.json', {**approval, 'approved': False, 'closed': True, 'closed_at': stamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--index', type=Path, default=INDEX, help='Only used by --prepare')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--execute', action='store_true')
    modes.add_argument('--resume', action='store_true')
    modes.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--review-partial', action='store_true')
    args = parser.parse_args(); run = args.run.resolve()
    if not run.is_relative_to(ROOT / 'artifacts/runs/03_benchmark/hotpotqa'):
        raise ValueError('Independent Hotpot run directory required')
    if args.prepare:
        if not args.index.resolve().is_relative_to(ROOT / 'artifacts/indexes/hotpotqa'):
            raise ValueError('Independent Hotpot index directory required')
        prepare(run, args.index.resolve())
    elif args.check:
        plan, sha = check_plan(run)
        catalog = shared.DiskCatalog(shared.BUNDLE)
        try:
            parts = committed_prefix(Path(plan['index_path']), plan, sha, catalog)
        finally:
            catalog.close()
        print(json.dumps({'CPU_check': 'passed', 'committed_rows': parts[-1]['stop'] if parts else 0,
                          'new_GPU_calls': 0, 'plan_sha256': sha}), flush=True)
    elif args.worker:
        worker(run, args.worker.resolve())
    else:
        execute(run, args.resume, args.review_partial)


if __name__ == '__main__':
    main()
