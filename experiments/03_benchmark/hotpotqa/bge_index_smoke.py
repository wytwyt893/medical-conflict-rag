"""Bounded Hotpot corpus encoding benchmark; never builds the full index or runs QA.

prepare/check are CPU-only. execute needs a manifest-bound batch approval and
physical GPU1 to be strictly idle. Existing encoder/index implementation is reused.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts'),
                str(ROOT / 'experiments/03_benchmark/common')]
from medical_conflict_rag.data import CorpusItem, fingerprint
from medical_conflict_rag.contracts import Candidate, SourceRef
from prepare_s2g_partner import DiskCatalog, render_chunk

DATA = ROOT / 'artifacts/data/derived/hotpotqa/s2g_v1_20261123'
BUNDLE = ROOT / 'artifacts/data/exports/partner_rag/s2g_v1_20261123/hotpotqa/full'
REVISION = '5617a9f61b028005a4858fdac845db406aefb181'
MODEL = ROOT / 'artifacts/models/bge_m3' / REVISION
GPU_UUID = 'GPU-677cef2a-aeb8-267d-4a59-19e72f682efc'
SEED = 20261130
BATCHES = (8, 16, 32, 64, 128)
TOTAL = 5233329


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def sample_ordinals(total, *, seed=SEED, windows=16, width=128):
    """One random aligned contiguous window in each equal corpus-order stratum."""
    blocks = total // width
    if blocks < windows:
        raise ValueError('Corpus too small for the fixed stratified windows')
    rng = random.Random(seed)
    chosen = [rng.randrange(i * blocks // windows, (i + 1) * blocks // windows)
              for i in range(windows)]
    return [block * width + j for block in chosen for j in range(width)]


def token_cost(lengths, batch):
    return {'actual': sum(lengths),
            'padded': sum(max(lengths[i:i + batch]) * len(lengths[i:i + batch])
                          for i in range(0, len(lengths), batch)),
            'batches': (len(lengths) + batch - 1) // batch}


def arm_plan():
    # Reverse the second repetition to reduce systematic warmup/order bias.
    return [{'id': f'{profile}_b{batch}_r{rep}', 'profile': profile,
             'batch_size': batch, 'repeat': rep}
            for rep, order in [(1, BATCHES), (2, BATCHES[::-1])]
            for batch in order for profile in ('representative', 'long_stress')]


def model_files():
    receipt = read(MODEL / 'DOWNLOAD.json')
    if receipt['canonical_revision'] != REVISION:
        raise ValueError('Model revision mismatch')
    files = {str(MODEL / f['path']): {k: f[k] for k in ('bytes', 'sha256')}
             for f in receipt['files']}
    for path, expected in files.items():
        if fingerprint(Path(path)) != expected:
            raise ValueError('Model file changed: ' + path)
    return files


def prepare(run):
    if run.exists():
        raise FileExistsError('Preparation never overwrites an existing run')
    started = time.monotonic()
    files = model_files()  # Reads bytes only; does not instantiate any model.
    corpus_hash = fingerprint(DATA / 'corpus.jsonl')
    if corpus_hash != read(DATA / 'manifest.json')['files']['corpus.jsonl']:
        raise ValueError('Corpus differs from frozen derived data')
    catalog = DiskCatalog(BUNDLE)
    try:
        if len(catalog) != TOTAL:
            raise ValueError('Unexpected corpus count')
        groups = {'representative': sample_ordinals(TOTAL),
                  'long_stress': [r[0] for r in catalog.db.execute(
                      'SELECT ordinal FROM chunks ORDER BY body_length DESC,ordinal LIMIT 128')]}
        counts = dict(catalog.db.execute('''SELECT CASE
            WHEN body_length < 500 THEN '<500_chars'
            WHEN body_length < 1000 THEN '500-999_chars'
            WHEN body_length < 2000 THEN '1000-1999_chars'
            ELSE '>=2000_chars' END, COUNT(*) FROM chunks GROUP BY 1'''))
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                                   trust_remote_code=False)
        frozen = []
        with (DATA / 'corpus.jsonl').open('rb') as source:
            for profile, ordinals in groups.items():
                for ordinal in ordinals:
                    rec = catalog.db.execute('SELECT * FROM chunks WHERE ordinal=?', (ordinal,)).fetchone()
                    source.seek(rec['source_offset'])
                    original = json.loads(source.read(rec['source_length']))
                    chunk, start = render_chunk(original)
                    if (chunk != catalog[rec['chunk_id']] or start != rec['body_start'] or
                            chunk['chunk_id'] != rec['chunk_id']):
                        raise ValueError('Source/catalog mapping mismatch')
                    length = len(tokenizer(chunk['content'], truncation=False)['input_ids'])
                    if not 0 < length <= 8192:
                        raise ValueError('No truncation allowed: sample outside encoder budget')
                    frozen.append({'profile': profile, 'ordinal': ordinal, **original,
                                   'content': chunk['content'], 'tokens': length,
                                   'content_sha256': rec['content_sha256'],
                                   'source_offset': rec['source_offset'], 'source_length': rec['source_length'],
                                   'source_line': rec['source_line'], 'body_start': start,
                                   'body_length': rec['body_length']})
    finally:
        catalog.close()
    run.mkdir(parents=True, exist_ok=False)
    with (run / 'samples.jsonl').open('x', encoding='utf-8') as stream:
        for row in frozen:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    arms = arm_plan()
    for arm in arms:
        lengths = [r['tokens'] for r in frozen if r['profile'] == arm['profile']]
        arm.update({'rows': len(lengths), 'max_tokens': max(lengths),
                    'token_cost': token_cost(lengths, arm['batch_size'])})
    source_files = [Path(__file__), ROOT / 'src/medical_conflict_rag/retrieval.py',
                    ROOT / 'src/medical_conflict_rag/data.py',
                    ROOT / 'src/medical_conflict_rag/contracts.py', ROOT / 'scripts/watch_gpu.py',
                    ROOT / 'experiments/03_benchmark/common/prepare_s2g_partner.py',
                    DATA / 'manifest.json', BUNDLE / 'manifest.json', BUNDLE / 'catalog.sqlite',
                    MODEL / 'DOWNLOAD.json', run / 'samples.jsonl']
    files.update({str(p.resolve()): fingerprint(p) for p in source_files})
    files[str(DATA / 'corpus.jsonl')] = corpus_hash
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'numpy', 'tokenizers')}
    manifest = {'schema': 'hotpot_bge_index_smoke_v1', 'git_sha': subprocess.check_output(
                    ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'created_at': datetime.now(timezone.utc).isoformat(), 'files': files,
                'seed': SEED, 'corpus_rows': TOTAL, 'corpus_body_char_bins': counts,
                'sample_method': '16 corpus-order strata; one aligned 128-row window per stratum; plus 128 longest bodies for stress only',
                'warmup': {'profile': 'representative', 'rows': 8, 'batch_size': 8},
                'arms': arms, 'max_encoded_rows': sum(a['rows'] for a in arms) + 8,
                'max_forward_calls': sum(a['token_cost']['batches'] for a in arms) + 1,
                'physical_gpu': 1, 'gpu_uuid': GPU_UUID, 'cuda_visible_devices': '1',
                'model': str(MODEL), 'revision': REVISION, 'dtype': 'bfloat16',
                'max_length': 8192, 'pooling': 'cls', 'normalization': 'l2',
                'storage_dtype': 'float32', 'dimension': 1024,
                'active_hard_seconds': 1200, 'per_batch_seconds': 120,
                'runtime_versions': versions, 'cpu_prepare_seconds': time.monotonic() - started,
                'full_index_allowed': False, 'qa_allowed': False, 'api_allowed': False,
                'no_retry': True, 'no_truncation': True,
                'limitations': ['Longest-body stress is not a representative throughput estimate.',
                    'Two repetitions estimate engineering variability, not statistical confidence.',
                    'Small DenseIndex save/load does not validate 5.23M-row RAM scaling or full QA runtime.',
                    'No full-corpus tokenizer scan: global token maximum is not established.']}
    write(run / 'manifest.json', manifest)
    write(run / 'gpu_approval.json', {'approved': False, 'closed': False,
                                     'manifest_sha256': fingerprint(run / 'manifest.json')['sha256']})
    print(json.dumps({'run': str(run), 'cpu_ready': True, 'profiles': {
        p: {'rows': len(groups[p]), 'max_tokens': max(r['tokens'] for r in frozen if r['profile'] == p)}
        for p in groups}, 'arms': len(arms), 'max_encoded_rows': manifest['max_encoded_rows'],
        'max_forward_calls': manifest['max_forward_calls'], 'seconds': manifest['cpu_prepare_seconds']}), flush=True)


def check(run, *, require_approval=False):
    manifest = read(run / 'manifest.json')
    approval = read(run / 'gpu_approval.json')
    if (approval.get('manifest_sha256') != fingerprint(run / 'manifest.json')['sha256'] or
            (require_approval and (approval.get('approved') is not True or approval.get('closed') is not False))):
        raise PermissionError('This exact GPU batch has not been approved, or is already closed')
    if manifest['physical_gpu'] != 1 or manifest['gpu_uuid'] != GPU_UUID:
        raise ValueError('Physical GPU scope changed')
    for path, expected in manifest['files'].items():
        if fingerprint(Path(path)) != expected:
            raise ValueError('Frozen file changed: ' + path)
    for name, version in manifest['runtime_versions'].items():
        if importlib.metadata.version(name) != version:
            raise ValueError('Environment changed: ' + name)
    samples = rows(run / 'samples.jsonl')
    for profile, count in [('representative', 2048), ('long_stress', 128)]:
        selected = [r for r in samples if r['profile'] == profile]
        if len(selected) != count or len({r['_id'] for r in selected}) != count:
            raise ValueError('Duplicate/missing sample identity')
    for row in samples:
        chunk, start = render_chunk({key: row[key] for key in ('_id', 'title', 'text')})
        if (chunk['content'] != row['content'] or start != row['body_start'] or
                hashlib.sha256(row['content'].encode()).hexdigest() != row['content_sha256']):
            raise ValueError('Frozen sample content changed')
    return manifest, samples


def items_for(samples, corpus_sha):
    return [CorpusItem(Candidate(r['_id'], r['content'],
                SourceRef(r['_id'], 'hotpotqa', corpus_sha, section_path=(r['title'],) if r['title'] else ()),
                {key: r[key] for key in ('ordinal', 'source_offset', 'source_length', 'source_line', 'body_start', 'body_length')}),
                r['content']) for r in samples]


def strict_gpu():
    from watch_gpu import read_snapshot, is_idle
    snapshot = read_snapshot((1,))[1]
    if snapshot['uuid'] != GPU_UUID or snapshot['total'] < 80000 or not is_idle(snapshot):
        raise RuntimeError('GPU1 is not strictly idle or its identity differs; no fallback GPU')
    return snapshot


@contextmanager
def deadline(seconds):
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Encoding batch timed out')))
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def worker(run):
    manifest, samples = check(run, require_approval=True)
    output = run / 'execution'
    launch = read(output / 'launch.json')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1' or os.getppid() != launch['parent_pid']:
        raise PermissionError('Worker must be launched by the guarded GPU1 parent')
    append(output / 'events.jsonl', {'stage': 'preload_gpu_check', **strict_gpu(), 'pid': os.getpid()})
    from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex
    import numpy as np
    load_started = time.monotonic()
    encoder = BgeM3Encoder.from_local(MODEL, expected_revision=REVISION, device='cuda:0',
                                     compute_dtype='bfloat16', batch_size=8, max_length=8192)
    torch = encoder._torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible physical GPU')
    torch.cuda.synchronize()
    append(output / 'events.jsonl', {'stage': 'model_loaded', 'seconds': time.monotonic() - load_started,
        'encoding': asdict(encoder.spec), 'attention_implementation': encoder._model.config._attn_implementation,
        'gpu_name': torch.cuda.get_device_name(0)})
    corpus_sha = manifest['files'][str(DATA / 'corpus.jsonl')]['sha256']
    by_profile = {p: [r for r in samples if r['profile'] == p] for p in ('representative', 'long_stress')}
    used_rows = used_calls = 0

    def encode(sample, batch, arm):
        nonlocal used_rows, used_calls
        vectors = []
        encoder.batch_size = batch
        for start in range(0, len(sample), batch):
            part = sample[start:start + batch]
            used_rows += len(part)
            used_calls += 1
            if used_rows > manifest['max_encoded_rows'] or used_calls > manifest['max_forward_calls']:
                raise RuntimeError('Encoding authorization budget exceeded')
            append(output / 'batch_calls.jsonl', {'event': 'start', 'arm': arm, 'offset': start,
                'rows': len(part), 'attempt': used_calls, 'time': time.time()})
            tick = time.monotonic()
            with deadline(manifest['per_batch_seconds']):
                arr = encoder.encode([r['content'] for r in part])
                torch.cuda.synchronize()
            vectors.append(arr)
            append(output / 'batch_calls.jsonl', {'event': 'complete', 'arm': arm, 'offset': start,
                'rows': len(part), 'attempt': used_calls, 'seconds': time.monotonic() - tick,
                'tokens': sum(r['tokens'] for r in part),
                'padded_tokens': max(r['tokens'] for r in part) * len(part),
                'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved()})
        return np.concatenate(vectors)

    encode(by_profile['representative'][:8], 8, 'warmup')
    references = {}
    for arm in manifest['arms']:
        sample = by_profile[arm['profile']]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        matrix = encode(sample, arm['batch_size'], arm['id'])
        seconds = time.monotonic() - tick  # Includes tokenizer, transfer, ledger fsync.
        if matrix.dtype != np.float32 or matrix.shape != (len(sample), 1024):
            raise ValueError('Unexpected vector shape or storage dtype')
        if arm['profile'] not in references:
            references[arm['profile']] = matrix.copy()
        reference = references[arm['profile']]
        cosine = np.sum(matrix * reference, axis=1)
        # Numerical drift is measured, never silently remap IDs to improve it.
        if float(cosine.min()) < 0.99:
            raise ValueError('Large batching-dependent vector drift; stop for review')
        items = items_for(sample, corpus_sha)
        tick = time.monotonic()
        index = DenseIndex(items, matrix, encoder.spec)
        index.save(output / arm['id'])
        for path in (output / arm['id']).iterdir():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        write_seconds = time.monotonic() - tick
        tick = time.monotonic()
        loaded = DenseIndex.load(output / arm['id'], items, encoder.spec)
        if loaded.candidate_ids != tuple(r['_id'] for r in sample) or not np.array_equal(loaded._vectors, matrix):
            raise ValueError('Index round-trip ID/vector mismatch')
        record = {**arm, 'encoding_wall_seconds': seconds,
                  'paragraphs_per_second': len(sample) / seconds,
                  'save_fsync_seconds': write_seconds, 'read_verify_seconds': time.monotonic() - tick,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'min_cosine_to_profile_first_arm': float(cosine.min()),
                  'max_abs_diff_to_profile_first_arm': float(np.max(np.abs(matrix - reference))),
                  'roundtrip_verified': True,
                  'index_bytes': sum(p.stat().st_size for p in (output / arm['id']).iterdir())}
        append(output / 'measurements.jsonl', record)
        print(json.dumps(record), flush=True)
    write(output / 'completion.json', {'state': 'completed', 'arms': len(manifest['arms']),
        'encoded_rows': used_rows, 'forward_calls': used_calls, 'full_build_started': False,
        'QA_calls': 0, 'API_calls': 0})


def execute(run):
    manifest, _ = check(run, require_approval=True)
    output = run / 'execution'
    if output.exists():
        raise FileExistsError('No overwrite/retry: inspect existing execution first')
    lockdir = ROOT / 'artifacts/tmux/tree04_parallel_gpu_locks'
    lockdir.mkdir(parents=True, exist_ok=True)
    with (lockdir / 'gpu1.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first = strict_gpu()
        print('[idle] GPU1 strict first check passed; second check in 30s', flush=True)
        time.sleep(30)
        second = strict_gpu()
        output.mkdir(exist_ok=False)
        write(output / 'launch.json', {'parent_pid': os.getpid(), 'time': time.time(),
                                     'idle_checks': [first, second]})
        approval = read(run / 'gpu_approval.json')
        write(output / 'approval_at_launch.json', approval)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false')
        try:
            with (output / 'worker.log').open('x') as log:
                process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                    '--run', str(run), '--worker'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
                write(output / 'worker_pid.json', {'pid': process.pid})
                try:
                    code = process.wait(timeout=manifest['active_hard_seconds'])
                except BaseException:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    raise
            if code != 0:
                raise RuntimeError(f'Worker failed, exit={code}; no automatic retry')
        except BaseException as exc:
            write(output / 'failure.json', {'type': type(exc).__name__, 'error': str(exc), 'time': time.time()})
            raise
        finally:
            approval.update(approved=False, closed=True, closed_at=time.time())
            temporary = run / 'gpu_approval.closed.tmp'
            write(temporary, approval)
            temporary.replace(run / 'gpu_approval.json')
        print('[done] BGE index smoke ended; no full build or QA scheduled', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / 'artifacts/runs/03_benchmark/hotpotqa'):
        raise ValueError('Run must be an independent Hotpot artifact directory')
    if args.prepare:
        prepare(run)
    elif args.check:
        manifest, samples = check(run)
        print(json.dumps({'CPU_checks': 'passed', 'sample_rows': len(samples), 'arms': len(manifest['arms']),
                          'gpu_approved': read(run / 'gpu_approval.json')['approved']}))
    elif args.execute:
        execute(run)
    else:
        worker(run)


if __name__ == '__main__':
    main()
