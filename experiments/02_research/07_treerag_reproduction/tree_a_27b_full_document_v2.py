#!/usr/bin/env python3
"""TreeRAG experiment A/v2: original chunks, one 27B semantic grouping per document.

Run from /data/wyt/medical_conflict_rag. Uses only canonical MedEvidence corpus;
never reads/reuses results from the prior A-6500 experiment.

Commands:
  python tree_a_27b_full_document_v2.py --prepare  # CPU, independent new run
  CUDA_VISIBLE_DEVICES=1 python tree_a_27b_full_document_v2.py --run
  python tree_a_27b_full_document_v2.py --status
  python tree_a_27b_full_document_v2.py --finalize  # CPU-only, if all results exist

Each successful LLM call is committed as a separate atomic + fsynced JSON file.
Restarting --run skips only verified committed jobs; failures stop without retry.
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path.cwd().resolve()
T = ROOT / 'experiments/02_research/07_treerag_reproduction'
CORPUS = ROOT / 'artifacts/data/derived/medevidence/retrieved_v1/inputs/corpus.jsonl'
MODEL = ROOT / 'artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0'
OUT = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/tree_a_27b_full_document_v2_20261127_01'
RESULTS = OUT / 'per_document'
GPU_PHYSICAL = 1
N_DOCS = 329
N_CHUNKS = 2709
MAX_NEW = 1024  # Explicitly approved after single-document 512/1024 tests
EXPECTED_MAX_FULL_PROMPT = 33088  # Measured on all 329 canonical documents
THINKING = False

sys.path[:0] = [str(ROOT / 'src'), str(T), str(T / 'qwen38_local')]
import tree_index as TI
from backend import render


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def atomic_bytes(path, payload):
    tmp = path.with_name(path.name + f'.{os.getpid()}.{time.time_ns()}.tmp')
    with tmp.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def atomic_jsonl(path, rows):
    atomic_bytes(path, ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows).encode('utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def checked_lock():
    lock = (OUT / '.run.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Another v2 runner/finalizer holds the lock; do not run in parallel')
    return lock


def versions():
    return {
        'runner_sha256': sha(Path(__file__).resolve()),
        'tree_index_sha256': sha(T / 'tree_index.py'),
        'backend_sha256': sha(T / 'qwen38_local/backend.py'),
        'corpus_sha256': sha(CORPUS),
        'model_config_sha256': sha(MODEL / 'config.json'),
        'tokenizer_config_sha256': sha(MODEL / 'tokenizer_config.json'),
    }


def verify_plan(plan):
    assert plan['experiment'] == 'TreeRAG_A_27B_full_document_fixed_chunk_v2'
    assert plan['documents'] == N_DOCS and plan['chunks'] == N_CHUNKS
    assert plan['model_path'] == str(MODEL.relative_to(ROOT))
    assert plan['max_new_tokens'] == MAX_NEW and plan['thinking'] is THINKING
    assert plan['dtype'] == 'bfloat16' and plan['attention'] == 'sdpa'
    assert plan['decoding'] == 'greedy' and plan['batch_size'] == 1
    assert plan['physical_gpu'] == GPU_PHYSICAL
    assert plan['full_document_one_call'] is True and plan['chunking_frozen'] is True
    assert plan['max_full_prompt_tokens'] == EXPECTED_MAX_FULL_PROMPT
    current = versions()
    for k, expected in plan['identity'].items():
        assert current[k] == expected, f'Identity changed: {k}; do not continue changed run'


def load_plan_jobs():
    assert (OUT / 'plan.json').is_file(), 'Run --prepare first'
    plan = json.loads((OUT / 'plan.json').read_text(encoding='utf-8'))
    verify_plan(plan)
    jobs = read_jsonl(OUT / 'jobs.jsonl')
    assert len(jobs) == N_DOCS
    assert len({x['document_id'] for x in jobs}) == N_DOCS
    assert [x['job_id'] for x in jobs] == list(range(1, N_DOCS + 1))
    assert max(x['input_tokens'] for x in jobs) == EXPECTED_MAX_FULL_PROMPT
    assert sum(x['chunk_count'] for x in jobs) == N_CHUNKS
    assert all(x['request_sha256'] == digest(x['request']) for x in jobs)
    assert all(x['input_tokens'] + MAX_NEW <= plan['model_max_position_embeddings'] for x in jobs)
    return plan, jobs


def result_file(index):
    return RESULTS / f'{index:04d}.json'


def load_completed(jobs):
    existing = sorted(RESULTS.glob('[0-9][0-9][0-9][0-9].json'))
    assert len(existing) <= len(jobs)
    assert [p.name for p in existing] == [result_file(i).name for i in range(1, len(existing) + 1)], \
        'Gap/duplicate in committed files; refuse implicit repair'
    for i, path in enumerate(existing):
        job = jobs[i]
        result = json.loads(path.read_text(encoding='utf-8'))
        assert result.get('job_id') == job['job_id']
        assert result.get('document_id') == job['document_id']
        assert result.get('request_sha256') == job['request_sha256']
        assert result.get('input_tokens') == job['input_tokens']
        assert result.get('accepted') is True and result.get('stop_reason') == 'eos', \
            f'Committed output invalid or incomplete: {path}'
        output = json.loads(result['raw'])
        groups = TI.boundary_groups_to_positions(job['request'], output)['groups']
        assert groups == result['groups'], f'Group contents changed: {path}'
    return len(existing)


def prepare():
    assert CORPUS.is_file() and (MODEL / 'config.json').is_file()
    assert not OUT.exists(), 'v2 output exists; never overwrite. Use --status/--run to resume.'
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                        trust_remote_code=False)
    chunks = tuple(TI.load_corpus(CORPUS))
    assert len(chunks) == N_CHUNKS
    assert len({c.source.document_id for c in chunks}) == N_DOCS
    tree = TI.TreeIndex.native(chunks)
    sections = [n for n in tree.nodes.values() if n['kind'] == 'section']
    assert len(sections) == N_DOCS
    ctx = json.loads((MODEL / 'config.json').read_text(encoding='utf-8'))['text_config']['max_position_embeddings']
    assert ctx == 262144, f'Fixed revision context changed: {ctx}'
    jobs = []
    for section in sections:
        request = tree.grouping_request(section['node_id'])
        messages = TI.boundary_grouping_messages(request)
        prompt = render(tok, messages, thinking=THINKING)
        tokens = len(tok(prompt, add_special_tokens=False, truncation=False)['input_ids'])
        jobs.append({
            'job_id': len(jobs) + 1,
            'document_id': section['document_id'],
            'parent_node_id': section['node_id'],
            'chunk_count': len(request['chunks']),
            'input_tokens': tokens,
            'request_sha256': digest(request),
            'request': request,
        })
    assert len(jobs) == N_DOCS
    assert sum(j['chunk_count'] for j in jobs) == N_CHUNKS
    observed = max(j['input_tokens'] for j in jobs)
    assert observed == EXPECTED_MAX_FULL_PROMPT, f'Full Prompt unexpectedly changed: {observed}'
    assert all(j['input_tokens'] + MAX_NEW <= ctx for j in jobs)
    plan = {
        'experiment': 'TreeRAG_A_27B_full_document_fixed_chunk_v2',
        'model_path': str(MODEL.relative_to(ROOT)),
        'documents': N_DOCS, 'chunks': N_CHUNKS, 'planned_calls': N_DOCS,
        'full_document_one_call': True, 'chunking_frozen': True,
        'max_full_prompt_tokens': observed, 'max_new_tokens': MAX_NEW,
        'model_max_position_embeddings': ctx,
        'thinking': THINKING, 'decoding': 'greedy', 'batch_size': 1,
        'dtype': 'bfloat16', 'attention': 'sdpa', 'physical_gpu': GPU_PHYSICAL,
        'no_auto_retry_on_bad_json_or_oom': True,
        'source_of_jobs': 'canonical MedEvidence corpus via TreeIndex.native',
        'old_A6500_results_reused': False,
        'old_A6500_status': 'superseded_excluded_from_v2',
        'medical_semantics_human_verified': False,
        'retrieval_evaluated': False,
        'identity': versions(),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    RESULTS.mkdir(parents=True, exist_ok=False)
    atomic_jsonl(OUT / 'jobs.jsonl', jobs)
    atomic_json(OUT / 'plan.json', plan)
    print('CPU preparation completed; no GPU/model weights loaded.', flush=True)
    print(json.dumps({k: v for k, v in plan.items() if k != 'identity'}, ensure_ascii=False, indent=2), flush=True)
    print('Input tokens min/max:', min(j['input_tokens'] for j in jobs), observed, flush=True)
    print('Output:', OUT, flush=True)


def gpu_status():
    raw = subprocess.check_output([
        'nvidia-smi', '-i', str(GPU_PHYSICAL),
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'
    ], text=True).strip()
    mem, util = (int(x.strip()) for x in raw.split(','))
    return mem, util


def gpu_preflight():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPU_PHYSICAL):
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES=1; refuse wrong GPU binding')
    for n in (1, 2):
        m, u = gpu_status()
        print(f'GPU1 idle check {n}: {m} MiB, {u}%', flush=True)
        if m > 16 or u != 0:
            raise RuntimeError('GPU1 not idle; do not overlap another process')
        if n == 1:
            time.sleep(3)


def build_model():
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Only GPU1 must be visible'
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                        trust_remote_code=False)
    print('Loading Qwen3.8-27B BF16/SDPA on physical GPU1...', flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='sdpa'
    ).to('cuda:0').eval()
    ctx = model.config.text_config.max_position_embeddings
    assert ctx == 262144
    stops = set()
    for obj in (model.generation_config, model.config.text_config, tok):
        eos = getattr(obj, 'eos_token_id', None)
        if isinstance(eos, (tuple, list)):
            stops.update(x for x in eos if x is not None)
        elif eos is not None:
            stops.add(eos)
    assert stops
    print('Model is on GPU, generation ready.', flush=True)
    return torch, model, tok, sorted(stops)


def perform_job(job, torch, model, tok, stops):
    messages = TI.boundary_grouping_messages(job['request'])
    prompt = render(tok, messages, thinking=THINKING)
    inputs = tok(prompt, add_special_tokens=False, return_tensors='pt', truncation=False)
    n = inputs['input_ids'].shape[1]
    assert n == job['input_tokens'], f'Tokenization changed for job {job["job_id"]}'
    assert n + MAX_NEW <= model.config.text_config.max_position_embeddings
    inputs = {k: v.to('cuda:0') for k, v in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=MAX_NEW, do_sample=False,
            eos_token_id=stops,
            pad_token_id=(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        )
    torch.cuda.synchronize()
    output_ids = output[0, n:].tolist()
    raw = tok.decode(output_ids, skip_special_tokens=True)
    reason = 'eos' if output_ids and output_ids[-1] in stops else 'length_or_other'
    result = {
        'job_id': job['job_id'], 'document_id': job['document_id'],
        'request_sha256': job['request_sha256'], 'input_tokens': int(n),
        'output_tokens': len(output_ids), 'max_new_tokens': MAX_NEW,
        'stop_reason': reason, 'raw': raw,
        'elapsed_seconds': round(time.monotonic() - start, 2),
        'peak_allocated_mib': round(torch.cuda.max_memory_allocated() / 2**20, 1),
        'peak_reserved_mib': round(torch.cuda.max_memory_reserved() / 2**20, 1),
        'accepted': False,
    }
    if reason != 'eos':
        result['error'] = 'No verified EOS; output may be truncated'
        return result
    try:
        payload = json.loads(raw.strip())
        normalized = TI.boundary_groups_to_positions(job['request'], payload)
        result['groups'] = normalized['groups']
        result['accepted'] = True
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def finalize(jobs):
    assert load_completed(jobs) == len(jobs), 'Not all 329 accepted; refuse partial tree'
    if (OUT / 'summary.json').exists():
        print('Already finalized:', OUT / 'summary.json', flush=True)
        return
    print('CPU finalization: rebuilding original TreeIndex...', flush=True)
    chunks = tuple(TI.load_corpus(CORPUS))
    tree = TI.TreeIndex.native(chunks)
    for j in jobs:
        result = json.loads(result_file(j['job_id']).read_text(encoding='utf-8'))
        tree = tree.grouped(j['request'], {'groups': result['groups']})
    assert len(tree.leaf_by_chunk) == N_CHUNKS
    assert set(tree.candidates) == {c.candidate_id for c in chunks}
    tree_rows = list(tree.nodes.values())
    augmented = []
    n_augmented = 0
    for c in chunks:
        text = tree.index_text(c.candidate_id)
        assert text.endswith(c.text), 'Original evidence body changed'
        n_augmented += (text != c.text)
        augmented.append({
            'candidate_id': c.candidate_id,
            'document_id': c.source.document_id,
            'augmented_text': text,
        })
    # Finalize into same run only after all jobs validated; each artifact atomic.
    atomic_jsonl(OUT / 'tree_nodes.jsonl', tree_rows)
    atomic_jsonl(OUT / 'augmented_corpus.jsonl', augmented)
    summary = {
        'status': 'complete', 'experiment': 'TreeRAG_A_27B_full_document_fixed_chunk_v2',
        'documents': N_DOCS, 'original_chunks': N_CHUNKS,
        'accepted_calls': len(jobs), 'planned_calls': N_DOCS,
        'generated_group_nodes': sum(n['kind'] == 'generated_group' for n in tree_rows),
        'total_tree_nodes': len(tree_rows),
        'chunks_with_prefix': n_augmented,
        'corpus_sha256': sha(CORPUS),
        'source_job_file_sha256': sha(OUT / 'jobs.jsonl'),
        'tree_nodes_sha256': sha(OUT / 'tree_nodes.jsonl'),
        'augmented_corpus_sha256': sha(OUT / 'augmented_corpus.jsonl'),
        'A6500_results_reused': False,
        'chunking_frozen': True, 'medical_semantics_human_verified': False,
        'new_embeddings_computed': False, 'reranker_executed': False,
        'retrieval_evaluated': False, 'qa_executed': False,
    }
    atomic_json(OUT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('All 329 v2 semantic groupings finalized:', OUT, flush=True)


def run():
    _plan, jobs = load_plan_jobs()
    with checked_lock():
        if (OUT / 'failure.json').exists():
            raise RuntimeError('Previous failure requires review; no automatic retries')
        committed = load_completed(jobs)
        print(f'Verified committed 27B full-document jobs: {committed}/{N_DOCS}', flush=True)
        if committed == len(jobs):
            finalize(jobs)
            return
        gpu_preflight()
        torch, model, tok, stops = build_model()
        try:
            for j in jobs[committed:]:
                i = j['job_id']
                start = time.monotonic()
                print(f'[{i}/{N_DOCS}] {j["document_id"]}, chunks={j["chunk_count"]}, '
                      f'input_tokens={j["input_tokens"]}', flush=True)
                try:
                    result = perform_job(j, torch, model, tok, stops)
                except Exception as exc:
                    failure = {'job_id': i, 'document_id': j['document_id'],
                               'error_type': type(exc).__name__, 'error': str(exc),
                               'action': 'stop_without_retry'}
                    atomic_json(OUT / 'failure.json', failure)
                    print('Generation failed:', failure, flush=True)
                    raise
                if not result['accepted']:
                    atomic_json(OUT / 'rejected.json', result)
                    atomic_json(OUT / 'failure.json', {
                        'job_id': i, 'document_id': j['document_id'],
                        'error': result.get('error'), 'action': 'stop_without_retry'
                    })
                    raise RuntimeError(f'Job {i} rejected; raw saved. No silent fallback or retry')
                atomic_json(result_file(i), result)
                print(f'[{i}/{N_DOCS}] accepted, {result["output_tokens"]} tokens, '
                      f'{result["elapsed_seconds"]} s, peak_reserved={result["peak_reserved_mib"]} MiB',
                      flush=True)
        finally:
            del model
            torch.cuda.empty_cache()
        finalize(jobs)


def status():
    if not OUT.is_dir():
        print('v2 is not prepared. Run --prepare (CPU only).')
        return
    p = OUT / 'plan.json'
    if not p.exists():
        print('v2 folder exists without plan; inspect, do not overwrite')
        return
    plan = json.loads(p.read_text(encoding='utf-8'))
    n = len(list(RESULTS.glob('[0-9][0-9][0-9][0-9].json'))) if RESULTS.is_dir() else 0
    print('Run:', OUT)
    print('Prepared documents:', plan.get('documents'))
    print('Completed per-document files:', n, '/', plan.get('planned_calls'))
    print('Old 6500 results reused:', plan.get('old_A6500_results_reused'))
    print('Failure:', (OUT / 'failure.json').exists())
    print('Finalized:', (OUT / 'summary.json').exists())
    if (OUT / 'failure.json').exists():
        print((OUT / 'failure.json').read_text(encoding='utf-8')[:2000])
    if (OUT / 'summary.json').exists():
        print((OUT / 'summary.json').read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare', 'run', 'status', 'finalize'):
        mode.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.run:
        run()
    elif args.status:
        status()
    else:
        _plan, jobs = load_plan_jobs()
        with checked_lock():
            assert not (OUT / 'failure.json').exists(), 'Failure recorded; do not finalize'
            finalize(jobs)


if __name__ == '__main__':
    main()
