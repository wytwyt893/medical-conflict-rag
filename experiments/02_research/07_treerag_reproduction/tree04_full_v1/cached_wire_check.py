"""Full-corpus ranking and SetR message checks using 16 existing query vectors.

This is CPU-only interface/capacity diagnosis, not new QA or a medical evaluation.
No model weights, labels, new encodings, reranker, or Retriever API are used.
"""
from collections import defaultdict
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
P = importlib.import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.preflight')
C, S = P.C, P.S
OLD = C.DEFAULT / 'route_a_t2_only'


def expanded_ids(seeds, nodes):
    """Exact existing parent-subtree policy, without a hidden candidate cutoff."""
    by_id = {n['node_id']: n for n in nodes}; children = defaultdict(list); leaves = {}
    for node in nodes:
        children[node['parent_id']].append(node['node_id'])
        if node['kind'] == 'leaf':
            leaves[node['chunk_id']] = node
    def descend(key):
        node = by_id[key]
        if node['kind'] == 'leaf':
            return [node['chunk_id']]
        return [cid for child in children[key] for cid in descend(child)]
    result = []
    for cid in seeds:
        if cid not in leaves:
            raise ValueError('Seed absent from the original tree')
        result.extend(descend(leaves[cid]['parent_id']))
    return list(dict.fromkeys(result))


def check(output):
    from medical_conflict_rag.adapters import build_setr_messages
    from medical_conflict_rag.retrieval import _vectors
    import numpy as np
    from transformers import AutoTokenizer
    started = time.monotonic()
    C.validate_branch(OLD)
    index = json.loads((P.INDEX / 'manifest.json').read_text())
    old_identity = json.loads((OLD / 'gpu_run_01/row_vector_identity.json').read_text())
    if index['encoding'] != old_identity['encoder']:
        raise ValueError('Cached queries were encoded by a different BGE model or recipe')
    if C.P.fingerprint(P.INDEX / 'vectors.npy') != index['vector_file']:
        raise ValueError('Full BGE vectors changed')
    queries = S.rows(OLD / 'queries.jsonl')
    qv = _vectors(np.load(OLD / 'gpu_run_01/query_vectors.npy', allow_pickle=False), len(queries), 1024)
    fv = np.load(P.INDEX / 'vectors.npy', mmap_mode='r', allow_pickle=False)
    if fv.shape != (35906, 1024):
        raise ValueError('Unexpected full-corpus vectors')
    ids = index['candidate_ids']; ranked = []
    for q in qv:
        scores = fv @ q
        positions = np.argsort(-scores, kind='stable')[:20]
        ranked.append([(ids[int(i)], float(scores[i])) for i in positions])
    requested = {cid for ranks in ranked for cid, _ in ranks}
    catalog = {}
    for line in P.CORPUS.open():
        row = json.loads(line)
        if row['candidate_id'] in requested:
            catalog[row['candidate_id']] = P.candidate(row)
    if set(catalog) != requested:
        raise ValueError('Cached rank and full canonical corpus IDs differ')
    # Validate cache/order against its actually recorded small-library retrieval.
    small = np.load(OLD / 'gpu_run_01/flat_index/vectors.npy', allow_pickle=False)
    small_ids = json.loads((OLD / 'gpu_run_01/flat_index/manifest.json').read_text())['candidate_ids']
    recorded = {(r['query_id'], r['method'], r['token_budget']): r for r in S.rows(OLD / 'gpu_run_01/retrieval_results.jsonl')}
    for qi, query in enumerate(queries):
        scores = small @ qv[qi]; positions = np.argsort(-scores, kind='stable')
        hits = recorded[query['query_id'], 'flat_bge', 16384]['hits']
        if [h['candidate_id'] for h in hits] != [small_ids[int(i)] for i in positions[:len(hits)]]:
            raise ValueError('Cached query vector ordering did not reproduce old results')
        if any(abs(h['score'] - float(scores[int(i)])) > 1e-6 for h, i in zip(hits, positions)):
            raise ValueError('Cached query vectors did not reproduce old scores')
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    tokenizer = AutoTokenizer.from_pretrained(local['models']['setr_round3_epoch1'], local_files_only=True, trust_remote_code=False)
    nodes = S.rows(P.NATIVE / 'nodes.jsonl')
    checks = []
    for query, ranks in zip(queries, ranked):
        selected = [catalog[cid] for cid, _ in ranks]
        messages = build_setr_messages(query['query'], selected)
        tokens = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        expanded = expanded_ids([cid for cid, _ in ranks], nodes)
        checks.append(dict(query_id=query['query_id'], kind=query['kind'], original_query=query['query'],
            seed_ids=[cid for cid, _ in ranks], original_seed_scores=[score for _, score in ranks],
            parent_subtree_candidate_count=len(expanded), seed_set_preserved=set(cid for cid, _ in ranks).issubset(expanded),
            setr_input_tokens=tokens, fits_frozen_setr_16384=tokens <= 16384,
            setr_candidate_count=len(selected), canonical_text_and_source_unchanged=True,
            QA_run=False, medical_recall=None))
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'query_contract_checks.jsonl').open('x') as stream:
        for row in checks:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = dict(query_count=len(checks), published_PICO=sum(x['kind'] == 'published_PICO' for x in checks),
        authored_probes=sum(x['kind'] == 'authored_condition_probe' for x in checks),
        exact_cached_query_replay=True, full_seed_ids_unique=True,
        max_setr_input_tokens=max(x['setr_input_tokens'] for x in checks),
        fits_frozen_setr_16384=sum(x['fits_frozen_setr_16384'] for x in checks),
        parent_subtree_pool_min=min(x['parent_subtree_candidate_count'] for x in checks),
        parent_subtree_pool_max=max(x['parent_subtree_candidate_count'] for x in checks),
        exceeds_old_56_candidate_budget=sum(x['parent_subtree_candidate_count'] > 56 for x in checks),
        new_encodings=0, new_model_calls=0, GPU_calls=0, API_calls=0, QA_calls=0,
        medical_recall=None, elapsed_seconds=time.monotonic() - started,
        warning='PICO questions occur in source text; probes are authored. Cache/interface checks are not retrieval accuracy.',
        source_files=[C.P.record(p) for p in [P.CORPUS, P.NATIVE / 'nodes.jsonl', P.INDEX / 'manifest.json',
            OLD / 'queries.jsonl', OLD / 'gpu_run_01/query_vectors.npy']])
    S.write(output / 'receipt.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'source_files'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.output.resolve().is_relative_to(ROOT / 'artifacts/runs/02_research/07_treerag_reproduction'):
        p.error('Use an independent Tree result directory')
    check(a.output.resolve())
