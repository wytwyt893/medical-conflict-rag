#!/usr/bin/env python3
"""复用已冻结的文本Benchmark，转换合作方字段；不读答案、不联网、不切块。"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import shutil
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'experiments/03_benchmark/tempomed/partner_rag'))
import export as bridge
import windows_client as client


def prepare(dataset, output, root=ROOT):
    if dataset not in client.TEXT_DATASETS:
        raise ValueError('仅准备已确定的HealthContradict或MedEvidence')
    output = (root/output).resolve()
    output.relative_to((root/'artifacts/data/exports/partner_rag'/dataset).resolve())
    if output.exists():
        raise FileExistsError('导出已存在，不覆盖原包')
    config = root/'experiments/03_benchmark'/dataset/'evaluation.toml'
    evaluation = tomllib.loads(config.read_text())
    if evaluation['protocol'] != 'retrieved' or not evaluation['hide_publisher_annotations']:
        raise ValueError('仅全库盲检索，发布立场/答案和配对名单不进入模型输入')
    source = root/evaluation['runtime_data']
    original = json.loads((source/'manifest.json').read_text())
    files = {name: source/name for name in ('inputs/corpus.jsonl', 'inputs/questions.jsonl')}
    for name, path in files.items():
        if client.fingerprint(path) != original['outputs'][name]:
            raise ValueError('冻结输入内容变化：' + name)
    corpus = list(bridge.read_rows(files['inputs/corpus.jsonl']))
    questions = list(bridge.read_rows(files['inputs/questions.jsonl']))
    counts = (len({r['source']['document_id'] for r in corpus}), len(corpus), len(questions))
    if counts != client.TEXT_DATASETS[dataset]:
        raise ValueError('题目、文段或文献数量偏离冻结版')
    if len({r['candidate_id'] for r in corpus}) != len(corpus):
        raise ValueError('重复文段ID')
    for row in corpus:
        if (set(row) != {'candidate_id', 'text', 'embedding_text', 'source', 'structure_refs'}
                or not row['text'].strip() or row['embedding_text'] != row['text']):
            raise ValueError('文段字段或正文不同')
    if (any(set(q) != {'question_id', 'question', 'language'} for q in questions)
            or len({q['question_id'] for q in questions}) != len(questions)):
        raise ValueError('问题输入含额外字段或重复ID')
    inputs = {str(p.relative_to(root)): client.fingerprint(p) for p in [config, source/'manifest.json', *files.values()]}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.partner_export_', dir=output.parent))
    try:
        full = staging/'windows/full'; full.mkdir(parents=True)
        private = staging/'linux_only'; private.mkdir()
        mapping = private/'chunk_sources.jsonl'
        bridge.write_rows(mapping, (bridge.local_source(c) for c in corpus))
        bridge.write_rows(full/'chunks.jsonl', (bridge.partner_chunk(c) for c in corpus))
        queries = [{'query_id': q['question_id'], 'Question': q['question'], 'time_constraint': None} for q in questions]
        bridge.write_rows(full/'queries.jsonl', queries)
        manifest = {'schema': 'text_evidence_partner_export_v1', 'dataset': dataset,
            'dataset_revision': original['revision'], 'protocol': 'retrieved', 'package': 'full',
            'file_count': 3, 'document_count': counts[0], 'chunk_count': counts[1], 'query_count': counts[2],
            'files': {name: client.fingerprint(full/name) for name in ('chunks.jsonl', 'queries.jsonl')},
            'source_inputs': inputs,
            'linux_source_map': {'relative_to_bundle': 'linux_only/chunk_sources.jsonl', **client.fingerprint(mapping)},
            'chunking': 'reuse_frozen_bge_chunks; no_rechunk_or_text_change',
            'deduplication': 'stable_ids; preserve_equal_text_with_distinct_sources',
            'query_policy': 'same_visible_question_as_frozen_bge; no_gold_stance_or_document_pairs',
            'time_policy': 'no_added_cutoff; unknown_times_remain_unknown',
            'upload_status': 'not_uploaded; explicit_batch_approval_required'}
        with (full/'manifest.json').open('x') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2); stream.write('\n')
        _, lookup, restored = client.check_package(full)
        if restored != queries or any(lookup[c['candidate_id']]['content'] != c['text'] for c in corpus):
            raise ValueError('转换后ID、正文或题面不同')
        collection = 'smk_' + dataset + '_full_v1_test'
        client.check_full_package_scope(manifest, collection)
        approval = {'schema': 'text_evidence_partner_execution_approval_v1', 'dataset': dataset,
            'approved': False, 'data_transfer_approved': False, 'license_review_status': 'not_reviewed',
            'approved_by': '', 'decision_reference': '', 'base_url': 'http://127.0.0.1:18191',
            'collection': collection, 'embedding_model': 'qwen3-embedding-0.6B', 'approved_operations': [],
            'chunks_sha256': manifest['files']['chunks.jsonl']['sha256'],
            'queries_sha256': manifest['files']['queries.jsonl']['sha256'],
            'approved_query_ids': [q['query_id'] for q in bridge.spread(queries, min(5, len(queries)))],
            'max_retrieve_requests': min(5, len(queries))}
        with (staging/'approval.json').open('x') as stream:
            json.dump(approval, stream, ensure_ascii=False, indent=2); stream.write('\n')
        if any(client.fingerprint(root/p) != expected for p, expected in inputs.items()):
            raise ValueError('准备期间冻结输入变化')
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging); raise
    print(f'{dataset}: {counts[0]}篇 / {counts[1]}块 / {counts[2]}题；ID、正文、题面不变；未读答案、未联网。')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=client.TEXT_DATASETS, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.dataset, args.output)
