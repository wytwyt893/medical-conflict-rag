"""Offline EM/F1 for isolated open QA predictions; no generation or network calls."""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import string
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_s2g_data import ROOT, UPSTREAM, fingerprint, upstream_functions
from prepare_s2g_partner import read_jsonl, write_json

POLICIES = ('s2g_csv', 'benchmark_aliases')
STATUSES = {'ok', 'invalid', 'error', 'abstain'}


def scoring_functions():
    # Pinned official pure functions, without importing sklearn, generation or models.
    funcs = upstream_functions('utils/evaluation.py',
        ['normalize_answer', 'exact_match_multiple', 'get_tokens', 'compute_f1_multiple'])
    funcs.update(collections=collections, string=string)
    return funcs


def load_references(derived, policy):
    if policy not in POLICIES:
        raise ValueError('Choose an explicit answer policy; no implicit alias change')
    derived = Path(derived)
    manifest = json.loads((derived / 'manifest.json').read_text())
    relative = 'offline/validation_official.csv' if policy == 's2g_csv' else 'offline/validation_labels.jsonl'
    path = derived / relative
    if fingerprint(path) != manifest['files'][relative]:
        raise ValueError('Offline reference identity changed')
    refs = {}
    if policy == 's2g_csv':
        # The official CSV also contains full source documents; Trivia rows can
        # exceed csv's 128KiB default even though we keep only ID and Answer.
        previous_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(max(previous_limit, 64 * 1024 * 1024))
            with path.open(encoding='utf-8', newline='') as stream:
                records = [{'question_id': row['ID'], 'answers': [row['Answer']]}
                           for row in csv.DictReader(stream)]
        finally:
            csv.field_size_limit(previous_limit)
    else:
        records = read_jsonl(path)
    for row in records:
        qid, answers = row['question_id'], row['answers']
        if (not isinstance(qid, str) or not qid or qid in refs or not isinstance(answers, list)
                or not answers or any(not isinstance(x, str) or not x.strip() for x in answers)):
            raise ValueError('Duplicate ID or unlabelled/invalid offline reference')
        refs[qid] = list(dict.fromkeys(answers))
    return refs, {'path': relative, **fingerprint(path)}


def evaluate(expected_ids, references, predictions):
    if (not expected_ids or any(not isinstance(qid, str) or not qid for qid in expected_ids)
            or len(set(expected_ids)) != len(expected_ids)):
        raise ValueError('Expected question IDs must be unique and nonempty')
    expected = set(expected_ids)
    if not expected <= references.keys():
        raise ValueError('Some expected questions lack offline labels')
    if any(not isinstance(references[qid], list) or not references[qid] or
           any(not isinstance(x, str) or not x.strip() for x in references[qid]) for qid in expected_ids):
        raise ValueError('Cannot score missing or malformed reference answers')
    by_id = {}
    for row in predictions:
        if not isinstance(row, dict):
            raise ValueError('Prediction is not an object')
        qid, status = row.get('question_id'), row.get('status')
        if not isinstance(qid, str) or qid not in expected or qid in by_id:
            raise ValueError('Unknown or duplicated prediction ID; do not guess the join')
        if (not isinstance(status, str) or status not in STATUSES or
                ('answer' in row and not isinstance(row['answer'], str)) or
                (status == 'ok' and not isinstance(row.get('answer'), str))):
            raise ValueError('Prediction needs explicit status and a textual answer when ok')
        by_id[qid] = row
    funcs, results, counts = scoring_functions(), [], collections.Counter()
    for qid in expected_ids:
        row = by_id.get(qid)
        status = row['status'] if row else 'missing'
        text = row.get('answer', '') if row else ''
        # Empty/invalid/missing answers stay in the denominator with zero credit.
        valid = status == 'ok' and bool(text.strip())
        em = funcs['exact_match_multiple'](text, references[qid]) if valid else 0
        f1 = funcs['compute_f1_multiple'](text, references[qid]) if valid else 0.0
        counts[status if status != 'ok' or valid else 'empty_answer'] += 1
        results.append({'question_id': qid, 'status': status, 'valid_answer': valid,
                        'answer': text, 'EM': em, 'F1': f1})
    n = len(expected_ids)
    return {'questions': n, 'prediction_records': len(by_id), 'status_counts': dict(counts),
            'EM_percent': 100 * sum(row['EM'] for row in results) / n,
            'F1_percent': 100 * sum(row['F1'] for row in results) / n,
            'valid_output_percent': 100 * sum(row['valid_answer'] for row in results) / n,
            'denominator': 'all explicitly expected IDs, including missing/invalid/error/abstain'}, results


def score(derived, predictions_path, expected_ids_path, policy, output):
    derived, output = Path(derived), Path(output)
    refs, evidence = load_references(derived, policy)
    ids = json.loads(Path(expected_ids_path).read_text())
    metrics, rows = evaluate(ids, refs, read_jsonl(predictions_path))
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'per_question.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    manifest = json.loads((derived / 'manifest.json').read_text())
    receipt = {**metrics, 'dataset': manifest['dataset'], 'split': 'validation',
        'answer_policy': policy, 'reference': evidence,
        'expected_ids': fingerprint(expected_ids_path), 'predictions': fingerprint(predictions_path),
        'official_s2g_commit': manifest['official_s2g_commit'],
        'official_scoring_source': fingerprint(UPSTREAM / 'utils/evaluation.py'),
        'scoring_implementation': fingerprint(Path(__file__)),
        'raw_answer_rewriting': False, 'gold_use': 'offline_scoring_only',
        'gpu_used': False, 'model_calls': 0, 'api_calls': 0}
    write_json(output / 'metrics.json', receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--derived', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True,
        help='JSONL: question_id, status=ok/invalid/error/abstain, answer=text for ok')
    p.add_argument('--expected-ids', type=Path, required=True)
    p.add_argument('--answer-policy', choices=POLICIES, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'artifacts/runs').resolve()):
        raise ValueError('Write scoring into a new artifacts/runs directory')
    result = score(args.derived, args.predictions, args.expected_ids, args.answer_policy, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
