#!/usr/bin/env python3
"""用已完成记录检查错题、重复循环与成本；不调用模型，不修改原结果。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.data import fingerprint, read_rows


def local(value):
    path = (ROOT / value).resolve()
    path.relative_to(ROOT)
    return path


def inspect(run):
    names = ['manifest.json', 'status.json', 'result.json', 'metrics.json',
             'predictions.jsonl', 'traces.jsonl', 'model_calls.jsonl']
    before = {n: fingerprint(run / n) for n in names}
    manifest, status, result, metrics = [json.loads((run / n).read_text()) for n in names[:4]]
    if status['state'] != 'completed':
        raise ValueError('只检查已完成的运行，不读取正在写入的结果')
    predictions, traces, calls = [read_rows(run / n) for n in names[4:]]
    labels_path = local(manifest['config']['prepared_data']) / 'evaluation/labels.jsonl'
    label_hash = fingerprint(labels_path)
    labels = {r['question_id']: r for r in read_rows(labels_path)}
    scored = {r['question_id']: r for r in metrics['details']}
    if [p['question_id'] for p in predictions] != manifest['question_ids']:
        raise ValueError('题目遗漏或顺序改变')
    grouped, role_calls = defaultdict(list), defaultdict(list)
    for trace in traces: grouped[trace['question_id']].append(trace)
    for call in calls: role_calls[call['role']].append(call)
    cases, repeated_seconds = [], 0.0
    for prediction in predictions:
        qid = prediction['question_id']; label = labels[qid]; turns = grouped[qid]
        current, prior = 'pubmed:' + label['current_source_pmid'], 'pubmed:' + label['prior_source_pmid']
        previous, seen_hits, seen_evidence = None, set(), set()
        summaries = []
        for trace in turns:
            ids = [h['candidate']['candidate_id'] for h in trace['retrieval_hits']]
            candidates = {h['candidate']['candidate_id']: h['candidate'] for h in trace['retrieval_hits']}
            evidence = trace['judge_evidence_view']
            visible = [e['evidence_id'] for e in evidence]
            selected = trace['setr_selected_ids']
            source_counts = lambda docs: dict(Counter('current' if d == current else 'prior' if d == prior else 'other' for d in docs))
            same_query = previous is not None and trace['retrieval_query'] == previous['retrieval_query']
            same_hits = previous is not None and ids == [h['candidate']['candidate_id'] for h in previous['retrieval_hits']]
            same_working = previous is not None and selected == previous['setr_selected_ids']
            same_evidence = previous is not None and evidence == previous['judge_evidence_view']
            same_gap = previous is not None and trace['gap_items'] == previous['gap_items']
            no_new = not (set(visible) - seen_evidence)
            repeated = bool(same_query and same_hits and same_working and same_evidence and same_gap)
            summaries.append({'turn': trace['turn'], 'retrieval_query': trace['retrieval_query'],
                'new_retrieved_ids': len(set(ids) - seen_hits), 'new_evidence_ids': len(set(visible) - seen_evidence),
                'same_query_as_previous': same_query, 'same_ordered_hits_as_previous': same_hits,
                'same_selected_order_as_previous': same_working, 'same_evidence_view_as_previous': same_evidence,
                'same_gap_as_previous': same_gap, 'repeated_state': repeated,
                'no_new_evidence_after_first_turn': bool(previous is not None and no_new),
                'retrieval_source_roles_evaluation_only': source_counts(candidates[i]['source']['document_id'] for i in ids),
                'selection_source_roles_evaluation_only': source_counts(candidates[i]['source']['document_id'] for i in selected),
                'visible_source_roles_evaluation_only': source_counts(e['source']['document_id'] for e in evidence),
                'selected_candidate_ids': selected, 'gap_items': trace['gap_items'],
                'visible_evidence_count': len(evidence), 'sufficient': trace['sufficiency']})
            seen_hits.update(ids); seen_evidence.update(visible); previous = trace
        qcalls = [c for c in calls if c['question_id'] == qid]
        cursor = 0
        for trace, summary in zip(turns, summaries):
            turn_calls = []
            for role in ('setr', 'extractor', 'judge', 'reasoner'):
                if trace.get(role + '_raw') is None: continue
                call = qcalls[cursor]; cursor += 1
                if call['role'] != role or call['raw'] != trace[role + '_raw']:
                    raise ValueError('调用与轮次不对应')
                turn_calls.append(call)
            summary['generation_seconds'] = sum(c['elapsed_seconds'] for c in turn_calls)
            if summary['repeated_state']: repeated_seconds += summary['generation_seconds']
        if cursor != len(qcalls): raise ValueError('存在未对应调用')
        final = {e['evidence_id']: e for e in prediction['final_evidence']}
        citations = [final[i] for i in prediction['answer']['citation_ids']]
        cases.append({'question_id': qid, 'idx': label['official_idx'], 'question': prediction['question'],
            'score': scored[qid], 'stop_reason': prediction['stop_reason'], 'turns': summaries,
            'final_evidence': prediction['final_evidence'],
            'cited_source_roles_evaluation_only': source_counts(e['source']['document_id'] for e in citations),
            'official_explanation_as_released': label['explanation_as_released'],
            'source_pair_evaluation_only': {'current': current, 'prior': prior},
            'independent_source_pair_is_not_gold_passage_mapping': True})
    repeated = [t for c in cases for t in c['turns'] if t['repeated_state']]
    role_costs = {r: {'calls': len(v), 'seconds': sum(c['elapsed_seconds'] for c in v),
        'input_tokens': sum(c['input_tokens'] for c in v), 'output_tokens': sum(c['output_tokens'] for c in v),
        'max_output_tokens': max(c['output_tokens'] for c in v),
        'finish_reasons': dict(Counter(c['raw']['finish_reason'] for c in v))} for r, v in role_calls.items()}
    if before != {n: fingerprint(run / n) for n in names} or fingerprint(labels_path) != label_hash:
        raise ValueError('检查期间原始记录或标签发生变化')
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    return {'status': 'completed_offline_diagnostics', 'source_run': str(run.relative_to(ROOT)),
        'accuracy_unchanged': metrics['accuracy'], 'incorrect_ids': [c['idx'] for c in cases if c['score']['status'] == 'incorrect'],
        'max_turn_ids': [c['idx'] for c in cases if c['stop_reason'] == 'max_turns'],
        'repeated_state_turns': len(repeated),
        'repeated_state_question_ids': [c['idx'] for c in cases if any(t['repeated_state'] for t in c['turns'])],
        'repeated_state_generation_seconds': repeated_seconds,
        'additional_turns_without_new_evidence': sum(t['no_new_evidence_after_first_turn'] for c in cases for t in c['turns']),
        'additional_turns': len(traces) - len(cases), 'role_costs': role_costs,
        'run_elapsed_seconds': result['elapsed_seconds'], 'source_fingerprints': before,
        'evaluation_labels_read_for_posthoc_analysis_only': True,
        'original_outputs_unchanged': True, 'new_model_predictions_generated': False,
        'gpu_used': False, 'model_weights_loaded': False, 'clinical_judgments_generated': False,
        'causal_improvement_verified': False, 'cases': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run, output = local(args.source_run), local(args.output)
    run.relative_to(ROOT / 'artifacts/runs'); output.relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed')
    if output.exists(): raise FileExistsError('不覆盖已有检查结果')
    report = inspect(run)
    output.mkdir(parents=True)
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['cases', 'source_fingerprints']}, ensure_ascii=False, indent=2))
