#!/usr/bin/env python3
"""只读重查本轮派生数据与历史输入；首次保存独立验收记录，不重跑模型。"""
from importlib import import_module
from pathlib import Path
from collections import Counter
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
M = import_module('experiments.02_research.18_extractor_failure_attribution.audit')


def verify(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    cases = list(M.rows(out / 'extractor_failure_cases.jsonl'))
    priority = list(M.rows(out / 'extractor_audit_priority_review.jsonl'))
    assert len(cases) == len({(c['dataset'], c['question_id']) for c in cases}) == 302
    assert len(priority) == len({c['question_id'] for c in priority}) == 28
    assert not any(c['mapping_errors'] or c['human_confirmed_evidence_units'] for c in cases)
    assert all(c['true_extractor_omission_rate'] is None for c in cases)
    for ds, expected in M.EXPECTED.items():
        cc = [c for c in cases if c['dataset'] == ds]
        assert Counter(c['outcome'] for c in cc) == Counter(dict(zip(('incorrect', 'invalid', 'abstain'), expected[1:])))
        assert dict(Counter(c['legacy_category'] for c in cc)) == manifest['counts'][ds]['legacy_categories']
    checked = Counter()
    for c in cases:
        previous = []
        assert [t['round'] for t in c['rounds']] == list(range(1, c['executed_rounds'] + 1))
        assert c['executed_rounds'] <= 4 and c['evidence_level_attribution'] == 'unknown_or_insufficient_evidence'
        for t in c['rounds']:
            checked['rounds'] += 1
            corpus = {v['candidate_id']: v for v in t['selected_chunks']}
            assert list(corpus) == t['setr_selected_ids']
            assert set(corpus) <= {h['candidate_id'] for h in t['retrieval_hits']}
            assert all(h['rank'] == i for i, h in enumerate(t['retrieval_hits'], 1))
            for s in t['sentence_registry']:
                chunk = corpus[s['candidate_id']]
                assert chunk['text'][s['start']:s['end']] == s['quote']
                assert chunk['document_id'] == s['document_id']
                assert s['clinical_relevance'] == 'unreviewed_not_gold'
                checked['sentence_spans'] += 1
            extracted = t['extracted_evidence']
            for e in extracted or []:
                assert corpus[e['candidate_id']]['text'][e['start']:e['end']] == e['text']
            # 累计仅检查真实可用视图，不把null当空；不得有无声记忆流失。
            if t['judge_evidence_view'] is not None:
                assert all(M.contained(e, t['judge_evidence_view']) for e in previous + (extracted or []))
            previous.extend(extracted or [])
            for role in ('judge', 'reasoner'):
                call = t.get(role + '_actual_call')
                if call:
                    assert len(call['actual_input_evidence']) == len(call['original_span_refs'])
                    assert call['evidence_mapping'] == 'exact_id_text_order'
                    checked[role + '_calls'] += 1
            assert not t['memory_loss_candidates'] and not t['judge_to_reasoner_loss_candidates']
    assert checked['rounds'] == 840 and checked['sentence_spans'] == 45204
    cohort = {c['question_id'] for c in cases}
    assert all(c['question_id'] in cohort and not c['human_verified'] and c['review_status'] == 'pending'
               and not c['evidence_set_complete'] for c in priority)
    alerts = {c['question_id'] for c in cases if c['legacy_category'] == 'selected_not_extracted'}
    assert len(alerts) == 22 and alerts <= {c['question_id'] for c in priority}
    for f in manifest['input_files']:
        assert M.sha(ROOT / f['path']) == f['sha256'], f['path']
    for f in manifest['outputs']:
        assert M.sha(out / f['path']) == f['sha256'], f['path']
    snapshot = ROOT / M.CFG['snapshot']
    frozen = json.loads((snapshot / 'manifest.json').read_text())
    hash_record = next(f for f in frozen['derived_files'] if f['path'] == 'file_hashes.jsonl')
    assert M.sha(snapshot / 'file_hashes.jsonl') == hash_record['sha256']
    old = {r['path']: r['sha256'] for r in M.rows(snapshot / 'file_hashes.jsonl')}
    matched = 0
    for f in manifest['input_files']:
        if f['path'] in old:
            assert f['sha256'] == old[f['path']]
            matched += 1
    return dict(status='passed', **checked, old_snapshot_file_hash_matches=matched,
                input_files=len(manifest['input_files']), cases=302, old_source_alerts=22,
                priority_review=28, gold_questions=0, omission_rate=None,
                gpu=False, api=False, training=False)


if __name__ == '__main__':
    out = ROOT / M.CFG['planned_run']
    result = verify(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    target = out / 'acceptance.json'
    if not target.exists():
        with target.open('x') as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
