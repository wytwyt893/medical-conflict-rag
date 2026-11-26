"""Read-only CPU review of the completed 106 rows; never change an acceptance decision.

Literal variants explain a navigation-topic rule mismatch. Neither literal support
nor this assistant review establishes medical correctness, completeness, or Gold.
"""
from collections import Counter, defaultdict
from html import escape
import argparse
import importlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
M = importlib.import_module('experiments.02_research.07_treerag_reproduction.qwen38_local.run_rows')
R, C, S = M.R, M.C, M.S
RAPID_VARIANT = re.compile(r'\brapid\s+antigen\s+(?:detection\s+)?test(?:ing|s)?\b', re.I)


def signature(payload, *, citations=False):
    topics = [(x['value'], x['ref']) if citations else (x['value'],) for x in payload['topics']]
    conditions = [(x['field'], x['value'], x['ref']) if citations else (x['field'], x['value'])
                  for x in payload['observed_conditions']]
    return sorted(topics), sorted(conditions)


def variant_match(error, payload, spans):
    """Explain only this topic's error, using the exact ref the model actually emitted."""
    if error.get('code') != 'unsupported_label' or error.get('field') != 'rapid_antigen_testing':
        return None
    ref = error.get('ref')
    if ref not in spans or not any(x == dict(value='rapid_antigen_testing', ref=ref) for x in payload['topics']):
        return None
    return RAPID_VARIANT.search(spans[ref]['text'])


def anchored_quote(span, start, end, registry):
    """Locate the existing literal in original XML and original Chunks, not a guessed offset."""
    if not 0 <= start < end <= len(span['text']):
        raise ValueError('Invalid local literal interval')
    origins, covered = [], []
    for fragment in span['source_spans']:
        a, b = max(start, fragment['unit_start']), min(end, fragment['unit_end'])
        if a >= b:
            continue
        origin = dict(fragment['origin'])
        origin['char_start'] = fragment['origin']['char_start'] + a - fragment['unit_start']
        origin['char_end'] = origin['char_start'] + b - a
        quote = span['text'][a:b]
        if registry.resolve(origin) != quote:
            raise ValueError('Original XML literal does not match current field text')
        links = registry.source_links(origin)
        if not C.U.covers([(x['origin_start'], x['origin_end']) for x in links], origin['char_start'], origin['char_end']):
            raise ValueError('Literal does not have full original Chunk coverage')
        origins.append(dict(origin=origin, quote=quote, chunk_links=links))
        covered.append((a, b))
    if not C.U.covers(covered, start, end):
        raise ValueError('Literal spans untraceable generated separator/context')
    return dict(quote=span['text'][start:end], start=start, end=end, span_id=span['span_id'], original_sources=origins)


def missing_literals(payload, source):
    """A finite, pre-existing lexical checklist, explicitly not medical Gold Recall."""
    observed = {(x['field'], x['value']) for x in payload['observed_conditions']}
    candidates = C.V.V1.grounded_literal_facets(source['unit'])['conditions']
    ref = 'C1' if source['unit']['table_layout'] == 'treatment' else 'C2'
    span = source['spans'][ref]
    missing = []
    for old_field, item in candidates.items():
        field = 'who_ordinal_scale' if old_field == 'who_scale' else old_field
        if (field, item['value']) in observed:
            continue
        a, b = item['literal_start'], item['literal_end']
        if span['text'][a:b] != item['literal_quote']:
            raise ValueError('Lexical diagnostic and provided field source disagree')
        missing.append(dict(field=field, value=item['value'], ref=ref, start=a, end=b,
            quote=item['literal_quote'], status='literal_omission_candidate_not_human_gold'))
    return missing


def schema_limits(source):
    """Examples of explicit source wording outside the current finite schema.

    Do not infer infection from a diagnostic question, oxygen from WHO, or clinical
    conditions from a broad table title. These records never add model labels.
    """
    ref = 'C1' if source['unit']['table_layout'] == 'treatment' else 'C2'
    text = source['spans'][ref]['text']
    examples = [('cancer_population', r'\bcancer patients\b'),
                ('intubation', r'\bintubated\b'), ('ECMO', r'\bon ECMO\b'),
                ('mild_severity', r'\bmild COVID-19\b'),
                ('specific_age_example', r'age <3\s*mo or ≥65\s*y')]
    if source['unit']['table_layout'] == 'treatment':
        examples.append(('positive_infection_as_reported', r'\bwith (?:mild |severe )?COVID-19\b'))
    return [dict(concept=concept, ref=ref, quote=m.group(), start=m.start(), end=m.end(),
                 status='not_expressible_by_current_enum_not_a_model_omission')
            for concept, pattern in examples if (m := re.search(pattern, text, re.I))]


def choose_sample(records):
    """Post-run diagnostic coverage; not a random accuracy estimate or Gold set."""
    chosen = {r['unit_id']: ['rejected_or_literal_omission'] for r in records
              if r['original_errors'] or r['missing_literals']}
    # Add one real example for each observed label and each explicit protocol gap.
    seen = set()
    for r in records:
        features = {('topic', x['value']) for x in r['payload']['topics']}
        features |= {('condition', x['field'], x['value']) for x in r['payload']['observed_conditions']}
        features |= {('schema_gap', x['concept']) for x in r['schema_limits']}
        if features - seen:
            chosen.setdefault(r['unit_id'], []).append('observed_topic_condition_or_protocol_gap_coverage')
        seen |= features
    # Include both source locations of each flagged equivalent row.
    eqs = {r['equivalence_id'] for r in records if r['unit_id'] in chosen}
    for r in records:
        if r['equivalence_id'] in eqs and r['content_consistent_with_equivalent'] is False:
            chosen.setdefault(r['unit_id'], []).append('equivalent_original_text_label_difference')
    return chosen


def render_page(path, records, summary):
    parts = ['<!doctype html><meta charset="utf-8"><title>Tree27B CPU复核</title>',
        '<style>body{font:16px system-ui;max-width:1200px;margin:24px auto;padding:0 16px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:12px}article{border-top:2px solid #ddd;margin:24px 0;padding-top:10px}.bad{color:#a31d1d}.note{color:#72531a}button{margin:4px;padding:8px}dt{font-weight:bold}</style>',
        '<h1>27B 106条：CPU复核</h1><p>原统计仍为100条来源门控通过、6条拒收。词面变体检查不改原决定，不把接口通过当医学正确；全部human_verified=false，医学Recall/准确率NA。</p>',
        '<p>只读审核页：展示助手检查和有限字面候选，不写入人工Gold。既有标签没有的医学条件仍需阅读原文，不能据此硬过滤。</p>',
        '<pre>' + escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre>',
        '<button data-view="sample">看重点抽查</button><button data-view="flagged">看异常/遗漏</button><button data-view="all">看全部106条</button>']
    for r in records:
        flagged = bool(r['original_errors'] or r['missing_literals'] or not r['content_consistent_with_equivalent'])
        parts.append(f'<article data-sample="{int(r["selected_for_assistant_review"])}" data-flagged="{int(flagged)}">')
        parts.append('<h2>' + escape(r['document_id'] + ' / Row ' + str(r['row_number']) + ' / ' + r['unit_id']) + '</h2>')
        for label, item in [('原输入全文（包括表头和上下文）', r['source_text']), ('27B原输出（未修复）', r['payload']),
            ('原拒收原因', r['original_errors']), ('仅词面规则的误拒收定位', r['topic_rule_diagnostics']),
            ('已在Schema中、但没有输出的明确词面条件', r['missing_literals']),
            ('Schema未容纳的原文条件示例', r['schema_limits']), ('等价原文比较', r['equivalent_review'])]:
            parts.append('<h3>' + label + '</h3><pre>' + escape(json.dumps(item, ensure_ascii=False, indent=2)) + '</pre>')
        parts.append('<details><summary>原始来源定位</summary><pre>' + escape(json.dumps(r['provenance'], ensure_ascii=False, indent=2)) + '</pre></details></article>')
    parts.append("<script>function show(v){document.querySelectorAll('article').forEach(a=>{a.hidden=v==='sample'?a.dataset.sample!=='1':v==='flagged'?a.dataset.flagged!=='1':false})}document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.view));show('sample');</script>")
    path.write_text('\n'.join(parts))


def review(run, output):
    plan, approval, jobs, sources = M.validate(run)
    if approval.get('approved') is not False or approval.get('closed') is not True:
        raise ValueError('Review only a stopped, closed batch')
    completion = json.loads((run / 'gpu_run_01/completion.json').read_text())
    if completion.get('status') != 'completed' or completion.get('calls') != 102:
        raise ValueError('The original 102-call batch must be complete')
    protected_paths = [run / 'manifest.json', run / 'gpu_approval.json',
        run / 'gpu_run_01/model_calls.jsonl', run / 'gpu_run_01/per_unit_results.jsonl',
        run / 'gpu_run_01/final_ledger_106.jsonl', run / 'gpu_run_01/completion.json']
    protected = {str(p): S.identity(p) for p in protected_paths}
    results = S.rows(run / 'gpu_run_01/final_ledger_106.jsonl')
    calls = S.rows(run / 'gpu_run_01/model_calls.jsonl') + S.rows(M.REUSE / 'gpu_run_01/model_calls.jsonl')
    calls_by_id = {r['unit_id']: r for r in calls}
    if len(calls_by_id) != len(calls) or [r['unit_id'] for r in results] != plan['all_unit_ids']:
        raise ValueError('Completed call/ledger identity mismatch')
    candidates, frozen_units, _ = C.inputs()
    unit_lookup = {u['unit_id']: u for u in frozen_units}
    registry = C.U.SpanRegistry(candidates)
    by_chunk = {c.candidate_id: c for c in candidates}
    records = []
    for result in results:
        uid = result['unit_id']; source = sources[uid]; unit = source['unit']
        if unit != unit_lookup[uid] or source['spans'] != C.source_context(unit, registry, by_chunk):
            raise ValueError('Source does not reconstruct from frozen T2/XML')
        call = calls_by_id[uid]
        if call['messages'] != R.messages(unit, source['spans']):
            raise ValueError('Actual Prompt differs from this exact Unit')
        payload, validation = R.parse(SimpleNamespace(**call['raw']), unit, source['spans'])
        if payload != result['payload'] or validation != result['validation']:
            raise ValueError('Original Parser/Validator replay changed')
        diagnostics = []
        for error in validation['errors']:
            match = variant_match(error, payload, source['spans'])
            if match:
                ref = error['ref']
                diagnostics.append(dict(kind='navigation_topic_literal_variant', original_error=error,
                    ref_unchanged=ref, label_unchanged='rapid_antigen_testing', original_decision_unchanged=True,
                    proof=anchored_quote(source['spans'][ref], match.start(), match.end(), registry)))
        missing = missing_literals(payload, source)
        for item in missing:
            item['proof'] = anchored_quote(source['spans'][item['ref']], item['start'], item['end'], registry)
        ref = 'C1' if unit['table_layout'] == 'treatment' else 'C2'
        records.append(dict(unit_id=uid, document_id=unit['document_id'], row_number=unit['row_number'],
            equivalence_id=unit['equivalence_id'], original_status=result['status'],
            original_source_gate=result['accepted_by_source_gate'], original_errors=validation['errors'],
            payload=payload, source_text={k: v['text'] for k, v in source['spans'].items()},
            topic_rule_diagnostics=diagnostics, missing_literals=missing, schema_limits=schema_limits(source),
            provenance=dict(parent_chunk_ids=unit['parent_chunk_ids'], passage_id=unit['passage_id'],
                condition_span_id=source['spans'][ref]['span_id'], condition_source_spans=source['spans'][ref]['source_spans']),
            human_verified=False, medical_accuracy=None, medical_recall=None))
    groups = defaultdict(list)
    for row in records:
        groups[row['equivalence_id']].append(row)
    for equivalent in groups.values():
        same_text = all(r['source_text'] == equivalent[0]['source_text'] for r in equivalent)
        content_same = same_text and all(signature(r['payload']) == signature(equivalent[0]['payload']) for r in equivalent)
        refs_same = same_text and all(signature(r['payload'], citations=True) == signature(equivalent[0]['payload'], citations=True) for r in equivalent)
        for row in equivalent:
            row.update(content_consistent_with_equivalent=content_same,
                equivalent_review=dict(unit_ids=[r['unit_id'] for r in equivalent], same_source_text=same_text,
                    same_labels=content_same, same_labels_and_refs=refs_same,
                    note='Observed consistency only; not proof of internal causality or medical correctness'))
    sample = choose_sample(records)
    for row in records:
        row.update(selected_for_assistant_review=row['unit_id'] in sample,
                   assistant_review_selection_reasons=sample.get(row['unit_id'], []))
    summary = dict(rows=len(records), equivalence_groups=len(groups),
        original_source_gate_passed=sum(r['original_source_gate'] for r in records),
        original_rejected=sum(not r['original_source_gate'] for r in records),
        topic_literal_mismatch_rows=sum(bool(r['topic_rule_diagnostics']) for r in records),
        topic_literal_mismatch_groups=len({r['equivalence_id'] for r in records if r['topic_rule_diagnostics']}),
        omission_candidate_rows=sum(bool(r['missing_literals']) for r in records),
        omission_candidate_groups=len({r['equivalence_id'] for r in records if r['missing_literals']}),
        omission_fields=dict(Counter(x['field'] for r in records for x in r['missing_literals'])),
        content_consistent_groups=sum(all(r['content_consistent_with_equivalent'] for r in rs) for rs in groups.values()),
        labels_and_refs_consistent_groups=sum(rs[0]['equivalent_review']['same_labels_and_refs'] for rs in groups.values()),
        selected_review_rows=len(sample), selected_review_groups=len({r['equivalence_id'] for r in records if r['selected_for_assistant_review']}),
        original_chunk_fragments_verified=registry.checked_fragments, historical_hashes_verified=len(plan['protected_history']),
        model_calls=0, gpu_calls=0, api_calls=0, medical_accuracy=None, medical_recall=None,
        all_review_human_verified=False, original_acceptance_decisions_changed=False)
    for path, expected in protected.items():
        if S.identity(Path(path)) != expected:
            raise ValueError('An original run artifact changed during CPU review')
    M.validate(run)
    output.mkdir(parents=True, exist_ok=False)
    M.write_rows(output / 'unit_review.jsonl', records)
    render_page(output / 'review.html', records, summary)
    # Reproduction receipt, not another human-facing report or a new medical score.
    S.write(output / 'receipt.json', dict(summary=summary, protected_run_files=protected,
        script=S.identity(Path(__file__)), reviewed_at=M.stamp()))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.output.resolve().is_relative_to(M.BASE):
        p.error('Use a new independent Tree result directory')
    review(a.run.resolve(), a.output.resolve())
