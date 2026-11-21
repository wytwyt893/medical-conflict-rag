#!/usr/bin/env python3
"""冻结G2的逐句流转检查；CPU离线，不给来源代理升级Gold。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import hashlib
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
P = 'experiments.03_benchmark.evidence_audit_v1'
S = import_module(P + '.sources')
D = import_module(P + '.paired_diagnosis')
T = import_module(P + '.trace_io')
C = import_module(P + '.checks')
A = import_module(P + '.annotations')
CFG = tomllib.loads(Path(__file__).with_name('experiment.toml').read_text())
EXPECTED = {'tempomed': [574, 140, 3, 4], 'healthcontradict': [68, 10, 3, 0],
            'medevidence': [142, 141, 1, 0]}


def rows(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_rows(path, values):
    with Path(path).open('x') as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def read_refs(refs):
    """按原行Hash验证，逐行流式读取，避免同时保留所有大Prompt。"""
    wanted = defaultdict(dict)
    for ref in refs:
        old = wanted[ref['path']].setdefault(ref['line'], ref['row_sha256'])
        if old != ref['row_sha256']:
            raise ValueError('Conflicting frozen row identity')
    for path, numbers in sorted(wanted.items()):
        seen = set()
        with (ROOT / path).open() as f:
            for n, line in enumerate(f, 1):
                if n in numbers:
                    value = json.loads(line)
                    if S.digest(value) != numbers[n]:
                        raise ValueError(f'Frozen row mapping error: {path}:{n}')
                    seen.add(n)
                    yield (path, n), value
                if n >= max(numbers):
                    break
        if seen != set(numbers):
            raise ValueError('Missing frozen source row: ' + path)


def span(e):
    return e['candidate_id'], e['start'], e['end'], S.digest(e['text'])


def contained(sentence, evidence):
    """同块、真实坐标的完整覆盖；不按相同PMID或相似语义替代。"""
    return any(e['candidate_id'] == sentence['candidate_id'] and
               e['start'] <= sentence['start'] and e['end'] >= sentence['end']
               for e in evidence)


def source_profile(p, turns):
    targets = set(p['source_proxy_documents'])
    retrieved = {h['document_id'] for t in turns for h in t['retrieved']}
    selected = {h['document_id'] for t in turns for h in t['retrieved']
                if h['candidate_id'] in t['selected_ids']}
    extracted = {e['document_id'] for t in turns for e in t['extracted']}
    final = {e['document_id'] for e in D.final_view(turns)}
    return dict(tier='source_proxy_not_necessary_evidence', target_documents=sorted(targets),
                retrieved=sorted(targets & retrieved), selected=sorted(targets & selected),
                ever_extracted=sorted(targets & extracted), final_excerpt=sorted(targets & final),
                per_document=[dict(document_id=doc, earliest_source_absence=(
                    'not_retrieved' if doc not in retrieved else 'not_selected' if doc not in selected else
                    'extractor_omission_candidate' if doc not in extracted else
                    'memory_loss_candidate' if doc not in final else 'evidence_available_answer_wrong'))
                    for doc in sorted(targets)])


def old_category(p, turns, raw_last):
    """逐字复现旧报告优先级；Health旧大stance池另行对照。"""
    if p['outcome'] == 'invalid':
        if 'Input exceeds' in (raw_last.get('format_error') or ''):
            return 'input_limit'
        if any((raw_last.get(role + '_raw') or {}).get('finish_reason') == 'length'
               for role in ('setr', 'extractor', 'judge', 'reasoner')):
            return 'output_limit'
        return 'format_error'
    if p['outcome'] == 'abstain':
        return 'abstain'
    f = source_profile(p, turns)
    if f['final_excerpt']:
        return ('evidence_uncertain' if p['dataset'] == 'medevidence' and
                p['gold_offline'] in {'uncertain effect', 'insufficient data'} else 'evidence_present')
    if f['selected']:
        return 'selected_not_extracted'
    if f['retrieved']:
        return 'retrieved_not_selected'
    return 'not_retrieved'


def cue_tags(text):
    """仅组织待审句；含否定词不等于相关反方证据。"""
    patterns = {
        'negation_uncertainty': r'\bno\b|\bnot\b|uncertain|insufficient|inconclusive|conflict',
        'result_statistics': r'\bresults?\b|improv|effect|\bp\s*[=<]|significant|risk|outcome',
        'clinical_condition': r'\bif\b|\bwhen\b|\bunless\b|\bonly\b|patients? with|aged|\bkg\b|\bweeks?\b',
        'recommendation_version': r'recommend|guideline|\b20[012]\d\b|supersed|previous',
        'measurement': r'self.report|clinician|objective|selective reminding|\bSRT\b',
        'prevention_treatment': r'prevent|incidence|treat|therapy',
    }
    return [k for k, v in patterns.items() if re.search(v, text, re.I)]


def flow_round(raw, normalized, data, previous_extracted):
    corpus = data['corpus']; selected = raw.get('setr_selected_ids') or []
    registry = raw.get('sentence_map')
    ext = raw.get('extracted_evidence')
    judge = raw.get('judge_evidence_view')
    reasoner = raw.get('reasoner_evidence_view')
    check = Counter(); sentence_records = []
    for s in registry or []:
        cid = s['candidate_id']; chunk = corpus[cid]
        if cid not in selected or chunk['text'][s['start']:s['end']] != s['text']:
            raise ValueError('Sentence registry mapping error')
        check['sentence_spans'] += 1
        sentence_records.append(dict(sentence_id='span:' + S.digest([cid, s['start'], s['end'], s['text']])[:24],
            extractor_local_id=s['local_id'], candidate_id=cid, document_id=chunk['source']['document_id'],
            start=s['start'], end=s['end'], quote=s['text'], cue_tags=cue_tags(s['text']),
            retained_this_round=(contained(s, ext) if ext is not None else None),
            ever_retained_before=contained(s, previous_extracted),
            in_judge=(contained(s, judge) if judge is not None else None),
            in_reasoner=(contained(s, reasoner) if reasoner is not None else None),
            clinical_relevance='unreviewed_not_gold'))
    coverage = []
    for cid in selected:
        text = corpus[cid]['text']; covered = set()
        for s in registry or []:
            if s['candidate_id'] == cid:
                covered.update(range(s['start'], s['end']))
        coverage.append(dict(candidate_id=cid, registry_available=registry is not None,
            uncovered_non_whitespace_characters=(sum(not c.isspace() and i not in covered for i, c in enumerate(text))
                                                if registry is not None else None)))
    # null表示阶段尚未执行/未完成，不能当作真实空视图或医学记忆丢失。
    losses = []
    expected = {span(e): e for e in previous_extracted + (ext or [])}
    if judge is not None:
        losses = [e for e in expected.values() if not contained(e, judge)]
    reasoner_losses = ([e for e in (judge or []) if not contained(e, reasoner)]
                       if reasoner is not None else [])
    return dict(round=raw['turn'], actual_query=raw['retrieval_query'], query_gap_items=raw['query_gap_items'],
        trace_ref=normalized['trace_ref'], retrieval_hits=normalized['retrieved'], setr_selected_ids=selected,
        selected_chunks=[dict(candidate_id=cid, document_id=corpus[cid]['source']['document_id'],
            text=corpus[cid]['text'], source=corpus[cid]['source'], corpus_ref=corpus[cid]['_ref']) for cid in selected],
        sentence_registry=sentence_records, input_coverage=coverage,
        extracted_evidence=ext, judge_evidence_view=judge, reasoner_evidence_view=reasoner,
        judge_sufficient=raw.get('sufficiency'), judge_gap_items=raw.get('gap_items'),
        stop_reason=raw.get('stop_reason'), decision_stop_reason=raw.get('decision_stop_reason'),
        format_error=raw.get('format_error'), evidence_view_policy=raw.get('evidence_view_policy'),
        memory_loss_candidates=losses, judge_to_reasoner_loss_candidates=reasoner_losses,
        field_availability=normalized['field_availability'], checks=dict(check))


def evidence_key(e):
    return tuple(e[k] for k in ('candidate_id', 'document_id', 'text'))


def inspect_call(call, ref, p, turn):
    C.check_model_input(call['messages'], p['original_question'])
    role = call['role']; result = dict(call_ref=ref, role=role, round=turn['round'],
        generated=call.get('raw') is not None, input_tokens=call.get('input_tokens'),
        output_tokens=call.get('output_tokens'), elapsed_seconds=call.get('elapsed_seconds'),
        config=call.get('config'), messages_sha256=S.digest(call['messages']))
    if role in {'judge', 'reasoner'}:
        payload = json.loads(next(m['content'] for m in call['messages'] if m['role'] == 'user'))
        got = payload['CONTEXT' if role == 'judge' else 'EVIDENCE']
        expected = turn['judge_evidence_view' if role == 'judge' else 'reasoner_evidence_view']
        # 回答重放缺reasoner_trace时只可使用已验证的最终累计视图，并显式标注。
        fallback = role == 'reasoner' and expected is None and p['answer_override'] is not None
        if fallback:
            expected = turn['judge_evidence_view']
        if expected is None:
            raise ValueError('Call has no corresponding observed evidence view')
        projected = [dict(candidate_id=e['candidate_id'], document_id=e['source']['document_id'], text=e['text'])
                     for e in expected]
        if [evidence_key(e) for e in got] != [evidence_key(e) for e in projected]:
            raise ValueError('Actual model input differs from Trace evidence/order')
        result.update(evidence_count=len(got), evidence_mapping='exact_id_text_order',
                      trace_view_fallback_for_answer_replay=fallback,
                      actual_input_evidence=got,
                      original_span_refs=[dict(candidate_id=e['candidate_id'], start=e['start'], end=e['end'],
                                               stable_evidence_id=e['evidence_id']) for e in expected])
    return result


def priority_list(cases):
    """全部22条旧预警＋6条不同断点；确定性人工复查队列，不是代表性抽样。"""
    selected = [c for c in cases if c['legacy_category'] == 'selected_not_extracted']
    extras = [('medevidence', 3), ('medevidence', 9), ('tempomed', 5),
              ('healthcontradict', 117), ('tempomed', 201), ('medevidence', 73)]
    for ds, idx in extras:
        c = next(c for c in cases if (c['dataset'], c['official_id']) == (ds, idx))
        if c not in selected:
            selected.append(c)
    result = []
    for c in selected:
        hints = []
        for t in c['rounds']:
            for s in t['sentence_registry']:
                if s['retained_this_round'] is False and s['cue_tags']:
                    hints.append(dict(round=t['round'], **s))
        # 原文完整保存在case，不因展示候选上限丢掉句子；相同Span跨轮归组。
        dedup = {}
        for h in sorted(hints, key=lambda x: (-len(x['cue_tags']), x['document_id'], x['start'], x['round'])):
            dedup.setdefault(h['sentence_id'], h)
        result.append(dict(priority=len(result) + 1, dataset=c['dataset'], question_id=c['question_id'],
            official_id=c['official_id'], question=c['question'], legacy_category=c['legacy_category'],
            reasons=c['review_flags'], source_proxy=c['source_proxy'],
            candidate_quotes=list(dedup.values())[:16], omitted_sentence_count=len(dedup),
            review_status='pending', human_verified=False, evidence_set_complete=False,
            tasks=['先看原问题和完整Selected Chunk，判断哪些结果及条件确实必需',
                   '逐项标原句/Chunk/Span与替代证据，再找最早断点',
                   '区分不同Outcome、版本/适用条件及不显著与无效；需要时核对未选候选',
                   '最后揭示评分答案；不要把关联来源或词面否定自动当Gold'],
            full_case_ref=dict(file='extractor_failure_cases.jsonl', question_id=c['question_id'])) )
    return result


def annotation_inventory(corpus_by_dataset):
    roots = [ROOT / CFG['snapshot'] / 'annotation',
             ROOT / 'artifacts/runs/02_research/12_multispan_review_pilot']
    files = []
    for base in roots:
        for path in sorted(base.rglob('*.jsonl')):
            if not any(x in path.name for x in ('annotation', 'review', 'gold', 'adjudicat')):
                continue
            statuses = Counter(); gold = []
            for row in rows(path):
                if row.get('schema_version') == 'mcr_evidence_annotation_v1':
                    A.validate_annotation(row, corpus_by_dataset[row['dataset']])
                    statuses[row['annotation_status']] += 1
                    if row['label_tier'] == 'gold':
                        gold.append(row)
                elif row.get('schema_version') == 'mcr_human_review_v1':
                    statuses[row['status']] += 1
                    if row.get('human_verified') or row['status'] != 'pending':
                        raise ValueError('New human review found: validate adjudication provenance before counting Gold')
            if statuses:
                files.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path), statuses=dict(statuses),
                                  confirmed_gold_questions=len(gold)))
                if gold:
                    raise ValueError('Human Gold found: implement unit-level attribution before report; do not ignore')
    return files


def run(out):
    if out.exists():
        raise FileExistsError('New independent result directory required')
    out.mkdir(parents=True)
    snapshot = ROOT / CFG['snapshot']
    manifest, predictions, normalized = D.load_snapshot(snapshot)
    cfg = tomllib.loads((ROOT / 'experiments/03_benchmark/evidence_audit_v1/experiment.toml').read_text())
    store = S.ReadOnlyStore()
    data = {ds: S.load_data(store, cfg, ds) for ds in S.DATASETS}
    inventory = annotation_inventory({ds: d['corpus'] for ds, d in data.items()})
    failed = [p for (g, _, _), p in predictions.items() if g == 'G2' and p['outcome'] != 'correct']
    for ds, expected in EXPECTED.items():
        counts = Counter(p['outcome'] for (g, d, _), p in predictions.items() if (g, d) == ('G2', ds))
        if [counts[k] for k in ('correct', 'incorrect', 'invalid', 'abstain')] != expected:
            raise ValueError('Frozen G2 final counts differ')
    if len(failed) != 302:
        raise ValueError('Wrong failed cohort')
    raws = dict(read_refs(r for p in failed for r in p['trace_refs']))
    cases = []; lookup = {}; counts_by_ds = {}; mappings = Counter()
    for p in failed:
        ds, qid = p['dataset'], p['question_id']; ts = normalized['G2', ds, qid]
        previous = None; history = set(); extracted = []; flow = []
        for n in ts:
            raw = raws[n['trace_ref']['path'], n['trace_ref']['line']]
            fresh = T.normalize_trace(raw, n['trace_ref'], data[ds], previous=previous, history=history)
            if any(fresh[k] != n[k] for k in fresh):
                raise ValueError('Normalized frozen Trace differs from source replay')
            flow.append(flow_round(raw, n, data[ds], extracted))
            extracted.extend(raw.get('extracted_evidence') or [])
            history.update(h['candidate_id'] for h in n['retrieved'])
            previous = raw
        psource = source_profile(p, ts); final = D.final_view(ts)
        flags = []
        if p['outcome'] == 'invalid': flags.append('engineering_invalid')
        if p['outcome'] == 'abstain': flags.append('abstain')
        missing = set(psource['selected']) - set(psource['final_excerpt'])
        if missing: flags.append('some_selected_associated_documents_have_no_final_excerpt')
        if p['dataset'] == 'medevidence' and p['gold_offline'] in {'uncertain effect', 'insufficient data'}:
            flags.append('offline_uncertain_or_insufficient_answer')
        if any(len(t['source_proxy_documents']) > 1 for t in [p]) and missing and psource['final_excerpt']:
            flags.append('partial_multi_source_coverage')
        if any(t['memory_loss_candidates'] or t['judge_to_reasoner_loss_candidates'] for t in flow):
            flags.append('memory_loss_candidate')
        if psource['final_excerpt']: flags.append('source_present_medical_completeness_unknown')
        cat = old_category(p, ts, raws[p['trace_refs'][-1]['path'], p['trace_refs'][-1]['line']])
        c = dict(dataset=ds, group='G2', question_id=qid, official_id=p['official_id'], question=p['original_question'],
            outcome=p['outcome'], answer=p['final_answer'], gold_offline=p['gold_offline'],
            legacy_category=cat, source_proxy=psource, review_flags=flags,
            evidence_level_attribution='unknown_or_insufficient_evidence',
            human_confirmed_evidence_units=[], true_extractor_omission_rate=None,
            rounds=flow, executed_rounds=len(flow), unexecuted_rounds_are_failures=False,
            final_accumulated_evidence=final, invalid_reason=p['invalid_reason'],
            merge_provenance=p['merge_provenance'], prediction_ref=p['prediction_ref'],
            answer_override=p['answer_override'], actual_calls=[], mapping_errors=[])
        cases.append(c); lookup[qid] = (c, p)
        mappings['trace_rounds'] += len(flow)
        mappings['sentence_spans'] += sum(len(t['sentence_registry']) for t in flow)
        mappings['retrieved_chunks'] += sum(len(t['retrieval_hits']) for t in flow)
        mappings['selected_chunks'] += sum(len(t['selected_chunks']) for t in flow)
    # 逐题调用按原日志顺序关联；Judge/Extractor每轮至多一次，回答优先采用明确重放来源。
    refs = [r for p in failed for r in p['call_refs']]
    counters = Counter()
    for key, call in read_refs(refs):
        c, p = lookup[call['question_id']]; role = call['role']
        ref = dict(path=key[0], line=key[1], row_sha256=S.digest(call))
        C.check_model_input(call['messages'], p['original_question'])
        mappings['call_inputs_checked'] += 1
        if role not in {'judge', 'reasoner'}:
            continue
        if role == 'reasoner' and p['answer_override'] is not None and ref != p['answer_override']:
            c['actual_calls'].append(dict(call_ref=ref, role=role, excluded='superseded_failed_answer_call'))
            continue
        available = ([t for t in c['rounds'] if t['judge_evidence_view'] is not None]
                     if role == 'judge' else [c['rounds'][-1]])
        i = counters[c['question_id'], role]; counters[c['question_id'], role] += 1
        try:
            if i >= len(available): raise ValueError('Extra model call without matching executed round')
            checked = inspect_call(call, ref, p, available[i])
            available[i][role + '_actual_call'] = checked
            c['actual_calls'].append(checked); mappings[role + '_views_checked'] += 1
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            c['mapping_errors'].append(dict(call_ref=ref, role=role, error=str(error)))
    for c in cases:
        for t in c['rounds']:
            for role in ('judge', 'reasoner'):
                if t[role + '_evidence_view'] is not None and role + '_actual_call' not in t:
                    c['mapping_errors'].append(dict(round=t['round'], role=role, error='Trace view without matched actual call'))
    # 对照旧脚本的Health更广stance池，确认22预警是否仍一致。
    broader_differences = []
    import csv
    csv.field_size_limit(32 * 1024 * 1024)
    healthpath = next((ROOT / 'artifacts/data/raw/healthcontradict').glob('*/doc/doc-all-stance.csv'))
    with healthpath.open() as f:
        broader = list(csv.DictReader(f))
    for c in cases:
        if c['dataset'] != 'healthcontradict': continue
        p = lookup[c['question_id']][1]; other = dict(p)
        other['source_proxy_documents'] = sorted({r['doc_id'] for r in broader if
            int(r['topic_id']) == c['official_id'] and r['stance'] == p['gold_offline']})
        ts = normalized['G2', c['dataset'], c['question_id']]
        old = old_category(other, ts, raws[p['trace_refs'][-1]['path'], p['trace_refs'][-1]['line']])
        if old != c['legacy_category']:
            broader_differences.append(dict(question_id=c['question_id'], old=old, pair_scope=c['legacy_category']))
    for ds in S.DATASETS:
        cc = [c for c in cases if c['dataset'] == ds]
        counts_by_ds[ds] = dict(total=S.COUNTS[ds], not_correct=len(cc),
            outcomes=dict(Counter(c['outcome'] for c in cc)),
            legacy_categories=dict(Counter(c['legacy_category'] for c in cc)),
            flags=dict(Counter(f for c in cc for f in c['review_flags'])),
            source_paths_all_outcomes=dict(Counter(
                'not_retrieved' if not c['source_proxy']['retrieved'] else
                'not_selected' if not c['source_proxy']['selected'] else
                'selected_no_final_excerpt' if not c['source_proxy']['final_excerpt'] else
                'final_excerpt_present' for c in cc)),
            memory_loss_questions=sum(any(t['memory_loss_candidates'] or t['judge_to_reasoner_loss_candidates']
                                          for t in c['rounds']) for c in cc),
            uncovered_input_questions=sum(any((v['uncovered_non_whitespace_characters'] or 0) > 0
                for t in c['rounds'] for v in t['input_coverage']) for c in cc))
    observed = [counts_by_ds[ds]['legacy_categories'].get('selected_not_extracted', 0) for ds in S.DATASETS]
    if observed != [14, 3, 5]: raise ValueError('Old22 source proxy warnings not reproduced: ' + str(observed))
    priorities = priority_list(cases)
    checks = dict(mappings, mapping_errors=sum(len(c['mapping_errors']) for c in cases),
        legacy_health_scope_category_differences=broader_differences,
        frozen_final_count_checks='G2: 3 benchmarks x 4 outcome counts matched; G1/G3 not analyzed',
        cohort_questions=302, duplicate_question_ids=len(cases)-len(lookup),
        human_confirmed_questions=0, evidence_level_unknown_questions=302,
        true_extractor_key_evidence_omission_rate=None, priority_review_questions=len(priorities),
        annotations=inventory, gpu=False, api=False, generated=False, training=False)
    write_rows(out / 'extractor_failure_cases.jsonl', cases)
    write_rows(out / 'extractor_audit_priority_review.jsonl', priorities)
    # 只保存复现所需摘要，不生成独立供汇报的重复结果报告。
    sources = {r['path'] for p in failed for r in p['trace_refs'] + p['call_refs']}
    sources.update(r['path'] for r in store.files.values())
    source_stamps = {p: (ROOT / p).stat().st_size for p in sources}
    record = dict(schema_version='extractor_failure_attribution_v1', source_snapshot=CFG['snapshot'],
        source_manifest_sha256=sha(snapshot / 'manifest.json'), counts=counts_by_ds, checks=checks,
        input_files=[dict(path=p, bytes=b, sha256=sha(ROOT / p)) for p, b in sorted(source_stamps.items())],
        outputs=[dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(out.glob('*.jsonl'))],
        code=[dict(path=str(p.relative_to(ROOT)), sha256=sha(p)) for p in sorted(Path(__file__).parent.glob('*')) if p.is_file()])
    # 文件级Hash还与旧冻结清单对照，不以本次新Hash替代历史完整性检查。
    frozen_hashes = {r['path']: r['sha256'] for r in rows(snapshot / 'file_hashes.jsonl')}
    for f in record['input_files']:
        if f['path'] in frozen_hashes and f['sha256'] != frozen_hashes[f['path']]:
            raise ValueError('Historical file changed: ' + f['path'])
    (out / 'manifest.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(counts=counts_by_ds, checks=checks), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / CFG['planned_run'])
    args = parser.parse_args()
    run(args.out)
