#!/usr/bin/env python3
"""复查真实模型输入、出处及逐轮因果边界；不加载模型或访问网络。"""
from __future__ import annotations
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
P = 'experiments.02_research.11_medical_evidence_state'
K = import_module(P + '.core')
D = import_module('experiments.03_benchmark.evidence_audit_v1.paired_diagnosis')


def source_key(source):
    return source['document_id'], source['chunk_id'], tuple(source['span']), source['quote']


def check_messages(record, question, allowed_quotes):
    """先解析JSON文本再查禁用字段；只查字面字符串会漏掉嵌套评分字段。"""
    messages = record['messages']
    if [m['role'] for m in messages] != ['system', 'user']:
        raise ValueError('Unexpected model message roles')
    payload = json.loads(messages[1]['content'])
    K.clean_input(payload)
    stage = record['job']
    if stage == 'requirements':
        if payload != {'question': question}:
            raise ValueError('Requirements input must be exactly the original question')
    elif stage == 'claims':
        if set(payload) not in ({'units'}, {'question', 'units'}):
            raise ValueError('Unexpected document Claim input fields')
        if 'question' in payload and payload['question'] != question:
            raise ValueError('Claim question mismatch')
        for unit in payload['units']:
            if set(unit) != {'unit_id', 'document_id', 'quote'}:
                raise ValueError('Unexpected quote input fields')
            if (unit['document_id'], unit['quote']) not in allowed_quotes:
                raise ValueError('Claim input quote not in this question candidate pool')
    elif stage == 'relations':
        if set(payload) != {'question', 'pairs'} or payload['question'] != question:
            raise ValueError('Unexpected relation model input')
        for pair in payload['pairs']:
            for claim in pair['claims']:
                src = claim['source']
                if (src['document_id'], src['quote']) not in allowed_quotes:
                    raise ValueError('Relation source crossed question candidate pools')
    else:
        raise ValueError('Unexpected offline model role')
    return payload


def check_state_row(row, turn, claims, previous_ids, observed_keys, selected_history):
    """检查当前可见来源而非仅用文章ID；Judge为true也不能自动补完临床要求。"""
    before, after = row['before_judge'], row['after_judge']
    K.C.validate_schema(before, K.schemas()['evidence_state'])
    K.clean_input(before)
    if before['round'] != turn['round'] or before['query_id'] != turn['question_id']:
        raise ValueError('State round/query mismatch')
    if before['mode'] != row['mode'] or before['judge_decision'] is not None:
        raise ValueError('Current/future Judge entered before_judge')
    if after != {**before, 'judge_decision': turn['judge']}:
        raise ValueError('Historical Judge changed State fields')
    if row['actual_retrieval_query'] != turn['query']:
        raise ValueError('Historical retrieval query was modified')
    ids = set(before['claim_ids'])
    if not previous_ids <= ids:
        raise ValueError('Cumulative Claims decreased')
    if any(r['status'] == 'supported' or r['supporting_claim_ids'] for r in before['requirements']):
        raise ValueError('Unreviewed clinical requirement auto-resolved')
    if set(before['unresolved_requirements']) != {r['requirement_id'] for r in before['requirements']}:
        raise ValueError('Unknown requirements silently removed')
    for cid in ids:
        c = claims[cid]
        if c['first_seen_round'] > row['round']:
            raise ValueError('Future Claim entered historical State')
        # A final Claim may later acquire additional positions; its original source must
        # already be visible by this round. Every later support is checked at its last round.
        for src in ([c['source']] if row['round'] < c['last_visible_round'] else c['supports']):
            observed = source_key(src) in observed_keys
            selected = src['chunk_id'] in selected_history
            if row['mode'] == 'historical_observed' and not observed:
                raise ValueError('Observed State contains non-historical evidence')
            if row['mode'] == 'enriched_analytical' and not (observed or selected):
                raise ValueError('Enriched State contains future/Pool B-only evidence')
    preview = row['query_preview']
    if preview['online_enabled'] or preview['retriever_called']:
        raise ValueError('Query preview unexpectedly enabled online retrieval')
    return ids


def verify():
    root = K.RUN
    samples = list(K.read_rows(root / 'sample_manifest.jsonl'))
    original = list(K.read_rows(K.SNAPSHOT / 'annotation/sample_manifest.jsonl'))
    if samples != original or len({r['question_id'] for r in samples}) != 72:
        raise ValueError('Original72 sample identity/fields changed')
    pools = {r['question_id']: r for r in K.read_rows(root / 'candidate_pools.jsonl')}
    corpus = {r['candidate_id']: r for r in K.read_rows(root / 'corpus_subset.jsonl')}
    raw_corpus = D.rows_by_refs([c['_ref'] for c in corpus.values()])
    for cid, c in corpus.items():
        ref = c['_ref']; raw = raw_corpus[ref['path'], ref['line']]
        if raw['candidate_id'] != cid or raw['text'] != c['text'] or raw['source'] != c['source']:
            raise ValueError('Pooled corpus differs from original frozen corpus')
    supports = 0; candidate_units = Counter()
    for row in pools.values():
        candidate_units['extra' if row['case_only'] else 'sample'] += len(row['candidate_units'])
        if len({u['unit_id'] for u in row['candidate_units']}) != len(row['candidate_units']):
            raise ValueError('Duplicate Evidence Unit after deduplication')
        for unit in row['candidate_units']:
            for src in unit['supports']:
                K.verify_source(src, corpus); supports += 1
    turns = list(K.read_rows(root / 'historical_turns.jsonl'))
    raw_turns = D.rows_by_refs([t['trace_ref'] for t in turns])
    n_sentences = Counter()
    for t in turns:
        ref = t['trace_ref']; raw = raw_turns[ref['path'], ref['line']]
        for sentence in raw.get('sentence_map') or []:
            c = corpus[sentence['candidate_id']]
            K.verify_source(dict(document_id=c['source']['document_id'], chunk_id=c['candidate_id'],
                quote=sentence['text'], span=[sentence['start'], sentence['end']]), corpus)
            n_sentences['extra' if pools[t['question_id']]['case_only'] else 'sample'] += 1
    calls = {}; warning_relations = 0; payload_count = 0
    for folder in (root, root / 'annotation_02'):
        for line, record in enumerate(K.read_rows(folder / 'model_calls.jsonl'), 1):
            row = pools[record['question_id']]
            allowed = {(u['source']['document_id'], u['source']['quote']) for u in row['candidate_units']}
            payload = check_messages(record, row['question'], allowed); payload_count += 1
            if record['job'] == 'relations':
                warning_relations += any(c.get('issues') for p in payload['pairs'] for c in p['claims'])
            if folder != root: calls.setdefault(record['question_id'], []).append((line, record, payload))
    links = []; silver = list(K.read_rows(root / 'annotation_02/silver_annotations.jsonl'))
    if {r['question_id'] for r in silver} != {r['question_id'] for r in samples} or len(silver) != 72:
        raise ValueError('Annotation output dropped or duplicated a sample')
    for row in silver:
        qid = row['question_id']; units = {u['unit_id']: u for u in pools[qid]['candidate_units']}
        if row['human_verified'] is not False or row['complete'] is not False:
            raise ValueError('Automatic annotation claimed human verification/completeness')
        for claim in row['claims']:
            K.validate_claim(claim, corpus); K.C.validate_schema(claim, K.schemas()['medical_claim'])
            if claim['unit_id'] not in pools[qid]['model_unit_ids']:
                raise ValueError('Claim was not in actual annotation scope')
            if claim['source'] != units[claim['unit_id']]['source']:
                raise ValueError('Claim source was relabeled')
            matches = [(line, c) for line, c, p in calls[qid] if c['job'] == 'claims' and any(
                (u['document_id'], u['quote']) == (claim['source']['document_id'], claim['source']['quote']) for u in p['units'])]
            if len(matches) != 1: raise ValueError('Claim cannot map uniquely to its raw model call')
            line, call = matches[0]
            links.append(dict(question_id=qid, unit_id=claim['unit_id'], claim_id=claim['claim_id'],
                model_call=dict(path=str((root / 'annotation_02/model_calls.jsonl').relative_to(K.ROOT)),
                    line=line, row_sha256=K.E.digest(call)),
                source=claim['source'], corpus_ref=corpus[claim['source']['chunk_id']]['_ref'],
                annotation_status='semantic_review_needed', label_tier='silver_unverified'))
        for rel in row['relations']:
            K.C.validate_schema(rel, K.schemas()['conflict_relation'])
            if not set(rel['claim_ids']) <= {c['claim_id'] for c in row['claims']}:
                raise ValueError('Silver relation refers to missing Claims')
    states = list(K.read_rows(root / 'state_snapshots.jsonl'))
    claims_by_state = defaultdict(dict); relations_by_state = defaultdict(dict)
    for c in K.read_rows(root / 'state_claims.jsonl'):
        K.validate_claim(c, corpus); claims_by_state[c['question_id'], c['mode']][c['claim_id']] = c
    for r in K.read_rows(root / 'state_relations.jsonl'):
        K.C.validate_schema(r, K.schemas()['conflict_relation'])
        relations_by_state[r['question_id'], r['mode']][r['relation_id']] = r
    g2 = {(t['question_id'], t['round']): t for t in turns if t['group'] == 'G2'}
    if len(states) != 2 * len(g2): raise ValueError('Replay modes/round count mismatch')
    previous = defaultdict(set); previous_relations = defaultdict(set)
    observed = defaultdict(set); selected = defaultdict(set); keys = set(); events = []
    for s in states:
        key = s['question_id'], s['mode']; qid, mode = key; t = g2[qid, s['round']]
        if (qid, mode, s['round']) in keys: raise ValueError('Duplicate replay round')
        keys.add((qid, mode, s['round']))
        for e in t['accumulated']:
            text = corpus[e['candidate_id']]['text'][e['start']:e['end']]
            observed[key].add((e['document_id'], e['candidate_id'], (e['start'], e['end']), text))
        selected[key].update(t['selected_ids'])
        previous[key] = check_state_row(s, t, claims_by_state[key], previous[key], observed[key], selected[key])
        for rid in s['before_judge']['relation_ids']:
            r = relations_by_state[key][rid]
            if r['first_seen_round'] > s['round'] or not set(r['claim_ids']) <= previous[key]:
                raise ValueError('Relation contains future Claims')
        question = pools[qid]['question']
        for q in ('q0_preview', 'q1_preview'):
            if not s['query_preview'][q].startswith(question) or len(s['query_preview'][q]) > s['query_preview']['max_chars']:
                raise ValueError('Preview lost original question or exceeded budget')
        relation_ids = set(s['before_judge']['relation_ids'])
        events.append(dict(run_id=s['before_judge']['run_id'], question_id=qid, mode=mode, round=s['round'],
            case_only=s['case_only'], new_claim_ids=s['before_judge']['new_claim_ids'],
            new_relation_ids=sorted(relation_ids - previous_relations[key]), resolved_requirement_ids=[],
            unresolved_requirement_ids=s['before_judge']['unresolved_requirements'],
            evidence_not_preserved_in_current_view=s['before_judge']['evidence_not_preserved_in_current_view'],
            judge_decision=s['after_judge']['judge_decision'], trace_complete=s['before_judge']['trace_complete'],
            snapshot=dict(path=str((root/'state_snapshots.jsonl').relative_to(K.ROOT)), line=len(events)+1, row_sha256=K.E.digest(s))))
        previous_relations[key] = relation_ids
    input_views = list(K.read_rows(root / 'state_input_views.jsonl'))
    by_key = {(r['question_id'],r['mode'],r['round']):r for r in states}
    if len(input_views) != len(states): raise ValueError('Missing per-round Judge input views')
    seen_views = set()
    for view in input_views:
        key = view['question_id'],view['mode'],view['round']
        if key in seen_views or key not in by_key: raise ValueError('Duplicate/unknown per-round input view')
        seen_views.add(key); state = by_key[key]['before_judge']; value = view['input']
        K.clean_input(value)
        if value['question'] != pools[key[0]]['question'] or value['evidence_state'] != state:
            raise ValueError('Judge input view changed original question/temporal State')
        if value['online_enabled'] or state['judge_decision'] is not None:
            raise ValueError('Judge input view contains current Judge or online enablement')
        if {c['claim_id'] for c in value['claims']} != set(state['claim_ids']):
            raise ValueError('Judge input view claim IDs mismatch')
        allowed_observed = set(); allowed_selected = set()
        for (qid,n), turn in g2.items():
            if qid != key[0] or n > key[2]:continue
            allowed_selected.update(turn['selected_ids'])
            for e in turn['accumulated']:
                text=corpus[e['candidate_id']]['text'][e['start']:e['end']]
                allowed_observed.add((e['document_id'],e['candidate_id'],(e['start'],e['end']),text))
        for claim in value['claims']:
            if set(claim) != {'claim_id','source','supports','claim_kind','context','finding','verification'}:
                raise ValueError('Raw/rejected fields entered future Judge adapter')
            for src in claim['supports']:
                K.verify_source(src,corpus)
                visible=source_key(src) in allowed_observed
                if key[1]=='enriched_analytical':visible=visible or src['chunk_id'] in allowed_selected
                if not visible: raise ValueError('Per-round input view includes future support position')
        if {r['relation_id'] for r in value['relations']} != set(state['relation_ids']):
            raise ValueError('Judge input view relation IDs mismatch')
    event_path = root / 'state_events.jsonl'
    if not event_path.exists(): K.write_rows(event_path, events)
    elif list(K.read_rows(event_path)) != events: raise ValueError('Previous replay events changed')
    link_path = root / 'silver_provenance_links.jsonl'
    if not link_path.exists(): K.write_rows(link_path, links)
    elif list(K.read_rows(link_path)) != links: raise ValueError('Previous provenance links changed')
    result = dict(status='passed', original_sample_questions=72, extra_cpu_cases=2,
        candidate_units=dict(candidate_units), pooled_source_positions=supports,
        sentence_map_positions=dict(n_sentences), original_corpus_rows_verified=len(corpus),
        historical_turn_rows_verified=len(turns), actual_model_inputs_checked=payload_count,
        accepted_claim_raw_call_links=len(links), replay_rows_verified=len(states),
        per_round_judge_input_views_verified=len(input_views),
        temporal_mapping_or_scoring_field_errors=0, automatic_clinical_requirements_resolved=0,
        relation_calls_exposed_to_rejected_fields=warning_relations,
        relation_warning='执行版关系输入含原始拒收建议；关系仅供人工候选复核，未来接口已过滤这些字段',
        claim_to_gold_semantic_accuracy=None, complete_evidence_recall=None, gpu=False, api=False)
    K.write_json(root / 'validation_checks.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': verify()
