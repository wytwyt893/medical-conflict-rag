#!/usr/bin/env python3
"""只读冻结终版：G2/G3配对表现、实际Gap进展、SetR来源排序代理。无模型/网络。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
S = import_module('experiments.03_benchmark.evidence_audit_v1.sources')
R = import_module('experiments.03_benchmark.evidence_audit_v1.setr_ranking')


def span_key(e):
    return e['candidate_id'], e['start'], e['end'], e['text_sha256']


def final_view(turns):
    return next((t['accumulated'] for t in reversed(turns) if t['accumulated_view_available']), [])


def stop_path(prediction, turns):
    """可观测路径，不冒充Judge真值或因果错因。"""
    if prediction['outcome'] == 'invalid':
        return 'engineering_invalid'
    last = turns[-1]['judge']['sufficient']
    if last is True:
        return 'sufficient_round1' if len(turns) == 1 else 'sufficient_later'
    if last is False and len(turns) == 4:
        return 'insufficient_at_round4'
    return 'other_or_missing'


def progression(turns):
    chunks, spans = set(), set(); transitions = []; judge_gaps = []
    for i, turn in enumerate(turns):
        current = {r['candidate_id'] for r in turn['retrieved']}
        extracted = {span_key(e) for e in turn['extracted']}
        if i:
            transitions.append(dict(round=turn['round'], retrieved=len(current),
                repeated_retrieved=len(current & chunks), new_chunks=len(current - chunks),
                new_exact_spans=len(extracted - spans),
                query_identical_to_previous=turn['query'] == turns[i-1]['query']))
        chunks |= current; spans |= extracted
        if turn['judge']['sufficient'] is False and turn['judge']['gap_items']:
            judge_gaps.append(S.digest(turn['judge']['gap_items']))
    return dict(transitions=transitions, exact_gap_repeat_transitions=sum(a == b for a,b in zip(judge_gaps,judge_gaps[1:])),
                exact_gap_comparable_transitions=max(0,len(judge_gaps)-1),
                all_later_no_new_chunks=bool(transitions) and all(t['new_chunks'] == 0 for t in transitions),
                all_later_no_new_exact_spans=bool(transitions) and all(t['new_exact_spans'] == 0 for t in transitions),
                last_no_new_chunks=bool(transitions) and transitions[-1]['new_chunks'] == 0,
                last_no_new_exact_spans=bool(transitions) and transitions[-1]['new_exact_spans'] == 0)


def source_path(prediction, turns):
    targets = set(prediction['source_proxy_documents'])
    retrieved = {c['document_id'] for t in turns for c in t['retrieved']}
    selected = {c['document_id'] for t in turns for c in t['retrieved'] if c['candidate_id'] in t['selected_ids']}
    extracted = {e['document_id'] for t in turns for e in t['extracted']}
    return dict(tier='source_proxy_not_key_evidence', targets=len(targets),
                retrieved_targets=sorted(targets & retrieved), selected_targets=sorted(targets & selected),
                extracted_targets=sorted(targets & extracted))


def load_snapshot(snapshot):
    manifest = json.loads((snapshot/'manifest.json').read_text())
    fingerprints = {r['path']: r for r in manifest['derived_files']}
    values = {}
    for filename in ('final_predictions.jsonl', 'normalized_turns.jsonl'):
        path = snapshot/filename; h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):h.update(block)
        candidates = [r for key,r in fingerprints.items() if Path(key).name == filename]
        if len(candidates) != 1 or h.hexdigest() != candidates[0]['sha256']:
            raise ValueError('Frozen derived file hash mismatch: '+filename)
        values[filename] = [json.loads(line) for line in path.open()]
    predictions = {}
    for row in values['final_predictions.jsonl']:
        key = row['group'], row['dataset'], row['question_id']
        if key in predictions:raise ValueError('Duplicate frozen prediction')
        predictions[key] = row
    turns = defaultdict(list)
    for row in values['normalized_turns.jsonl']:
        turns[row['group'], row['dataset'], row['question_id']].append(row)
    if set(predictions) != set(turns):raise ValueError('Missing prediction/trace association')
    for key, ts in turns.items():
        if [t['round'] for t in ts] != list(range(1, len(ts)+1)) or len(ts) != predictions[key]['rounds']:
            raise ValueError('Round association mismatch')
    for ds in S.DATASETS:
        ids = [{k[2] for k in predictions if k[:2] == (g,ds)} for g in ('G1','G2','G3')]
        if ids[0] != ids[1] or ids[1] != ids[2] or len(ids[0]) != S.COUNTS[ds]:
            raise ValueError('Missing paired question')
    return manifest, predictions, turns


def rows_by_refs(refs):
    wanted = defaultdict(dict)
    for ref in refs:
        previous = wanted[ref['path']].get(ref['line'])
        if previous and previous != ref['row_sha256']:raise ValueError('Conflicting row reference')
        wanted[ref['path']][ref['line']] = ref['row_sha256']
    result = {}
    for path, numbers in wanted.items():
        with (ROOT/path).open() as stream:
            for n,line in enumerate(stream,1):
                if n in numbers:
                    row = json.loads(line)
                    if S.digest(row) != numbers[n]:raise ValueError('Frozen source row hash mismatch')
                    result[path,n] = row
                if n >= max(numbers):break
        if len([k for k in result if k[0] == path]) != len(numbers):raise ValueError('Missing referenced source row')
    return result


def paired_cases(predictions, turns):
    cases = []
    for (group,ds,qid), a in predictions.items():
        if group != 'G2':continue
        b = predictions['G3',ds,qid]; aa = turns['G2',ds,qid]; bb = turns['G3',ds,qid]
        if a['original_question'] != b['original_question'] or a['gold_offline'] != b['gold_offline']:
            raise ValueError('Paired input/gold mismatch')
        va, vb = list(map(span_key,final_view(aa))), list(map(span_key,final_view(bb)))
        direction = 'regression' if a['outcome'] == 'correct' and b['outcome'] != 'correct' else 'recovery' if a['outcome'] != 'correct' and b['outcome'] == 'correct' else 'unchanged_correctness'
        row = dict(dataset=ds, question_id=qid, official_id=b['official_id'], direction=direction,
                   question=a['original_question'], gold_offline=a['gold_offline'],
                   same_final_exact_span_set=set(va) == set(vb), same_final_exact_span_order=va == vb,
                   same_first_round_exact_span_set={span_key(e) for e in aa[0]['extracted']} == {span_key(e) for e in bb[0]['extracted']},
                   first_round_judge_g2=aa[0]['judge']['sufficient'], first_round_judge_g3=bb[0]['judge']['sufficient'])
        for g,p,ts in (('G2',a,aa),('G3',b,bb)):
            row[g] = dict(outcome=p['outcome'], answer=p['final_answer'], rounds=len(ts),
                stop_path=stop_path(p,ts), invalid_reason=p['invalid_reason'],
                progression=progression(ts), source_path=source_path(p,ts),
                last_gap=ts[-1]['judge']['gap_items'], prediction_ref=p['prediction_ref'],
                trace_refs=p['trace_refs'], merge_rule=p['merge_provenance']['rule'])
        cases.append(row)
    # 固定输入的精确比对只读既有调用；相同证据集合不等于相同Prompt。
    changed = [c for c in cases if c['direction'] != 'unchanged_correctness']
    refs = [r for c in changed for g in ('G2','G3') for r in predictions[g,c['dataset'],c['question_id']]['call_refs']]
    calls = rows_by_refs(refs)
    for c in changed:
        last_calls = []
        for g in ('G2','G3'):
            record = predictions[g,c['dataset'],c['question_id']]
            available = [(r,calls[r['path'],r['line']]) for r in record['call_refs']]
            answers = [(r,x) for r,x in available if x['role'] == 'reasoner']
            if record['answer_override']:
                override = record['answer_override']; answers = [(override,calls[override['path'],override['line']])]
            if not answers:
                c[g]['reasoner_call'] = None; last_calls.append(None);continue
            ref,x = answers[-1]; last_calls.append(x)
            user = next((m['content'] for m in reversed(x['messages']) if m['role'] == 'user'),'')
            try:payload=json.loads(user)
            except json.JSONDecodeError:payload=None
            c[g]['reasoner_call'] = dict(ref=ref, messages_sha256=S.digest(x['messages']),
                config=x.get('config'), asset_id=x.get('asset_id'), generated=x.get('raw') is not None,
                payload_field_hashes={k:S.digest(v) for k,v in payload.items()} if isinstance(payload,dict) else None)
        c['same_reasoner_messages'] = (last_calls[0]['messages'] == last_calls[1]['messages']) if all(last_calls) else None
    return cases


def progress_summary(cases, group):
    rows = [c[group]['progression'] for c in cases]; ts = [t for p in rows for t in p['transitions']]
    return dict(n=len(rows), later_transitions=len(ts),
        repeated_retrieval_numerator=sum(t['repeated_retrieved'] for t in ts),
        repeated_retrieval_denominator=sum(t['retrieved'] for t in ts),
        repeated_retrieval_rate=sum(t['repeated_retrieved'] for t in ts)/sum(t['retrieved'] for t in ts) if ts and sum(t['retrieved'] for t in ts) else None,
        no_new_chunk_transitions=sum(t['new_chunks'] == 0 for t in ts),
        no_new_exact_span_transitions=sum(t['new_exact_spans'] == 0 for t in ts),
        exact_query_repeat_transitions=sum(t['query_identical_to_previous'] for t in ts),
        exact_gap_repeat_questions=sum(p['exact_gap_repeat_transitions'] > 0 for p in rows),
        exact_gap_repeat_transitions=sum(p['exact_gap_repeat_transitions'] for p in rows),
        gap_comparable_transitions=sum(p['exact_gap_comparable_transitions'] for p in rows),
        all_later_no_new_chunks=sum(p['all_later_no_new_chunks'] for p in rows),
        all_later_no_new_exact_spans=sum(p['all_later_no_new_exact_spans'] for p in rows),
        last_no_new_chunks=sum(p['last_no_new_chunks'] for p in rows),
        last_no_new_exact_spans=sum(p['last_no_new_exact_spans'] for p in rows))


def gap_shape_summary(turns):
    """统计描述形状并逐条核对原始JSON→Trace，没有语义质量打分。流式读取避免复制全文Trace。"""
    wanted = defaultdict(dict); buckets = defaultdict(list)
    for (g,ds,_), ts in turns.items():
        if g not in {'G2','G3'}:continue
        for t in ts:
            if t['judge']['sufficient'] is not False:continue
            buckets[g,ds].append(t['judge']['gap_items'])
            ref = t['trace_ref'];wanted[ref['path']][ref['line']] = t
    checked = 0
    for path, numbers in wanted.items():
        with (ROOT/path).open() as stream:
            for n,line in enumerate(stream,1):
                if n in numbers:
                    row = json.loads(line); t = numbers[n]
                    if S.digest(row) != t['trace_ref']['row_sha256']:raise ValueError('Gap source row changed')
                    original = json.loads(row['judge_raw']['text'])
                    if original.get('sufficient') is not False or original.get('gap_items') != t['judge']['gap_items']:
                        raise ValueError('Judge raw JSON differs from accepted Gap')
                    checked += 1
                if n >= max(numbers):break
    if checked != sum(map(len,wanted.values())):raise ValueError('Missing original Gap JSON')
    return dict(raw_false_verdicts_checked=checked, parse_crop_or_drop_mismatches=0, groups=[dict(
        group=g,dataset=ds,insufficient_calls=len(rows),
        gap_count_distribution=dict(Counter(str(len(gaps)) for gaps in rows)),
        mean_gaps_per_insufficient_call=mean(len(gaps) for gaps in rows),
        mean_description_words_per_call=mean(sum(len(gap['description'].split()) for gap in gaps) for gaps in rows))
        for (g,ds),rows in sorted(buckets.items())])


def summarize(cases):
    result = {}
    for ds in (*S.DATASETS, 'all'):
        rows = [c for c in cases if ds == 'all' or c['dataset'] == ds]
        reg = [c for c in rows if c['direction'] == 'regression']; rec = [c for c in rows if c['direction'] == 'recovery']
        stall = [c for c in reg if c['G3']['stop_path'] == 'insufficient_at_round4']
        net = sum(c['G3']['outcome'] == 'correct' for c in rows)-sum(c['G2']['outcome'] == 'correct' for c in rows)
        if net != len(rec)-len(reg):raise ValueError('Paired flip accounting mismatch')
        first = Counter(str(c['first_round_judge_g2'])+'->'+str(c['first_round_judge_g3']) for c in rows
                        if c['same_first_round_exact_span_set'] and c['first_round_judge_g2'] is not None and c['first_round_judge_g3'] is not None)
        result[ds] = dict(n=len(rows), regressions=len(reg), recoveries=len(rec), net_correct=net,
            regression_paths=dict(Counter(c['G3']['stop_path'] for c in reg)),
            regression_outcomes=dict(Counter(c['G3']['outcome'] for c in reg)),
            insufficient_round4_regression_progress={g:progress_summary(stall,g) for g in ('G2','G3')},
            same_first_round_span_set_judge_transitions=dict(first),
            same_final_span_set_regressions=sum(c['same_final_exact_span_set'] for c in reg),
            identical_reasoner_messages_regressions=sum(c.get('same_reasoner_messages') is True for c in reg),
            regression_source_proxy_absent_in_g3_extracted=sum(not c['G3']['source_path']['extracted_targets'] for c in reg),
            regression_round_changes=dict(Counter('fewer' if c['G3']['rounds'] < c['G2']['rounds'] else 'more' if c['G3']['rounds'] > c['G2']['rounds'] else 'same' for c in reg)),
            regression_answer_shifts=dict(Counter(str(c['gold_offline'])+' -> '+str(c['G3']['answer']) for c in reg)),
            groups={g:dict(correct=sum(c[g]['outcome'] == 'correct' for c in rows),
                mean_rounds=mean(c[g]['rounds'] for c in rows),
                stop_outcomes=dict(Counter(c[g]['stop_path']+'|'+c[g]['outcome'] for c in rows)),
                answer_distribution=dict(Counter(str(c[g]['answer']) for c in rows)),
                progression=progress_summary(rows,g)) for g in ('G2','G3')})
    return result


def ranking_summary(predictions, turns):
    buckets = defaultdict(list)
    for key, ts in turns.items():
        p = predictions[key]
        for t in ts:
            row = R.source_proxy_order(t,p['source_proxy_documents'])
            if row['eligible']:
                buckets[key[0],key[1],'all',key[2]].append(row)
                if t['round'] == 1:buckets[key[0],key[1],'round1',key[2]].append(row)
    result = []
    for g in ('G1','G2','G3'):
        for ds in S.DATASETS:
            for scope in ('round1','all'):
                items = [v for k,v in buckets.items() if k[:3] == (g,ds,scope)]
                flat = [r for v in items for r in v]
                result.append(dict(group=g,dataset=ds,scope=scope,tier='source_proxy',unit='document',k=5,
                    eligible_questions=len(items),eligible_rounds=len(flat),
                    retriever_restricted_ndcg=mean(mean(r['retriever_restricted']['ndcg']['value'] for r in v) for v in items) if items else None,
                    setr_ndcg=mean(mean(r['setr']['ndcg']['value'] for r in v) for v in items) if items else None,
                    paired_delta=mean(mean(r['ndcg_delta'] for r in v) for v in items) if items else None,
                    round_improved=sum(r['ndcg_delta'] > 1e-12 for r in flat),
                    round_worsened=sum(r['ndcg_delta'] < -1e-12 for r in flat),
                    round_tied=sum(abs(r['ndcg_delta']) <= 1e-12 for r in flat)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=ROOT/'artifacts/runs/03_benchmark/evidence_audit_v1/freeze_20261118_02')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/runs/03_benchmark/evidence_audit_v1/g2_g3_diagnosis_20261118_01')
    args = parser.parse_args()
    if args.output.exists():raise FileExistsError('Refusing to overwrite diagnosis output')
    manifest,predictions,turns = load_snapshot(args.snapshot)
    cases = paired_cases(predictions,turns)
    summary = dict(schema='mcr_paired_diagnosis_v1', snapshot=str(args.snapshot.relative_to(ROOT)),
        snapshot_manifest_sha256=hashlib.sha256((args.snapshot/'manifest.json').read_bytes()).hexdigest(),
        evaluation_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(R.__file__))},
        gpu=False,api=False,training=False,summary=summarize(cases),gap_shape=gap_shape_summary(turns),
        setr_order_source_proxy=ranking_summary(predictions,turns),
        causal_limit=manifest['comparison_limit'],
        unavailable=dict(conflict_caused_early_stop_rate=None, true_judge_false_sufficient_rate=None,
                         gap_semantic_quality=None, pure_reasoner_error_rate=None, gold_setr_rank_quality=None))
    args.output.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        with (args.output/name).open('x') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    write('analysis.json',summary)
    with (args.output/'paired_cases.jsonl').open('x') as stream:
        for c in cases:stream.write(json.dumps(c,ensure_ascii=False,allow_nan=False)+'\n')
    write('setr_ranking_schema.json',R.ranking_schema())
    # 一个真实轮次的空表仅作接口例子，不打分、不改72题原包。
    t=next(ts[0] for k,ts in turns.items() if k[0]=='G3' and k[1]=='tempomed')
    write('setr_ranking_blank_example.json',R.ranking_template(t))
    print(json.dumps({k:{n:r[n] for n in ('n','regressions','recoveries','net_correct','regression_paths')}
                      for k,r in summary['summary'].items()},ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
