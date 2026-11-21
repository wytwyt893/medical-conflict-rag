#!/usr/bin/env python3
"""人工导出文件检查/合并。单人意见与两人一致均不自动升级Gold，须显式人工裁决。"""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from importlib import import_module
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
D=import_module('experiments.02_research.12_multispan_review_pilot.domain');K=D.K

def template(case,bundle_id):
    return dict(schema_version='mcr_human_review_v1',bundle_id=bundle_id,question_id=case['question_id'],
        cohort_role=case['cohort_role'],annotator='',status='pending',reviewed_at=None,review_notes='',
        initial_review_completed_at=None,reference_revealed_at=None,human_verified=False,
        evidence_reviews={uid:dict(review_status='pending',relevance='unknown',**dict.fromkeys(D.CHECKS,'unknown'),
            span_completeness='unknown',missing_key_result='unknown',corrected_claims=[],review_notes='') for uid in case['highlight_unit_ids']},
        relation_reviews={r['relation_id']:dict(review_status='pending',relation_type='unknown',comparability_confirmed=False,source_span_ids=[],review_notes='') for r in case['silver_relations']},
        additional_claims=[],additional_relations=[],question_review=dict(sufficiency='unknown',conclusion_text='',requirements=[],
            missing_requirements=[],sufficient_evidence_sets=[],uncertainty_reason='',evidence_complete=False,
            reviewed_search_scope='highlighted',review_notes=''))

def timestamp(value,required=False):
    if value is None and not required:return
    if not isinstance(value,str):raise ValueError('Review timestamp must be ISO8601 with timezone')
    try:t=datetime.fromisoformat(value.replace('Z','+00:00'))
    except ValueError:raise ValueError('Invalid review timestamp') from None
    if t.tzinfo is None:raise ValueError('Review timestamp must include timezone')

def validate(record,bundle,corpus):
    cases={r['question_id']:r for r in bundle['cases']}
    qid=record.get('question_id');case=cases.get(qid)
    if case is None or record.get('bundle_id')!=bundle['bundle_id']:raise ValueError('Review belongs to a different bundle/question')
    expected=set(template(case,bundle['bundle_id']))
    if set(record)!=expected or record['schema_version']!='mcr_human_review_v1' or record['cohort_role']!=case['cohort_role']:
        raise ValueError('Human review schema/identity fields')
    if record['human_verified'] is not False:raise ValueError('Raw review must not grant Gold/human_verified automatically')
    if record['status'] not in {'pending','in_progress','submitted'}:raise ValueError('Review status')
    if not isinstance(record['annotator'],str) or not isinstance(record['review_notes'],str):raise ValueError('Reviewer/notes must be text')
    submitted=record['status']=='submitted'
    if submitted and not record['annotator'].strip():raise ValueError('Submitted review needs annotator')
    timestamp(record['reviewed_at'],submitted);timestamp(record['initial_review_completed_at']);timestamp(record['reference_revealed_at'])
    if record['reference_revealed_at']:
        if not record['initial_review_completed_at']:raise ValueError('Reference revealed before initial evidence review')
        if datetime.fromisoformat(record['reference_revealed_at'].replace('Z','+00:00')) < datetime.fromisoformat(record['initial_review_completed_at'].replace('Z','+00:00')):
            raise ValueError('Reference timestamp precedes initial evidence review')
    units={u['unit_id']:u for u in case['candidates']};known_spans=D.span_registry(case['candidates'])
    claims={c['claim_id']:c for c in case['silver_claims']};reviewed=0;corrected_ids=set()
    if not isinstance(record['evidence_reviews'],dict) or not set(record['evidence_reviews'])<=set(units):raise ValueError('Unknown/cross-question Evidence Unit')
    for uid,r in record['evidence_reviews'].items():
        fields={'review_status','relevance',*D.CHECKS,'span_completeness','missing_key_result','corrected_claims','review_notes'}
        if set(r)!=fields or r['review_status'] not in {'pending','reviewed'}:raise ValueError('Evidence review fields/status')
        reviewed+=r['review_status']=='reviewed'
        if r['relevance'] not in {'relevant','partial','irrelevant','unknown'}:raise ValueError('Relevance enum')
        if any(r[k] not in D.CORRECTNESS for k in D.CHECKS):raise ValueError('Medical correctness enum')
        if r['span_completeness'] not in {'complete','incomplete','unknown'} or r['missing_key_result'] not in {'yes','no','unknown'}:raise ValueError('Span/result review enum')
        if not isinstance(r['review_notes'],str) or not isinstance(r['corrected_claims'],list):raise ValueError('Evidence notes/claims')
        if r['review_status']=='reviewed' and (r['relevance']=='unknown' or 'unknown' in [r[k] for k in D.CHECKS]) and not r['review_notes'].strip():
            raise ValueError('Reviewed but uncertain evidence needs an explanation')
        for c in r['corrected_claims']:
            if c['claim_id'] in corrected_ids:raise ValueError('Duplicate corrected Claim ID; combine support spans explicitly')
            corrected_ids.add(c['claim_id'])
            D.validate_claim(c,corpus,allowed_span_ids=set(known_spans));claims[c['claim_id']]=c
    for c in record['additional_claims']:
        D.validate_claim(c,corpus,allowed_span_ids=set(known_spans))
        if c['claim_id'] in claims:raise ValueError('Additional Claim ID already exists; use corrected_claims for revisions')
        claims[c['claim_id']]=c
    originals={r['relation_id']:r for r in case['silver_relations']}
    if not isinstance(record['relation_reviews'],dict) or not set(record['relation_reviews'])<=set(originals):raise ValueError('Relation review ID')
    all_relations=[(originals[rid]['claim_ids'],r) for rid,r in record['relation_reviews'].items()]
    for r in record['additional_relations']:
        if set(r)!={'relation_id','claim_ids','review'}:raise ValueError('Additional relation fields')
        if r['relation_id'] in originals:raise ValueError('Duplicate relation ID')
        originals[r['relation_id']]=r
        all_relations.append((r['claim_ids'],r['review']))
    for ids,r in all_relations:
        if set(r)!={'review_status','relation_type','comparability_confirmed','source_span_ids','review_notes'}:raise ValueError('Relation review fields')
        if len(ids)!=2 or len(set(ids))!=2 or not set(ids)<=set(claims):raise ValueError('Relation must reference two visible Claims')
        if r['relation_type'] not in D.RELATIONS or r['review_status'] not in {'pending','reviewed'} or type(r['comparability_confirmed']) is not bool:raise ValueError('Relation review enum')
        if not isinstance(r['source_span_ids'],list) or not set(r['source_span_ids'])<=set(known_spans):raise ValueError('Unknown relation support spans')
        if not isinstance(r['review_notes'],str):raise ValueError('Relation notes must be text')
        if r['review_status']=='reviewed' and r['relation_type']=='unknown' and not r['review_notes'].strip():
            raise ValueError('Uncertain reviewed relation needs an explanation')
        if r['review_status']=='reviewed' and r['relation_type']=='comparable_disagreement' and not r['comparability_confirmed']:
            raise ValueError('Comparable disagreement requires explicit clinical comparability check')
        if r['review_status']=='reviewed' and r['relation_type'] not in {'unknown','unrelated'} and (not r['source_span_ids'] or not r['review_notes'].strip()):
            raise ValueError('Confirmed candidate relation needs cited source spans and explanation')
        if r['review_status']=='reviewed' and r['relation_type'] not in {'unknown','unrelated'} and any(
                not set(r['source_span_ids']) & {s['span_id'] for s in claims[cid]['source_spans']} for cid in ids):
            raise ValueError('Reviewed comparison must cite original support from both Claims')
    q=record['question_review'];expected_q=set(template(case,bundle['bundle_id'])['question_review'])
    if set(q)!=expected_q or q['sufficiency'] not in {'sufficient','insufficient','unknown'} or type(q['evidence_complete']) is not bool:raise ValueError('Question review schema')
    if q['reviewed_search_scope'] not in {'highlighted','expanded_candidates','independent_fulltext'}:raise ValueError('Reviewed search scope')
    if q['evidence_complete'] and (q['reviewed_search_scope']!='independent_fulltext' or not q['review_notes'].strip()):
        raise ValueError('Cannot claim complete evidence after reviewing only highlighted candidates')
    known=set(units)|set(claims)|set(known_spans)
    for group in q['sufficient_evidence_sets']:
        if not isinstance(group,list) or not group or not set(group)<=known:raise ValueError('Sufficient combination contains missing/cross-question evidence')
    for field in ('requirements','missing_requirements'):
        if not isinstance(q[field],list) or any(not isinstance(v,str) or not v.strip() for v in q[field]):raise ValueError('Requirements must be nonempty text items')
    if submitted and not reviewed:raise ValueError('Submitted review has no explicitly reviewed evidence')
    return dict(question_id=qid,status=record['status'],reviewed_evidence=reviewed,
        pending_evidence=sum(r['review_status']=='pending' for r in record['evidence_reviews'].values()),clinical_gold=False)

def clinical_vote(record):
    def strip(value):
        if isinstance(value,dict):return {k:strip(v) for k,v in value.items() if k not in {'review_notes'}}
        if isinstance(value,list):return [strip(v) for v in value]
        return value
    return strip({k:record[k] for k in ('evidence_reviews','relation_reviews','additional_claims','additional_relations','question_review')})

def compare_votes(a,b,prefix='$'):
    if type(a)!=type(b):return [prefix]
    if isinstance(a,dict):
        return [p for k in sorted(set(a)|set(b)) for p in ([prefix+'.'+k] if k not in a or k not in b else compare_votes(a[k],b[k],prefix+'.'+k))]
    if isinstance(a,list):return [] if a==b else [prefix]
    return [] if a==b else [prefix]

def load_bundle(package):
    package=Path(package);bundle=json.loads((package/'bundle.json').read_text())
    corpus={r['candidate_id']:r for r in K.read_rows(package/'corpus.jsonl')}
    content={k:v for k,v in bundle.items() if k!='bundle_id'}
    if K.E.digest(content)!=bundle['bundle_id']:raise ValueError('Review bundle identity changed')
    for case in bundle['cases']:
        for u in case['candidates']:
            for s in u['supports']:K.verify_source(s,corpus)
    return bundle,corpus

def merge(records,bundle,corpus,adjudications=()):
    byq=defaultdict(list);seen=set();all_checks=[]
    for r in records:
        all_checks.append(validate(r,bundle,corpus))
        if r['status']!='submitted':continue
        key=r['question_id'],r['annotator'].strip()
        if key in seen:raise ValueError('Duplicate final export from the same annotator/question; choose one file explicitly')
        seen.add(key);byq[key[0]].append(r)
    summaries=[];gold=[];adjs={a['question_id']:a for a in adjudications}
    if len(adjs)!=len(adjudications):raise ValueError('Duplicate adjudication question')
    for qid,rs in byq.items():
        differences=sorted({p for r in rs[1:] for p in compare_votes(clinical_vote(rs[0]),clinical_vote(r))})
        summaries.append(dict(question_id=qid,reviewers=[r['annotator'] for r in rs],review_count=len(rs),
            status='needs_adjudication' if len(rs)>=2 else 'single_review_only',differing_fields=differences,
            label_tier='human_reviewed_silver',human_verified=False))
    for qid,a in adjs.items():
        if set(a)!={'bundle_id','question_id','adjudicator','status','reviewed_at','review_notes','final_review'} or a['bundle_id']!=bundle['bundle_id']:
            raise ValueError('Adjudication schema/identity')
        if qid not in {c['question_id'] for c in bundle['cases']}:raise ValueError('Unknown adjudication question')
        if a['status']=='pending':continue
        if a['status']!='adjudicated' or not a['adjudicator'].strip() or not a['review_notes'].strip():raise ValueError('Adjudication needs explicit human decision and explanation')
        timestamp(a['reviewed_at'],True)
        if len(byq[qid])<2:raise ValueError('Gold requires at least two independent submitted reviews')
        final=a['final_review'];validate(final,bundle,corpus)
        if final['question_id']!=qid or final['status']!='submitted':raise ValueError('Adjudicated final review identity/status')
        if any(r['review_status']!='reviewed' for r in final['evidence_reviews'].values()) or any(r['review_status']!='reviewed' for r in final['relation_reviews'].values()):
            raise ValueError('Pending items must not be promoted to Gold; review or explicitly remove them from final adjudication')
        if final['question_review']['sufficiency']=='unknown' and not final['question_review']['review_notes'].strip():
            raise ValueError('Unknown adjudicated sufficiency needs an explicit explanation')
        gold.append(dict(question_id=qid,label_tier='gold',annotation_status='human_adjudicated',human_verified=True,
            evidence_set_complete=final['question_review']['evidence_complete'],adjudicator=a['adjudicator'],reviewed_at=a['reviewed_at'],
            review_notes=a['review_notes'],reviewers=[r['annotator'] for r in byq[qid]],review=deepcopy(final)))
    return summaries,gold,all_checks

def main(default_mode=None,default_package=None):
    p=argparse.ArgumentParser(description=__doc__)
    if default_mode is None:p.add_argument('mode',choices=['validate','merge'])
    p.add_argument('--package',type=Path,default=default_package or D.RUN/'annotation/review_pilot')
    p.add_argument('--reviews',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path)
    p.add_argument('--adjudication',type=Path);a=p.parse_args();mode=default_mode or a.mode
    bundle,corpus=load_bundle(a.package);records=[r for f in a.reviews for r in K.read_rows(f)]
    if mode=='validate':
        checks=[validate(r,bundle,corpus) for r in records]
        print(json.dumps(dict(records=len(checks),submitted=sum(c['status']=='submitted' for c in checks),
            pending=sum(c['status']!='submitted' for c in checks),clinical_gold_created=0),ensure_ascii=False));return
    if a.out is None:raise ValueError('Merge needs --out in a NEW directory')
    adjudications=list(K.read_rows(a.adjudication)) if a.adjudication else []
    summaries,gold,checks=merge(records,bundle,corpus,adjudications)
    a.out.mkdir(parents=True,exist_ok=False)
    K.write_rows(a.out/'submitted_reviews.jsonl',[r for r in records if r['status']=='submitted'])
    K.write_rows(a.out/'review_comparison.jsonl',summaries);K.write_rows(a.out/'adjudicated_evidence.jsonl',gold)
    K.write_rows(a.out/'adjudication_template.jsonl',[dict(bundle_id=bundle['bundle_id'],question_id=r['question_id'],
        adjudicator='',status='pending',reviewed_at=None,review_notes='',final_review=None) for r in summaries])
    print(json.dumps(dict(checked=len(checks),questions_with_submitted_reviews=len(summaries),gold_after_explicit_adjudication=len(gold)),ensure_ascii=False))

if __name__=='__main__':main()
