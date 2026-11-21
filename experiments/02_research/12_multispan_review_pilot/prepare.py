#!/usr/bin/env python3
"""复用72题已有候选，生成12题+3诊断本地审核包、只读记忆和固定输入；不推理。"""
from __future__ import annotations
from collections import Counter,defaultdict
from copy import deepcopy
from importlib import import_module
import argparse
import html
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
P='experiments.02_research.12_multispan_review_pilot'
D=import_module(P+'.domain');R=import_module(P+'.reviews');K=D.K
OLD=import_module('experiments.03_benchmark.evidence_audit_v1.paired_diagnosis')

def safe_json(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e').replace('\u2028','\\u2028').replace('\u2029','\\u2029')

def render_workbench(package):
    bundle=json.loads((package/'bundle.json').read_text());references=json.loads((package/'reference_answers.json').read_text())
    templates=list(K.read_rows(package/'human_review_template.jsonl'));corpus={c['candidate_id']:c for c in K.read_rows(package/'corpus.jsonl')}
    page=Path(__file__).with_name('workbench.html').read_text()
    for key,value in [('__BUNDLE__',{**bundle,'chunks':corpus}),('__TEMPLATES__',templates),('__REFERENCES__',references)]:page=page.replace(key,safe_json(value))
    (package/'index.html').write_text(page)

def selection_check(rows):
    checks=[]
    for row in rows:
        chosen=set(row['model_unit_ids']);eligible=[u for u in row['candidate_units'] if 30<=len(u['source']['quote'])<=3500]
        cues={u['unit_id'] for u in eligible if 'negative_or_uncertain' in D.medical_cues(u['source']['quote'])}
        docs=Counter(u['source']['document_id'] for u in row['candidate_units'] if u['unit_id'] in chosen)
        checks.append(dict(question_id=row['question_id'],dataset=row['dataset'],official_id=row['official_id'],
            candidate_count=len(row['candidate_units']),eligible_count=len(eligible),selected_count=len(chosen),
            negative_or_uncertain_cue_candidates=len(cues),negative_or_uncertain_cue_selected=len(cues&chosen),
            selected_max_same_document=max(docs.values()),
            excluded_short=sum(len(u['source']['quote'])<30 for u in row['candidate_units']),
            excluded_long=sum(len(u['source']['quote'])>3500 for u in row['candidate_units']),clinical_relevance_verified=False))
    return checks

def original_calls(turn,raw):
    path=K.ROOT/turn['trace_ref']['path'];file=path.with_name('model_calls.jsonl');result={}
    expected={'extractor':raw.get('extractor_messages')}
    for n,row in enumerate(K.read_rows(file),1):
        if row.get('question_id')!=turn['question_id'] or row.get('role') not in {'extractor','judge'}:continue
        role=row['role'];payload=json.loads(row['messages'][1]['content'])
        if role=='extractor' and row['messages']!=expected[role]:continue
        if role=='judge':
            if payload.get('ORIGINAL QUESTION')!=raw['retrieval_query']:continue # qid3第一轮，原题==Query
            texts=[e['text'] for e in raw['judge_evidence_view'] or []]
            if [e['text'] for e in payload.get('CONTEXT',[])]!=texts:continue
        if role in result:raise ValueError('Original module call matched more than once')
        result[role]=dict(ref=dict(path=str(file.relative_to(K.ROOT)),line=n,row_sha256=K.E.digest(row)),record=row)
    if set(result)!={'extractor','judge'}:raise ValueError('Could not recover exact qid3 original calls')
    return result

def diagnostic_input(pool,turn,raw,corpus):
    selected=turn['selected_ids'];sentence_map=raw['sentence_map']
    if not selected or any(s['candidate_id'] not in selected for s in sentence_map):raise ValueError('Diagnostic sentences are not from current selected chunks')
    registry={}
    for row in sentence_map:
        source=dict(document_id=corpus[row['candidate_id']]['source']['document_id'],chunk_id=row['candidate_id'],quote=row['text'],span=[row['start'],row['end']])
        K.verify_source(source,corpus);registry[str(row['local_id'])]=D.span(source)
    return dict(question_id=pool['question_id'],question=pool['question'],round=1,selected_ids=selected,
        selected_chunks=[corpus[cid] for cid in selected],sentence_map=sentence_map,span_registry=registry,
        historical_extractor_messages=raw['extractor_messages'],historical_extractor_output=raw['extractor_raw'],
        historical_extracted_evidence=raw['extracted_evidence'],historical_judge_output=raw['judge_raw'],
        original_module_calls=original_calls(turn,raw),trace_ref=turn['trace_ref'],
        windows=D.windows(pool['question'],sentence_map,D.CFG['max_windows_per_document'],D.CFG['window_radius']),
        evidence_token_budget=D.CFG['evidence_token_budget'],api=False,original_g2_unchanged=True)

def prepare():
    out=D.RUN;out.mkdir(parents=True,exist_ok=False);package=out/'annotation/review_pilot';package.mkdir(parents=True)
    pools=list(K.read_rows(D.SOURCE/'candidate_pools.jsonl'));byq={r['question_id']:r for r in pools}
    samples=list(K.read_rows(D.SOURCE/'sample_manifest.jsonl'));queue=list(K.read_rows(D.SOURCE/'review_queue.jsonl'))
    silver={r['question_id']:r for r in K.read_rows(D.SOURCE/'annotation_02/silver_annotations.jsonl')}
    offline={r['question_id']:r for r in K.read_rows(D.SOURCE/'offline_review.jsonl')}
    corpus={r['candidate_id']:r for r in K.read_rows(D.SOURCE/'corpus_subset.jsonl')}
    diagnostics=[next(r for r in pools if (r['dataset'],r['official_id'])==key) for key in [('tempomed',5),('medevidence',3),('healthcontradict',117)]]
    dev_ids={r['question_id'] for r in diagnostics};chosen=[]
    for ds in K.E.DATASETS:chosen.extend([byq[r['question_id']] for r in queue if r['dataset']==ds and r['question_id'] not in dev_ids][:4])
    if len(chosen)!=12 or len({r['question_id'] for r in chosen})!=12:raise ValueError('12 distinct existing-sample questions required')
    turns=defaultdict(list)
    for t in K.read_rows(D.SOURCE/'historical_turns.jsonl'):
        if t['group']=='G2':turns[t['question_id']].append(t)
    raw=OLD.rows_by_refs([t['trace_ref'] for ts in turns.values() for t in ts])
    cases=[];references={};used_chunks=set();cards=package/'review_cards';cards.mkdir()
    intent={'tempomed':'时间／版本与病例适用条件','healthcontradict':'预防／治疗、结局与适用情境差异','medevidence':'干预／对照／测量结局与不同研究结论'}
    for row in chosen+diagnostics:
        qid=row['question_id'];s=silver.get(qid,{});high=D.highlights(row,D.CFG['highlight_sentences']);old_claims={c['unit_id']:c for c in s.get('claims',[])}
        candidates=[];multi=[]
        for u in row['candidate_units']:
            old=old_claims.get(u['unit_id']);proposal=D.sentence_claim(u['source'],corpus,old)
            if old:multi.append(proposal)
            used_chunks.update(s['chunk_id'] for s in u['supports'])
            candidates.append(dict(unit_id=u['unit_id'],source=u['source'],supports=u['supports'],support_spans=[D.span(s) for s in u['supports']],
                score=u['score'],origins=u['origins'],highlight_reasons=high.get(u['unit_id'],[]),
                was_in_original_12=u['unit_id'] in row['model_unit_ids'],claim_id=proposal['claim_id'],
                sentence_proposal=proposal,rejected_fields=(old or {}).get('issues',[])))
        case=dict(dataset=row['dataset'],official_id=row['official_id'],question_id=qid,question=row['question'],
            cohort_role='development_diagnostic' if qid in dev_ids else 'review_pilot',in_original72=not row['case_only'],
            coverage_intent=intent[row['dataset']],question_requirements=s.get('requirements'),highlight_unit_ids=list(high),
            candidates=candidates,silver_claims=multi,silver_relations=s.get('relations',[]),
            g2_path=[dict(round=t['round'],retrieved=len(t['retrieved']),selected=len(t['selected_ids']),extracted=len(t['extracted']),
                sufficient=t['judge']['sufficient'],trace_ref=t['trace_ref']) for t in turns[qid]],
            completeness='unknown',human_verified=False)
        cases.append(case)
        o=offline[qid];references[qid]=dict(reference_answer=o['reference_answer'],published_sources=o['associated_sources'],
            publisher_explanation=o['label_as_released'].get('explanation_as_released'),groups=o['groups'],offline_only=True)
    bundle=dict(schema_version='mcr_review_bundle_v1',cases=cases,original72_sha256=K.E.digest(samples),
        selection_rule='每套原审核队列前4题，排除3个独立诊断案例；覆盖意图非已确认冲突类型',
        reviewer_instructions='先原句后参考；未知保持未知；不自动生成Gold')
    bundle['bundle_id']=K.E.digest(bundle);K.write_json(package/'bundle.json',bundle)
    K.write_json(package/'reference_answers.json',references)
    K.write_rows(package/'corpus.jsonl',[corpus[cid] for cid in sorted(used_chunks)])
    templates=[R.template(c,bundle['bundle_id']) for c in cases];K.write_rows(package/'human_review_template.jsonl',templates)
    for r in templates:R.validate(r,bundle,corpus)
    render_workbench(package)
    for i,case in enumerate(cases):
        rows=['# '+case['dataset']+' · '+str(case['official_id']),case['question'],
            '**人工状态：pending。自动候选不是Gold；参考答案默认不放在本卡。**',
            '打开同级index.html可编辑并导出；本卡供VS Code快速阅读。完整候选、上下文及多Span见工作台。']
        for uid in case['highlight_unit_ids']:
            u=next(u for u in case['candidates'] if u['unit_id']==uid)
            rows.extend(['## '+uid,'`'+u['source']['chunk_id']+'` '+str(u['source']['span']),'> '+u['source']['quote'].strip().replace('\n','\n> '),
                '优先原因：'+'；'.join(u['highlight_reasons'])])
        (cards/(case['dataset']+'_'+str(case['official_id'])+'.md')).write_text('\n\n'.join(rows)+'\n')
    for name,mode in [('validate_reviews.py','validate'),('merge_reviews.py','merge')]:
        rel=os.path.relpath(D.ROOT,package)
        script=f'''#!/usr/bin/env python3
from pathlib import Path
import sys
from importlib import import_module
sys.path.insert(0,str((Path(__file__).resolve().parent/{rel!r}).resolve()))
if __name__=='__main__':import_module('experiments.02_research.12_multispan_review_pilot.reviews').main({mode!r},Path(__file__).resolve().parent)
'''
        (package/name).write_text(script)
    checks=selection_check([r for r in pools if not r['case_only']]);K.write_rows(out/'preselection_checks.jsonl',checks)
    memory=[D.candidate_memory(t,raw[t['trace_ref']['path'],t['trace_ref']['line']]) for ts in turns.values() for t in ts]
    K.write_rows(out/'candidate_memory.jsonl',memory)
    q3=next(r for r in diagnostics if r['dataset']=='medevidence');t=turns[q3['question_id']][0]
    pilot=diagnostic_input(q3,t,raw[t['trace_ref']['path'],t['trace_ref']['line']],corpus)
    K.write_json(out/'qid3_fixed_input.json',pilot)
    K.write_json(out/'phase0_checks.json',dict(original72_question_count=len(samples),review_pilot_count=12,development_diagnostic_count=3,
        original72_unchanged=True,preselection='关键词加权匹配；B/A交替与来源分散、长度过滤；不足则补齐，不是语义覆盖优化',
        questions_no_negative_cue_selected_despite_candidates=sum(r['negative_or_uncertain_cue_candidates']>0 and r['negative_or_uncertain_cue_selected']==0 for r in checks),
        questions_fallback_exceeded_three_per_document=sum(r['selected_max_same_document']>3 for r in checks),
        clinical_systematic_omission_rate=None,reason='缺少人工关键Evidence/Outcome标签；词面风险不能当医学遗漏率',
        candidate_memory_rounds=len(memory),candidate_memory_entries=sum(len(m['entries']) for m in memory),
        relevant_claim_extracted='null_until_human_review',gpu=False,api=False))
    K.write_json(out/'input_manifest.json',dict(source_run=D.CFG['source_run'],source_delivery_manifest_sha256=__import__('hashlib').sha256((D.SOURCE/'delivery_manifest.json').read_bytes()).hexdigest(),
        bundle_id=bundle['bundle_id'],sample_identity_hash=K.E.digest(samples),review_ids=[r['question_id'] for r in cases if r['cohort_role']=='review_pilot'],
        diagnostic_ids=[r['question_id'] for r in diagnostics],gpu_approved=False,online_enabled=False))
    # 旧包和旧Schema只读；新Schema在独立实验内一次写入。
    schema=Path(__file__).with_name('multispan_claim.schema.json')
    if not schema.exists():K.write_json(schema,D.schemas())
    print('Prepared12 review +3 diagnostic cases; original72 unchanged; no GPU/API',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--refresh-view',action='store_true');args=parser.parse_args()
    render_workbench(D.RUN/'annotation/review_pilot') if args.refresh_view else prepare()
