"""多Span Claim、引用与候选记忆；纯CPU，程序只确认出处，不确认医学含义。"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
K=import_module('experiments.02_research.11_medical_evidence_state.core')
A=import_module('experiments.02_research.11_medical_evidence_state.prepare')
CFG=tomllib.loads(Path(__file__).with_name('experiment.toml').read_text())
SOURCE=ROOT/CFG['source_run']; RUN=ROOT/CFG['run']
FIELDS=(*K.SLOTS,'direction','statistical_status','outcome_measurement')
RELATIONS=('supports','comparable_disagreement','context_differs','temporal_update','insufficient_comparison','unrelated','unknown')
CHECKS=('pico_correct','outcome_measurement_correct','direction_significance_correct')
CORRECTNESS=('correct','incorrect','unknown','not_applicable')
OFFLINE=K.OFFLINE|{'offline_reference','reference_answer','published_sources','reference_check','outcome_as_released'}

def clean(value):
    if isinstance(value,dict):
        if set(value)&OFFLINE:raise ValueError('Offline evaluation field in model input')
        for child in value.values():clean(child)
    elif isinstance(value,list):
        for child in value:clean(child)
    return value

def span(source):
    return dict(span_id='span:'+K.E.digest(source)[:24],**deepcopy(source))

def span_registry(units):
    result={}
    for unit in units:
        for source in unit['supports']:
            s=span(source);result[s['span_id']]=s
    return result

def validate_anchor(anchor,spans):
    if set(anchor)!={'span_id','quote','span'}:raise ValueError('Field provenance anchor schema')
    parent=spans.get(anchor['span_id'])
    if parent is None:raise ValueError('Unknown provenance span')
    a,b=anchor['span'];x,y=parent['span']
    if type(a) is not int or type(b) is not int or not x<=a<b<=y or parent['quote'][a-x:b-x]!=anchor['quote']:
        raise ValueError('Field anchor differs from original source span')
    return True

def validate_claim(claim,corpus,*,allowed_span_ids=None):
    required={'claim_id','atomic_proposition','source_spans','field_provenance','document_scope',
        'context','finding','outcome_measurement','context_support_status','atomicity','human_verified','label_tier'}
    if set(claim)!=required:raise ValueError('Multi-span Claim schema fields')
    if claim['human_verified'] is not False or claim['label_tier']!='silver_unverified':
        raise ValueError('Automatic Claim cannot grant human/Gold status')
    if not isinstance(claim['atomic_proposition'],str) or not claim['atomic_proposition'].strip():raise ValueError('Empty proposition')
    if claim['atomicity'] not in {'unverified_sentence_level','candidate_atomic'}:raise ValueError('Atomicity status')
    if claim['context_support_status'] not in {'needs_review','incomplete','all_fields_have_literal_anchors'}:raise ValueError('Context support status')
    if not claim['source_spans']:raise ValueError('Claim needs original spans')
    spans={}
    for s in claim['source_spans']:
        if set(s)!={'span_id','document_id','chunk_id','quote','span'}:raise ValueError('Source span fields')
        K.verify_source(s,corpus)
        if s['span_id']!=span({k:v for k,v in s.items() if k!='span_id'})['span_id'] or s['span_id'] in spans:
            raise ValueError('Span identity changed or duplicated')
        if allowed_span_ids is not None and s['span_id'] not in allowed_span_ids:raise ValueError('Future/offline span entered Claim')
        spans[s['span_id']]=s
    docs={s['document_id'] for s in spans.values()}
    if len(docs)!=1:raise ValueError('Cross-document studies cannot be merged into one atomic Claim')
    scope=claim['document_scope']
    if set(scope)!={'document_id','study_id','comparison_id','subgroup_id','same_study_status'} or scope['document_id'] not in docs:
        raise ValueError('Document/study scope mismatch')
    if scope['same_study_status'] not in {'single_span','needs_review','human_confirmed'}:raise ValueError('Study scope status')
    if scope['same_study_status']=='human_confirmed':raise ValueError('Automatic Claim cannot confirm study comparability')
    for key in ('study_id','comparison_id','subgroup_id'):
        value=scope[key]
        if value is not None and (not isinstance(value,str) or not value or not any(value in s['quote'] for s in spans.values())):
            raise ValueError('Study/comparison/subgroup identifier has no original support')
    if set(claim['context'])!=set(K.SLOTS):raise ValueError('PICO context fields')
    if set(claim['finding'])!={'direction','statistical_status'} or claim['finding']['direction'] not in K.DIRECTIONS:
        raise ValueError('Finding schema')
    if claim['finding']['statistical_status'] not in {'significant','not_significant','uncertain','not_reported','unknown'}:
        raise ValueError('Statistical status')
    if set(claim['field_provenance'])!=set(FIELDS):raise ValueError('Each field needs explicit provenance or an empty list')
    for key,anchors in claim['field_provenance'].items():
        if not isinstance(anchors,list):raise ValueError('Field provenance must be a list')
        for anchor in anchors:validate_anchor(anchor,spans)
        value=claim['context'].get(key,claim['finding'].get(key,claim.get(key)))
        if value is not None and not isinstance(value,str):raise ValueError('Context values must be strings/null')
        if value not in (None,'unknown','not_reported') and not anchors:raise ValueError('Non-unknown field lacks original support: '+key)
        if key in K.SLOTS or key=='outcome_measurement':
            if value is not None and not any(value in a['quote'] for a in anchors):raise ValueError('Context is not literally grounded: '+key)
    # 数字可自动检查，医学同义/方向仍不能靠这个检查证明。
    numbers=lambda t:set(re.findall(r'(?<!\w)\d+(?:\.\d+)?',t))
    if not numbers(claim['atomic_proposition'])<=numbers(' '.join(s['quote'] for s in spans.values())):
        raise ValueError('Proposition introduced an unreferenced number')
    clean(claim);return True

def sentence_claim(source,corpus,silver=None):
    s=span(source);context=dict.fromkeys(K.SLOTS);finding=dict(direction='unknown',statistical_status='unknown')
    provenance={k:[] for k in FIELDS}
    if silver:
        context=deepcopy(silver['context']);finding={k:silver['finding'][k] for k in finding}
        for key in FIELDS:
            value=context.get(key)
            if key in finding:value=silver['finding'].get(key+'_evidence' if key=='direction' else 'statistical_evidence')
            if value and value in source['quote']:
                a=source['span'][0]+source['quote'].index(value)
                provenance[key]=[dict(span_id=s['span_id'],quote=value,span=[a,a+len(value)])]
    result=dict(claim_id=(silver or {}).get('claim_id','claim:'+K.E.digest(source)[:24]),
        atomic_proposition=source['quote'],source_spans=[s],field_provenance=provenance,
        document_scope=dict(document_id=s['document_id'],study_id=None,comparison_id=None,subgroup_id=None,same_study_status='single_span'),
        context=context,finding=finding,outcome_measurement=None,context_support_status='needs_review',
        atomicity='unverified_sentence_level',human_verified=False,label_tier='silver_unverified')
    validate_claim(result,corpus);return result

def medical_cues(text):
    low=text.lower();result=[]
    for name,pattern in [('negative_or_uncertain',r'no significant|not significant|did not|does not|insufficient|uncertain|inconclusive|no evidence'),
                         ('measurement_or_followup',r'self.report|primary outcome|secondary outcome|objective|subjective|follow.up|\d+\s*(months?|weeks?)'),
                         ('conditional_or_version',r'\bif\b|\bunless\b|recommended|guideline|life expectancy')]:
        if re.search(pattern,low):result.append(name)
    return result

def highlights(row,limit=10):
    ranked=sorted(row['candidate_units'],key=lambda u:(-u['score'],u['unit_id']));picked={}
    def add(u,reason):
        if u['unit_id'] in picked:picked[u['unit_id']].append(reason)
        elif len(picked)<limit:picked[u['unit_id']]=[reason]
    docs=set()
    for u in ranked:
        if u['source']['document_id'] not in docs:
            add(u,'文献分散，相关性未人工确认');docs.add(u['source']['document_id'])
        if len(docs)>=3:break
    for cue in ('negative_or_uncertain','measurement_or_followup','conditional_or_version'):
        for u in [u for u in ranked if cue in medical_cues(u['source']['quote'])][:2]:add(u,'词面提示：'+cue+'（不等于关键证据）')
    for u in [u for u in ranked if all(e.get('pool')=='B' for e in u['origins'])][:2]:add(u,'Pool B独有补充候选')
    for u in ranked:
        if any(e['component'] in {'extractor','judge_visible'} for e in u['origins']):add(u,'历史Extractor/Judge见过')
    for u in ranked:add(u,'原题词面得分补齐')
    return picked

def windows(question,sentence_map,max_per_doc=2,radius=1):
    """只从当轮已选块建立有界窗口，不按正误/答案决定锚点。"""
    groups={}
    for row in sentence_map:groups.setdefault(row['candidate_id'],[]).append(row)
    result=[];terms=set(A.words(question))
    for cid,rows in groups.items():
        ranked=sorted(range(len(rows)),key=lambda i:(-len(terms&set(A.words(rows[i]['text']))),i))
        chosen=[]
        for i in ranked:
            if any(abs(i-j)<=radius for j in chosen):continue
            chosen.append(i)
            if len(chosen)>=max_per_doc:break
        for i in chosen:
            local=rows[max(0,i-radius):min(len(rows),i+radius+1)]
            # 首句可提供研究对象/设计，但仍是独立Span，不能伪装成连续正文。
            if rows[0] not in local:local=[rows[0]]+local
            result.append(dict(window_id='window:'+K.E.digest([cid,i])[:18],chunk_id=cid,
                sentence_ids=[r['local_id'] for r in local],selection_method='question_word_overlap_plus_adjacent_and_first_sentence'))
    return result

def candidate_memory(turn,raw):
    selected=set(turn['selected_ids']);extracted={e['candidate_id'] for e in turn['extracted']}
    raw_generation=raw.get('extractor_raw');generated=bool(raw_generation and raw_generation.get('text'))
    entries=[]
    for hit in turn['retrieved']:
        cid=hit['candidate_id'];chosen=cid in selected;has=cid in extracted
        processed=generated if chosen else False
        entries.append(dict(chunk_id=cid,document_id=hit['document_id'],retrieval_round=turn['round'],retriever_rank=hit['rank'],score=hit['score'],
            setr_selected=chosen,setr_position=turn['selected_ids'].index(cid)+1 if chosen else None,
            extractor_processed=processed,any_sentence_extracted=has,relevant_claim_extracted=None,
            unextracted_candidate=not has,extraction_verification_status='generated_semantics_pending' if processed else 'selected_no_successful_generation' if chosen else 'not_selected',
            observed_verified_medical_claim=False,corpus_ref=hit['corpus_ref']))
    return dict(question_id=turn['question_id'],run_id=turn['trace_ref']['path'].rsplit('/',1)[0],round=turn['round'],
        actual_query=turn['query'],entries=entries,rank_fusion_enabled=False,clinical_relevance_verified=False)

def schemas():
    s={'type':'string'};nullable={'type':['string','null']}
    source={'type':'object','properties':dict(span_id=s,document_id=s,chunk_id=s,quote=s,span={'type':'array','items':{'type':'integer'},'minItems':2}),
        'required':['span_id','document_id','chunk_id','quote','span'],'additionalProperties':False}
    return dict(schema_version='mcr_multispan_claim_v1',type='object',properties=dict(
        claim_id=s,atomic_proposition=s,source_spans={'type':'array','items':source,'minItems':1},
        context={'type':'object','properties':{k:nullable for k in K.SLOTS},'required':list(K.SLOTS),'additionalProperties':False},
        field_provenance={'type':'object','required':list(FIELDS)},document_scope={'type':'object'},finding={'type':'object'},
        outcome_measurement=nullable,context_support_status={'enum':['needs_review','incomplete','all_fields_have_literal_anchors']},
        atomicity={'enum':['unverified_sentence_level','candidate_atomic']},human_verified={'const':False},label_tier={'const':'silver_unverified'}),
        required=['claim_id','atomic_proposition','source_spans','field_provenance','document_scope','context','finding','outcome_measurement','context_support_status','atomicity','human_verified','label_tier'],additionalProperties=False)
