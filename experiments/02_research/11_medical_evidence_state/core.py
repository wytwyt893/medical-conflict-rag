"""医学Claim/关系的可追溯接口；CPU导入，无网络/模型。未知不补造。"""
from __future__ import annotations
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
E=import_module('experiments.03_benchmark.evidence_audit_v1.sources')
C=import_module('experiments.03_benchmark.evidence_audit_v1.checks')
CONFIG=tomllib.loads(Path(__file__).with_name('experiment.toml').read_text())
RUN=ROOT/CONFIG['run']; SNAPSHOT=ROOT/CONFIG['snapshot']
SLOTS=('population','intervention','comparator','outcome','dosage','disease_stage','follow_up','guideline_version')
DIRECTIONS=('higher','lower','no_significant_difference','uncertain_effect','insufficient_evidence','not_reported','unknown')
RELATIONS=('supports','contradicts','context_differs','updates_or_supersedes','insufficient_comparison','unrelated','unknown')
KINDS=('trial_result','guideline_recommendation','systematic_review_conclusion','other','unknown')
OFFLINE={'gold_offline','gold_answer','reference_answer','explanation_as_released','outcomes','error_category',
         'source_proxy_documents','associated_sources','sampling_stratum','answer_as_released',
         'current_source_pmid','prior_source_pmid','correct_display_option','relevant_document_ids','selection_uses_outcome_for_analysis_only'}


def read_rows(path):
    with Path(path).open() as f:
        for line in f:yield json.loads(line)


def write_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_suffix(p.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(p)


def write_rows(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def clean_input(value):
    """按结构字段隔离，不因合法题面有answer/no等单词误报。"""
    if isinstance(value,dict):
        if set(value)&OFFLINE:raise ValueError('Offline scoring field entered online component')
        for child in value.values():clean_input(child)
    elif isinstance(value,list):
        for child in value:clean_input(child)
    return value


def verify_source(source,corpus):
    chunk=corpus.get(source['chunk_id'])
    a,b=source['span']
    if (chunk is None or chunk['source']['document_id']!=source['document_id'] or
        type(a) is not int or type(b) is not int or not 0<=a<b<=len(chunk['text']) or
        chunk['text'][a:b]!=source['quote']):raise ValueError('Quote/span/document mapping error')
    return True


def numeric_anchors(text):
    return [dict(text=m.group(),span=[m.start(),m.end()],coordinate_scope='within_quote') for m in
            re.finditer(r'(?<!\w)[<>≤≥]?[−-]?\d+(?:[.,]\d+)*(?:\s*(?:%|mg|µg|mcg|kg|mL|cm|mm|months?|weeks?|years?|days?|g/dL|mg/dL))?',text)]


def literal_findings(text):
    """词面候选而非医学判断；不显著与证明零效应分开。"""
    low=text.lower();kinds=[]
    patterns={
      'no_significant_difference':r'no (?:statistically )?significant (?:difference|differences)|did not differ significantly|not statistically significant',
      'uncertain_effect':r'inconclusive|uncertain|conflicting evidence',
      'insufficient_evidence':r'insufficient evidence|insufficient data',
      'higher':r'\bhigher\b|\bincreased\b|\bincrease\b|\bgreater\b',
      'lower':r'\blower\b|\breduced\b|\breduction\b|\bdecreased\b'}
    for name,pattern in patterns.items():
        match=re.search(pattern,low)
        if match:kinds.append((name,match))
    if not kinds:return dict(direction='not_reported',statistical_status='unknown',direction_evidence=None,statistical_evidence=None)
    # 同句出现方向、统计显著性可能对应多个Outcome，不自动决定哪一个适用于题目。
    direction=kinds[0][0] if len(kinds)==1 else 'unknown'
    m=kinds[0][1]
    return dict(direction=direction,statistical_status='not_significant' if any(k=='no_significant_difference' for k,_ in kinds) else 'unknown',
                direction_evidence=text[m.start():m.end()] if direction!='unknown' else None,
                statistical_evidence=next((text[x.start():x.end()] for k,x in kinds if k=='no_significant_difference'),None))


def make_claim(source,corpus,*,origin='historical_extractor',semantic=None,question_id=None):
    verify_source(source,corpus);text=source['quote'];context={k:None for k in SLOTS}
    finding=literal_findings(text);kind='unknown';issues=[]
    if semantic:
        allowed={'unit_id','claim_kind',*SLOTS,'direction','direction_evidence','statistical_status','statistical_evidence'}
        if set(semantic)!=allowed or semantic['claim_kind'] not in KINDS or semantic['direction'] not in DIRECTIONS:
            raise ValueError('Invalid semantic Claim schema')
        if semantic['statistical_status'] not in {'significant','not_significant','uncertain','not_reported','unknown'}:
            raise ValueError('Invalid statistical status')
        for k in SLOTS:
            v=semantic[k]
            if v is not None and (not isinstance(v,str) or not v.strip() or v not in text):
                raise ValueError('Claim context field has no literal support: '+k)
            context[k]=v
        for k in ('direction_evidence','statistical_evidence'):
            v=semantic[k]
            if v is not None and (not isinstance(v,str) or not v or v not in text):raise ValueError('Finding anchor not in quote')
        if semantic['direction'] not in {'unknown','not_reported'} and not semantic['direction_evidence']:
            raise ValueError('Direction needs original text anchor')
        if semantic['statistical_status'] not in {'unknown','not_reported'} and not semantic['statistical_evidence']:
            raise ValueError('Statistical status needs original text anchor')
        kind=semantic['claim_kind'];finding={k:semantic[k] for k in ('direction','direction_evidence','statistical_status','statistical_evidence')}
    identity=dict(document_id=source['document_id'],quote=text,context=context,finding=finding,kind=kind)
    return dict(claim_id='claim:'+E.digest(identity)[:24],question_id=question_id,source=deepcopy(source),
        supports=[deepcopy(source)],claim_kind=kind,context=context,finding=finding,
        numerical_anchors=numeric_anchors(text),time_scope=None,source_type='unknown',
        verification='semantic_review_needed',provenance_verified=True,semantic_method='qwen_silver' if semantic else 'literal_rules_candidate_only',
        human_verified=False,origin=origin,issues=issues)


def validate_claim(claim,corpus):
    if claim.get('human_verified') is not False or claim.get('verification')=='human_verified':
        raise ValueError('Automatic process cannot grant human verification')
    verify_source(claim['source'],corpus)
    for source in claim['supports']:verify_source(source,corpus)
    if claim['finding']['direction'] not in DIRECTIONS or claim['claim_kind'] not in KINDS:raise ValueError('Claim enums invalid')
    for k,v in claim['context'].items():
        if k not in SLOTS or (v is not None and not any(v in s['quote'] for s in claim['supports'])):raise ValueError('Unsupported context')
    for anchor in claim['numerical_anchors']:
        a,b=anchor['span']
        if claim['source']['quote'][a:b]!=anchor['text']:raise ValueError('Numeric mapping error')
    return True


def compare_claims(a,b):
    """保守筛选规则：字段同名并不证明可比，方向相反也不自动标contradicts。"""
    mismatched=[k for k in SLOTS if a['context'][k] is not None and b['context'][k] is not None
                and a['context'][k].casefold()!=b['context'][k].casefold()]
    known=all(a['context'][k] and b['context'][k] for k in ('intervention','comparator','outcome'))
    candidates=[]
    if mismatched:relation='context_differs';comparability='limited';candidates=['context_differs']
    elif not known:relation='unknown';comparability='unknown';candidates=['insufficient_comparison']
    else:
        comparability='lexically_aligned_not_clinically_verified';relation='unknown'
        if a['finding']['direction']==b['finding']['direction'] and a['finding']['direction'] not in {'unknown','not_reported'}:candidates=['supports']
        elif {a['finding']['direction'],b['finding']['direction']}=={'higher','lower'}:candidates=['contradicts']
    return dict(relation_id='relation:'+E.digest(sorted([a['claim_id'],b['claim_id']]))[:24],
        claim_ids=[a['claim_id'],b['claim_id']],relation_type=relation,comparability=comparability,
        mismatched_slots=mismatched,candidate_types=candidates,unresolved_reason='需要回看人群、比较组、结局与原文，规则不能确认医学关系',
        verification='semantic_review_needed',human_verified=False,method='conservative_lexical_screen')


def candidate_relations(claims,limit=24):
    pairs=[]
    for i,a in enumerate(claims):
        for b in claims[i+1:]:
            if a['source']['document_id']==b['source']['document_id'] and a['source']['quote']==b['source']['quote']:continue
            words=lambda s:set(re.findall(r'[a-z]{4,}',s.lower()))
            wa,wb=words(a['source']['quote']),words(b['source']['quote'])
            overlap=len(wa&wb)/max(1,len(wa|wb))
            if overlap<.08:continue
            pairs.append((overlap,compare_claims(a,b)))
    return [p for _,p in sorted(pairs,key=lambda x:(-x[0],x[1]['relation_id']))[:limit]]


def schemas():
    string={'type':'string'};nullable={'type':['string','null']}
    source={'type':'object','properties':dict(document_id=string,chunk_id=string,quote=string,
        span={'type':'array','items':{'type':'integer'},'minItems':2}),
        'required':['document_id','chunk_id','quote','span'],'additionalProperties':False}
    claim={'type':'object','properties':dict(claim_id=string,source=source,supports={'type':'array','items':source},
        claim_kind={'enum':list(KINDS)},context={'type':'object','properties':{k:nullable for k in SLOTS},'required':list(SLOTS),'additionalProperties':False},
        finding={'type':'object','properties':dict(direction={'enum':list(DIRECTIONS)},statistical_status=string,
            direction_evidence=nullable,statistical_evidence=nullable),'required':['direction','statistical_status','direction_evidence','statistical_evidence'],'additionalProperties':False},
        human_verified={'const':False},provenance_verified={'const':True}),
        'required':['claim_id','source','supports','claim_kind','context','finding','human_verified','provenance_verified']}
    relation={'type':'object','properties':dict(relation_id=string,claim_ids={'type':'array','items':string,'minItems':2},
        relation_type={'enum':list(RELATIONS)},comparability=string,mismatched_slots={'type':'array','items':{'enum':list(SLOTS)}},
        verification={'const':'semantic_review_needed'},human_verified={'const':False}),
        'required':['relation_id','claim_ids','relation_type','comparability','mismatched_slots','verification','human_verified']}
    state={'type':'object','properties':dict(schema_version={'const':'mcr_evidence_state_v1'},run_id=string,query_id=string,
        round={'type':'integer','minimum':1},mode={'enum':['historical_observed','enriched_analytical']},
        claim_ids={'type':'array','items':string,'uniqueItems':True},relation_ids={'type':'array','items':string,'uniqueItems':True}),
        'required':['schema_version','run_id','query_id','round','mode','claim_ids','relation_ids']}
    return dict(medical_claim=claim,conflict_relation=relation,evidence_state=state)
