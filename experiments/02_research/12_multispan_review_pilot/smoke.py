#!/usr/bin/env python3
"""qid3固定输入X0/X1/X2与J0/J1/J2。默认CPU计划；新增GPU须具体批准。"""
from __future__ import annotations
from copy import deepcopy
from importlib import import_module
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import tomllib

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
D=import_module('experiments.02_research.12_multispan_review_pilot.domain');K=D.K
from medical_conflict_rag.adapters import strict_json,parse_verdict
from medical_conflict_rag.contracts import RawOutput
from medical_conflict_rag.model_ports import SUFF_SYSTEM_PROMPT

X1_PROMPT='''You select verbatim sentence IDs for the ORIGINAL QUESTION. Use only supplied SENTENCES. Preserve each relevant study result together with necessary adjacent sentences that identify population, intervention, comparator, outcome measurement and statistical meaning. Preserve relevant null/negative/uncertain results as well as positive results. Distinguish self-reported from objective outcomes and prevention from treatment. Do not assume disagreement without comparable clinical conditions. Do not invent facts. Return only {"evidence_global_ids":[...]}, unique supplied integer IDs. An empty array is allowed. The downstream exact quote budget is 1024 tokens; select concise complete evidence.'''
CLAIM_PROMPT='''Extract candidate atomic medical Claims ONLY from supplied original source_spans. No answers or Gold are provided. Do not answer the question. Separate different outcomes, treatment arms or study populations into different Claims. Context can come from several supplied spans in the SAME document, but do not infer that all spans describe the same study/subgroup. Each non-null field value must be copied verbatim from a cited anchor. Unknown=null, direction/statistics unknown. No significant difference is NOT proof of zero effect.
Return exactly {"claims":[...]} with at most THREE Claims. Each Claim contains exactly: atomic_proposition (one concise proposition), source_span_ids (unique original IDs), fields, study_scope. fields MUST contain population, intervention, comparator, outcome, dosage, disease_stage, follow_up, guideline_version, direction, statistical_status, outcome_measurement. Each field is {"value":null,"anchors":[]}; anchors are {"span_id":"exact supplied ID","quote":"verbatim substring"}. direction: higher/lower/no_significant_difference/uncertain_effect/insufficient_evidence/not_reported/unknown. statistical_status: significant/not_significant/uncertain/not_reported/unknown. study_scope contains study_id,comparison_id,subgroup_id, all strings or null; unconfirmed=null. Every proposition needs at least one source span. Do not assign human verification or completeness.'''
SELECT_PROMPT='''Select supplied candidate Claim IDs to address ORIGINAL QUESTION. Preserve clinically relevant results and necessary conditions; distinguish measured outcomes, treatment/comparator direction and uncertainty. Do not infer that different studies are directly contradictory. Do not invent Claims or use a known answer. Return exactly {"selected_claim_ids":[...]}, unique supplied IDs. The union of source_spans text must fit evidence_token_budget. Use quoted_tokens_per_claim as a conservative estimate. Choose concise complementary evidence. An empty list is allowed.'''
JUDGE_PROMPT='''You judge whether the current evidence is enough to answer ORIGINAL QUESTION reliably. Use only current CONTEXT and original question constraints, not outside knowledge. Distinguish population, treatment/comparator, measured outcome, versions and uncertainty. Conflicting results can be enough to answer uncertainty; conflict need not disappear. Return one JSON object with exactly sufficient (boolean), decision_basis (a concise evidence-grounded explanation, not a hidden reasoning transcript), supporting_claim_ids, unresolved_requirement_ids, unresolved_relation_ids, gap_items. All IDs must be supplied in this input. Explain which original evidence supports your decision or which condition remains unknown. Do not invent evidence or treat unknown requirements as resolved merely because sufficient=true. gap_items is a list of {category,target,slot,description}; category is bridge_entity/attribute/relation/evidence_span/other. sufficient=true requires gap_items=[].'''

def model_path():
    path=Path(tomllib.loads((D.ROOT/'configs/local.toml').read_text())['models']['qwen3_4b_instruct_2507'])
    return path if path.is_absolute() else D.ROOT/path

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_path(),local_files_only=True,trust_remote_code=False)

def messages(prompt,payload):
    D.clean(payload)
    return [dict(role='system',content=prompt),dict(role='user',content=json.dumps(payload,ensure_ascii=False))]

def selected_sources(data,ids):
    if len(ids)!=len(set(ids)) or any(type(i) is not int or str(i) not in data['span_registry'] for i in ids):raise ValueError('Extractor sentence ID mismatch/duplicate')
    return [data['span_registry'][str(i)] for i in ids]

def quote_tokens(spans,tok):
    unique={s['span_id']:s for s in spans}
    return len(tok.encode('\n\n'.join(s['quote'] for s in unique.values()),add_special_tokens=False))

def budget(spans,tok):
    n=quote_tokens(spans,tok)
    if n>D.CFG['evidence_token_budget']:raise ValueError(f'Exact quoted evidence budget exceeded: {n}>{D.CFG["evidence_token_budget"]}; no truncation')
    return n

def parse_claims(value,spans,corpus):
    if set(value)!={'claims'} or not isinstance(value['claims'],list) or len(value['claims'])>3:raise ValueError('Atomic Claim output count/schema')
    registry={s['span_id']:s for s in spans};result=[]
    for raw in value['claims']:
        if set(raw)!={'atomic_proposition','source_span_ids','fields','study_scope'} or set(raw['fields'])!=set(D.FIELDS):raise ValueError('Atomic Claim raw fields')
        ids=raw['source_span_ids']
        if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(registry):raise ValueError('Claim refers to unprovided source spans')
        sources=[registry[x] for x in ids];fp={};values={}
        for key,v in raw['fields'].items():
            if set(v)!={'value','anchors'}:raise ValueError('Medical field schema')
            values[key]=v['value'];fp[key]=[]
            for anchor in v['anchors']:
                if set(anchor)!={'span_id','quote'} or anchor['span_id'] not in ids:raise ValueError('Unknown field support')
                s=registry[anchor['span_id']];q=anchor['quote']
                if not isinstance(q,str) or not q or q not in s['quote']:raise ValueError('Field support is not verbatim')
                a=s['span'][0]+s['quote'].index(q);fp[key].append(dict(span_id=s['span_id'],quote=q,span=[a,a+len(q)]))
        scope=raw['study_scope']
        if set(scope)!={'study_id','comparison_id','subgroup_id'} or any(v is not None and not isinstance(v,str) for v in scope.values()):raise ValueError('Study scope schema')
        c=dict(claim_id='claim:'+K.E.digest(raw)[:24],atomic_proposition=raw['atomic_proposition'],source_spans=sources,field_provenance=fp,
            document_scope=dict(document_id=sources[0]['document_id'],**scope,same_study_status='needs_review' if len(sources)>1 else 'single_span'),
            context={k:values[k] for k in K.SLOTS},finding={k:values[k] or 'unknown' for k in ('direction','statistical_status')},
            outcome_measurement=values['outcome_measurement'],context_support_status='needs_review',atomicity='candidate_atomic',human_verified=False,label_tier='silver_unverified')
        D.validate_claim(c,corpus,allowed_span_ids=set(registry));result.append(c)
    if len({c['claim_id'] for c in result})!=len(result):raise ValueError('Duplicate atomic Claims')
    return result

def requirements(question):
    parts=[('answer_target',question)]
    m=re.search(r'when comparing (.+?) to (.+?) in patients with (.+?)\?$',question)
    if m:parts.extend(zip(('intervention','comparator','population'),m.groups()))
    return [dict(requirement_id='req:'+K.E.digest([k,v])[:16],slot=k,description=v,origin='question_verbatim',status='unresolved') for k,v in parts]

def judge_input(data,claims):
    original=data['original_module_calls']['judge']['record']['messages']
    payload=json.loads(original[1]['content'])
    # J0_control与J1完全共用这个输入；J0_history另保留，新增ID和要求的影响不混称Prompt收益。
    payload['CONTEXT']=deepcopy(claims);payload['REQUIREMENTS']=requirements(data['question']);payload['RELATIONS']=[]
    D.clean(payload);return payload

def validate_decision(value,claims,reqs,relations):
    if set(value)!={'sufficient','decision_basis','supporting_claim_ids','unresolved_requirement_ids','unresolved_relation_ids','gap_items'}:raise ValueError('Grounded Judge schema')
    parse_verdict(RawOutput(json.dumps({k:value[k] for k in ('sufficient','gap_items')})))
    if not isinstance(value['decision_basis'],str) or not value['decision_basis'].strip() or len(value['decision_basis'])>2000:raise ValueError('Judge basis missing/too long')
    for field,known in [('supporting_claim_ids',{c['claim_id'] for c in claims}),('unresolved_requirement_ids',{r['requirement_id'] for r in reqs}),('unresolved_relation_ids',{r['relation_id'] for r in relations})]:
        ids=value[field]
        if not isinstance(ids,list) or len(ids)!=len(set(ids)) or not set(ids)<=known:raise ValueError('unsupported_decision_basis: unknown/duplicate/future '+field)
    if value['sufficient'] and claims and not value['supporting_claim_ids']:raise ValueError('unsupported_decision_basis: sufficient without visible Claim citations')
    return dict(reference_check='passed',medical_support='needs_human_review',unsupported_decision_basis=None,
        true_with_unresolved_requirements=bool(value['sufficient'] and value['unresolved_requirement_ids']),requirements_auto_resolved=False)

def cpu_plan():
    data=json.loads((D.RUN/'qid3_fixed_input.json').read_text());tok=tokenizer();corpus={c['candidate_id']:c for c in data['selected_chunks']}
    x0=selected_sources(data,json.loads(data['historical_extractor_output']['text'])['evidence_global_ids']);budget(x0,tok)
    baseline_claims=[D.sentence_claim({k:v for k,v in s.items() if k!='span_id'},corpus) for s in x0]
    probes=[('X1_extractor',[dict(role='system',content=X1_PROMPT),*data['historical_extractor_messages'][1:]])]
    probes.append(('X0_claim',messages(CLAIM_PROMPT,dict(source_spans=x0))))
    for w in data['windows']:probes.append(('X2_'+w['window_id'],messages(CLAIM_PROMPT,dict(source_spans=selected_sources(data,w['sentence_ids'])))))
    common=judge_input(data,baseline_claims)
    probes.extend([('J0_control',messages(SUFF_SYSTEM_PROMPT,common)),('J1',messages(JUDGE_PROMPT,common))])
    measured=[]
    prepared=[]
    for role,msg in probes:
        count=len(tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True))
        if count>D.CFG['input_limit']:raise ValueError('Prepared probe exceeds conservative16K input')
        measured.append(dict(role=role,input_tokens=count))
        prepared.append(dict(role=role,question_id=data['question_id'],messages=msg,input_tokens=count,model_executed=False))
    prepared_file=D.RUN/'prepared_model_inputs.jsonl'
    if not prepared_file.exists():K.write_rows(prepared_file,prepared)
    elif list(K.read_rows(prepared_file))!=prepared:raise ValueError('Prepared prompt inputs changed; preserve old package and create a new revision')
    n=7+len(data['windows']) # X0 builder + X1 extract/builder + X2 windows/select + J0/J1/J2
    if n>D.CFG['gpu_smoke_max_calls']:raise ValueError('GPU call plan exceeds declared maximum')
    plan=dict(status='cpu_ready_gpu_not_authorized',question_id=data['question_id'],round=1,selected_documents=len({c['source']['document_id'] for c in data['selected_chunks']}),
        fixed_input_sha256=file_hash(D.RUN/'qid3_fixed_input.json'),asset_receipt_sha256=file_hash(D.SOURCE/'asset_check.json'),
        selected_chunks=len(data['selected_chunks']),selected_sentence_count=len(data['sentence_map']),windows=len(data['windows']),
        historical_x0_tokens=quote_tokens(x0,tok),evidence_token_budget=D.CFG['evidence_token_budget'],new_gpu_max_calls=n,
        conservative_initial_input_measurements=measured,dynamic_claim_selector_input='生成后测长，超长记异常，不截断',
        model=str(model_path()),adapter=None,gpu_cards=1,compute_dtype='bfloat16',attention='sdpa',do_sample=False,batch=1,
        new_builder_input_context_output=[16384,20480,4096],x1_and_judge_input_context_output=[32768,36864,1024],
        gpu_minutes_cap=D.CFG['gpu_smoke_minutes_limit'],estimated_minutes_including_load='5—15，硬上限30分钟',
        x0_and_j0_history_reused=True,j0_control_vs_j1='完全相同原句/Claim容器/题目要求输入，只改系统Prompt及输出Schema',
        j1_vs_j2='固定新Prompt，替换为X2选中的结构Claim；证据内容与表示同时变化，不称纯模型收益',
        x3='not_enabled_until_human_semantic_review',health117='CPU素材已备，本批GPU不包含',gpu_approved=False,api=False,training=False)
    K.write_json(D.RUN/'gpu_plan.json',plan);print(json.dumps(plan,ensure_ascii=False,indent=2))

def execute(approved):
    if not approved or not D.CFG['gpu_approved']:raise PermissionError('新批GPU尚未批准；先展示gpu_plan.json，不能沿用上一批授权')
    from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
    GPU=import_module('experiments.02_research.11_medical_evidence_state.annotate')
    plan=json.loads((D.RUN/'gpu_plan.json').read_text())
    if file_hash(D.RUN/'qid3_fixed_input.json')!=plan['fixed_input_sha256'] or file_hash(D.SOURCE/'asset_check.json')!=plan['asset_receipt_sha256']:
        raise RuntimeError('Prepared input/model identity changed')
    receipt=json.loads((D.SOURCE/'asset_check.json').read_text())
    for item in receipt['checked_files']:
        if file_hash(model_path()/item['path'])!=item['sha256']:raise RuntimeError('Model asset identity changed: '+item['path'])
    data=json.loads((D.RUN/'qid3_fixed_input.json').read_text());tok=tokenizer();corpus={c['candidate_id']:c for c in data['selected_chunks']}
    out=D.RUN/'gpu_smoke_01';out.mkdir(exist_ok=False);status=dict(state='preflight',calls=0,completed_groups=[],api=False,training=False)
    K.write_json(out/'status.json',status)
    first=GPU.gpu_state()
    if not first:raise RuntimeError('No strictly idle GPU; no waiting/retry started')
    print('GPU idle check1:',first,'; checking again in30 seconds',flush=True)
    time.sleep(30);available=sorted(set(first)&set(GPU.gpu_state()))
    if not available:raise RuntimeError('GPU no longer strictly idle')
    os.environ['CUDA_VISIBLE_DEVICES']=str(available[0]);status.update(physical_gpu=available[0],state='loading')
    K.write_json(out/'status.json',status)
    print('GPU idle check2 passed; loading original Qwen on GPU',available[0],flush=True)
    started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Pilot GPU budget reached')));signal.alarm(D.CFG['gpu_smoke_minutes_limit']*60)
    builder_cfg=GenerationConfig(16384,20480,4096);legacy_cfg=GenerationConfig(32768,36864,1024)
    records=[];current={};callfile=(out/'model_calls.jsonl').open('x')
    class Backend(TransformersChatBackend):
        def generation_options(self,role,input_tokens):return {'num_beams':1,'use_model_defaults':False},{'pilot':'fixed_qid3_multispan','adapter':None}
    def sink(r):r.update(current);callfile.write(json.dumps(r,ensure_ascii=False)+'\n');callfile.flush()
    try:
        backend=Backend.from_local(model_path(),asset_id='qwen3_4b_multispan_pilot',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
        def generate(role,msg,cfg=builder_cfg):
            if status['calls']>=D.CFG['gpu_smoke_max_calls']:raise RuntimeError('Declared call count exceeded')
            for m in msg:
                if m['role']=='user':D.clean(json.loads(m['content']))
            current.update(job=role,question_id=data['question_id']);status['calls']+=1;status.update(state='running',job=role);K.write_json(out/'status.json',status)
            print('CALL',status['calls'],'/',D.CFG['gpu_smoke_max_calls'],role,'begin',flush=True)
            raw=backend.generate(msg,role=role,config=cfg)
            print('CALL',status['calls'],role,'generation finished',flush=True)
            return strict_json(raw)
        def builder(role,spans):return parse_claims(generate(role,messages(CLAIM_PROMPT,dict(source_spans=spans))),spans,corpus)
        extracted={};claims={}
        x0=selected_sources(data,json.loads(data['historical_extractor_output']['text'])['evidence_global_ids']);extracted['X0']=x0
        for group in ('X0','X1','X2'):
            try:
                if group=='X0':cs=builder('X0_claim',x0)
                elif group=='X1':
                    value=generate('X1_extractor',[dict(role='system',content=X1_PROMPT),*data['historical_extractor_messages'][1:]],legacy_cfg)
                    if set(value)!={'evidence_global_ids'}:raise ValueError('X1 output schema')
                    spans=selected_sources(data,value['evidence_global_ids']);budget(spans,tok);extracted[group]=spans;cs=builder('X1_claim',spans)
                else:
                    candidates=[]
                    for i,w in enumerate(data['windows']):
                        try:candidates.extend(builder('X2_window_'+str(i+1),selected_sources(data,w['sentence_ids'])))
                        except (ValueError,TypeError,KeyError) as e:records.append(dict(stage='X2_window',window_id=w['window_id'],status='invalid',error=str(e)))
                    candidates=list({c['claim_id']:c for c in candidates}.values())
                    K.write_rows(out/'x2_candidate_claims.jsonl',candidates)
                    payload=dict(ORIGINAL_QUESTION=data['question'],evidence_token_budget=D.CFG['evidence_token_budget'],
                        candidates=[dict(claim=c,quoted_tokens_per_claim=quote_tokens(c['source_spans'],tok)) for c in candidates])
                    value=generate('X2_select',messages(SELECT_PROMPT,payload));lookup={c['claim_id']:c for c in candidates}
                    if set(value)!={'selected_claim_ids'} or len(value['selected_claim_ids'])!=len(set(value['selected_claim_ids'])) or not set(value['selected_claim_ids'])<=set(lookup):raise ValueError('X2 selected IDs invalid')
                    cs=[lookup[x] for x in value['selected_claim_ids']]
                sources=[s for c in cs for s in c['source_spans']];n=budget(sources,tok);claims[group]=cs
                records.append(dict(stage=group,status='silver_ready',claims=cs,quoted_tokens=n,
                    extractor_selected_spans=extracted.get(group),
                    extractor_spans_not_retained_by_claim=sorted({s['span_id'] for s in extracted.get(group,[])}-{s['span_id'] for s in sources}),
                    documents=sorted({s['document_id'] for s in sources}),evidence_recall=None,relation_f1=None,human_review='pending'))
                status['completed_groups'].append(group)
                print('GROUP',group,'silver_ready; claims=',len(cs),'quoted_tokens=',n,flush=True)
            except (ValueError,TypeError,KeyError) as e:records.append(dict(stage=group,status='invalid',error=str(e),human_review='pending'))
        x0_containers=[D.sentence_claim({k:v for k,v in s.items() if k!='span_id'},corpus) for s in x0]
        for role,prompt,visible in [('J0_control',SUFF_SYSTEM_PROMPT,x0_containers),('J1',JUDGE_PROMPT,x0_containers),('J2',JUDGE_PROMPT,claims.get('X2'))]:
            if visible is None:records.append(dict(stage=role,status='skipped_dependency'));continue
            payload=judge_input(data,visible)
            try:
                value=generate(role,messages(prompt,payload),legacy_cfg)
                if role=='J0_control':
                    if set(value)!={'sufficient','gap_items'}:raise ValueError('Original Judge control schema changed')
                    parse_verdict(RawOutput(json.dumps(value)));check=dict(medical_support='needs_human_review')
                else:check=validate_decision(value,visible,payload['REQUIREMENTS'],payload['RELATIONS'])
                records.append(dict(stage=role,status='silver_ready',decision=value,validation=check,qa_accuracy=None,human_review='pending'))
            except (ValueError,TypeError,KeyError) as e:records.append(dict(stage=role,status='invalid',error=str(e),unsupported_decision_basis=True if 'unsupported_decision_basis' in str(e) else None))
        K.write_rows(out/'results.jsonl',records);status['state']='completed_with_review_pending'
    except BaseException as e:
        status.update(state='stopped_critical',error_type=type(e).__name__,error=str(e));raise
    finally:
        callfile.close();signal.alarm(0);status['elapsed_gpu_seconds']=time.monotonic()-started;K.write_json(out/'status.json',status)
        print('FINAL',json.dumps(status,ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute-approved',action='store_true');a=p.parse_args()
    execute(True) if a.execute_approved else cpu_plan()
