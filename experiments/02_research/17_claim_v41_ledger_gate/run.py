#!/usr/bin/env python3
"""V4.1：默认只做CPU重放/准备；--gpu须本批单独批准，最多2次B。"""
from importlib import import_module
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
L=import_module('experiments.02_research.17_claim_v41_ledger_gate.ledger')
W,P,I,D,S,K,R=L.W,L.P,L.I,L.D,L.S,L.K,L.R
CFG=Path(__file__).with_name('experiment.toml')
V4=ROOT/W.config()['run']
def cfg():return tomllib.loads(CFG.read_text())
def get(p):return json.loads(p.read_text())
def read(p):return list(K.read_rows(p))

def protected():
    rows=get(V4/'protected_inputs.json')+get(V4/'completion_manifest.json')['files']+[R.record(V4/'completion_manifest.json')]
    rows=list({r['path']:r for r in rows}.values());R.verify(rows);return rows

def jobs(data,records,ledger):
    return [dict(job=f'V41_B_{n}',document_id=doc,messages=L.messages(data['question'],records,doc,ledger))
        for n,doc in enumerate(dict.fromkeys(r['document_id'] for r in records),1)]

def measure(jobs):
    tok=S.tokenizer();c=cfg();counts=[]
    for j in jobs:
        count=len(tok.encode(tok.apply_chat_template(j['messages'],tokenize=False,add_generation_prompt=True),add_special_tokens=False));counts.append(count)
        if count>c['input_limit'] or count+c['output_limit']>c['context_limit']:raise ValueError('Actual prompt exceeds fixed budget; no truncation')
    return counts

def legacy(data,records,base):
    """严格重放原V4；仅将现有字段投影到诊断，不补漏项或更改旧接收结果。"""
    corpus={c['candidate_id']:c for c in data['selected_chunks']};old=[];diagnostics=[];assembly=[]
    inputs={j['document_id']:j for j in read(V4/'stage_b_inputs.jsonl')}
    calls=read(V4/'stage_b_model_calls.jsonl');saved=read(V4/'stage_b_results.jsonl')
    for call,row in zip(calls,saved):
        doc=row['document_id'];job=inputs[doc];raw=I.RawOutput(call['raw']['text'],call['raw']['finish_reason'])
        assert P.assemble(raw,records,doc,job['results'],corpus)==row['validation']
        original=json.loads(raw.text);projection=[]
        for item in original['links']:
            links=[];unknown=[]
            for name,f in item['fields'].items():
                if f['value'] is None:unknown.append(dict(field=name,reason='legacy explicit null; absence not verified'))
                else:links.append(dict(field=name,sentence_ids=f['sentence_ids'],**{('value' if name in L.SEMANTIC else 'text'):f['value']}))
            projection.append(dict(result_id=item['result_ref'],status='linked',links=links,unknown_fields=unknown,not_applicable_fields=[],unresolved_fields=[],reason='legacy shape projection for diagnosis only'))
        result=L.receive(I.RawOutput(json.dumps(dict(results=projection)),'stop'),base,records,doc,corpus)
        allowed={r['result_ref'] for r in job['results']}
        for r in result['ledger']:
            r.update(mode='historical_v4',a_discovered=True,entered_b=r['result_id'] in allowed,original_v4_program_accepted=False)
            if r['result_id'] not in allowed:
                r.update(stage_b_status='needs_review',assembly_status='rejected',gap_type='prior_source_review_excluded',
                    unresolved_reasons=['Original V4 source review excluded this candidate before B; not a B omission'],first_failure='prior_source_review_excluded')
                for a in result['assembly_validation']:
                    if a['result_id']==r['result_id']:a.update(first_failure='prior_source_review_excluded')
            original_item=next((c for c in row['validation']['checks'] if c['raw'].get('result_ref')==r['result_id']),None)
            if original_item and original_item['errors']:
                r['original_v4_errors']=original_item['errors']
                r['first_failure']='missing_output_field' if any(e['code']=='required' for e in original_item['errors']) else original_item['errors'][0]['code']
                r['gap_type']=r['first_failure']
            old.append(r)
        diagnostics += [dict(mode='historical_v4',**f) for f in result['field_diagnostics']]
        assembly += [dict(mode='historical_v4',**a) for a in result['assembly_validation']]
    return dict(ledger=old,fields=diagnostics,assembly=assembly,original_replay_equal=True,projection_does_not_repair_output=True)

def prepare():
    c=cfg();run=ROOT/c['run'];history=protected();data=get(V4/'fixed_input.json');records=read(V4/'sentence_registry.jsonl')
    corpus={chunk['candidate_id']:chunk for chunk in data['selected_chunks']};P.verify_registry(records,corpus)
    a=read(V4/'stage_a_results.jsonl');a_calls=read(V4/'stage_a_model_calls.jsonl')
    if len(a_calls)!=len(a):raise I.IdentityError('Original A call count differs')
    for call,row in zip(a_calls,a):
        raw=I.RawOutput(call['raw']['text'],call['raw']['finish_reason'])
        if P.receive_a(raw,records,row['document_id'])!=row['validation']:raise I.IdentityError('Original A replay differs')
    base=L.gate1(a,records)
    if len(base)!=4 or len(records)!=26 or any(r['gate_1_status']!='passed' for r in base):raise I.IdentityError('Expected frozen 4 A candidates / 26 source sentences')
    prepared=jobs(data,records,base);counts=measure(prepared);old=legacy(data,records,base)
    run.mkdir(parents=True,exist_ok=False)
    K.write_json(run/'fixed_input.json',data);K.write_rows(run/'sentence_registry.jsonl',records)
    K.write_rows(run/'frozen_stage_a_results.jsonl',a);K.write_rows(run/'frozen_result_ledger.jsonl',base)
    K.write_rows(run/'stage_b_inputs.jsonl',prepared);K.write_json(run/'stage_b_output.schema.json',L.output_schema())
    K.write_json(run/'legacy_v4_replay.json',old);K.write_json(run/'protected_inputs.json',history)
    # CPU草稿独立保存，给真实B汇总保留只建新文件的目标；旧run不迁移。
    draft=run/'cpu_preflight';draft.mkdir()
    K.write_rows(draft/'result_ledger.jsonl',base);K.write_rows(draft/'stage_transition_audit.jsonl',old['ledger'])
    K.write_rows(draft/'field_link_diagnostics.jsonl',old['fields']);K.write_rows(draft/'cpu_assembly_validation.jsonl',old['assembly'])
    K.write_json(run/'preflight.json',dict(coverage_sentences=26,frozen_a_results=4,gate1_passed=4,b_input_result_ids=[r['result_id'] for r in base],
        b_input_tokens=counts,b_calls_max=2,a_calls=0,judge_calls=0,api_calls=0,local_rechecks=0,
        automatic_local_rechecks=False,stage_a_raw_replay_equal=True,stage_b_raw_replay_equal=True,
        final_schema_changed=False,constrained_decoding=False,protected_files=len(history),medical_accuracy=None))
    code=sorted(set([CFG,*CFG.parent.glob('*.py'),ROOT/'tests/research/test_claim_v41_ledger_gate.py',
        *Path(W.__file__).parent.glob('*.py'),*Path(P.__file__).parent.glob('*.py'),*Path(I.__file__).parent.glob('*.py'),I.SCHEMA_PATH,
        *Path(S.__file__).parent.glob('*.py'),*Path(K.__file__).parent.glob('*.py'),*(ROOT/'src/medical_conflict_rag').glob('*.py')]))
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for p in code:archive.add(p,arcname=str(p.relative_to(ROOT)))
    names=('fixed_input.json','sentence_registry.jsonl','frozen_stage_a_results.jsonl','frozen_result_ledger.jsonl','stage_b_inputs.jsonl',
        'stage_b_output.schema.json','legacy_v4_replay.json','protected_inputs.json','preflight.json','source_snapshot.tar.gz')
    K.write_json(run/'run_manifest.json',dict(date=R.now(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        uncommitted_changes=True,code_files=[R.record(p) for p in code],files=[R.record(run/n) for n in names],stage_a_frozen=True,max_calls=2))
    K.write_json(run/'gpu_approval.json',dict(gpu_approved=False,max_calls=2,manifest_sha256=S.file_hash(run/'run_manifest.json'),approval_text=None))
    K.write_json(run/'status.json',dict(status='cpu_prepared',calls=0,date=R.now(),gpu_loaded=False))
    print(json.dumps(get(run/'preflight.json'),ensure_ascii=False,indent=2))

def check_inputs(run):
    m=get(run/'run_manifest.json');R.verify(m['files']+m['code_files']);R.verify(get(run/'protected_inputs.json'))

def authorized(run):
    a=get(run/'gpu_approval.json');c=cfg()
    if (a.get('gpu_approved') is not True or not a.get('approval_text') or a.get('max_calls')!=2 or c['max_calls']!=2 or
        a.get('manifest_sha256')!=S.file_hash(run/'run_manifest.json') or any(c[k] for k in ('lora','stage_a_gpu','judge_gpu','api','training'))):
        raise PermissionError('New explicit approval for only two frozen-A Stage B calls is required')
    return a

def generate(prepared,base,records,corpus,backend,limits,save):
    result=[]
    if len(prepared)!=2:raise I.IdentityError('Exactly the two fixed papers, no extra GPU calls')
    for j in prepared:
        print(R.now(),'START',j['job'],j['document_id'],flush=True)
        try:raw=backend.generate(j['messages'],role=j['job'],config=limits)
        except I.OutputFormatError as exc:raw=I.RawOutput('',str(exc))
        output=L.receive(raw,base,records,j['document_id'],corpus)
        row=dict(job=j['job'],document_id=j['document_id'],validation=output);save(row);result.append(row)
        print(R.now(),'END',j['job'],'returned',output['proposed_count'],'program_claims',sum(len(a['accepted']) for a in output['assembly_validation']),flush=True)
    return result

def publish(run,rows):
    old=get(run/'legacy_v4_replay.json');base=read(run/'frozen_result_ledger.jsonl');ledger=[];fields=[];assemblies=[]
    for row in rows:
        ledger+=row['validation']['ledger'];fields+=row['validation']['field_diagnostics'];assemblies+=row['validation']['assembly_validation']
    if len(ledger)!=len(base) or {r['result_id'] for r in ledger}!={r['result_id'] for r in base}:raise I.IdentityError('A result disappeared from ledger')
    K.write_rows(run/'result_ledger.jsonl',ledger)
    K.write_rows(run/'stage_transition_audit.jsonl',old['ledger']+[dict(mode='v41',a_discovered=True,entered_b=True,**r) for r in ledger])
    K.write_rows(run/'field_link_diagnostics.jsonl',old['fields']+[dict(mode='v41',**r) for r in fields])
    K.write_rows(run/'cpu_assembly_validation.jsonl',old['assembly']+[dict(mode='v41',**a) for a in assemblies])
    accepted={}
    for a in assemblies:
        for claim in a['accepted']:
            if claim['claim_id'] not in accepted:accepted[claim['claim_id']]=dict(claim=claim,result_ids=[])
            accepted[claim['claim_id']]['result_ids'].append(a['result_id'])
    K.write_rows(run/'accepted_claims.jsonl',accepted.values());K.write_rows(run/'assembled_claims.jsonl',[dict(result_id=a['result_id'],claim=a['proposal']) for a in assemblies if a.get('proposal')])
    calls=read(run/'model_calls.jsonl')
    summary=dict(date=R.now(),ledger_total=len(ledger),ledger_retention=1.0,b_returned=sum(r.get('b_returned',False) for r in ledger),
        field_accounting_complete=sum(r.get('field_accounting_complete',False) for r in ledger),
        program_claims_accepted_unique=len(accepted),result_ids_with_program_claims=sum(r.get('program_claim_accepted',False) for r in ledger),
        field_gap_counts={g:sum(f['gap_type']==g for f in fields) for g in ('missing_output_field','missing_evidence_link','semantic_uncertainty')},
        explicit_literal_links=sum(f['origin']=='links' and f['field'] not in L.SEMANTIC for f in fields),
        literal_links_grounded=sum(f['origin']=='links' and f['field'] not in L.SEMANTIC and f['status']=='linked' for f in fields),
        calls=len(calls),input_tokens=sum(c.get('input_tokens',0) for c in calls),output_tokens=sum(c.get('output_tokens',0) for c in calls),
        generation_seconds=sum(c.get('elapsed_seconds',0) for c in calls),local_rechecks=0,local_resolved_gaps=0,local_extra_model_calls=0,
        human_verified=False,medical_accuracy=None,gold_recall=None,conflict_f1=None)
    K.write_json(run/'acceptance.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))

def execute():
    c=cfg();run=ROOT/c['run'];check_inputs(run);approval=authorized(run)
    if get(run/'status.json')['status']!='cpu_prepared':raise PermissionError('One-shot; no restart')
    data=get(run/'fixed_input.json');records=read(run/'sentence_registry.jsonl');base=read(run/'frozen_result_ledger.jsonl');prepared=read(run/'stage_b_inputs.jsonl')
    if prepared!=jobs(data,records,base):raise I.IdentityError('B differs from frozen A, question or complete chunks')
    measure(prepared);(run/'gpu_started').open('x').write(R.now()+'\n');K.write_json(run/'execution_approval.json',approval)
    calls=[];started=time.monotonic()
    def status(state,**extra):K.write_json(run/'status.json',dict(status=state,calls=len(calls),date=R.now(),**extra))
    def timeout(*_):raise TimeoutError('20-minute limit reached, no automatic restart')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(c['hard_limit_seconds'])
    try:
        status('checking_identity',gpu_loaded=False);receipt=get(D.SOURCE/'asset_check.json')
        for f in receipt['checked_files']:
            if S.file_hash(S.model_path()/f['path'])!=f['sha256']:raise I.IdentityError('Model changed')
        GPU=import_module('experiments.02_research.11_medical_evidence_state.annotate')
        first=[i for i in GPU.gpu_state() if i in (0,1)];print(R.now(),'IDLE_CHECK_1',first,flush=True)
        if not first:raise RuntimeError('No strictly idle GPU')
        time.sleep(30);second=[i for i in GPU.gpu_state() if i in first];print(R.now(),'IDLE_CHECK_2',second,flush=True)
        if not second:raise RuntimeError('GPU no longer idle')
        gpu=second[0];os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        class Backend(TransformersChatBackend):
            def generation_options(self,role,input_tokens):return {'num_beams':1,'use_model_defaults':False},{'pilot':'claim_v41','adapter':None}
        with (run/'model_calls.jsonl').open('x') as rawfile,(run/'stage_b_results.jsonl').open('x') as out:
            def sink(row):calls.append(row);rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
            def save(row):out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())
            status('loading_model',gpu_loaded=False,physical_gpu=gpu)
            backend=Backend.from_local(S.model_path(),asset_id='qwen3_4b_instruct_2507_claim_v41',model_type='qwen3',device='cuda:0',compute_dtype=c['compute_dtype'],call_sink=sink)
            backend.torch.cuda.reset_peak_memory_stats('cuda:0')
            rows=generate(prepared,base,records,{a['candidate_id']:a for a in data['selected_chunks']},backend,GenerationConfig(c['input_limit'],c['context_limit'],c['output_limit']),save)
            allocated=backend.torch.cuda.max_memory_allocated('cuda:0');reserved=backend.torch.cuda.max_memory_reserved('cuda:0')
            del backend.model;backend.torch.cuda.empty_cache()
        check_inputs(run)
        for f in receipt['checked_files']:
            if S.file_hash(S.model_path()/f['path'])!=f['sha256']:raise I.IdentityError('Model changed after calls')
        publish(run,rows);status('completed',gpu_loaded=False,physical_gpu=gpu,elapsed_seconds=time.monotonic()-started,
            peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,model_files_checked=len(receipt['checked_files']))
    except BaseException as exc:
        status('critical_stopped',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started);raise
    finally:
        signal.alarm(0);K.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed_at=R.now()))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gpu',action='store_true');args=parser.parse_args()
    execute() if args.gpu else prepare()
