#!/usr/bin/env python3
"""qid3解耦Smoke：默认CPU；A和B分别执行，中间必须检查当前原文。"""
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

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
P=import_module('experiments.02_research.16_claim_v4_decoupled.interfaces')
V,I,D,S,K,R=P.V,P.I,P.D,P.S,P.K,P.R
CFG=Path(__file__).with_name('experiment.toml')
V3=ROOT/'artifacts/runs/02_research/15_claim_v3_smoke/qid3_20261119_01'


def config():return tomllib.loads(CFG.read_text())
def read(path):return list(K.read_rows(path))
def get(path):return json.loads(path.read_text())


def protected():
    records=V.history_records()+get(V3/'completion_manifest.json')['files']+[R.record(V3/'completion_manifest.json')]
    records=list({r['path']:r for r in records}.values());R.verify(records);return records


def docs(records):return list(dict.fromkeys(r['document_id'] for r in records))


def a_jobs(data,records):
    return [dict(job=f'A_{n}',document_id=doc,messages=P.stage_a_messages(data['question'],records,doc))
        for n,doc in enumerate(docs(records),1)]


def token_counts(jobs,stage):
    cfg=config();tok=S.tokenizer();counts=[]
    for job in jobs:
        text=tok.apply_chat_template(job['messages'],tokenize=False,add_generation_prompt=True)
        count=len(tok.encode(text,add_special_tokens=False));counts.append(count)
        if count>cfg[f'stage_{stage}_input'] or count+cfg[f'stage_{stage}_output']>cfg[f'stage_{stage}_context']:
            raise ValueError('Actual stage input exceeds fixed budget; no truncation or GPU launch')
    return counts


def prepare():
    cfg=config();run=ROOT/cfg['run'];data=R.fixed_input();records=P.registry(data)
    corpus={c['candidate_id']:c for c in data['selected_chunks']};P.verify_registry(records,corpus)
    jobs=a_jobs(data,records);counts=token_counts(jobs,'a');history=protected()
    # 空结果的B模板仅供CPU看接口/基准长度，不伪造A的预期答案或调用B。
    preview=[dict(job=f'B_preview_{n}',document_id=doc,messages=P.stage_b_messages(data['question'],records,doc,[])) for n,doc in enumerate(docs(records),1)]
    bcounts=token_counts(preview,'b')
    run.mkdir(parents=True,exist_ok=False)
    K.write_json(run/'fixed_input.json',data);K.write_rows(run/'sentence_registry.jsonl',records)
    K.write_rows(run/'stage_a_inputs.jsonl',jobs);K.write_rows(run/'stage_b_preview.jsonl',preview)
    K.write_json(run/'stage_schemas.json',dict(stage_a=P.stage_schema('a'),stage_b=P.stage_schema('b'),
        final_schema=str(I.SCHEMA_PATH.relative_to(ROOT)),final_schema_sha256=S.file_hash(I.SCHEMA_PATH),
        final_schema_changed=False,measurement_types=P.MEASUREMENTS,result_kinds=P.KINDS))
    transcript=[]
    for job,count in zip(jobs,counts):
        n=sum(r['document_id']==job['document_id'] for r in records)
        transcript.append(f'{job["document_id"]}: {n}/13 sentences; Stage A tokens={count}\n'+json.dumps(job['messages'],ensure_ascii=False,indent=2))
    (run/'preflight.log').write_text('\n\n'.join(transcript)+'\n')
    K.write_json(run/'preflight.json',dict(full_input_sentences=26,stage_a_input_tokens=counts,stage_b_empty_preview_tokens=bcounts,
        stage_b_actual_budget_checked_after_a=True,final_schema_changed=False,constrained_decoding=False,
        cpu_statement_template=True,statement_is_not_free_paraphrase=True,max_calls=dict(a=2,b=2,total=4),medical_accuracy=None))
    K.write_json(run/'protected_inputs.json',history)
    code=sorted(set([CFG,*CFG.parent.glob('*.py'),ROOT/'tests/research/test_claim_v4_decoupled.py',
        *Path(V.__file__).parent.glob('*.py'),*Path(R.__file__).parent.glob('*.py'),*Path(I.__file__).parent.glob('*.py'),I.SCHEMA_PATH,
        *Path(S.__file__).parent.glob('*.py'),*Path(K.__file__).parent.glob('*.py'),*(ROOT/'src/medical_conflict_rag').glob('*.py')]))
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for path in code:archive.add(path,arcname=str(path.relative_to(ROOT)))
    names=('fixed_input.json','sentence_registry.jsonl','stage_a_inputs.jsonl','stage_b_preview.jsonl','stage_schemas.json','preflight.log','preflight.json','protected_inputs.json','source_snapshot.tar.gz')
    K.write_json(run/'run_manifest.json',dict(date=R.now(),git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        uncommitted_changes=True,code_files=[R.record(p) for p in code],files=[R.record(run/n) for n in names],
        max_calls=4,stage_a_calls=2,stage_b_calls=2,final_schema_changed=False))
    K.write_json(run/'gpu_approval.json',dict(gpu_approved=False,max_stage_a_calls=2,max_stage_b_calls=2,max_total_calls=4,
        manifest_sha256=S.file_hash(run/'run_manifest.json'),approval_text=None))
    K.write_json(run/'stage_a_status.json',dict(status='cpu_prepared',calls=0,date=R.now(),gpu_loaded=False))
    print(json.dumps(get(run/'preflight.json'),ensure_ascii=False,indent=2))


def check_inputs(run):
    manifest=get(run/'run_manifest.json');R.verify(manifest['code_files']+manifest['files'])
    R.verify(get(run/'protected_inputs.json'))


def prepare_b():
    run=ROOT/config()['run'];check_inputs(run)
    if get(run/'stage_a_status.json')['status']!='completed':raise ValueError('Stage A must finish before B')
    rows=read(run/'stage_a_results.jsonl');accepted=[r for row in rows for r in row['validation']['accepted']]
    review_path=run/'stage_a_source_review.json'
    if not review_path.exists():
        K.write_json(review_path,{r['result_ref']:dict(allow_stage_b=None,reason='',reviewer_type='pending',human_verified=False) for r in accepted})
        print('Source review template prepared. Check actual current sentences; no Stage B launched.');return
    review=get(review_path);data=get(run/'fixed_input.json');records=read(run/'sentence_registry.jsonl')
    jobs=P.stage_b_jobs(data['question'],records,rows,review)
    if not jobs:
        K.write_json(run/'stage_b_status.json',dict(status='skipped_no_useful_a',calls=0,date=R.now(),gpu_loaded=False))
        approval=get(run/'gpu_approval.json');K.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed_at=R.now()))
        print('No source-reviewed result; Stage B skipped and approval closed.');return
    counts=token_counts(jobs,'b')
    if len(jobs)>2:raise I.IdentityError('More than two B documents')
    if (run/'stage_b_inputs.jsonl').exists():raise FileExistsError('No overwrite of prepared Stage B')
    K.write_rows(run/'stage_b_inputs.jsonl',jobs)
    names=('stage_a_inputs.jsonl','stage_a_model_calls.jsonl','stage_a_results.jsonl','stage_a_source_review.json','stage_b_inputs.jsonl')
    K.write_json(run/'stage_b_manifest.json',dict(date=R.now(),files=[R.record(run/n) for n in names],input_tokens=counts,
        calls=len(jobs),source_review_is_not_gold=True))
    K.write_json(run/'stage_b_status.json',dict(status='cpu_prepared',calls=0,date=R.now(),gpu_loaded=False))
    print(json.dumps(dict(stage_b_jobs=len(jobs),input_tokens=counts),ensure_ascii=False))


def authorized(run):
    cfg=config();a=get(run/'gpu_approval.json')
    if (a.get('gpu_approved') is not True or not a.get('approval_text') or
        a.get('manifest_sha256')!=S.file_hash(run/'run_manifest.json') or
        (a.get('max_stage_a_calls'),a.get('max_stage_b_calls'),a.get('max_total_calls'))!=(2,2,4) or
        (cfg['max_stage_a_calls'],cfg['max_stage_b_calls'],cfg['max_total_calls'])!=(2,2,4) or
        any(cfg[k] for k in ('lora','judge_gpu','api','training'))):
        raise PermissionError('Explicit authorization for A2 and conditional B<=2 is required')
    return a


def generate(stage,data,records,jobs,backend,limits,save):
    jobs=list(jobs);corpus={c['candidate_id']:c for c in data['selected_chunks']}
    if stage=='a' and jobs!=a_jobs(data,records):raise I.IdentityError('Stage A input identity differs')
    if not 1<=len(jobs)<=2:raise I.IdentityError('Only the two fixed documents are permitted')
    saved=[]
    for job in jobs:
        print(f'{R.now()} START {job["job"]} {job["document_id"]}',flush=True)
        try:
            raw=backend.generate(job['messages'],role=job['job'],config=limits)
            validation=P.receive_a(raw,records,job['document_id']) if stage=='a' else P.assemble(raw,records,job['document_id'],job['results'],corpus)
        except I.OutputFormatError as exc:
            validation=dict(proposed_count=None,accepted=[],checks=[],assembled=[],errors=[dict(code='generation_format_error',detail=str(exc))])
        row=dict(job=job['job'],document_id=job['document_id'],validation=validation)
        save(row);saved.append(row)
        print(f'{R.now()} END {job["job"]} proposed={validation["proposed_count"]} accepted={len(validation["accepted"])}',flush=True)
    return saved


def execute(stage):
    cfg=config();run=ROOT/cfg['run'];check_inputs(run);approval=authorized(run)
    state_path=run/f'stage_{stage}_status.json'
    if get(state_path)['status']!='cpu_prepared':raise PermissionError('Stage is one-shot; no restart')
    data=get(run/'fixed_input.json');records=read(run/'sentence_registry.jsonl')
    jobs=read(run/f'stage_{stage}_inputs.jsonl')
    spent=0
    if stage=='b':
        state_a=get(run/'stage_a_status.json')
        if state_a['status']!='completed':raise PermissionError('A must complete before B')
        bm=get(run/'stage_b_manifest.json');R.verify(bm['files'])
        expected=P.stage_b_jobs(data['question'],records,read(run/'stage_a_results.jsonl'),get(run/'stage_a_source_review.json'))
        if jobs!=expected or len(jobs)>2:raise I.IdentityError('B input differs from current accepted A and source review')
        spent=state_a['elapsed_seconds']
    remaining=int(cfg['hard_limit_seconds']-spent)
    if remaining<1:raise PermissionError('Cumulative runtime budget exhausted')
    token_counts(jobs,stage)
    with (run/f'stage_{stage}_started').open('x') as lock:lock.write(R.now()+'\n')
    K.write_json(run/f'stage_{stage}_execution_approval.json',approval)
    calls=[];started=time.monotonic()
    def status(state,**kw):K.write_json(state_path,dict(status=state,calls=len(calls),date=R.now(),**kw))
    def timeout(*_):raise TimeoutError('Cumulative 20-minute runtime budget reached; no retry')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(remaining)
    close=True
    try:
        status('checking_identity',gpu_loaded=False)
        receipt=get(D.SOURCE/'asset_check.json')
        for f in receipt['checked_files']:
            if S.file_hash(S.model_path()/f['path'])!=f['sha256']:raise I.IdentityError('Model weights changed')
        GPU=import_module('experiments.02_research.11_medical_evidence_state.annotate')
        first=[i for i in GPU.gpu_state() if i in (0,1)];print(f'{R.now()} IDLE_CHECK_1 {first}',flush=True)
        if not first:raise RuntimeError('No strictly idle GPU')
        time.sleep(30);second=[i for i in GPU.gpu_state() if i in first];print(f'{R.now()} IDLE_CHECK_2 {second}',flush=True)
        if not second:raise RuntimeError('GPU no longer strictly idle')
        gpu=second[0];os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        class Backend(TransformersChatBackend):
            def generation_options(self,role,input_tokens):
                return {'num_beams':1,'use_model_defaults':False},{'pilot':'claim_v4_decoupled','stage':stage,'adapter':None}
        with (run/f'stage_{stage}_model_calls.jsonl').open('x') as rawfile,(run/f'stage_{stage}_results.jsonl').open('x') as out:
            def sink(row):
                calls.append(row);rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
            def save(row):
                out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno());status('generating',gpu_loaded=True,physical_gpu=gpu)
            status('loading_model',gpu_loaded=False,physical_gpu=gpu)
            backend=Backend.from_local(S.model_path(),asset_id='qwen3_4b_instruct_2507_claim_v4',model_type='qwen3',device='cuda:0',compute_dtype=cfg['compute_dtype'],call_sink=sink)
            backend.torch.cuda.reset_peak_memory_stats('cuda:0')
            results=generate(stage,data,records,jobs,backend,GenerationConfig(cfg[f'stage_{stage}_input'],cfg[f'stage_{stage}_context'],cfg[f'stage_{stage}_output']),save)
            allocated=backend.torch.cuda.max_memory_allocated('cuda:0');reserved=backend.torch.cuda.max_memory_reserved('cuda:0')
            del backend.model;backend.torch.cuda.empty_cache()
        check_inputs(run)
        for f in receipt['checked_files']:
            if S.file_hash(S.model_path()/f['path'])!=f['sha256']:raise I.IdentityError('Model changed after generation')
        eligible=sum(r['result_kind']!='unknown' for row in results for r in row['validation']['accepted']) if stage=='a' else 0
        status('completed',gpu_loaded=False,physical_gpu=gpu,elapsed_seconds=time.monotonic()-started,
            peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,model_files_checked=len(receipt['checked_files']),
            awaiting_source_review=(stage=='a' and eligible>0))
        close=not(stage=='a' and eligible>0)
        print(f'{R.now()} COMPLETED stage={stage} calls={len(calls)} awaiting_source_review={not close}',flush=True)
    except BaseException as exc:
        status('critical_stopped',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started);raise
    finally:
        signal.alarm(0)
        if close:K.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed_at=R.now()))


def finish():
    run=ROOT/config()['run'];check_inputs(run)
    if get(run/'stage_a_status.json')['status']!='completed':raise RuntimeError('A not complete')
    data=get(run/'fixed_input.json');records=read(run/'sentence_registry.jsonl');a=read(run/'stage_a_results.jsonl')
    b=[]
    if (run/'stage_b_status.json').exists():
        state_b=get(run/'stage_b_status.json')
        if state_b['status']=='completed':b=read(run/'stage_b_results.jsonl')
        elif state_b['status']!='skipped_no_useful_a':raise RuntimeError('B not complete')
    elif any(r['result_kind']!='unknown' for row in a for r in row['validation']['accepted']):
        raise RuntimeError('A source inspection / conditional B still pending')
    if get(run/'gpu_approval.json')['gpu_approved']:raise RuntimeError('Close this batch before finalization')
    assembled=[];accepted=[];checks=[];a_checks=[]
    for row in a:
        a_checks += [dict(document_id=row['document_id'],**c) for c in row['validation']['checks']]
    for row in b:
        assembled+=row['validation']['assembled'];accepted+=row['validation']['accepted']
        checks += [dict(document_id=row['document_id'],**c) for c in row['validation']['checks']]
    K.write_rows(run/'assembled_claims.jsonl',assembled);K.write_rows(run/'accepted_claims.jsonl',accepted)
    K.write_rows(run/'per_claim_validation.jsonl',checks);K.write_rows(run/'stage_a_validation.jsonl',a_checks)
    calls=[];costs={}
    for stage in ('a','b'):
        path=run/f'stage_{stage}_model_calls.jsonl';current=read(path) if path.exists() else []
        calls+=current
        costs[stage]=dict(calls=len(current),input_tokens=sum(c.get('input_tokens',0) for c in current),output_tokens=sum(c.get('output_tokens',0) for c in current),
            generation_seconds=sum(c['elapsed_seconds'] for c in current),gpu=get(run/f'stage_{stage}_status.json') if (run/f'stage_{stage}_status.json').exists() else None)
    # 仅生成全部结束后读取诊断句，不参与A/B Prompt或来源检查放行。
    diagnostic=[]
    for local_id in (9,22,25):
        sid=f'S{local_id}'
        diagnostic.append(dict(sentence_id=sid,provided=True,a_result_refs=[r['result_ref'] for row in a for r in row['validation']['accepted'] if r['result_sentence_id']==sid],
            accepted_claims_citing_span=[c['claim_id'] for c in accepted if data['span_registry'][str(local_id)]['span_id'] in {s['span_id'] for s in c['source_spans']}],medical_result_correct=None))
    summary=dict(date=R.now(),actual_input_sentences=26,a_proposed_known=sum(row['validation']['proposed_count'] or 0 for row in a),
        a_uncountable_documents=sum(row['validation']['proposed_count'] is None for row in a),a_accepted=len([r for row in a for r in row['validation']['accepted']]),
        b_proposed_known=sum(row['validation']['proposed_count'] or 0 for row in b),assembled=len(assembled),accepted=len(accepted),
        documents=sorted({s['document_id'] for c in accepted for s in c['source_spans']}),multi_span_claims=sum(len(c['source_spans'])>1 for c in accepted),
        costs=costs,diagnostic=diagnostic,human_verified=False,medical_accuracy=None,gold_recall=None,conflict_f1=None,
        statement_template='verbatim field values + semantic enum labels; not a free-form Qwen paraphrase',
        schema_envelope_limit_applied_per_claim=True,comparison_to_v3_is_not_pure_model_ability=True,judge_calls=0,api_calls=0)
    K.write_json(run/'acceptance.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['a','b']);parser.add_argument('--prepare-b',action='store_true');parser.add_argument('--finish',action='store_true')
    args=parser.parse_args()
    if sum([args.stage is not None,args.prepare_b,args.finish])>1:parser.error('Choose one stage')
    if args.stage:execute(args.stage)
    elif args.prepare_b:prepare_b()
    elif args.finish:finish()
    else:prepare()
