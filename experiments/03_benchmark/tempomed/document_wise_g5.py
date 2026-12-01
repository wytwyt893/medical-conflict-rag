"""G5 overnight: reuse completed Health/Med, single-card Tempo Smoke then Full.

CPU preparation first; execution is bound to this user's explicit 2026-11-27
overnight scope. Existing ports, Document-wise extractor and generation backend
are reused, without modifying the old runners or adding retries/semantic repair.
"""
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'experiments/03_benchmark/common')]
import run_classification as QA
from medical_conflict_rag.contracts import IdentityError,LoopConfig
from medical_conflict_rag.generation import GenerationConfig,TransformersChatBackend
from medical_conflict_rag.model_ports import ModelPorts,SetRSelector
from medical_conflict_rag.retrieval import BgeM3Encoder,DenseIndex,DenseRetriever,EncoderSpec
from scripts.watch_gpu import read_snapshot,is_idle
B=import_module('experiments.03_benchmark.medevidence.run_document_wise_full')
C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')
D=import_module('experiments.02_research.07_treerag_reproduction.tree04_full_dual_v1.run_full')
CONFIG=Path(__file__).with_suffix('.toml')
REUSED={
 'healthcontradict':'artifacts/runs/03_benchmark/healthcontradict/full_document_wise_parallel_20261126_02',
 'medevidence':'artifacts/runs/03_benchmark/medevidence/full_document_wise_parallel_20261126_01'}


def stamp():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def rows(path):return QA.read_rows(path)
def write(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def status(path,value):
    value['updated_at']=stamp();tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def write_rows(path,values):
    with path.open('x') as f:
        for v in values:f.write(json.dumps(v,ensure_ascii=False)+'\n')


def configuration():
    cfg=tomllib.loads(CONFIG.read_text())
    expected=dict(schema='g5_tempomed_document_wise_v1',dataset='tempomed',question_count=721,variant='shuffle_1',
        smoke_count=5,gpu_preference=[1,0],qa_batch_size=1,top_k=20,max_turns=4,compute_dtype='bfloat16',
        attention='sdpa',decoding='greedy',extractor_mode='document_wise',judge_lora=False,
        per_operation_seconds=600,hard_limit_seconds=172800,automatic_retry=False,training=False,
        api_calls=0,new_corpus_embeddings=0,reuse_smoke_as_full_prefix=True)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise IdentityError('Only this fixed G5 scope is authorized')
    return cfg


def audit_completed(dataset,folder,budgets):
    """Validate completed original artifacts, score with the existing CPU scorer."""
    cfg=tomllib.loads((ROOT/f'experiments/03_benchmark/{dataset}/evaluation.toml').read_text())
    corpus,qs=QA.task.runtime_inputs(QA.local(cfg['runtime_data']))
    p=rows(folder/'predictions.jsonl');m=json.loads((folder/'manifest.json').read_text());s=json.loads((folder/'status.json').read_text())
    expected={q.question_id for q in qs}
    if (s['state']!='completed' or s['questions_completed']!=len(qs) or len(p)!=len(qs)
            or len({r['question_id'] for r in p})!=len(qs) or {r['question_id'] for r in p}!=expected
            or m.get('extractor_mode')!='document_wise' or m['effective_generation']!=budgets
            or m['config'].get('retrieval_backend','bge')!='bge'
            or 'checkpoint-602' not in m['models']['setr_round3_epoch1']):raise IdentityError('Existing G5 run not eligible for reuse')
    turns=Counter();doccalls=Counter();joint=0
    for t in rows(folder/'traces.jsonl'):
        if t['question_id'] not in expected or t['turn']!=turns[t['question_id']]+1:raise IdentityError('Existing G5 trace gap/duplicate')
        turns[t['question_id']]+=1;B.transition_check(t)
        if t.get('extractor_raw') is not None:joint+=1
        doccalls['T'+str(t['turn'])]+=len(t.get('extractor_document_wise_calls',[]))
    for r in p:
        if turns[r['question_id']]!=r['turns']:raise IdentityError('Existing G5 prediction/trace mismatch')
    roles=Counter()
    for c in rows(folder/'model_calls.jsonl'):
        if c['config']!=budgets[c['role']] or c.get('do_sample') is not False:raise IdentityError('Existing generation budget/decoding differs')
        asset='setr_round3_epoch1' if c['role']=='setr' else 'qwen3_4b_instruct_2507'
        if c['asset_id']!=asset:raise IdentityError('Unexpected LoRA/27B/other model')
        roles[c['role']]+=1
    if joint or roles['extractor']!=sum(doccalls.values()):raise IdentityError('Existing B-mode reconciliation failed')
    data=QA.local(cfg['runtime_data']);labels=rows(data/'evaluation/labels.jsonl')
    score=QA.task.score_answers(dataset,labels,p)
    log=(ROOT/'experiments/03_benchmark/healthcontradict/extractor_ab_archive_20261126_01/logs/hc_full_docwise_parallel.log'
         if dataset=='healthcontradict' else ROOT/'artifacts/tmux/med_docwise_b_20261126_01/run.log')
    logged=[json.loads(l[len('[score] '):]) for l in log.read_text().splitlines() if l.startswith('[score] ')]
    if len(logged)!=1 or logged[0]!=score:raise IdentityError('Original final score does not match CPU recomputation')
    return dict(run=str(folder.relative_to(ROOT)),state='completed_reused',score=score,
        questions=len(qs),document_calls=dict(doccalls),joint_fallback_turns=joint,role_calls=dict(roles),
        elapsed_seconds=s['elapsed_seconds'],mean_question_seconds=sum(r['elapsed_seconds'] for r in p)/len(p),
        setr_files=m['setr_files'],models=m['models'],log=str(log.relative_to(ROOT)),
        files={str(p.relative_to(ROOT)):QA.fingerprint(p) for p in
            [folder/n for n in ['manifest.json','status.json','predictions.jsonl','traces.jsonl','model_calls.jsonl']]+[log]})


def load_data(cfg):
    data=ROOT/cfg['prepared_data'];dm=json.loads((data/'manifest.json').read_text())
    for n in ['inputs/questions.jsonl','inputs/corpus.jsonl']:
        if QA.fingerprint(data/n)!=dm['outputs'][n]:raise IdentityError('TempoMed fixed input changed')
    corpus,allq=QA.baseline.load_inputs(data/'inputs')
    qs=QA.baseline.baseline_questions(allq,['shuffle_1'],721)
    if (len(qs),len(corpus),len({r.candidate.source.document_id for r in corpus.values()}))!=(721,35906,557):raise IdentityError('Wrong TempoMed scope')
    frozen=tomllib.loads((ROOT/cfg['frozen']).read_text())
    original=json.loads((ROOT/'artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01/manifest.json').read_text())['config']
    for k in ['loop','retrieval','setr_gap_mode','extractor_gap_mode','source_metadata_mode','generation']:
        if frozen[k]!=original[k]:raise IdentityError('Frozen downstream behavior changed:'+k)
    catalog,source_files=QA.baseline.frozen_catalog(frozen)
    return corpus,qs,catalog,frozen,source_files


def prepare():
    cfg=configuration();run=ROOT/cfg['run'];analysis=ROOT/cfg['analysis']
    if run.exists() or analysis.exists():raise FileExistsError('Use the existing run/resume; never overwrite')
    ref=json.loads((ROOT/cfg['budget_reference']).read_text());budgets=ref['effective_generation']
    reused={ds:audit_completed(ds,ROOT/path,budgets) for ds,path in REUSED.items()}
    if reused['healthcontradict']['setr_files']!=reused['medevidence']['setr_files']:raise IdentityError('SetR weight identities differ')
    corpus,qs,_,frozen,source_files=load_data(cfg)
    index=ROOT/cfg['index'];spec=EncoderSpec(**json.loads((index/'manifest.json').read_text())['encoding'])
    DenseIndex.load(index,tuple(corpus.values()),spec) # Only CPU validation, never re-encode corpus.
    local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    qwen,setr,certificate,setr_files=QA.baseline.verify_assets(local,assets)
    if setr_files!=reused['medevidence']['setr_files']:raise IdentityError('New SetR files differ from G5 reference')
    if budgets!={'setr':dict(input_limit=16384,context_limit=20480,max_new_tokens=4096),
        'extractor':dict(input_limit=49152,context_limit=53248,max_new_tokens=1024),
        'judge':dict(input_limit=49152,context_limit=53248,max_new_tokens=1024),
        'reasoner':dict(input_limit=32768,context_limit=36864,max_new_tokens=1024)}:raise IdentityError('Keep completed G5 budgets')
    paths=[Path(__file__),CONFIG,ROOT/'experiments/03_benchmark/common/g5_three_report.py',
        Path(B.__file__),Path(C.__file__),Path(D.__file__),Path(QA.__file__),Path(QA.task.__file__),
        ROOT/'scripts/watch_gpu.py',ROOT/'configs/local.toml',ROOT/'configs/assets.toml',ROOT/cfg['budget_reference'],
        ROOT/cfg['prepared_data']/'manifest.json',ROOT/cfg['prepared_data']/'inputs/questions.jsonl',
        ROOT/cfg['prepared_data']/'inputs/corpus.jsonl',index/'manifest.json',index/'vectors.npy',
        *QA.baseline.source_paths(ROOT/cfg['frozen'])]
    files={str(p.relative_to(ROOT)):QA.fingerprint(p) for p in dict.fromkeys(paths)}
    files.update(source_files)
    for r in reused.values():files.update(r['files'])
    # Compare actual B implementation with both completed runs, not a new Prompt.
    for rel in ['src/medical_conflict_rag/pipeline.py','src/medical_conflict_rag/extractor_docwise.py',
                'experiments/03_benchmark/tempomed/run_gap_selection.py']:
        if files[rel]!=ref['source_files'][rel]:raise IdentityError('Completed G5 implementation changed:'+rel)
    models=dict(bge=str(QA.baseline.shared.model_path(local,'bge_m3')),qwen=str(qwen),setr=str(setr))
    models['bge_revision']=assets['bge_m3']['revision']
    run.mkdir(parents=True);analysis.mkdir(parents=True)
    plan=dict(schema=cfg['schema'],created_at=stamp(),config=cfg,question_ids=[q.question_id for q in qs],
        smoke_ids=[q.question_id for q in qs[:5]],frozen=frozen,budgets=budgets,models=models,
        setr_files=setr_files,qwen_identity_certificate=certificate,reused=reused,files=files,
        git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        whole_new_question_count=721,maximum_retrieval_calls=2884,maximum_generation_attempts=721*89,
        original_data_read_only=True,training=False,api_calls=0,new_corpus_embeddings=0,
        labels_read_by_gpu_workers=False,smoke_reused_as_full_prefix=True,
        estimate='Measured Health 81q=2.30h, Med284q=6.92h; Tempo5q smoke will report actual extrapolation, not a guarantee.',
        time_policy='7-8h is planning window only; no truncation of full experiment; hard48h for runaway process guard')
    write(run/'manifest.json',plan)
    write(run/'gpu_approval.json',dict(approved=True,closed=False,manifest=QA.fingerprint(run/'manifest.json'),
        scope='G5 missing TempoMed721, smoke5 included once; optional1/2 truly idle GPUs; reuse HC81 and Med284',
        user_instruction='2026-11-27用户明确授权过夜缺失全量：Smoke通过自动Full；最新要求先测单卡TempoMed Smoke时长并估时。',
        maximum_retrieval_calls=2884,maximum_generation_attempts=64169))
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as tar:
        for rel in files:
            if rel.endswith(('.py','.toml')) and rel!='configs/local.toml':tar.add(ROOT/rel,arcname=rel,recursive=False)
    write(run/'cpu_preflight.json',dict(passed=True,questions=721,chunks=35906,documents=557,
        existing_index_verified=True,models_file_verified=True,reused_results_verified=True,
        gpu_used=False,model_weights_loaded=False))
    print('[CPU PASS] Health65/81 and Med135/284 reused; new Tempo721 only, first5 single-card.',flush=True)
    return run


def validate(run):
    plan=json.loads((run/'manifest.json').read_text());a=json.loads((run/'gpu_approval.json').read_text())
    if not a.get('approved') or a.get('closed') or a['manifest']!=QA.fingerprint(run/'manifest.json'):raise PermissionError('No active scope-bound GPU approval')
    for rel,expected in plan['files'].items():
        if QA.fingerprint(QA.local(rel))!=expected:raise IdentityError('Protected source/data changed:'+rel)
    return plan,a


def completed_rows(run,expected):
    """Only committed final prediction rows count; partial traces never count as done."""
    found={};owners={}
    for path in sorted((run/'batches').glob('*/predictions.jsonl')):
        # A concurrently written final row is not committed until its newline.
        # Never parse a partial tail as a finished question during live progress.
        complete=[]
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):break
                complete.append(json.loads(line))
        for row in complete:
            qid=row['question_id']
            if qid not in expected or qid in found:raise IdentityError('Foreign/duplicate committed prediction')
            found[qid]=row;owners[qid]=str(path.parent.relative_to(ROOT))
    return found,owners


def score(run,plan,predictions):
    ids={r['question_id'] for r in predictions}
    if len(ids)!=len(predictions):raise IdentityError('Duplicate score cohort')
    data=ROOT/plan['config']['prepared_data'];dm=json.loads((data/'manifest.json').read_text())
    if QA.fingerprint(data/'evaluation/labels.jsonl')!=dm['outputs']['evaluation/labels.jsonl']:raise IdentityError('Offline labels changed')
    labels=[r for r in rows(data/'evaluation/labels.jsonl') if r['question_id'] in ids]
    if {r['question_id'] for r in labels}!=ids:raise IdentityError('Score labels mismatch')
    return QA.baseline.task.score_rows(labels,predictions)


def worker(run,jobfile):
    plan,_=validate(run);job=json.loads(jobfile.read_text());gpu=job['physical_gpu'];folder=jobfile.parent
    if job['parent_pid']!=os.getppid() or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):raise PermissionError('Worker must be launched by approved parent')
    if (folder/'status.json').exists():raise FileExistsError('Worker already started; no retry')
    ids=job['question_ids'];current=dict(question_id=None,turn=None);used=Counter();roles=Counter();tokens=Counter()
    st=dict(state='running',stage='cpu_input_checks',completed=0,total=len(ids),pid=os.getpid(),physical_gpu=gpu,started_at=stamp())
    started=time.monotonic();deadline=job['deadline_monotonic']
    def update(stage):
        st.update(stage=stage,current=current,attempts=dict(used),role_calls=dict(roles),tokens=dict(tokens),elapsed_seconds=time.monotonic()-started)
        status(folder/'status.json',st)
    def timeout(*_):raise TimeoutError('G5 operation/batch timeout; stop without retry')
    def interrupted(*_):raise InterruptedError('G5 stopped; preserve completed rows')
    old={s:signal.signal(s,h) for s,h in [(signal.SIGALRM,timeout),(signal.SIGTERM,interrupted),(signal.SIGINT,interrupted)]}
    def arm(op=False):
        n=int(deadline-time.monotonic())
        if n<=0:raise TimeoutError('G5 full-run deadline')
        signal.alarm(min(n,plan['config']['per_operation_seconds']) if op else n)
    try:
        arm();update('cpu_input_checks');corpus,qs,catalog,frozen,_=load_data(plan['config'])
        selected=[q for q in qs if q.question_id in set(ids)]
        if [q.question_id for q in selected]!=ids:raise IdentityError('Worker shard IDs/order mismatch')
        local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
        qwen_path,setr_path,_,setrfiles=QA.baseline.verify_assets(local,assets)
        if setrfiles!=plan['setr_files']:raise IdentityError('SetR files changed')
        device=read_snapshot((gpu,))[gpu]
        if device['uuid']!=job['device']['uuid'] or not is_idle(device,max_memory_mib=0):raise RuntimeError('GPU is no longer empty before loading')
        write(folder/'preload_gpu_check.json',device)
        with ExitStack() as stack:
            streams={n:stack.enter_context((folder/(n+'.jsonl')).open('x')) for n in ['predictions','traces','model_calls','retrieval_calls']}
            def emit(name,row):
                streams[name].write(json.dumps(row,ensure_ascii=False)+'\n');streams[name].flush()
                if name=='predictions':os.fsync(streams[name].fileno())
            encoder=None
            def sink(row):
                roles[row['role']]+=1;tokens['input']+=row.get('input_tokens',0);tokens['output']+=row.get('output_tokens',0)
                emit('model_calls',dict(**current,physical_gpu=gpu,**row,
                    peak_reserved_bytes=encoder._torch.cuda.max_memory_reserved('cuda:0')))
                st['peak_allocated_bytes']=max(st.get('peak_allocated_bytes',0),row.get('peak_allocated_bytes',0))
                st['peak_reserved_bytes']=encoder._torch.cuda.max_memory_reserved('cuda:0')
            class Backend(TransformersChatBackend):
                def generate(self,messages,*,role,config):
                    if used['generations']>=len(ids)*89:raise RuntimeError('Generation attempt budget exceeded')
                    used['generations']+=1;arm(True)
                    try:return super().generate(messages,role=role,config=config)
                    finally:arm()
            class Retriever(DenseRetriever):
                def retrieve(self,query,turn):
                    if used['retrievals']>=len(ids)*4:raise RuntimeError('Retrieval call budget exceeded')
                    used['retrievals']+=1;current['turn']=turn;arm(True);tick=time.monotonic()
                    emit('retrieval_calls',dict(**current,event='attempt',query=query))
                    result=super().retrieve(query,turn)
                    emit('retrieval_calls',dict(**current,event='returned',query=query,hits=[asdict(r) for r in result],elapsed_seconds=time.monotonic()-tick))
                    arm();return result
            update('load_models')
            encoder=BgeM3Encoder.from_local(Path(plan['models']['bge']),expected_revision=plan['models']['bge_revision'],
                device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
            index=DenseIndex.load(ROOT/plan['config']['index'],tuple(corpus.values()),encoder.spec)
            retriever=Retriever(index,encoder,top_k=20)
            setr=Backend.from_local(setr_path,asset_id='setr_round3_epoch1',model_type='llama',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            qwen=Backend.from_local(qwen_path,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            budgets={k:GenerationConfig(**v) for k,v in plan['budgets'].items()}
            r=QA.baseline.task.McqRoles(qwen,{k:v for k,v in budgets.items() if k!='setr'},citation_id_mode='call_local',document_order_mode='per_turn')
            ports,pipeline=QA.baseline.assemble_pipeline(frozen,ModelPorts(retriever,SetRSelector(setr,budgets['setr']),r),corpus,catalog)
            ports.extractor_mode='document_wise';cache={};lasttrace=[];load_seconds=time.monotonic()-started
            write(folder/'environment.json',dict(physical_gpu=gpu,models=plan['models'],budgets=plan['budgets'],load_and_checks_seconds=load_seconds,
                torch=encoder._torch.__version__,transformers=__import__('transformers').__version__,extractor_mode='document_wise',judge_lora=None))
            def trace_sink(t):
                B.transition_check(t);lasttrace.append(t)
                QA.baseline.save_trace(t,corpus,cache,streams['traces'])
            update('models_ready')
            for q in selected:
                if (run/'STOP').exists():raise InterruptedError('Parent STOP flag')
                current.update(question_id=q.question_id,turn=None);lasttrace.clear();tick=time.monotonic();update('question_begin')
                sample_error=None;state=None
                try:state=pipeline(q.question_id,q.question,LoopConfig(**frozen['loop']),ports,trace_sink=trace_sink)
                except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError,NotImplementedError) as exc:
                    sample_error=dict(type=type(exc).__name__,message=str(exc))
                answer=state.final_answer if state is not None else None
                row=dict(question_id=q.question_id,question=q.question,answer=answer,stop_reason=state.stop_reason if state else 'sample_processing_error',
                    turns=len(state.traces) if state else len(lasttrace),final_evidence=[asdict(e) for e in state.memory.view()] if state else None,
                    document_selection_history=state.document_selection_history if state else [],sample_error=sample_error,
                    elapsed_seconds=time.monotonic()-tick,mode='real_model_benchmark_baseline',extractor_mode='document_wise',gpu_used=True)
                emit('predictions',row);st['completed']+=1;update('question_done')
                print('[question]',stamp(),st['completed'],'/',len(ids),q.question_id,round(row['elapsed_seconds'],2),'s',row['turns'],row['stop_reason'],flush=True)
        st.update(state='completed',finished_at=stamp());update('finished')
    except BaseException as exc:
        st.update(state='failed',error_type=type(exc).__name__,error=str(exc));update('stopped_no_retry');raise
    finally:
        signal.alarm(0)
        for s,h in old.items():signal.signal(s,h)


def launch_jobs(run,plan,parts,phase,deadline,locks):
    """Reuse existing parent child-stop/wait helpers; only kill children we create."""
    children=[]
    with ExitStack() as stack:
        for gpu,ids,device in parts:
            folder=run/'batches'/(phase+'_gpu'+str(gpu)+'_'+str(time.time_ns()));folder.mkdir(parents=True)
            job=dict(question_ids=ids,physical_gpu=gpu,device=device,parent_pid=os.getpid(),deadline_monotonic=deadline)
            write(folder/'job.json',job)
            log=stack.enter_context((folder/'run.log').open('x'))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
            children.append(subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--run',str(run),'--worker',str(folder/'job.json')],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT))
        def progress():
            found,_=completed_rows(run,plan['question_ids'])
            workers={str(c.pid):dict(pid=c.pid,exit_code=c.poll()) for c in children}
            status(run/'status.json',dict(state='running',stage=phase,completed=len(found),total=721,
                parent_pid=os.getpid(),workers=workers))
        print('[launch]',stamp(),phase,[(g,len(i)) for g,i,_ in parts],'worker_pids',[c.pid for c in children],flush=True)
        try:D.wait_children(children,deadline=deadline,progress=progress)
        except BaseException:
            D.stop_children(children);raise


def reserve(preference):
    # Busy cards are waited for, never treated as failed GPU operations/retried jobs.
    limit=time.monotonic()+12*3600
    while True:
        snapshot=read_snapshot(tuple(preference))
        print('[idle]',stamp(),snapshot,flush=True)
        if any(is_idle(v,max_memory_mib=0) for v in snapshot.values()):
            return C.reserve_idle(reader=lambda _:read_snapshot(tuple(preference)))
        if time.monotonic()>=limit:raise TimeoutError('Idle wait exceeded12h')
        time.sleep(30)


def parent(run,resume=False):
    plan,a=validate(run);cfg=plan['config'];locks=[];started=time.monotonic();deadline=started+cfg['hard_limit_seconds']
    if (run/'status.json').exists() and not resume:raise FileExistsError('Use explicit resume; never automatically rerun')
    lock=(run/'run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    def stop(*_):raise InterruptedError('Parent interrupted; retain checkpoints')
    previous={s:signal.signal(s,stop) for s in [signal.SIGTERM,signal.SIGINT]}
    try:
        (run/'batches').mkdir(exist_ok=True)
        found,_=completed_rows(run,plan['question_ids'])
        smoke_pending=[i for i in plan['smoke_ids'] if i not in found]
        if smoke_pending:
            gpu,handle,checks=reserve([1,0]);locks.append(handle)
            write(run/('smoke_launch_'+str(time.time_ns())+'.json'),dict(parent_pid=os.getpid(),gpu=gpu,checks=checks,at=stamp()))
            launch_jobs(run,plan,[(gpu,smoke_pending,checks['second'][gpu])],'smoke',deadline,locks)
            handle.close();locks.remove(handle)
        found,owners=completed_rows(run,plan['question_ids'])
        smoke=[found[i] for i in plan['smoke_ids']]
        paths={owners[i] for i in plan['smoke_ids']};document_calls=0;multi_doc=False;rolecounts=Counter()
        for folder in paths:
            for t in rows(ROOT/folder/'traces.jsonl'):
                if t['question_id'] not in plan['smoke_ids']:continue
                info=B.transition_check(t);document_calls+=info['calls'];multi_doc|=info['documents']>=2
            for c in rows(ROOT/folder/'model_calls.jsonl'):
                if c['question_id'] in plan['smoke_ids']:rolecounts[c['role']]+=1
        valid=sum(bool(r['answer']) and r['answer']['answer'] in 'ABCDE' for r in smoke)
        smoke_score=score(run,plan,smoke)
        elapsed=sum(r['elapsed_seconds'] for r in smoke);mean_seconds=elapsed/5
        timing=dict(passed=bool(valid and multi_doc and all(rolecounts[r]>0 for r in ['setr','extractor','judge','reasoner'])),
            questions=5,score=smoke_score,valid=valid,question_seconds=[r['elapsed_seconds'] for r in smoke],
            mean_qa_seconds=mean_seconds,mean_turns=sum(r['turns'] for r in smoke)/5,document_calls=document_calls,
            role_calls=dict(rolecounts),single_gpu_linear_hours=mean_seconds*721/3600,dual_gpu_ideal_hours=mean_seconds*721/7200,
            caveat='First5 engineering Smoke, not representative random sample; ideal dual excludes imbalance/load/long-tail. No early cutoff.',
            smoke_predictions_reused=True,checked_at=stamp())
        if not (run/'smoke_evaluation.json').exists():write(run/'smoke_evaluation.json',timing)
        print('[SMOKE]',json.dumps(timing,ensure_ascii=False),flush=True)
        if not timing['passed']:raise RuntimeError('Smoke B chain gate failed; no automatic Full')
        if os.environ.get('G5_STOP_AFTER_SMOKE')=='1':
            status(run/'status.json',dict(state='paused_after_smoke_by_user_environment',completed=len(found),total=721));return
        pending=[i for i in plan['question_ids'] if i not in found]
        if pending:
            gpu,handle,check=reserve([1,0]);locks.append(handle);gpus=[(gpu,check['second'][gpu])]
            other=1-gpu;snap=read_snapshot((other,))[other]
            if is_idle(snap,max_memory_mib=0):
                # GPU0 is used only on the same strict zero-occupancy policy.
                second,h2,c2=C.reserve_idle(reader=lambda _:read_snapshot((other,)))
                locks.append(h2);gpus.append((second,c2['second'][second]))
            parts=[(g,pending[j::len(gpus)],dev) for j,(g,dev) in enumerate(gpus)]
            launch_jobs(run,plan,parts,'full',deadline,locks)
        validate(run)
        final,owners=completed_rows(run,plan['question_ids'])
        merged=QA.baseline.merge_predictions(tuple(type('QuestionID',(),dict(question_id=q))() for q in plan['question_ids']),
            [[final[q] for q in plan['question_ids']]])
        write_rows(run/'predictions.jsonl',merged)
        # Consolidated traces are final-trajectory only; partial attempts remain in batches.
        with (run/'traces.jsonl').open('x') as f:
            for folder in sorted(set(owners.values())):
                for t in rows(ROOT/folder/'traces.jsonl'):
                    if owners.get(t['question_id'])==folder:f.write(json.dumps(t,ensure_ascii=False)+'\n')
        write(run/'evaluation.json',score(run,plan,merged))
        write(run/'final_owners.json',owners)
        status(run/'status.json',dict(state='completed',stage='finished',completed=721,total=721,parent_pid=os.getpid(),elapsed_seconds=time.monotonic()-started))
        print('[FULL COMPLETED]',json.dumps(json.loads((run/'evaluation.json').read_text())['counts']),flush=True)
    except BaseException as exc:
        found,_=completed_rows(run,plan['question_ids'])
        status(run/'status.json',dict(state='failed',completed=len(found),total=721,error_type=type(exc).__name__,error=str(exc),resume_available=True))
        raise
    finally:
        for s,h in previous.items():signal.signal(s,h)
        for h in reversed(locks):h.close()
        # An explicit user resume command must issue a new approval receipt after critical failure.
        a.update(approved=False,closed=True,closed_at=stamp());(run/'gpu_approval.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
        subprocess.run([sys.executable,'-B',str(ROOT/'experiments/03_benchmark/common/g5_three_report.py'),'--run',str(run)],cwd=ROOT,check=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--run',type=Path)
    p.add_argument('--execute',action='store_true');p.add_argument('--worker',type=Path);p.add_argument('--resume',action='store_true')
    p.add_argument('--renew-same-scope-approval',action='store_true',help='Only when user explicitly requests a manual same-scope resume after reviewing failure')
    args=p.parse_args()
    if args.prepare:prepare()
    elif args.run:
        run=args.run.resolve()
        if not run.is_relative_to(ROOT/'artifacts/runs/03_benchmark/tempomed'):p.error('Independent TempoMed run required')
        if args.worker:worker(run,args.worker.resolve())
        elif args.execute:
            if args.renew_same_scope_approval:
                if not args.resume:p.error('Approval renewal only for explicit manual resume')
                a=json.loads((run/'gpu_approval.json').read_text());a.update(approved=True,closed=False,renewed_at=stamp(),manual_resume=True)
                (run/'gpu_approval.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
            parent(run,args.resume)
        else:p.error('--execute or --worker required')
    else:p.error('--prepare or --run required')
