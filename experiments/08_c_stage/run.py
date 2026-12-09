"""Authorized C1/C2/C3 overnight queue; one idle GPU, durable per-call commits."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from protocol import ROOT, digest, judge_messages, semantic_messages, check_judge, check_semantic
from prepare import RUN, HERE, load, readl, sha, save, writel

def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def append(p, row):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())

def status(run, stage, **extra):
    save(run/'status.json',dict(stage=stage,updated_at=now(),pid=os.getpid(),**extra))

def verify(run):
    m=load(run/'manifest.json')
    if not load(run/'cpu_acceptance.json')['passed']:raise RuntimeError('CPU gate failed')
    for p,h in m['immutable_hashes'].items():
        if sha(Path(p))!=h:raise RuntimeError('Frozen identity changed: '+p)
    c=load(run/'config.json')
    if not c['approved']:raise RuntimeError('No authorization')
    return c,sha(run/'manifest.json')

def gpu_snapshots():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu',
           '--format=csv,noheader,nounits'],text=True,timeout=10)
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory',
           '--format=csv,noheader,nounits'],text=True,timeout=10)
    result=[]
    for line in out.splitlines():
        i,u,n,used,total,util=[s.strip() for s in line.split(',')]
        result.append(dict(index=int(i),uuid=u,name=n,used_mib=int(used),total_mib=int(total),
            utilization=int(util),processes=[p for p in procs.splitlines() if p.startswith(u)],time=now()))
    return result

def idle(s,c):
    return (s['index'] in c['physical_candidates'] and 'A100' in s['name'] and
            s['total_mib']>=c['min_total_memory_mib'] and not s['processes'] and
            s['used_mib']<=c['memory_threshold_mib'] and s['utilization']<=c['utilization_threshold'])

def acquire(run,c,phase,idle_seconds,poll_seconds,memory_threshold):
    rule=dict(c['gpu'],idle_seconds=idle_seconds,poll_seconds=poll_seconds,memory_threshold_mib=memory_threshold)
    since={}; lockdir=ROOT/rule['lock_directory'];lockdir.mkdir(parents=True,exist_ok=True)
    while True:
        snapshots=gpu_snapshots(); stamp=time.monotonic()
        append(run/'resource_usage.jsonl',dict(phase=phase,stage='waiting',snapshots=snapshots))
        for s in snapshots:
            i=s['index']
            if not idle(s,rule):since.pop(i,None);continue
            since.setdefault(i,stamp)
            if stamp-since[i]<idle_seconds:continue
            lock=(lockdir/f'gpu{i}.lock').open('a+')
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();since.pop(i,None);continue
            check=next(x for x in gpu_snapshots() if x['index']==i)
            if idle(check,rule) and check['uuid']==s['uuid']:
                append(run/'resource_usage.jsonl',dict(stage='acquired',phase=phase,check=check,idle_seconds=stamp-since[i]))
                return lock,check
            lock.close();since.pop(i,None)
        durations={str(i):round(stamp-t) for i,t in since.items()}
        status(run,'waiting_gpu',phase=phase,gpu=snapshots,idle_seconds=durations,
               waiting_reason='Need continuous 5 minutes idle and shared lock; other jobs are never interrupted')
        print(now(),'WAIT',phase,'idle_seconds',durations,flush=True)
        time.sleep(poll_seconds)

def record_path(run,arm,kind,key):
    return run/'arms'/arm/('per_evidence' if kind=='semantic' else 'per_state')/(digest(key)+'.json')

def receipt(path, identity, message_hash):
    r=load(path);h=r.pop('record_sha256')
    if digest(r)!=h or r['run_identity']!=identity or r['messages_sha256']!=message_hash:
        raise RuntimeError('Invalid resume receipt: '+str(path))
    return r

def blocked(run,arm):return (run/'arms'/arm/'smoke_failed.json').exists()

def tasks(run,kind,arms,phase):
    c=load(run/'config.json'); rows=readl(run/'runtime_inputs.jsonl')
    if phase=='smoke':rows=[r for r in rows if r['state_id'] in c['smoke_state_ids']]
    links=load(run/'state_evidence_links.json')
    evs={e['task_id']:e for e in readl(run/'evidence_tasks.jsonl')}
    used={k for r in rows for k in links[r['state_id']]}
    for arm in arms:
        if blocked(run,arm):continue
        variant=arm.split('_')[0]
        if kind=='semantic':
            for key,e in evs.items():
                if key in used:
                    yield dict(arm=arm,kind=kind,key=key,task=e,messages=semantic_messages(e['question'],e['evidence'],variant))
        else:
            for row in rows:
                structures=[];errors=[]
                if arm.startswith('C3'):
                    for key in links[row['state_id']]:
                        p=record_path(run,arm,'semantic',key)
                        if not p.exists():raise RuntimeError('Missing semantic dependency '+str(p))
                        sem=load(p);h=sem.pop('record_sha256')
                        if digest(sem)!=h:raise RuntimeError('Semantic receipt changed')
                        expected=semantic_messages(evs[key]['question'],evs[key]['evidence'],variant)
                        if sem['messages_sha256']!=digest(expected) or sem['run_identity']!=sha(run/'manifest.json'):
                            raise RuntimeError('Semantic identity mismatch')
                        if not sem['validation']['valid']:
                            errors.append(dict(evidence_task=key,errors=sem['validation']['errors']))
                        structures.append(dict(evidence_id=evs[key]['evidence']['evidence_id'],
                           document_id=evs[key]['evidence']['document_id'],claims=sem['validation']['claims']))
                yield dict(arm=arm,kind=kind,key=row['state_id'],task=row,
                           messages=judge_messages(row,arm,structures if arm.startswith('C3') else None),
                           upstream_errors=errors)

def mark_smoke_failure(run,task,check):
    p=run/'arms'/task['arm']/'smoke_failed.json'
    if not p.exists():save(p,dict(time=now(),task=task['key'],kind=task['kind'],errors=check['errors'],
        policy='Arm stopped; no automatic prompt modification or full run; other independent arms may continue'))

def worker(a):
    run=a.run;c,identity=verify(run)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(a.gpu)
    m=c['models'][a.model]
    for n,st in m['file_stats'].items():
        cur=(Path(m['path'])/n).stat()
        if [cur.st_size,cur.st_mtime_ns,cur.st_ino]!=st:raise RuntimeError('Model stat changed after SHA verification')
    work=list(tasks(run,a.kind,a.arms.split(','),a.phase))
    pending=[]
    for t in work:
        p=record_path(run,t['arm'],t['kind'],t['key'])
        if p.exists():receipt(p,identity,digest(t['messages']))
        else:pending.append(t)
    if not pending:
        print('NO_PENDING_TASKS',a.phase,a.kind,a.arms,flush=True);return
    # Uncommitted inflight calls never silently re-run after a crash.
    for t in pending:
        started=record_path(run,t['arm'],t['kind'],t['key']).with_suffix('.started.json')
        if started.exists():raise RuntimeError('Uncommitted inflight call needs explicit review: '+str(started))
    before=next(x for x in gpu_snapshots() if x['index']==a.gpu)
    if not idle(before,c['gpu']) or before['uuid']!=a.uuid:raise RuntimeError('GPU no longer safely idle')
    import torch
    import transformers
    torch.manual_seed(c['seed'])
    if torch.cuda.device_count()!=1:raise RuntimeError('Visible GPU identity failure')
    actual=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    if actual!=a.uuid.lower().removeprefix('gpu-'):raise RuntimeError('CUDA UUID mismatch')
    t0=time.monotonic()
    stagefile=run/'workers'/a.worker_id
    stagefile.mkdir(parents=True,exist_ok=True)
    save(stagefile/'environment.json',dict(model=a.model,physical_gpu=a.gpu,uuid=a.uuid,
         torch=torch.__version__,transformers=transformers.__version__,python=sys.version,started_at=now(),pid=os.getpid()))
    tok=transformers.AutoTokenizer.from_pretrained(m['path'],local_files_only=True,trust_remote_code=False)
    config=transformers.AutoConfig.from_pretrained(m['path'],local_files_only=True,trust_remote_code=False)
    model_cls=getattr(transformers,config.architectures[0])
    status(stagefile,'loading_model',model=a.model)
    model=model_cls.from_pretrained(m['path'],local_files_only=True,trust_remote_code=False,
          torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    save(stagefile/'generation_config.json',model.generation_config.to_dict())
    load_seconds=time.monotonic()-t0
    def alarm(*_):raise TimeoutError('Model call exceeded fixed timeout')
    signal.signal(signal.SIGALRM,alarm)
    eos=model.generation_config.eos_token_id
    stopids=set(eos if isinstance(eos,list) else [eos])-{None}
    if tok.eos_token_id is not None:stopids.add(tok.eos_token_id)
    if not stopids:raise RuntimeError('Missing EOS configuration')
    for t in pending:
        if blocked(run,t['arm']):continue
        p=record_path(run,t['arm'],t['kind'],t['key'])
        budget=c[t['kind']]
        prompt=tok.apply_chat_template(t['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=tok.encode(prompt,add_special_tokens=False)
        raw=None; seconds=0;newids=[];peak=reserved=0;generated_call=False
        record=dict(arm=t['arm'],kind=t['kind'],key=t['key'],phase=a.phase,model=a.model,
           run_identity=identity,messages_sha256=digest(t['messages']),messages=t['messages'],input_tokens=len(ids),
           budget=budget,cache_key=digest(dict(model=m['repo'],revision=m['revision'],schema_version=t['arm'].split('_')[0],
               prompt_hash=digest(t['messages'][0]),decoding_config=c['generation'],
               question_hash=digest(t['task'].get('question',t['task'].get('input',{}).get('ORIGINAL QUESTION'))),
               evidence_text_hash=digest(t['task'].get('evidence',t['task'].get('input',{}))))),
           physical_gpu=a.gpu,worker=a.worker_id,started_at=now())
        if t.get('upstream_errors'):
            check=dict(valid=False,parsed=None,errors=[dict(stage='upstream_semantic',details=t['upstream_errors'])])
        elif len(ids)>budget['input_limit'] or len(ids)+budget['max_new_tokens']>min(budget['context_limit'],m['native_context']):
            check=dict(valid=False,parsed=None,errors=['input_over_budget_no_truncation'])
        else:
            started=p.with_suffix('.started.json')
            save(started,dict(key=t['key'],messages_sha256=record['messages_sha256'],run_identity=identity,started_at=now()))
            inp=torch.tensor([ids],dtype=torch.long,device='cuda:0');mask=torch.ones_like(inp)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
            status(stagefile,a.phase,arm=t['arm'],key=t['key'],model=a.model,completed_at=now())
            signal.alarm(c['budgets']['call_timeout_seconds'])
            try:
                with torch.inference_mode():
                    out=model.generate(input_ids=inp,attention_mask=mask,do_sample=False,num_beams=1,
                        max_new_tokens=budget['max_new_tokens'],use_cache=True,eos_token_id=sorted(stopids),
                        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                        temperature=None,top_p=None,top_k=None)
                torch.cuda.synchronize()
            finally:signal.alarm(0)
            seconds=time.monotonic()-start;newids=out[0,len(ids):].tolist()
            raw=dict(text=tok.decode(newids,skip_special_tokens=True),
                     finish_reason='stop' if newids and newids[-1] in stopids else 'length')
            peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();generated_call=True
            del out,inp,mask
            check=(check_semantic(raw,t['task']['evidence'],t['arm'].split('_')[0]) if a.kind=='semantic' else check_judge(raw))
        record.update(raw=raw,output_tokens=len(newids),output_token_ids=newids,validation=check,
                      generated_call=generated_call,elapsed_seconds=seconds,peak_allocated_bytes=peak,
                      peak_reserved_bytes=reserved,completed_at=now())
        if p.exists():raise RuntimeError('Refuse overwrite '+str(p))
        save(p,dict(record,record_sha256=digest(record)))
        append(run/('semantic_outputs.jsonl' if a.kind=='semantic' else 'results.jsonl'),record)
        if not check['valid']:append(run/'errors.jsonl',dict(arm=t['arm'],key=t['key'],time=now(),errors=check['errors']))
        print(now(),'DONE',t['arm'],a.phase,t['key'],'valid',check['valid'],'tokens',len(ids),len(newids),'sec',round(seconds,2),flush=True)
        if a.phase=='smoke' and not check['valid']:mark_smoke_failure(run,t,check)
    status(stagefile,'complete',model=a.model,load_seconds=load_seconds,total_seconds=time.monotonic()-t0)

def queue(a):
    run=a.run;c,identity=verify(run)
    own=(run/'queue.lock').open('a+');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # The CLI can increase waiting conservatism, never relax the user's five-minute gate.
    if a.idle_seconds<300 or a.poll_seconds<1 or a.memory_threshold!=0:raise ValueError('Only strict idle (0MiB) and >=300s permitted')
    if (run/'critical_failure.json').exists():raise RuntimeError('Critical failure needs reviewed recovery; no automatic retry')
    save(run/'queue_identity.json',dict(pid=os.getpid(),started_at=now(),run_identity=identity,
         idle_seconds=a.idle_seconds,poll_seconds=a.poll_seconds,approved=True,
         scope='11 C-stage groups only; no training/retrieval/QA/other projects'))
    plan=[('smoke','judge','4B',['C1','C2'])]
    for m in ['4B','8B','27B']:plan.append(('smoke','semantic',m,[v+'_'+m for v in ['C3a','C3b','C3c']]))
    allc3=[g for g in c['groups'] if g.startswith('C3')]
    plan += [('smoke','judge','4B',allc3),('full','judge','4B',['C1','C2'])]
    for m in ['4B','8B','27B']:plan.append(('full','semantic',m,[v+'_'+m for v in ['C3a','C3b','C3c']]))
    plan.append(('full','judge','4B',allc3))
    active=sum(load(p).get('active_seconds',0) for p in (run/'stages').glob('*.json'))
    for no,(phase,kind,model,arms) in enumerate(plan):
        stage_id=f'{no:02d}_{phase}_{kind}_{model}';done=run/'stages'/f'{stage_id}.json'
        if done.exists():continue
        viable=[arm for arm in arms if not blocked(run,arm)]
        if not viable:
            save(done,dict(stage=stage_id,status='all_arms_blocked',active_seconds=0));continue
        if phase=='full':
            for arm in viable:
                gate=run/'arms'/arm/'smoke_passed.json'
                if not gate.exists():raise RuntimeError('Missing complete smoke gate: '+arm)
        if active>=c['budgets']['active_seconds']:
            status(run,'active_budget_reached',active_seconds=active);break
        lock,gpu=acquire(run,c,stage_id,a.idle_seconds,a.poll_seconds,a.memory_threshold)
        try:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu['index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            cmd=[c['models'][model]['python'],'-u',str(HERE/'run.py'),'worker','--run',str(run),
                 '--model',model,'--kind',kind,'--phase',phase,'--arms',','.join(viable),
                 '--gpu',str(gpu['index']),'--uuid',gpu['uuid'],'--worker-id',stage_id]
            status(run,'running',phase=stage_id,model=model,gpu=gpu,active_seconds=active)
            start=time.monotonic(); print(now(),'START',stage_id,'GPU',gpu['index'],flush=True)
            # Inherited lock remains held if the parent is unexpectedly disconnected/killed.
            p=subprocess.Popen(cmd,env=env,pass_fds=(lock.fileno(),))
            save(run/'current_worker.json',dict(pid=p.pid,stage=stage_id,command=cmd,gpu=gpu))
            try:rc=p.wait(timeout=c['budgets']['active_seconds']-active)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                raise TimeoutError('Active run limit reached; only our own child was stopped')
            elapsed=time.monotonic()-start;active+=elapsed
            if rc!=0:raise RuntimeError(f'Worker {stage_id} stopped rc={rc}; no automatic retry')
            save(done,dict(stage=stage_id,status='completed',active_seconds=elapsed,finished_at=now()))
        finally:lock.close()
        if phase=='smoke':
            for arm in viable:
                if blocked(run,arm):continue
                if kind=='semantic':continue # must also pass downstream Judge smoke
                expected=list(tasks(run,'judge',[arm],'smoke'))
                assert len(expected)==len(c['smoke_state_ids'])
                for t in expected:
                    r=receipt(record_path(run,arm,'judge',t['key']),identity,digest(t['messages']))
                    assert r['validation']['valid']
                save(run/'arms'/arm/'smoke_passed.json',dict(passed=True,state_ids=c['smoke_state_ids'],
                     criterion='engineering only, not accuracy',time=now()))
        subprocess.run([sys.executable,str(HERE/'summarize.py'),'--run',str(run)],check=True)
    else:
        status(run,'finished',active_seconds=active,blocked_arms=[g for g in c['groups'] if blocked(run,g)])
    subprocess.run([sys.executable,str(HERE/'summarize.py'),'--run',str(run)],check=True)
    save(run/'closed.json',dict(time=now(),status=load(run/'status.json')['stage'],no_followup=True))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['queue','worker']);p.add_argument('--run',type=Path,default=RUN)
    p.add_argument('--model');p.add_argument('--kind',choices=['semantic','judge']);p.add_argument('--phase',choices=['smoke','full'])
    p.add_argument('--arms');p.add_argument('--gpu',type=int);p.add_argument('--uuid');p.add_argument('--worker-id')
    p.add_argument('--idle-seconds',type=int,default=300);p.add_argument('--poll-seconds',type=int,default=30)
    p.add_argument('--memory-threshold',type=int,default=0);a=p.parse_args()
    try:
        if a.mode=='worker':worker(a)
        else:queue(a)
    except BaseException as exc:
        if isinstance(exc,KeyboardInterrupt):raise
        detail=dict(time=now(),pid=os.getpid(),mode=a.mode,error=repr(exc),traceback=traceback.format_exc())
        append(a.run/'errors.jsonl',detail)
        if a.mode=='queue':
            save(a.run/'critical_failure.json',detail);status(a.run,'stopped_critical',error=repr(exc))
            subprocess.run([sys.executable,str(HERE/'summarize.py'),'--run',str(a.run)],check=False)
        raise

if __name__=='__main__':main()
