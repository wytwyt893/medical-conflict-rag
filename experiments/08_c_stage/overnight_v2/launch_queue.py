"""Durable stage orchestration. Only the inference subprocess sees CUDA."""
from evaluate import *
from diagnostics import export
from run import verify,acquire
from contextlib import contextmanager
import subprocess,traceback

def phase(stage,model,variants,gate='strict',relations=False,semantic=None):
    sem=semantic or model
    job='__'.join([stage,model,sem,','.join(variants),gate,str(int(relations))])
    done=RUN/'stages'/(job+'.json')
    if done.exists():return
    if model=='35B' and not (RUN/'35b_ready.json').exists():raise RuntimeError('35B deployment not ready')
    if (RUN/'system_failures'/f'{model}.json').exists():raise RuntimeError('Previous system failure for '+model)
    lock,s=acquire(RUN,BASE,job,300,30,0)
    try:
        cmd=[MODELS['4B' if model=='4B' else '8B']['python'],'-Bu',str(HERE/'engine.py'),stage,model,','.join(variants),gate,str(int(relations)),str(s['index']),s['uuid']]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(s['index']),C_SEM_MODEL=sem,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        save(RUN/'status.json',dict(stage=job,physical_gpu=s['index'],pid=os.getpid(),started=time.time()))
        t=time.monotonic()
        p=subprocess.Popen(cmd,env=env,pass_fds=(lock.fileno(),));rc=p.wait()
        if rc:
            save(RUN/'system_failures'/f'{model}.json',dict(job=job,returncode=rc));raise RuntimeError(f'{model} system failure {rc}')
        save(done,dict(job=job,worker_pid=p.pid,wall_seconds=time.monotonic()-t))
    finally:lock.close()
    snapshot();export()

def verify_local():
    for m in ['4B','8B']:
        for n,st in MODELS[m]['file_stats'].items():
            p=Path(MODELS[m]['path'])/n;s=p.stat()
            if [s.st_size,s.st_mtime_ns,s.st_ino]!=st and sha(p)!=MODELS[m]['files_sha256'][n]:raise RuntimeError('Changed asset '+n)
    for n,h in A3['sha256'].items():
        if sha(Path(A3['path'])/n)!=h:raise RuntimeError('Changed A3B asset '+n)
def main():
    lock=(RUN/'queue.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (RUN/'closed.json').exists()
    verify(OLD);verify_local()
    for p,h in load(RUN/'manifest.json')['code'].items():assert sha(p)==h
    save(RUN/'queue_identity.json',dict(pid=os.getpid(),started=time.time()))
    models=[]
    def bigstage(m):
        try:phase('extract',m,ORIG);models.append(m)
        except RuntimeError as e:
            if not (RUN/'system_failures'/f'{m}.json').exists():raise
            log('big_model_unavailable',model=m,error=str(e))
    bigstage('30B')
    if (RUN/'35b_ready.json').exists():bigstage('35B')
    phase('extract','8B',['Compact','Full']+ORIG)
    for v in ['Compact','Full','C3a']:
        phase('judge','4B',[v],'.80',semantic='8B')
        phase('pair','8B',[v],'.80',True)
        phase('judge','4B',[v],'.80',True,semantic='8B')
    if '35B' not in models and not (RUN/'system_failures/35B.json').exists():
        while not (RUN/'35b_ready.json').exists():
            if subprocess.run(['tmux','has-session','-t','mcr_c35_download_1208'],capture_output=True).returncode:
                log('deployment_failed',model='35B');break
            save(RUN/'status.json',dict(stage='waiting_for_verified_35B'));time.sleep(30)
        if (RUN/'35b_ready.json').exists():bigstage('35B')
    if not models:raise RuntimeError('No usable large model; E3/E4 unavailable')
    best=big_winner(models)
    phase('extract',best,['Full'])
    phase('judge','4B',['C3b','C3c'],'.80',semantic='8B')
    v=interface_winner(best);gates=['.60','.70','.75','.80','.85','.90','core']
    relaxed=[]
    for m in ['8B',best]:
        for gate in gates:
            relaxed.append(extract_metrics(m,v,gate))
            phase('judge','4B',[v],gate,semantic=m)
    save(RUN/'threshold_metrics.json',relaxed)
    if any(x['usable']<x['n'] for x in relaxed):
        options=enum_plan(best,v)
        if options:
            for m in ['8B',best]:
                phase('extract',m,[v+'-enum'])
                phase('judge','4B',[v+'-enum'],'.80',semantic=m)
        else:log('no_applicable_enum_change',reason='No observed dev errors in eligible categorical fields')
    snapshot();save(RUN/'closed.json',dict(completed=time.time(),large_models=models,selected_model=best,selected_interface=v))
    save(RUN/'status.json',dict(stage='finished',large_model_count=len(models)))
if __name__=='__main__':
    try:main()
    except Exception as e:
        save(RUN/'status.json',dict(stage='stopped',error=repr(e),traceback=traceback.format_exc()));raise
