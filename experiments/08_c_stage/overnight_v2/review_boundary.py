"""Finish only E2, then replay the exact seven historical 27B inputs with 35B and park."""
import os
import signal
import select
import sys
import time
import traceback
import subprocess
from pathlib import Path
import fcntl

import oom_queue as policy
import launch_queue as q

ROOT = q.RUN / 'e2_review_boundary'
ARMS = ['Compact','Full','C3a']
OLD_JOB = policy.job('extract','8B','8B',ARMS+['C3b','C3c'],'strict',False)

def matched():
    ev={e['task_id']:e for e in q.EV}
    rows=[]
    for r in q.readl(q.OLD/'semantic_outputs.jsonl'):
        if r['model']!='27B':continue
        arm=r['arm'].split('_')[0]
        e=ev[r['key']]
        msgs=q.extraction(e,arm)
        assert msgs==r['messages'] and q.digest(msgs)==r['messages_sha256']
        rows.append(dict(arm=arm,key=r['key'],message_hash=q.digest(msgs)))
    assert len(rows)==len({(r['arm'],r['key']) for r in rows})==7
    assert len({r['key'] for r in rows})==4
    targets={ev[r['key']]['question'] for r in rows}
    assert {r['dev_id'] for r in q.readl(q.OLD/'supplied/question_ledger.jsonl') if r['question'] in targets}=={'healthcontradict:105','medevidence:77'}
    return rows

def verified():
    assert q.load(ROOT/'plan.json')['pairs']==matched()
    assert q.load(ROOT/'plan.json')['policy_sha']==q.sha(__file__)
    for p,h in q.load(q.RUN/'manifest.json')['code'].items():
        assert q.sha(p)==h

def transfer_control():
    s=q.load(q.RUN/'status.json')
    assert s['stage']==OLD_JOB
    parent=s['pid']; guard=q.load(policy.POLICY/'armed.json')['pid']
    def get(pid,script):
        fd=os.pidfd_open(pid)
        args=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
        assert Path(f'/proc/{pid}/cwd').resolve()==q.ROOT
        assert any(Path(a).resolve()==q.HERE/script for a in args)
        return fd,args
    pf,_=get(parent,'launch_queue.py')
    gf,_=get(guard,'oom_queue.py')
    child,=map(int,Path(f'/proc/{parent}/task/{parent}/children').read_text().split())
    cf,args=get(child,'engine.py')
    assert args[-8:-3]==['extract','8B','Compact,Full,C3a,C3b,C3c','strict','0']
    # Freeze only the old dispatcher. The original inference child keeps its GPU and current item.
    signal.pidfd_send_signal(pf,signal.SIGSTOP)
    try:
        signal.pidfd_send_signal(gf,signal.SIGTERM)
        q.save(ROOT/'active.json',dict(supervisor=os.getpid(),retired_scheduler=parent,ongoing_worker=child,
              allowed_after_current='E2 only, then 7 matched 35B calls',armed=time.time()))
        poll=select.poll();poll.register(cf,select.POLLIN)
        last=q.cp('8B','C3a',q.EV[-1]['task_id'])
        while not last.exists():
            if poll.poll(500):break
        if not last.exists():
            text=policy.tail_from(0).rsplit(' WAIT '+OLD_JOB+' idle_seconds ',1)[-1]
            failure=policy.decode_failure(text,OLD_JOB)
            if not failure:raise RuntimeError('Adopted worker stopped unexpectedly; see run.log')
            policy.record_failure(failure,time.time())
        if not poll.poll(0):signal.pidfd_send_signal(cf,signal.SIGTERM)
        if not poll.poll(60000):raise RuntimeError('Worker has not released its device')
    finally:
        signal.pidfd_send_signal(pf,signal.SIGTERM)
        signal.pidfd_send_signal(pf,signal.SIGCONT)

def pilot(gpu,uuid):
    verified()
    import engine
    tasks={e['task_id']:e for e in q.EV}
    engine.RUN=ROOT/'pilot35'
    model=engine.Engine('35B',gpu,uuid)
    def timeout(*args):raise TimeoutError('Single call exceeded 600s')
    signal.signal(signal.SIGALRM,timeout)
    for i,r in enumerate(matched(),1):
        e=tasks[r['key']];v=r['arm']
        out=model.call(engine.cp('35B',v,r['key']),q.extraction(e,v),'semantic',lambda raw:q.assess(raw,e,v))
        q.save(q.RUN/'status.json',dict(stage='pilot35_matched',done=i,total=7,variant=v,physical_gpu=gpu))
        q.log('pilot35_progress',done=i,total=7,arm=v,strict=out['validation']['strict'])

def finish():
    checks={}
    for v in ARMS:
        paths=[q.cp('8B',v,e['task_id']) for e in q.EV]
        if not all(p.exists() for p in paths):
            if not policy.phase('extract','8B',[v]):continue
        checks[v]=[policy.phase('judge','4B',[v],'.80',sem='8B')]
        paired=policy.phase('pair','8B',[v],'.80',True)
        checks[v].extend([paired, paired and policy.phase('judge','4B',[v],'.80',True,'8B')])
    q.snapshot();q.export()
    q.save(ROOT/'e2_receipt.json',dict(arms=checks,all_complete=len(checks)==3 and all(all(val) for val in checks.values())))
    ready=q.RUN/'35b_ready.json'
    while not ready.exists():
        if subprocess.run(['tmux','has-session','-t','mcr_c35_download_1208'],capture_output=True).returncode:
            raise RuntimeError('35B download stopped before verification')
        q.save(q.RUN/'status.json',dict(stage='waiting_for_verified_35B'))
        time.sleep(30)
    spec=q.MODELS['35B']; receipt=q.load(ready)
    assert receipt['revision']==spec['revision'] and Path(receipt['path'])==Path(spec['path'])
    assert len(receipt['weights_sha256'])==14
    policy.cooldown()
    lock,gpu=q.acquire(q.RUN,q.BASE,'pilot35_matched',300,30,0)
    try:
        offset=(q.RUN/'run.log').stat().st_size
        q.save(q.RUN/'status.json',dict(stage='pilot35_matched',done=0,total=7,physical_gpu=gpu['index']))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu['index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2')
        cmd=[q.MODELS['8B']['python'],'-Bu',__file__,'pilot',str(gpu['index']),gpu['uuid']]
        rc=subprocess.run(cmd,env=env,pass_fds=(lock.fileno(),)).returncode
    finally:lock.close()
    if rc and not any(policy.OOM.match(line) for line in policy.tail_from(offset).splitlines()):
        raise RuntimeError(f'35B pilot failed: {rc}')
    q.save(q.RUN/'status.json',dict(stage='paused_after_e2_pilot',pilot='skipped_oom' if rc else 'complete',E3=False,E4=False))

if __name__=='__main__':
    if sys.argv[1]=='prepare':
        assert not (ROOT/'plan.json').exists()
        q.save(ROOT/'plan.json',dict(pairs=matched(),policy_sha=q.sha(__file__),allow_e3=False,allow_e4=False,max_new_35b_calls=7))
    elif sys.argv[1]=='pilot':pilot(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='handoff':
        verified()
        with (ROOT/'lock').open('a+') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            transfer_control()
            with (q.RUN/'queue.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                try:finish()
                except Exception as e:
                    q.save(q.RUN/'status.json',dict(stage='stopped',error=repr(e),traceback=traceback.format_exc()))
                    raise
