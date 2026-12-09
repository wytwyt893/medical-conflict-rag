"""OOM-only continuation policy for the frozen 1208 queue. No changes to inference."""
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import launch_queue as q

RUN = q.RUN
POLICY = RUN / 'oom_policy'
OOM = re.compile(r'^(?:(?:torch(?:\.cuda)?\.)?OutOfMemoryError:.*(?:CUDA|GPU)|RuntimeError: CUDA out of memory)', re.I)
COOLDOWN = 60


def job(op, model, sem, arms, gate, pair):
    return '__'.join((op, model, sem, ','.join(arms), gate, str(int(pair))))


def decode_failure(text, key):
    op, model, sem, names, gate, pair = key.split('__')
    arms = names.split(',')
    loaded = False
    arm = arms[0]
    error = None
    for line in text.splitlines():
        if OOM.match(line):
            error = line[:1000]
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get('model') != model:
            continue
        if event.get('event') == 'model_loaded':
            loaded = True
        if event.get('event') == 'progress' and event.get('stage') == op and event.get('arm') in arms:
            arm = event['arm']
            if event['done'] == event['total'] and arms.index(arm) + 1 < len(arms):
                arm = arms[arms.index(arm) + 1]
    if not error:
        return None
    return dict(job=key, model=model, arm=arm, during_load=not loaded, error=error)


def tail_from(offset):
    with (RUN/'run.log').open('rb') as f:
        f.seek(offset)
        return f.read().decode(errors='replace')


def record_failure(failure, stamp):
    op, model, sem, names, gate, pair = failure['job'].split('__')
    arms = names.split(',')
    arm = failure['arm']
    for previous in arms[:arms.index(arm)]:
        mark('done', job(op, model, sem, [previous], gate, int(pair)), {'source_job':failure['job']})
    key = job(op, model, sem, [arm], gate, int(pair))
    data = dict(failure, failed_at=stamp, resume_after=stamp + COOLDOWN)
    mark('oom', key, data)
    if failure['during_load']:
        mark('model_unavailable', model, data)
    q.log('oom_skipped', **data)
    return data


def mark(kind, key, data):
    p = POLICY/kind/(key+'.json')
    if not p.exists():
        q.save(p, data)


def cooldown():
    until = max((q.load(p)['resume_after'] for p in (POLICY/'oom').glob('*.json')), default=0)
    if until > time.time():
        q.save(RUN/'status.json',dict(stage='oom_cooldown',resume_after=until))
        time.sleep(max(0,until-time.time()))


def phase(op, model, arms, gate='strict', pair=False, sem=None):
    sem = sem or model
    def key(vs):
        return job(op, model, sem, vs, gate, pair)
    original = key(arms)
    if (RUN/'stages'/(original+'.json')).exists():
        return True
    failed = False
    pending = []
    for v in arms:
        name = key([v])+'.json'
        if (POLICY/'done'/name).exists() or (RUN/'stages'/name).exists():
            continue
        if (POLICY/'oom'/name).exists() or (POLICY/'model_unavailable'/(model+'.json')).exists():
            failed = True
            continue
        pending.append(v)
    while pending:
        cooldown()
        stage = key(pending)
        lock,gpu = q.acquire(RUN,q.BASE,stage,300,30,0)
        try:
            cmd=[q.MODELS['4B' if model=='4B' else '8B']['python'],'-Bu',str(q.HERE/'engine.py'),
                 op,model,','.join(pending),gate,str(int(pair)),str(gpu['index']),gpu['uuid']]
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu['index']), C_SEM_MODEL=sem, HF_HUB_OFFLINE='1',
                     TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
            q.save(RUN/'status.json',dict(stage=stage,physical_gpu=gpu['index'],pid=os.getpid(),started=time.time()))
            start=time.monotonic()
            offset=(RUN/'run.log').stat().st_size
            p=subprocess.run(cmd,env=env,pass_fds=(lock.fileno(),))
        finally:
            lock.close()
        if not p.returncode:
            for v in pending:
                mark('done',key([v]),{'source_job':stage})
            q.save(RUN/'stages'/(stage+'.json'),dict(job=stage,wall_seconds=time.monotonic()-start))
            break
        failure=decode_failure(tail_from(offset),stage)
        if not failure:
            raise RuntimeError(f'Worker {stage} exited {p.returncode}; see run.log')
        record_failure(failure,time.time())
        failed=True
        pending=[] if failure['during_load'] else pending[pending.index(failure['arm'])+1:]
        cooldown()
    q.snapshot()
    q.export()
    return not failed


def run_remaining():
    cooldown()
    models=[]
    def big(m):
        if phase('extract',m,q.ORIG):
            models.append(m)
    big('30B')
    if (RUN/'35b_ready.json').exists():
        big('35B')
    variants=['Compact','Full','C3a','C3b','C3c']
    phase('extract','8B',variants)
    def complete(model,v):
        return all(q.cp(model,v,e['task_id']).is_file() for e in q.EV)
    for v in ['Compact','Full','C3a']:
        if complete('8B',v):
            phase('judge','4B',[v],'.80',sem='8B')
            if phase('pair','8B',[v],'.80',True):
                phase('judge','4B',[v],'.80',True,'8B')
    if '35B' not in models and not (RUN/'35b_ready.json').exists():
        while subprocess.run(['tmux','has-session','-t','mcr_c35_download_1208'],capture_output=True).returncode==0:
            q.save(RUN/'status.json',{'stage':'waiting_for_verified_35B'})
            time.sleep(30)
        if (RUN/'35b_ready.json').exists():
            big('35B')
    for v in ['C3b','C3c']:
        if complete('8B',v):
            phase('judge','4B',[v],'.80',sem='8B')
    best=q.big_winner(models) if models else None
    v=None
    if best and phase('extract',best,['Full']) and all(complete('8B',x) and
            all((RUN/'judge'/f'8B_{x}_.80_single'/(q.digest(r['state_id'])+'.json')).exists() for r in q.ROWS)
            for x in q.ORIG+['Full']):
        v=q.interface_winner(best)
        relaxed=[]
        for m in ['8B',best]:
            for g in ['.60','.70','.75','.80','.85','.90','core']:
                relaxed.append(q.extract_metrics(m,v,g))
                phase('judge','4B',[v],g,sem=m)
        q.save(RUN/'threshold_metrics.json',relaxed)
        if any(x['usable']<x['n'] for x in relaxed) and q.enum_plan(best,v):
            for m in ['8B',best]:
                if phase('extract',m,[v+'-enum']):
                    phase('judge','4B',[v+'-enum'],'.80',sem=m)
    else:
        mark('blocked','interface_selection',{'reason':'Missing complete inputs for the prespecified selection; dependent E3/E4 unavailable'})
    q.snapshot()
    q.export()
    skips=[p.stem for p in (POLICY/'oom').glob('*.json')]
    q.save(RUN/'closed.json',dict(completed=time.time(),large_models=models,selected_model=best,selected_interface=v,oom_skipped=skips))
    q.save(RUN/'status.json',dict(stage='finished',oom_skipped=skips))


def watch():
    # Leave the healthy queue and workers alone. Take the exclusive queue lock only if it stopped on CUDA OOM.
    armed=time.time()
    q.save(POLICY/'armed.json',dict(pid=os.getpid(),armed=armed,cooldown_seconds=COOLDOWN,
           policy_sha256=q.sha(__file__),manifest_sha256=q.sha(RUN/'manifest.json')))
    while True:
        for p in (RUN/'system_failures').glob('*.json'):
            key=q.load(p)['job']
            seen=POLICY/'observed'/(key+'.json')
            if seen.exists():
                continue
            # The last waiting line for this exact phase marks its output boundary.
            content=tail_from(0)
            waits=list(re.finditer(r' WAIT '+re.escape(key)+r' idle_seconds ',content))
            if not waits:
                continue
            segment=content[waits[-1].end():]
            segment=re.split(r'\n[^\n]* WAIT ',segment,maxsplit=1)[0]
            found=decode_failure(segment,key)
            if found:
                record_failure(found,p.stat().st_mtime)
                if key==job('extract',found['model'],found['model'],q.ORIG,'strict',False) and found['model'] in ('30B','35B'):
                    mark('model_unavailable',found['model'],{'reason':'original large-model block skipped after OOM','job':key})
            mark('observed',key,{'cuda_oom':bool(found),'job':key})
        if (RUN/'closed.json').exists():
            return
        status=q.load(RUN/'status.json')
        if status.get('stage')=='stopped':
            # The legacy parent skips a failed large-model block itself. Do not restart unrelated later errors.
            matched=[q.load(p) for p in (POLICY/'oom').glob('*.json')
                     if (q.load(p)['model']+' system failure ') in status.get('error','')]
            large_selection_blocked='No usable large model;' in status.get('error','') and any((POLICY/'oom').glob('*.json'))
            if not matched and not large_selection_blocked:
                return
            with (RUN/'queue.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if (RUN/'closed.json').exists():return
                q.verify(q.OLD)
                q.verify_local()
                for p,h in q.load(RUN/'manifest.json')['code'].items():
                    if q.sha(p)!=h:raise RuntimeError('Source identity changed: '+p)
                try:run_remaining()
                except Exception as exc:
                    q.save(RUN/'status.json',dict(stage='stopped',error=repr(exc),traceback=traceback.format_exc()))
                    raise
                return
        time.sleep(2)


if __name__=='__main__':
    POLICY.mkdir(exist_ok=True)
    with (POLICY/'guard.lock').open('a+') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch()
