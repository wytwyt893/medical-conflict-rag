"""User-directed GPU0-only continuation; immutable G5 worker and completed IDs reused."""
from importlib import import_module
from pathlib import Path
import argparse,fcntl,json,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
G=import_module('experiments.03_benchmark.tempomed.document_wise_g5')

def remaining(plan,found):
    if not set(found)<=set(plan['question_ids']):raise ValueError('Foreign completed IDs')
    return [q for q in plan['question_ids'] if q not in found]

def prepare(run):
    if json.loads((run/'status.json').read_text()).get('state')=='running':raise RuntimeError('Old parent still running')
    plan=json.loads((run/'manifest.json').read_text());found,_=G.completed_rows(run,plan['question_ids'])
    amendment=run/'gpu0_continuation_20261127_01';amendment.mkdir(exist_ok=False)
    for name in ['status.json','gpu_approval.json']:
        (amendment/('previous_'+name)).write_bytes((run/name).read_bytes())
    receipt=dict(user_instruction='2026-11-27用户明确GPU0做G5，GPU1做G4；同预算继续剩余TempoMed。',
        physical_gpu=0,completed_ids=list(found),pending_ids=remaining(plan,found),
        original_manifest=G.QA.fingerprint(run/'manifest.json'),
        launcher=G.QA.fingerprint(Path(__file__)),old_worker_unchanged=True,
        user_requested_interruption=True,automatic_retry=False,created_at=G.stamp())
    G.write(amendment/'manifest.json',receipt)
    approval=json.loads((run/'gpu_approval.json').read_text())
    approval.update(approved=True,closed=False,resource_amendment=str(amendment.relative_to(ROOT)),
        physical_gpus=[0],renewed_at=G.stamp(),user_authorized_resource_change=True)
    (run/'gpu_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')
    print('Prepared GPU0 continuation:',len(found),'retained,',len(receipt['pending_ids']),'pending',flush=True)

def execute(run):
    plan,approval=G.validate(run);amendment=run/'gpu0_continuation_20261127_01'
    receipt=json.loads((amendment/'manifest.json').read_text())
    if receipt['launcher']!=G.QA.fingerprint(Path(__file__)) or receipt['original_manifest']!=G.QA.fingerprint(run/'manifest.json'):raise ValueError('Continuation identity changed')
    lock=(run/'run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    locks=[lock];start=time.monotonic();deadline=start+plan['config']['hard_limit_seconds']
    def interrupted(*_):raise InterruptedError('User interrupted GPU0 continuation; no automatic retry')
    old={s:signal.signal(s,interrupted) for s in [signal.SIGINT,signal.SIGTERM]}
    try:
        found,_=G.completed_rows(run,plan['question_ids']);pending=remaining(plan,found)
        if pending:
            G.status(run/'status.json',dict(state='running',stage='waiting_gpu0',completed=len(found),total=721,parent_pid=os.getpid(),physical_gpus=[0]))
            gpu,handle,checks=G.reserve([0]);locks.append(handle)
            if gpu!=0:raise RuntimeError('Only physical GPU0 authorized for G5')
            G.write(amendment/('launch_'+str(time.time_ns())+'.json'),dict(pid=os.getpid(),gpu=gpu,checks=checks,question_count=len(pending),at=G.stamp()))
            G.launch_jobs(run,plan,[(gpu,pending,checks['second'][gpu])],'full_gpu0_continuation',deadline,locks)
        G.validate(run);final,owners=G.completed_rows(run,plan['question_ids'])
        merged=G.QA.baseline.merge_predictions(tuple(type('QuestionID',(),dict(question_id=q))() for q in plan['question_ids']),[[final[q] for q in plan['question_ids']]])
        G.write_rows(run/'predictions.jsonl',merged)
        with (run/'traces.jsonl').open('x') as f:
            for folder in sorted(set(owners.values())):
                for t in G.rows(ROOT/folder/'traces.jsonl'):
                    if owners.get(t['question_id'])==folder:f.write(json.dumps(t,ensure_ascii=False)+'\n')
        G.write(run/'evaluation.json',G.score(run,plan,merged));G.write(run/'final_owners.json',owners)
        G.status(run/'status.json',dict(state='completed',stage='finished',completed=721,total=721,parent_pid=os.getpid(),physical_gpus=[0],elapsed_seconds=time.monotonic()-start,timing_scope='GPU0 continuation only; earlier smoke/dual attempts preserved'))
        print('[FULL COMPLETED]',json.dumps(json.loads((run/'evaluation.json').read_text())['counts']),flush=True)
    except BaseException as exc:
        found,_=G.completed_rows(run,plan['question_ids'])
        G.status(run/'status.json',dict(state='failed',completed=len(found),total=721,error_type=type(exc).__name__,error=str(exc),resume_available=True,resource_policy='GPU0 only'))
        raise
    finally:
        for s,h in old.items():signal.signal(s,h)
        for h in reversed(locks):h.close()
        approval.update(approved=False,closed=True,closed_at=G.stamp())
        (run/'gpu_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')
        subprocess.run([sys.executable,'-B',str(ROOT/'experiments/03_benchmark/common/g5_three_report.py'),'--run',str(run)],cwd=ROOT,check=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--prepare-resource-change',action='store_true');a=p.parse_args()
    run=a.run.resolve()
    if a.prepare_resource_change:prepare(run)
    else:execute(run)
