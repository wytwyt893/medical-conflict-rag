#!/usr/bin/env python3
"""B: four independent single-row calls, behind a separate approval gate."""
from __future__ import annotations
from importlib import import_module
import argparse,json,math,os,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.'
C=import_module(B+'common');R=import_module(B+'route_b')


def validate(run,approved=False):
    m,p=C.validate_branch(run,approved=approved)
    if (p['branch'],p['model'],p['revision'],p['lora'],p['max_calls'],p['units_per_call'],p['hard_limit_seconds'])!=(
        'B','qwen3_4b_instruct_2507','cdbee75f17c01a7cc42f958dc650907174af0554',None,4,1,600):raise ValueError('B scope changed')
    jobs=C.P.read_rows(run/'model_jobs.jsonl');sources={s['unit_id']:s for s in C.P.read_rows(run/'unit_sources.jsonl')}
    if len(jobs)!=4 or [j['unit_id'] for j in jobs]!=p['unit_ids'] or len(sources)!=4:raise ValueError('B selected inputs changed')
    for j in jobs:
        s=sources[j['unit_id']]
        if j['messages']!=R.messages(s['unit'],s['spans']) or (j['input_limit'],j['context_limit'],j['max_new_tokens'])!=(8192,10240,512):
            raise ValueError('B prompt or budget changed')
    return m,p,jobs,sources


def execute(run):
    m,p,jobs,sources=validate(run,True)
    output=run/'gpu_run_01';output.mkdir(exist_ok=False);torch=None;backend=None;gpu_lock=None;calls=[];started=time.monotonic()
    def status(state,**kw):C.P.write_json(output/'status.json',dict(state=state,calls=len(calls),elapsed_seconds=time.monotonic()-started,**kw))
    try:
        physical,gpu_lock,idle=C.reserve_idle();C.write_new_json(output/'idle_checks.json',idle)
        os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        import torch as t
        torch=t
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        def timeout(*_):raise TimeoutError('B per-call120s or activity600s limit; no retry')
        signal.signal(signal.SIGALRM,timeout);deadline=time.monotonic()+600;signal.alarm(600)
        C.P.verify_models(json.loads((C.OLD/'manifest.json').read_text())['original_configuration'])
        with (output/'model_calls.jsonl').open('x') as rf,(output/'per_unit_validation.jsonl').open('x') as vf:
            def sink(record):
                record['peak_reserved_bytes']=torch.cuda.max_memory_reserved('cuda:0')
                record.setdefault('peak_allocated_bytes',torch.cuda.max_memory_allocated('cuda:0'))
                calls.append(record);rf.write(json.dumps(record,ensure_ascii=False)+'\n');rf.flush();os.fsync(rf.fileno())
            backend=TransformersChatBackend.from_local(C.P.model_path(p['model']),asset_id='qwen3_4b_tree_T3_lite',
                model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            rows=[]
            for j in jobs:
                remaining=math.floor(deadline-time.monotonic())
                if remaining<=0:raise TimeoutError('B global budget exhausted')
                signal.alarm(min(remaining,120));torch.cuda.reset_peak_memory_stats('cuda:0')
                status('generating_single_unit',unit_id=j['unit_id'],physical_gpu=physical)
                raw=backend.generate(j['messages'],role=j['job_id'],config=GenerationConfig(8192,10240,512))
                s=sources[j['unit_id']]
                try:payload,check=R.parse(raw,s['unit'],s['spans']);row=dict(unit_id=j['unit_id'],payload=payload,validation=check)
                except ValueError as exc:row=dict(unit_id=j['unit_id'],payload=None,validation=dict(schema_valid=False,accepted_by_source_gate=False,
                    errors=[dict(category='protocol',code='truncated' if raw.finish_reason=='length' else 'invalid_JSON',detail=str(exc))],medical_accuracy=None))
                vf.write(json.dumps(row,ensure_ascii=False)+'\n');vf.flush();os.fsync(vf.fileno());rows.append(row)
                if raw.finish_reason!='stop':raise RuntimeError('B truncated; stop without further calls')
                if any(e['category']=='identity' for e in row['validation']['errors']):raise RuntimeError('B identity/reference failure; stop without retry')
                signal.alarm(max(1,math.floor(deadline-time.monotonic())))
            C.P.write_rows(output/'results.jsonl',rows)
        C.validate_branch(run)
        status('completed',physical_gpu=physical,source_gate_passed=sum(r['validation']['accepted_by_source_gate'] for r in rows),
            input_tokens=sum(c.get('input_tokens',0) for c in calls),output_tokens=sum(c.get('output_tokens',0) for c in calls),
            generation_seconds=sum(c['elapsed_seconds'] for c in calls),medical_accuracy=None)
    except BaseException as exc:status('stopped',error_type=type(exc).__name__,reason=str(exc));raise
    finally:
        signal.alarm(0)
        if backend is not None:del backend.model
        if torch is not None:torch.cuda.empty_cache()
        if gpu_lock is not None:gpu_lock.close()
        a=json.loads((run/'gpu_approval.json').read_text());C.P.write_json(run/'gpu_approval.json',dict(a,gpu_approved=False,closed=True))
        # A partial run still receives an honest CPU report; never restart inference.
        import_module(B+'review_b').finalize(run)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,default=C.DEFAULT/'route_b_t3_lite');ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if args.execute:execute(args.run.resolve())
    else:validate(args.run.resolve());print('B CPU manifest/scope check passed; no model or GPU started')
