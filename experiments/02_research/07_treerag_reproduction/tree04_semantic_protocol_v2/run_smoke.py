#!/usr/bin/env python3
"""Locked 8-row protocol test. Default is CPU verification; execution requires approval."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib import import_module
import json
import os
from pathlib import Path
import signal
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.'
G=import_module(B+'protocol');Q=import_module(B+'prepare');P=G.P


def validate_plan(run, *, require_approval=False):
    run=run.resolve()
    if not run.is_relative_to(Q.OLD.parent) or run==Q.OLD:
        raise PermissionError('Only a new independent preparation directory is supported')
    manifest=json.loads((run/'manifest.json').read_text())
    P.verify(manifest['files']+manifest['code']+manifest['protected_history'])
    plan=json.loads((run/'gpu_plan.json').read_text())
    jobs=Q.rows(run/'model_jobs.jsonl');selection=Q.rows(run/'smoke_selection.jsonl')
    ids=[r['unit_id'] for r in selection]
    if len(ids)!=8 or len(set(ids))!=8 or len(jobs)!=6:
        raise PermissionError('Expected exactly eight distinct recommendation rows and six calls')
    if (plan['model'],plan['revision'],plan['lora'],plan['api_approved'],plan['automatic_retry'],
        plan['generation_batch_size'],plan['compute_dtype'],plan['attention'],plan['do_sample'],plan['hard_limit_seconds']) != (
        'qwen3_4b_instruct_2507','cdbee75f17c01a7cc42f958dc650907174af0554',None,False,False,1,'bfloat16','sdpa',False,900):
        raise PermissionError('Model identity or scope changed')
    units={u['unit_id']:u for u in Q.rows(Q.OLD/'evidence_units.jsonl')}
    index=0
    for size in (2,4):
        for start in range(0,8,size):
            job=jobs[index];index+=1
            expected=ids[start:start+size]
            if job['unit_ids']!=expected or job['messages']!=G.messages([units[i] for i in expected]):
                raise PermissionError('Input identity, order or protocol changed')
            if (job['rows_per_call'],job['input_limit'],job['context_limit'],job['max_new_tokens'])!=(size,16384,20480,512*size):
                raise PermissionError('Unapproved budget or sample size')
    if require_approval:
        approval=json.loads((run/'gpu_approval.json').read_text())
        if approval.get('gpu_approved') is not True or approval.get('manifest_sha256') != P.fingerprint(run/'manifest.json')['sha256']:
            raise PermissionError('This exact new GPU batch needs explicit user approval bound to its CPU manifest')
    return manifest,plan,jobs,units


def run_smoke(run):
    manifest,plan,jobs,units=validate_plan(run,require_approval=True)
    output=run/'qwen_smoke_01';output.mkdir(exist_ok=False)
    backend=None;torch=None;started=time.monotonic();calls=[]
    def status(state,**kwargs):
        data=dict(state=state,time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),calls=len(calls),**kwargs)
        P.write_json(output/'status.json',data);print(json.dumps(data,ensure_ascii=False),flush=True)
    try:
        original=json.loads((Q.OLD/'manifest.json').read_text())
        P.verify_models(original['original_configuration'])
        from scripts.watch_gpu import read_snapshot,is_idle
        first=read_snapshot((0,1));ready=[i for i,d in first.items() if is_idle(d,max_memory_mib=0)]
        if not ready:raise RuntimeError('No strictly idle GPU; no preemption or automatic retry')
        status('first_idle_check_passed',candidates=ready);time.sleep(30)
        second=read_snapshot((0,1))
        ready=[i for i in ready if first[i]['uuid']==second[i]['uuid'] and is_idle(second[i],max_memory_mib=0)]
        if not ready:raise RuntimeError('No GPU remained strictly idle on both checks')
        physical=ready[0];os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        import torch as torch_module
        torch=torch_module
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        def timeout(*_):raise TimeoutError('900-second activity limit; no automatic restart')
        signal.signal(signal.SIGALRM,timeout);signal.alarm(plan['hard_limit_seconds'])
        accepted=[];diagnostics=[]
        with (output/'model_calls.jsonl').open('x') as rawfile,(output/'per_unit_validation.jsonl').open('x') as vf:
            def sink(record):
                calls.append(record);rawfile.write(json.dumps(record,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
                if len(calls)>6:raise RuntimeError('Call budget exceeded')
            status('loading_original_qwen_no_lora',physical_gpu=physical)
            backend=TransformersChatBackend.from_local(P.model_path(plan['model']),asset_id='qwen3_4b_tree_facets_compact_v2',
                model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            torch.cuda.reset_peak_memory_stats('cuda:0')
            for job in jobs:
                status('generating',job=job['job_id'],row_count=len(job['unit_ids']),physical_gpu=physical)
                raw=backend.generate(job['messages'],role=job['job_id'],
                    config=GenerationConfig(job['input_limit'],job['context_limit'],job['max_new_tokens']))
                try:
                    passed,ds=G.parse(raw,[units[i] for i in job['unit_ids']])
                except ValueError as exc:
                    passed=[];ds=[dict(unit_id=uid,status='truncated' if raw.finish_reason=='length' else 'batch_format_error',
                        errors=[dict(category='protocol',code=str(exc))]) for uid in job['unit_ids']]
                # Persist accepted records per call; later interruption must not lose them.
                P.write_rows(output/(job['job_id']+'_accepted.jsonl'),passed)
                for d in ds:vf.write(json.dumps(dict(job_id=job['job_id'],**d),ensure_ascii=False)+'\n')
                vf.flush();os.fsync(vf.fileno());accepted += [dict(job_id=job['job_id'],**r) for r in passed];diagnostics+=ds
                status('job_finished',job=job['job_id'],source_gate_passed=len(passed))
            memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),
                peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'))
        P.verify(manifest['files']+manifest['code']+manifest['protected_history'])
        P.write_rows(output/'accepted_facets.jsonl',accepted)
        arms={}
        for size in (2,4):
            selected=[c for c in calls if c.get('role','').startswith(f'rows{size}_')]
            ds=[d for d in Q.rows(output/'per_unit_validation.jsonl') if d['job_id'].startswith(f'rows{size}_')]
            arms[str(size)]=dict(calls=len(selected),row_presentations=8,
                input_tokens=sum(c.get('input_tokens') or 0 for c in selected),
                output_tokens=sum(c.get('output_tokens') or 0 for c in selected),
                generation_seconds=sum(c['elapsed_seconds'] for c in selected),
                truncated_calls=sum(c.get('raw',{}).get('finish_reason')=='length' for c in selected),
                raw_schema_passed=sum(d.get('raw_schema_valid',False) for d in ds),
                normalized_schema_passed=sum(d.get('normalized_schema_valid',False) for d in ds),
                source_gate_passed=sum(d['status']=='source_reference_valid_semantics_pending' for d in ds),
                medical_accuracy=None)
        status('completed',physical_gpu=physical,arms=arms,memory=memory,elapsed_seconds=time.monotonic()-started,
            human_verified=False,reason='Source/structure gate passing is not medical correctness; full106 remains unapproved')
    except BaseException as exc:
        status('stopped',error_type=type(exc).__name__,reason=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)
        if backend is not None and hasattr(backend,'model'):del backend.model
        if torch is not None:torch.cuda.empty_cache()
        approval=json.loads((run/'gpu_approval.json').read_text())
        P.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.execute:run_smoke(args.run.resolve())
    else:
        _,plan,jobs,_=validate_plan(args.run.resolve())
        print(json.dumps(dict(cpu_check='passed',calls=len(jobs),gpu_started=False,gpu_approved=False),ensure_ascii=False))
