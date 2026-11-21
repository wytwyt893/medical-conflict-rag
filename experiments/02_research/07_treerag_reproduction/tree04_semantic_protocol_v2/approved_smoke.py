#!/usr/bin/env python3
"""Execution-only guards for the approved six jobs; frozen prompts/schema untouched."""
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
S=import_module(B+'run_smoke');G=S.G;P=S.P;Q=S.Q


class StopBatch(RuntimeError):
    """No next generation after a user-specified stop condition."""


def contamination_flags(payload, batch):
    """Conservative stop signal, not proof of the model's internal causal mechanism.

    An asserted condition has no lexical support in its own scope but is explicitly
    supported in another input row. Keep both texts; never move the label or ref.
    """
    lookup={u['unit_id']:u for u in batch};flags=[]
    if not isinstance(payload,dict) or not isinstance(payload.get('units'),list):return flags
    for row in payload['units']:
        if not isinstance(row,dict):continue
        uid=row.get('unit_id')
        if not isinstance(uid,str) or uid not in lookup:
            flags.append(dict(code='foreign_or_missing_unit_identity',unit_id=uid));continue
        unit=lookup[uid];conditions=row.get('conditions')
        if not isinstance(conditions,dict):continue
        scope='C1' if unit['table_layout']=='treatment' else 'C2'
        own=G.compact_spans(unit).get(scope)
        for field,c in conditions.items():
            if not isinstance(c,dict):continue
            value=G.normalize_value(field,c.get('value'))
            if field not in G.FIELDS or value not in G.FIELDS[field]:continue
            if own and G.literal_support(field,value,own):continue
            others=[]
            for other in batch:
                if other['unit_id']==uid:continue
                ref='C1' if other['table_layout']=='treatment' else 'C2'
                span=G.compact_spans(other).get(ref)
                if span and G.literal_support(field,value,span):
                    others.append(dict(unit_id=other['unit_id'],scope_ref=ref,scope_text=span['text']))
            if others:flags.append(dict(code='possible_cross_row_condition_contamination',unit_id=uid,field=field,
                value=value,own_scope_text=own['text'] if own else None,other_supporting_rows=others))
        for t in row.get('topics',[]) if isinstance(row.get('topics'),list) else []:
            if not isinstance(t,dict):continue
            pattern=next((p for label,p in G.V1.TOPIC_RULES if label==t.get('label')),None)
            if not pattern:continue
            import re
            if any(re.search(pattern,s['text'],re.I) for s in G.compact_spans(unit).values()):continue
            matches=[u['unit_id'] for u in batch if u['unit_id']!=uid and any(
                re.search(pattern,s['text'],re.I) for s in G.compact_spans(u).values())]
            if matches:flags.append(dict(code='possible_cross_row_topic_contamination',unit_id=uid,
                topic=t['label'],other_supporting_unit_ids=matches))
    return flags


def validate_execution(run):
    manifest,plan,jobs,units=S.validate_plan(run,require_approval=True)
    approval=json.loads((run/'gpu_approval.json').read_text())
    execution=json.loads((run/'execution_manifest.json').read_text())
    if approval.get('execution_manifest_sha256')!=P.fingerprint(run/'execution_manifest.json')['sha256']:
        raise PermissionError('Execution-only guard code not bound to this approval')
    if execution['original_manifest_sha256']!=P.fingerprint(run/'manifest.json')['sha256']:
        raise PermissionError('Submitted manifest changed')
    P.verify(execution['files'])
    return manifest,plan,jobs,units


def execute(run):
    manifest,plan,jobs,units=validate_execution(run)
    output=run/'qwen_smoke_01';output.mkdir(exist_ok=False)
    calls=[];backend=None;torch=None;started=time.monotonic();current=None
    def state(stage,**kw):
        data=dict(state=stage,time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),calls=len(calls),**kw)
        P.write_json(output/'status.json',data);print(json.dumps(data,ensure_ascii=False),flush=True)
    try:
        state('checking_original_model_identity')
        original=json.loads((Q.OLD/'manifest.json').read_text());P.verify_models(original['original_configuration'])
        from scripts.watch_gpu import read_snapshot,is_idle
        first=read_snapshot((0,1));ready=[i for i,d in first.items() if is_idle(d,max_memory_mib=0)]
        state('first_idle_check',snapshot=first)
        if not ready:raise StopBatch('No strictly idle GPU; no preemption')
        time.sleep(30);second=read_snapshot((0,1))
        ready=[i for i in ready if first[i]['uuid']==second[i]['uuid'] and is_idle(second[i],max_memory_mib=0)]
        P.write_json(output/'gpu_idle_checks.json',dict(first=first,second=second,interval_seconds=30))
        if not ready:raise StopBatch('GPU no longer strictly idle; no automatic retry')
        physical=ready[0];os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        import torch as torch_module
        torch=torch_module
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        def timeout(*_):raise TimeoutError('900-second approved activity limit; stop without retry')
        signal.signal(signal.SIGALRM,timeout);signal.alarm(900)
        with (output/'model_calls.jsonl').open('x') as rf,(output/'per_unit_validation.jsonl').open('x') as vf:
            def sink(record):
                record['wall_time_beijing']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
                record['peak_reserved_bytes']=torch.cuda.max_memory_reserved('cuda:0')
                record.setdefault('peak_allocated_bytes',torch.cuda.max_memory_allocated('cuda:0'))
                calls.append(record);rf.write(json.dumps(record,ensure_ascii=False)+'\n');rf.flush();os.fsync(rf.fileno())
            state('loading_original_qwen_no_lora',physical_gpu=physical)
            backend=TransformersChatBackend.from_local(P.model_path(plan['model']),asset_id='qwen3_4b_tree_facets_compact_v2',
                model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            for job in jobs:
                if len(calls)>=6:raise StopBatch('Six-call limit reached')
                current=job['job_id'];batch=[units[i] for i in job['unit_ids']]
                state('generating',job=current,unit_ids=job['unit_ids'],physical_gpu=physical)
                torch.cuda.reset_peak_memory_stats('cuda:0')
                raw=backend.generate(job['messages'],role=current,
                    config=GenerationConfig(job['input_limit'],job['context_limit'],job['max_new_tokens']))
                if calls[-1]['input_tokens']!=job['input_tokens']:
                    raise StopBatch('Measured input identity differs from submitted tokenizer count')
                flags=[]
                try:
                    payload=P.strict_json(raw)
                    flags=contamination_flags(payload,batch)
                    accepted,diagnostics=G.parse(raw,batch)
                except ValueError as exc:
                    accepted=[];diagnostics=[dict(unit_id=uid,status='truncated' if raw.finish_reason=='length' else 'batch_format_error',
                        errors=[dict(category='protocol',code=str(exc))]) for uid in job['unit_ids']]
                P.write_rows(output/(current+'_accepted.jsonl'),accepted)
                for d in diagnostics:vf.write(json.dumps(dict(job_id=current,**d),ensure_ascii=False)+'\n')
                vf.flush();os.fsync(vf.fileno())
                P.write_json(output/(current+'_stop_checks.json'),dict(finish_reason=raw.finish_reason,contamination_flags=flags))
                state('job_finished',job=current,source_gate_passed=len(accepted),finish_reason=raw.finish_reason,
                    stop_flags=len(flags),physical_gpu=physical)
                if raw.finish_reason!='stop':raise StopBatch('Batch truncated; remaining calls cancelled')
                if flags:raise StopBatch('Possible cross-row contamination or identity mismatch; remaining calls cancelled')
        P.verify(manifest['files']+manifest['code']+manifest['protected_history'])
        state('completed',physical_gpu=physical,elapsed_seconds=time.monotonic()-started,
            input_tokens=sum(c.get('input_tokens') or 0 for c in calls),
            output_tokens=sum(c.get('output_tokens') or 0 for c in calls),
            generation_seconds=sum(c['elapsed_seconds'] for c in calls),
            peak_allocated_bytes=max(c['peak_allocated_bytes'] for c in calls),
            peak_reserved_bytes=max(c['peak_reserved_bytes'] for c in calls),
            medical_accuracy=None,automatic_next_stage=False)
    except BaseException as exc:
        state('stopped',job=current,error_type=type(exc).__name__,reason=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)
        if backend is not None and hasattr(backend,'model'):del backend.model
        if torch is not None:torch.cuda.empty_cache()
        approval=json.loads((run/'gpu_approval.json').read_text())
        P.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed=True,
            finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();execute(args.run.resolve())
