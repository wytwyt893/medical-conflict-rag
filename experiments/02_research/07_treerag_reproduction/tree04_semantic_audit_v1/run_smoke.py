#!/usr/bin/env python3
"""Locked optional Qwen facet Smoke. No retrieval, embeddings, reranking, QA or training."""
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
B='experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.'
A=import_module(B+'audit');G=import_module(B+'grouping');P=A.P
from medical_conflict_rag.contracts import IdentityError


def validate_plan(run):
    if not run.is_relative_to(A.T0.parent) or run==A.T0:raise PermissionError('Only independent CPU preparation directories accepted')
    approval=json.loads((run/'gpu_approval.json').read_text())
    if approval.get('gpu_approved') is not True:raise PermissionError('This exact new GPU batch has not been approved')
    manifest=json.loads((run/'cpu_preparation_manifest.json').read_text())
    if approval['manifest_sha256']!=P.fingerprint(run/'cpu_preparation_manifest.json')['sha256']:
        raise PermissionError('GPU approval not bound to this CPU manifest')
    if approval['api_approved'] is not False or approval['lora'] is not None or approval['automatic_retry'] is not False:
        raise PermissionError('Scope or model role changed')
    if (approval['input_limit'],approval['context_limit'],approval['max_new_tokens'],approval['hard_limit_seconds'],
            approval['generation_batch_size'],approval['compute_dtype'],approval['attention'],approval['do_sample'])!=(16384,20480,4096,1200,1,'bfloat16','sdpa',False):
        raise PermissionError('Unapproved parameters')
    P.verify(manifest['files']+manifest['code']+manifest['logical_freeze'])
    jobs=P.read_rows(run/'model_jobs.jsonl');units=P.read_rows(run/'evidence_units.jsonl')
    ids=[uid for j in jobs for uid in j['unit_ids']]
    expected={u['unit_id'] for u in units if u['kind']=='table_recommendation' and u['extraction_status']=='supported'}
    if len(ids)!=len(set(ids)) or set(ids)!=expected or len(jobs)!=approval['max_calls'] or len(ids)!=106:
        raise PermissionError('This is not the fixed 106-row/56-Chunk scope')
    return approval,manifest,jobs,units


def run_smoke(run):
    approval,manifest,jobs,units=validate_plan(run)
    output=run/'qwen_smoke_01';backend=None;torch=None;calls=[];started=time.monotonic();created=False
    def status(state,**kw):
        data=dict(state=state,time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),calls=len(calls),**kw)
        P.write_json(output/'status.json',data);print(json.dumps(data,ensure_ascii=False),flush=True)
    try:
        output.mkdir(exist_ok=False)
        created=True
        original=json.loads((run/'manifest.json').read_text())
        if (approval['model'],approval['revision'])!=('qwen3_4b_instruct_2507',original['original_configuration']['qwen_revision']):
            raise PermissionError('Unapproved Qwen identity')
        P.verify_models(original['original_configuration']) # only reads existing pinned asset identities
        from scripts.watch_gpu import read_snapshot,is_idle
        status('checking_strict_idle')
        first=read_snapshot((0,1));ready=[i for i,d in first.items() if is_idle(d,max_memory_mib=0)]
        if not ready:raise RuntimeError('No strictly idle GPU; do not preempt')
        time.sleep(30);second=read_snapshot((0,1))
        ready=[i for i in ready if first[i]['uuid']==second[i]['uuid'] and is_idle(second[i],max_memory_mib=0)]
        if not ready:raise RuntimeError('GPU did not remain strictly idle on both checks')
        physical=ready[0];os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        import torch as torch_module
        torch=torch_module
        from medical_conflict_rag.generation import TransformersChatBackend,GenerationConfig
        def timeout(*_):raise TimeoutError('Activity budget exceeded; no automatic retry')
        signal.signal(signal.SIGALRM,timeout);signal.alarm(approval['hard_limit_seconds'])
        lookup={u['unit_id']:u for u in units};accepted=[];diagnostics=[]
        with (output/'model_calls.jsonl').open('x') as rawfile,(output/'per_unit_validation.jsonl').open('x') as validation:
            def sink(row):
                calls.append(row);rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
                if len(calls)>approval['max_calls']:raise RuntimeError('Call budget exceeded')
            status('loading_original_qwen_no_lora',physical_gpu=physical)
            backend=TransformersChatBackend.from_local(P.model_path(approval['model']),asset_id='qwen3_4b_tree_facets_v1',
                model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            torch.cuda.reset_peak_memory_stats('cuda:0')
            budget=GenerationConfig(16384,20480,4096)
            for job in jobs:
                batch=[lookup[uid] for uid in job['unit_ids']]
                if job['messages']!=G.messages(batch):raise RuntimeError('Prepared input changed; no regeneration')
                status('generating_facets',job=job['job_id'],unit_count=len(batch),physical_gpu=physical)
                raw=backend.generate(job['messages'],role=job['job_id'],config=budget)
                try:passed,ds=G.parse_facets(raw,batch)
                except (ValueError,IdentityError) as exc:
                    passed=[];ds=[dict(unit_id=uid,status='batch_format_error',reasons=[str(exc)]) for uid in job['unit_ids']]
                accepted+=passed;diagnostics+=ds
                for row in ds:validation.write(json.dumps(dict(job_id=job['job_id'],**row),ensure_ascii=False)+'\n')
                validation.flush();os.fsync(validation.fileno())
                status('job_finished',job=job['job_id'],accepted_source_linked_units=len(passed),physical_gpu=physical)
            memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'))
            del backend.model;backend=None;torch.cuda.empty_cache()
        corpus={c.candidate_id:c for c in P.T.load_corpus(A.T0/'corpus.jsonl')}
        overlay=G.build_overlay(units,accepted,corpus)
        P.write_rows(output/'accepted_facets.jsonl',accepted);P.write_json(output/'topic_groups.json',overlay)
        P.verify(manifest['files']+manifest['code']+manifest['logical_freeze'])
        status('completed',physical_gpu=physical,accepted_source_linked_units=len(accepted),
            unresolved_unit_count=len(overlay['unresolved_unit_ids']),input_tokens=sum(c.get('input_tokens',0) for c in calls),
            output_tokens=sum(c.get('output_tokens',0) for c in calls),generation_seconds=sum(c['elapsed_seconds'] for c in calls),
            elapsed_seconds=time.monotonic()-started,memory=memory,medical_accuracy=None,retrieval_recall=None,
            reason='no human Gold or new retrieval; interface/literal-gate acceptance is not medical accuracy')
    except BaseException as exc:
        if created:status('stopped',error_type=type(exc).__name__,reason=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)
        if backend is not None and hasattr(backend,'model'):del backend.model
        if torch is not None:torch.cuda.empty_cache()
        P.write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();run_smoke(args.run.resolve())
