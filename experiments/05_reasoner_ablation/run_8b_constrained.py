#!/usr/bin/env python3
"""GPU0 follow-on, 117 original citation-invalid questions only."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
import run_overnight_qwen as W
from citation_constraint import TokenConstraint

RUN=W.ROOT/'artifacts/runs/05_reasoner_ablation/g1_reasoner8b_constrained_20261202_01'

def worker():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    plan=W.load(RUN/'manifest.json')
    for p,h in plan['hashes'].items():assert W.sha(Path(p))==h,p
    inputs=W.index(W.readl(W.OLD.D/'runtime_inputs.jsonl'))
    original=W.index(W.readl(W.RUN/'qwen8/reasoner_outputs.jsonl'))
    selected=plan['question_ids'];assert len(selected)==117
    assert set(selected)=={q for q,x in original.items() if not W.validate(x['raw'],inputs[q]['messages'])['valid']}
    identity=W.fingerprint(plan)
    done=W.completed_rows(RUN,inputs,identity)
    assert not done and not (RUN/'inflight.json').exists(), 'Existing attempts require explicit reviewed resume; no automatic retry'
    deploy=W.load(W.RUN/'qwen8_deployment.json')
    for name,h in deploy['sha256'].items():assert W.sha(Path(deploy['path'])/name)==h,name
    from transformers import AutoTokenizer,AutoConfig
    tokenizer=AutoTokenizer.from_pretrained(deploy['path'],local_files_only=True)
    config=AutoConfig.from_pretrained(deploy['path'],local_files_only=True)
    for q in selected:
        ids=tokenizer.apply_chat_template(inputs[q]['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        assert len(ids)==plan['input_lengths'][q] and len(ids)+1024<=config.max_position_embeddings
    trie=TokenConstraint.build_trie(tokenizer)
    lock=(W.ROOT/'artifacts/tmux/tree04_parallel_gpu_locks/gpu0.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    W.wait_gpu(RUN)
    snapshot=W.gpu_snapshot();assert snapshot['used_mib']==snapshot['utilization']==0 and not snapshot['processes']
    import torch
    import transformers
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==W.GPU_UUID.lower().removeprefix('gpu-')
    W.status(RUN/'status.json','loading_8b',completed=0,target=117)
    start=time.monotonic()
    cls=getattr(transformers,config.architectures[0])
    model=cls.from_pretrained(deploy['path'],local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    load_seconds=time.monotonic()-start
    W.save(RUN/'environment.json',dict(torch=torch.__version__,transformers=transformers.__version__,physical_gpu=0,uuid=W.GPU_UUID,load_seconds=load_seconds))
    W.save(RUN/'effective_generation_config.json',model.generation_config.to_dict())
    eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
    def timeout(signum,frame):raise TimeoutError('Single generation exceeded 600 seconds')
    signal.signal(signal.SIGALRM,timeout)
    for q in selected:
        phase='smoke' if q in plan['smoke_ids'] else 'full_invalid_only'
        if phase!='smoke':assert all(s in done and done[s]['validation']['valid'] for s in plan['smoke_ids'])
        row=inputs[q]
        messages=row['messages'];assert W.fingerprint(messages)==row['messages_sha256']
        evidence=json.loads(messages[1]['content'])['EVIDENCE'];allowed=[e['evidence_id'] for e in evidence]
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        gate=TokenConstraint(tokenizer,allowed,len(ids),eos,token_trie=trie)
        W.save(RUN/'inflight.json',dict(question_id=q,time=W.now(),phase=phase))
        W.status(RUN/'status.json',phase,completed=len(done),target=117,question_id=q)
        tensor=torch.tensor([ids],dtype=torch.long,device='cuda:0');mask=torch.ones_like(tensor)
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.monotonic();signal.alarm(600)
        try:
            with torch.inference_mode():
                generated=model.generate(input_ids=tensor,attention_mask=mask,do_sample=False,num_beams=1,
                    max_new_tokens=1024,use_cache=True,prefix_allowed_tokens_fn=gate)
            torch.cuda.synchronize()
        finally:signal.alarm(0)
        elapsed=time.monotonic()-t
        new=generated[0,len(ids):].tolist();finish='stop' if new and new[-1] in eos else 'length' if len(new)>=1024 else 'unknown'
        raw=dict(text=tokenizer.decode(new,skip_special_tokens=True).strip(),finish_reason=finish)
        valid=W.validate(raw,messages)
        record=dict(question_id=q,messages_sha256=row['messages_sha256'],run_identity=identity,raw=raw,validation=valid,
            input_tokens=len(ids),output_tokens=len(new),output_token_ids=new,elapsed_seconds=elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            phase=phase,completed_at=W.now(),allowed_evidence_ids=allowed,constraint_calls=gate.calls,
            generation_source='8B-Constrained (invalid-only replay)')
        assert gate.calls==len(new), 'Constraint must be invoked on every token including EOS'
        path=RUN/'per_question'/f'{hashlib.sha256(q.encode()).hexdigest()}.json';assert not path.exists()
        W.save(path,dict(record,record_sha256=W.fingerprint(record)));done[q]=record
        (RUN/'inflight.json').unlink()
        print(f'CONSTRAINED {len(done)}/117 phase={phase} valid={valid["valid"]} seconds={elapsed:.2f} output={len(new)}',flush=True)
        del generated,tensor,mask,gate
        if not valid['valid']:raise RuntimeError('Constraint/format failure: stop without retries: '+str(valid))
        if all(s in done for s in plan['smoke_ids']) and not (RUN/'smoke_acceptance.json').exists():
            W.save(RUN/'smoke_acceptance.json',dict(passed=True,ids=plan['smoke_ids'],reused_in_full=True,time=W.now()))
    assert set(done)==set(selected)
    merged={q:done.get(q,old) for q,old in original.items()}
    assert len(merged)==705 and all(merged[q]==original[q] for q in set(original)-set(selected))
    with (RUN/'merged_705.jsonl').open('x') as f:
        for q in original:f.write(json.dumps(merged[q],ensure_ascii=False)+'\n')
        f.flush();os.fsync(f.fileno())
    W.save(RUN/'merge_receipt.json',dict(replayed=117,reused_unchanged=588,original_sha256=W.sha(W.RUN/'qwen8/reasoner_outputs.jsonl'),
        merged_sha256=W.sha(RUN/'merged_705.jsonl'),classification='invalid-only replay hybrid; not a fresh full run'))
    W.status(RUN/'status.json','inference_complete',completed=117,target=117,merged=705)

def queue():
    W.status(RUN/'queue_status.json','waiting_for_a3b_and_cpu_ready')
    W.save(RUN/'queue_process.json',dict(pid=os.getpid(),time=W.now(),physical_gpu=0))
    deadline=time.monotonic()+24*3600
    previous=W.RUN/'continuation_02/status.json'
    while True:
        if time.monotonic()>deadline:raise TimeoutError('Predecessor/readiness timeout')
        state=W.load(previous)
        if state['stage'] in ('failed','stopped_with_failure'):raise RuntimeError('A3B predecessor failed; follow-on not launched')
        if state['stage']=='complete' and (RUN/'cpu_ready.json').exists():break
        time.sleep(30)
    assert W.load(W.RUN/'qwen_a3b/status.json')['stage']=='complete'
    ready=W.load(RUN/'cpu_ready.json')
    for p,h in ready['hashes'].items():assert W.sha(Path(p))==h,p
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID')
    W.status(RUN/'queue_status.json','running_constrained')
    with (RUN/'worker.log').open('x') as log:
        p=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker'],env=env,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        W.save(RUN/'worker_process.json',dict(pid=p.pid,time=W.now(),physical_gpu=0))
        try:rc=p.wait(timeout=6*3600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            rc=124
    if rc:raise RuntimeError(f'Constrained worker failed ({rc}); no retry')
    env['CUDA_VISIBLE_DEVICES']=''
    subprocess.run([sys.executable,'-B',str(W.HERE/'score_8b_constrained.py')],env=env,check=True)
    W.status(RUN/'queue_status.json','complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['queue','worker']);args=p.parse_args()
    try:queue() if args.mode=='queue' else worker()
    except BaseException as e:
        W.status(RUN/('queue_status.json' if args.mode=='queue' else 'status.json'),'failed',error=repr(e))
        raise
