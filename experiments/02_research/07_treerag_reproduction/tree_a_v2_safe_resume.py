"""Append-only overlay for the frozen Tree A V2 run; never writes its directory.

Default is CPU verification. --execute requires a separately approved, hash-bound
batch. No prepare command, no automatic retry and no implicit continuation scope.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(Path(__file__).parent)]
OLD = importlib.import_module('tree_a_27b_full_document_v2')
TI = OLD.TI
DEFAULT = OLD.OUT.parent / 'tree_a_v2_resume_audit_20261127_01'
OUTPUT_LIMIT = 2048


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def record(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=OLD.sha(path))


def verify(records):
    for row in records:
        require(record(row['path']) == row, 'File identity changed: ' + row['path'])


def write_new(path, value):
    """Atomic publication WITHOUT replacement; orphan temp files are never commits."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    with tmp.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp, path)  # EEXIST protects existing records, including failures.
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink()  # Only this invocation's newly created temporary file.


@contextmanager
def locked(path, *, existing=False):
    with Path(path).open('rb' if existing else 'a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle


def eos_ids():
    config = read(OLD.MODEL / 'config.json')
    generation = read(OLD.MODEL / 'generation_config.json')
    # Tokenizer's actual ID is additionally checked when CPU tokenization runs.
    ids = set(generation['eos_token_id'])
    ids.add(config['text_config']['eos_token_id'])
    return sorted(ids)


def validate_result(job, result, *, limit, terminal_proof=False):
    for key in ('job_id', 'document_id', 'request_sha256', 'input_tokens'):
        require(result.get(key) == job[key], 'Result identity mismatch: ' + key)
    require(result.get('max_new_tokens') == limit, 'Output budget changed')
    n = result.get('output_tokens')
    require(type(n) is int and 0 < n <= limit, 'Invalid output token count')
    require(result.get('stop_reason') == 'eos', 'No verified EOS; never repair truncation')
    if terminal_proof:
        ids = result.get('output_token_ids')
        require(type(ids) is list and len(ids) == n and all(type(i) is int and i >= 0 for i in ids),
                'Missing output token proof')
        require(result.get('eos_token_ids') == eos_ids() and ids[-1] in eos_ids(), 'EOS proof mismatch')
    payload = json.loads(result['raw'])
    normalized = TI.boundary_groups_to_positions(job['request'], payload)['groups']
    require(result.get('accepted') is True and result.get('groups') == normalized,
            'Acceptance/groups differ from strict validator')
    return normalized


def validate_prefix(directory, jobs, *, start=1, limit=1024):
    """No hole, foreign identity, unexpected result name, partial or rejected success."""
    files = sorted(Path(directory).glob('*.json'))
    require([p.name for p in files] == [f'{i:04d}.json' for i in range(start, start + len(files))],
            'Completed results are not a continuous prefix')
    require(start + len(files) - 1 <= len(jobs), 'Too many results')
    for path in files:
        result = read(path)
        validate_result(jobs[int(path.stem)-1], result, limit=limit)
    return len(files)


def verify_canonical(jobs):
    tree = TI.TreeIndex.native(tuple(TI.load_corpus(OLD.CORPUS)))
    sections = [n for n in tree.nodes.values() if n['kind'] == 'section']
    require(len(sections) == len(jobs), 'Canonical document count changed')
    for job, section in zip(jobs, sections):
        request = tree.grouping_request(section['node_id'])
        require(job['request'] == request and job['request_sha256'] == OLD.digest(request),
                f'Canonical source/order mismatch at {job["job_id"]}')
        require(job['document_id'] == section['document_id'] and
                job['parent_node_id'] == section['node_id'] and job['chunk_count'] == len(request['chunks']),
                'Canonical job metadata changed')


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(OLD.MODEL), local_files_only=True, trust_remote_code=False)


def render_job(tok, job):
    prompt = OLD.render(tok, TI.boundary_grouping_messages(job['request']), thinking=False)
    ids = tok(prompt, add_special_tokens=False, truncation=False)['input_ids']
    require(len(ids) == job['input_tokens'], 'Full input tokenization changed')
    return prompt, ids


def inspect(run, *, model_hashes=False):
    require(not sys.flags.optimize, 'Python -O disables historical assertions; refuse')
    manifest = read(run / 'resume_manifest.json')
    require(manifest['schema'] == 'tree_a_v2_resume_overlay_v1' and manifest['output_limit'] == OUTPUT_LIMIT,
            'Wrong resume manifest or budget')
    verify(manifest['protected_files'] + manifest['code_files'])
    actual = sorted(str(p.resolve()) for p in OLD.OUT.rglob('*') if p.is_file())
    require(actual == sorted(r['path'] for r in manifest['protected_files']), 'Original run file set changed')
    plan, jobs = OLD.load_plan_jobs()  # Old runner and original plan remain unchanged.
    count = validate_prefix(OLD.RESULTS, jobs)
    require(count == manifest['frozen_completed'] == 151, 'Frozen 151-result prefix changed')
    require(read(OLD.OUT/'failure.json')['job_id'] == count+1 == 152, 'Unreviewed failure identity')
    failure = read(OLD.OUT/'rejected.json')
    require(failure['document_id'] == jobs[count]['document_id'] and
            failure['request_sha256'] == jobs[count]['request_sha256'] and not failure['accepted'],
            'Rejected request identity changed')
    verify_canonical(jobs)
    asset = read(manifest['asset_receipt']['path'])
    verify([manifest['asset_receipt']])
    for name, row in asset['files'].items():
        path = OLD.MODEL / name
        require(path.is_file() and path.stat().st_size == row['bytes'], 'Model size changed: ' + name)
        if model_hashes or not name.endswith('.safetensors'):
            require(OLD.sha(path) == row['sha256'], 'Model SHA changed: ' + name)
    require(all(importlib.metadata.version(n) == v for n,v in manifest['environment'].items()),
            'Environment version changed')
    completed = count
    commits = sorted((run / 'per_document').glob('*.json')) if (run / 'per_document').exists() else []
    require([p.name for p in commits] == [f'{i:04d}.json' for i in range(count+1, count+len(commits)+1)],
            'Overlay has a gap or duplicate')
    tok = tokenizer() if commits else None
    for path in commits:
        receipt = read(path)
        raw_path = Path(receipt['result']['path'])
        require(raw_path.is_relative_to((run/'attempts').resolve()), 'Foreign attempt path')
        verify([receipt['result']])
        result = read(raw_path)
        require(receipt['job_id'] == int(path.stem), 'Commit identity mismatch')
        validate_result(jobs[int(path.stem)-1], result, limit=OUTPUT_LIMIT, terminal_proof=True)
        require(tok.decode(result['output_token_ids'],skip_special_tokens=True) == result['raw'],
                'Stored raw text differs from output token IDs')
        completed += 1
    return manifest, jobs, completed


def check_approval(run, path, completed, total):
    approval = read(path)
    require(approval.get('approved') is True and approval.get('closed') is False and
            bool(approval.get('user_confirmation')), 'This GPU batch has not been explicitly approved')
    require(approval.get('manifest') == record(run/'resume_manifest.json'), 'Approval manifest mismatch')
    require(approval.get('reviewed_failure') == record(OLD.OUT/'failure.json') and
            approval.get('reviewed_rejected') == record(OLD.OUT/'rejected.json'), 'Failed #152 must be reviewed')
    ids = approval.get('job_ids', [])
    require(type(ids) is list and bool(ids) and all(type(i) is int for i in ids) and
            ids == list(range(completed+1, completed+len(ids)+1)) and ids[-1] <= total,
            'Approval must name exactly the next continuous, uncompleted jobs')
    require(approval.get('physical_gpu') == 1 and approval.get('max_new_tokens') == OUTPUT_LIMIT and
            approval.get('max_calls') == len(ids), 'GPU scope/budget mismatch')
    require(type(approval.get('hard_limit_seconds')) is int and 0 < approval['hard_limit_seconds'] <= 43200 and
            approval.get('per_call_seconds') == 300, 'Missing explicit time budget')
    if completed == 151:
        require(ids == [152] and approval['hard_limit_seconds'] <= 900,
                'First batch must only retry #152, at most 15 minutes; no automatic 177-doc continuation')
    for batch in (run/'attempts').glob('*') if (run/'attempts').exists() else []:
        require((batch/'complete.json').exists() or (batch/'cpu_recovered.json').exists(),
                'Unresolved previous attempt; CPU review required: ' + str(batch))
        require(not (batch/'failure.json').exists(), 'A new failure needs a new reviewed repair package')
    return approval


def publish(run, job, raw_path):
    result = read(raw_path)
    validate_result(job, result, limit=OUTPUT_LIMIT, terminal_proof=True)
    write_new(run/'per_document'/f'{job["job_id"]:04d}.json',
              dict(job_id=job['job_id'], document_id=job['document_id'], result=record(raw_path)))


def generate(job, torch, model, tok, stops):
    prompt, ids = render_job(tok, job)
    require(job['input_tokens'] + OUTPUT_LIMIT <= model.config.text_config.max_position_embeddings,
            'Context overflow')
    inputs = tok(prompt, add_special_tokens=False, truncation=False, return_tensors='pt')
    inputs = {k: v.to('cuda:0') for k,v in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    tick = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=OUTPUT_LIMIT, do_sample=False,
            eos_token_id=stops, pad_token_id=(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
    torch.cuda.synchronize()
    out_ids = output[0, len(ids):].tolist()
    result = {k: job[k] for k in ('job_id','document_id','request_sha256','input_tokens')}
    result.update(raw=tok.decode(out_ids, skip_special_tokens=True), output_token_ids=out_ids,
        eos_token_ids=stops, output_tokens=len(out_ids), max_new_tokens=OUTPUT_LIMIT,
        stop_reason='eos' if out_ids and out_ids[-1] in stops else 'length_or_other',
        elapsed_seconds=time.monotonic()-tick, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, accepted=False)
    try:
        require(result['stop_reason']=='eos', 'No verified EOS; output may be truncated')
        result['groups']=TI.boundary_groups_to_positions(job['request'], json.loads(result['raw']))['groups']
        result['accepted']=True
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
    return result


def recover_cpu(run, batch_id):
    """Only commit an already persisted valid response, never generate/retry on recovery."""
    require(Path(batch_id).name == batch_id, 'Invalid batch ID')
    batch = run/'attempts'/batch_id
    require(not (batch/'failure.json').exists(), 'Recorded failure requires further explicit review')
    manifest, jobs, completed = inspect(run)
    approval = read(batch/'approval.json')
    require(approval['manifest']==record(run/'resume_manifest.json'), 'Attempt identity changed')
    ids = approval['job_ids']
    require(ids == list(range(ids[0],ids[-1]+1)) and ids[0]<=completed+1<=ids[-1]+1, 'Recovery sequence changed')
    tok = tokenizer()
    for i in ids:
        raw = batch/f'{i:04d}'/'result.json'
        require(raw.exists(), 'No persisted output; cannot infer success or retry automatically')
        result = read(raw)
        validate_result(jobs[i-1], result, limit=OUTPUT_LIMIT, terminal_proof=True)
        require(tok.decode(result['output_token_ids'],skip_special_tokens=True)==result['raw'], 'Token/raw mismatch')
        if i<=completed:
            require(read(run/'per_document'/f'{i:04d}.json')['result']==record(raw), 'Different committed response')
        else:
            require(i==completed+1, 'Cannot skip a failed document')
            publish(run,jobs[i-1],raw);completed=i
    write_new(batch/'cpu_recovered.json',dict(completed=completed, model_calls=0,
              reason='Explicit CPU-only commit recovery; original raw output unchanged'))


def execute(run, approval_path):
    # Reject unapproved execution before any GPU query, model import/load or new output.
    require(read(approval_path).get('approved') is True, 'GPU not approved; CPU-only task')
    with locked(OLD.OUT/'.run.lock', existing=True), locked(run/'.overlay.lock'):
        manifest,jobs,completed=inspect(run)
        approval=check_approval(run,approval_path,completed,len(jobs))
        inspect(run,model_hashes=True)  # All 18 weight hashes, not path name alone.
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='1', 'Only physical GPU1 is allowed')
        batch_id=OLD.sha(approval_path)
        batch=run/'attempts'/batch_id
        batch.mkdir(parents=True,exist_ok=False)  # Approval is one-shot, even after process death.
        write_new(batch/'approval.json',approval)
        write_new(batch/'started.json',dict(pid=os.getpid(),unix_time=time.time(),completed=completed))
        gpu_lock=None
        previous_handler=None
        def timeout(*_):
            raise TimeoutError('Activity/call deadline reached; stop without retry')
        try:
            from scripts.watch_gpu import read_snapshot,is_idle
            lock_dir=ROOT/'artifacts/tmux/tree04_parallel_gpu_locks'
            lock_dir.mkdir(parents=True,exist_ok=True)
            gpu_lock=(lock_dir/'gpu1.lock').open('a+b')
            fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            snapshots=[]
            for index in range(2):
                snap=read_snapshot((1,))[1];snapshots.append(snap)
                require(is_idle(snap,max_memory_mib=0) and snap['total']>=80000, 'GPU1 is not strictly idle A10080GB-size')
                if index==0:time.sleep(30)
            require(snapshots[0]['uuid']==snapshots[1]['uuid'],'GPU identity changed')
            last=read_snapshot((1,))[1]
            require(last['uuid']==snapshots[0]['uuid'] and is_idle(last,max_memory_mib=0),'GPU1 busy before loading')
            write_new(batch/'idle_checks.json',dict(checks=snapshots,preload=last,interval_seconds=30))
            previous_handler=signal.signal(signal.SIGALRM,timeout)
            deadline=time.monotonic()+approval['hard_limit_seconds']
            signal.alarm(approval['hard_limit_seconds'])
            import torch
            require(torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0),
                    'Expected exactly the approved A100 GPU')
            torch,model,tok,stops=OLD.build_model()
            require(stops==eos_ids(),'Loaded EOS set changed')
            for i in approval['job_ids']:
                target=batch/f'{i:04d}'
                prompt,_=render_job(tok,jobs[i-1])
                write_new(target/'started.json',dict(job_id=i,request_sha256=jobs[i-1]['request_sha256'],prompt=prompt))
                remaining=deadline-time.monotonic()
                require(remaining>0,'Activity deadline exceeded')
                signal.alarm(max(1,math.ceil(min(300,remaining))))
                result=generate(jobs[i-1],torch,model,tok,stops)
                write_new(target/'result.json',result)  # Raw survives even if validation rejects.
                validate_result(jobs[i-1],result,limit=OUTPUT_LIMIT,terminal_proof=True)
                publish(run,jobs[i-1],target/'result.json')
                print(f'accepted {i}/{len(jobs)}; {result["output_tokens"]} output tokens',flush=True)
            write_new(batch/'complete.json',dict(job_ids=approval['job_ids'],remaining=329-approval['job_ids'][-1],
                       next_batch_automatically_started=False))
        except BaseException as exc:
            # Includes interrupted call; no automatic retry and no deletion of started/raw files.
            signal.alarm(0)
            write_new(batch/'failure.json',dict(error_type=type(exc).__name__,error=str(exc),action='stop_requires_review'))
            raise
        finally:
            signal.alarm(0)
            if previous_handler is not None:signal.signal(signal.SIGALRM,previous_handler)
            if gpu_lock is not None:gpu_lock.close()
        # Process exits; no finalize of the original run, no embedding or continuation.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=DEFAULT)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--execute',action='store_true')
    group.add_argument('--recover-cpu',metavar='BATCH_ID')
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--verify-model-hashes',action='store_true')
    args=parser.parse_args();run=args.audit.resolve()
    if args.execute:
        execute(run,args.approval or run/'gpu_approval_152.json')
    elif args.recover_cpu:
        with locked(OLD.OUT/'.run.lock',existing=True),locked(run/'.overlay.lock'):
            recover_cpu(run,args.recover_cpu)
    else:
        manifest,jobs,completed=inspect(run,model_hashes=args.verify_model_hashes)
        print(json.dumps(dict(status='CPU_verified_only',completed=completed,next_job=completed+1,
              remaining=len(jobs)-completed,output_limit=OUTPUT_LIMIT,gpu_started=False,
              original_run_untouched=True),ensure_ascii=False))


if __name__=='__main__':main()
