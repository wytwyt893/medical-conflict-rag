#!/usr/bin/env python3
"""GPU0-only, frozen-message Reasoner replay. Gold is read only by CPU scorer."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = Path('/data/wyt/medical_conflict_rag')
HERE = Path(__file__).resolve().parent
RUN = ROOT/'artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01'
GPU_UUID = 'GPU-628327af-6e58-d49d-6c43-aef764bd3e3d'
spec = importlib.util.spec_from_file_location('original_replay', HERE/'run_g1_reasoner27b_full.py')
OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
load, sha, fingerprint, readl, index = OLD.load, OLD.sha, OLD.fingerprint, OLD.readl, OLD.index
KEYS = ['qwen8', 'qwen_a3b']
GEN = dict(dtype='bfloat16', attention='sdpa', batch_size=1, do_sample=False,
           num_beams=1, enable_thinking=False, max_new_tokens=1024, use_cache=True,
           physical_gpu=0, automatic_retry=False, retrieval_calls=0)

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def status(path, stage, **extra):
    save(path, dict(stage=stage, updated_at=now(), pid=os.getpid(), **extra))

def check_sources():
    plan = load(RUN/'experiment_manifest.json')
    for p, digest in plan['source_sha256'].items():
        if sha(Path(p)) != digest:
            raise RuntimeError(f'Frozen source identity changed: {p}')
    return plan

def frozen_parser():
    sys.path.insert(0, str(RUN))
    from frozen_g1.adapters import parse_answer
    from frozen_g1.contracts import RawOutput
    return parse_answer, RawOutput

def validate(raw, messages):
    """Reuse original G1 answer/citation/EOS gate, no answer repair."""
    parse_answer, RawOutput = frozen_parser()
    try:
        payload = json.loads(messages[1]['content'])
        evidence = [SimpleNamespace(evidence_id=e['evidence_id']) for e in payload['EVIDENCE']]
        parsed = parse_answer(RawOutput(raw['text'], raw['finish_reason']), evidence)
        ans = OLD.answer(parsed.answer)
        if ans is None:
            raise ValueError('Invalid displayed MCQ answer')
        return dict(valid=True, answer=ans, citations=list(parsed.citation_ids), error=None)
    except Exception as exc:
        return dict(valid=False, answer=None, citations=None, error=f'{type(exc).__name__}: {exc}')

def gpu_snapshot():
    out = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True).strip().split(', ')
    uuid, name, used, total, util = out
    proc = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    own_gpu = [s for s in proc.splitlines() if s.startswith(uuid)]
    assert uuid == GPU_UUID and 'A100' in name and int(total) >= 80000
    return dict(uuid=uuid, name=name, used_mib=int(used), utilization=int(util), processes=own_gpu, time=now())

def wait_gpu(out):
    started = time.monotonic()
    while time.monotonic()-started < 12*3600:
        first = gpu_snapshot()
        idle = lambda x: x['used_mib'] == 0 and x['utilization'] == 0 and not x['processes']
        if idle(first):
            time.sleep(30)
            second = gpu_snapshot()
            if idle(second):
                save(out/'gpu_idle_checks.json', [first, second])
                return
        status(out/'status.json', 'waiting_gpu0', gpu=first)
        print('WAIT_GPU0', first, flush=True)
        time.sleep(30)
    raise TimeoutError('GPU0 did not become strictly idle within 12 hours')

def completed_rows(out, rows, cfg_hash):
    result = {}
    for p in sorted((out/'per_question').glob('*.json')):
        record = load(p)
        receipt = record.pop('record_sha256')
        assert fingerprint(record) == receipt, p
        qid = record['question_id']
        assert qid in rows and qid not in result, qid
        assert p.stem == hashlib.sha256(qid.encode()).hexdigest(), p
        assert record['messages_sha256'] == rows[qid]['messages_sha256'], qid
        assert record['run_identity'] == cfg_hash, qid
        result[qid] = record
    return result

def worker(key, resume_reviewed=False):
    assert key in KEYS and os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    plan = check_sources()
    out = RUN/key
    out.mkdir(exist_ok=True)
    if (out/'status.json').exists() and load(out/'status.json')['stage'] == 'complete':
        print(f'{key}: already complete; no GPU load', flush=True)
        return
    if (out/'failure.json').exists() and not resume_reviewed:
        raise RuntimeError('Failed run requires explicit --resume-reviewed; no automatic retry')
    deploy = load(RUN/f'{key}_deployment.json')
    assert deploy['status'] == 'complete'
    model_path = Path(deploy['path'])
    assert model_path.parent == Path('/data/setr_repro/models')
    for name, digest in deploy['sha256'].items():
        assert sha(model_path/name) == digest, name
    from transformers import AutoTokenizer, AutoConfig
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    tc = getattr(config, 'text_config', config)
    context = tc.max_position_embeddings
    rows = index(readl(OLD.D/'runtime_inputs.jsonl'))
    assert len(rows) == 705
    lengths = {}
    for qid, row in rows.items():
        assert fingerprint(row['messages']) == row['messages_sha256']
        ids = tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=False)
        assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
        if len(ids)+1024 > context:
            raise RuntimeError(f'Native context incompatible (no truncation): {qid}: {len(ids)}+1024>{context}')
        lengths[qid] = len(ids)
    order = sorted(rows, key=lambda q: (-lengths[q], q))
    smoke_ids = order[:3]
    identity = dict(model_repo=deploy['repo'], model_revision=deploy['revision'],
                    model_files_sha256=deploy['sha256'], generation=GEN, native_context=context,
                    input_sha256=plan['runtime_sha256'], code_sha256=plan['code_sha256'], smoke_ids=smoke_ids)
    cfg_hash = fingerprint(identity)
    if (out/'manifest.json').exists():
        assert load(out/'manifest.json') == identity
    else:
        save(out/'manifest.json', identity)
    save(out/'input_lengths.json', dict(lengths=lengths, smoke_ids=smoke_ids, max_input=max(lengths.values()),
                                      model_context=context, truncation=False))
    (out/'per_question').mkdir(exist_ok=True)
    done = completed_rows(out, rows, cfg_hash)
    if (out/'inflight.json').exists():
        inflight = load(out/'inflight.json')
        if inflight['question_id'] not in done and not resume_reviewed:
            raise RuntimeError('Uncommitted interrupted call: explicit --resume-reviewed required')
        archive = out/'resume_history'/str(time.time_ns())
        archive.mkdir(parents=True)
        (out/'inflight.json').rename(archive/'inflight.json')
    if resume_reviewed and (out/'failure.json').exists():
        archive = out/'resume_history'/str(time.time_ns())
        archive.mkdir(parents=True)
        (out/'failure.json').rename(archive/'failure.json')
    # A completed failed smoke never becomes an automatic full-run approval on resume.
    for qid in smoke_ids:
        if qid in done and not done[qid]['validation']['valid']:
            raise RuntimeError('Existing smoke output failed validation; cannot enter Full')
    lock_dir = ROOT/'artifacts/tmux/tree04_parallel_gpu_locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir/'gpu0.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    wait_gpu(out)
    before_load = gpu_snapshot()
    assert before_load['used_mib'] == 0 and before_load['utilization'] == 0 and not before_load['processes']
    import torch
    import transformers
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    actual = str(torch.cuda.get_device_properties(0).uuid)
    assert actual.lower().removeprefix('gpu-') == GPU_UUID.lower().removeprefix('gpu-'), actual
    save(out/'environment.json', dict(torch=torch.__version__, transformers=transformers.__version__,
                                    cuda=torch.version.cuda, physical_gpu=0, visible_uuid=actual,
                                    python=sys.version, started_at=now(), pid=os.getpid()))
    status(out/'status.json', 'loading_model', completed=len(done), target=705)
    tload = time.monotonic()
    model_cls = getattr(transformers, config.architectures[0])
    model = model_cls.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.bfloat16,
                                      device_map={'':0}, attn_implementation='sdpa')
    model.eval()
    load_seconds = time.monotonic()-tload
    save(out/'effective_generation_config.json', model.generation_config.to_dict())
    started = time.monotonic()
    def alarm_handler(signum, frame):
        raise TimeoutError('Single Reasoner call exceeded 600 seconds')
    signal.signal(signal.SIGALRM, alarm_handler)
    for qid in order:
        if qid in done:
            continue
        row = rows[qid]
        phase = 'smoke' if qid in smoke_ids else 'full'
        if phase == 'full':
            assert all(q in done and done[q]['validation']['valid'] for q in smoke_ids)
        status(out/'status.json', phase, completed=len(done), target=705, question_id=qid,
               load_seconds=load_seconds, elapsed_seconds=time.monotonic()-started)
        ids = tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=False)
        assert len(ids) == lengths[qid]
        save(out/'inflight.json', dict(question_id=qid, phase=phase, started_at=now(), run_identity=cfg_hash))
        input_ids = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        attention_mask = torch.ones_like(input_ids)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        signal.alarm(600)
        try:
            with torch.inference_mode():
                generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                           do_sample=False, num_beams=1, max_new_tokens=1024, use_cache=True)
            torch.cuda.synchronize()
        finally:
            signal.alarm(0)
        elapsed = time.monotonic()-t0
        new_ids = generated[0, len(ids):].tolist()
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        finish = 'stop' if new_ids and new_ids[-1] in eos else 'length' if len(new_ids)>=1024 else 'unknown'
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        raw = dict(text=text, finish_reason=finish)
        checked = validate(raw, row['messages'])
        legacy, valid_json = OLD.parse_raw(raw)
        record = dict(question_id=qid, messages_sha256=row['messages_sha256'], run_identity=cfg_hash,
                      raw=raw, validation=checked, parsed_diagnostic=legacy, json_valid=valid_json,
                      input_tokens=len(ids), output_tokens=len(new_ids), output_token_ids=new_ids,
                      elapsed_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), phase=phase,
                      completed_at=now(), generation_source='frozen_message_replay')
        path = out/'per_question'/f'{hashlib.sha256(qid.encode()).hexdigest()}.json'
        assert not path.exists(), path
        save(path, dict(record, record_sha256=fingerprint(record)))
        done[qid] = record
        (out/'inflight.json').unlink()
        print(f'{key} DONE {len(done)}/705 phase={phase} input={len(ids)} output={len(new_ids)} '
              f'valid={checked["valid"]} seconds={elapsed:.2f} reserved={record["peak_reserved_bytes"]/2**30:.2f}GiB', flush=True)
        del generated, input_ids, attention_mask
        if phase == 'smoke' and not checked['valid']:
            raise RuntimeError(f'Smoke output failure: {qid}: {checked["error"]}')
        if all(q in done for q in smoke_ids) and not (out/'smoke_acceptance.json').exists():
            save(out/'smoke_acceptance.json', dict(passed=True, ids=smoke_ids, reused_in_full=True,
                                                max_input=max(lengths[q] for q in smoke_ids), time=now()))
        status(out/'status.json', phase, completed=len(done), target=705, load_seconds=load_seconds,
               generation_seconds=sum(x['elapsed_seconds'] for x in done.values()))
    assert set(done) == set(rows)
    output = out/'reasoner_outputs.jsonl'
    if not output.exists():
        temp = output.with_suffix('.jsonl.tmp')
        with temp.open('x') as f:
            for qid in sorted(done):
                f.write(json.dumps(done[qid], ensure_ascii=False)+'\n')
            f.flush(); os.fsync(f.fileno())
        temp.replace(output)
    else:
        assert index(readl(output)) == done
    status(out/'status.json', 'complete', completed=705, target=705,
           output_sha256=sha(output), load_seconds=load_seconds,
           generation_seconds=sum(x['elapsed_seconds'] for x in done.values()))

def queue():
    ready = load(RUN/'cpu_ready.json')
    for p, digest in ready['code_sha256'].items():
        assert sha(Path(p)) == digest, p
    check_sources()
    results = {}
    save(RUN/'queue_identity.json', dict(pid=os.getpid(), started_at=now(), physical_gpu=0,
                                       approved=True, scope='705 frozen messages per new model; no retry, no upstream'))
    for key in KEYS:
        deploy = load(RUN/f'{key}_deployment.json')
        if deploy['status'] != 'complete':
            results[key] = dict(stage='deployment_failed', error=deploy.get('error'))
            continue
        status(RUN/'status.json', 'running_model', model=key, results=results)
        out = RUN/key
        out.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID')
        with (out/'worker.log').open('a') as log:
            proc = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker','--model',key],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(out/'process.json', dict(pid=proc.pid, physical_gpu=0, started_at=now()))
            try:
                code = proc.wait(timeout=24*3600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                code = 124
                save(out/'failure.json', dict(error='24h worker watchdog timeout', time=now()))
        results[key] = dict(returncode=code, status=load(out/'status.json') if (out/'status.json').exists() else None)
        # A failed worker is never retried. The next independent model may run after idle checks.
        status(RUN/'status.json', 'model_finished', model=key, results=results)
    status(RUN/'status.json', 'scoring', results=results)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable,'-B','-u',str(HERE/'score_overnight_qwen.py')], env=env)
    status(RUN/'status.json', 'finished' if p.returncode == 0 else 'scoring_failed', results=results,
           scoring_returncode=p.returncode, report='docs/G1_Reasoner消融-2026-12-02.md')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['queue','worker'])
    parser.add_argument('--model', choices=KEYS)
    parser.add_argument('--resume-reviewed', action='store_true')
    args = parser.parse_args()
    if args.mode == 'queue':
        queue()
    else:
        try:
            worker(args.model, args.resume_reviewed)
        except BaseException as exc:
            out = RUN/args.model
            save(out/f'failure_{time.time_ns()}.json', dict(error=repr(exc), time=now(), traceback=traceback.format_exc()))
            save(out/'failure.json', dict(error=repr(exc), time=now(), automatic_retry=False))
            status(out/'status.json', 'failed', error=repr(exc),
                   completed=len(list((out/'per_question').glob('*.json'))), target=705)
            traceback.print_exc()
            sys.exit(1)
