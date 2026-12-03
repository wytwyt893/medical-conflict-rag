#!/usr/bin/env python3
"""Explicitly authorized continuation; original inference runner stays unchanged."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
import run_overnight_qwen as W

C = W.RUN/'continuation_02'
REPO = 'Qwen/Qwen3-30B-A3B-Instruct-2507'
REV = '0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe'
DEST = Path('/data/setr_repro/models/Qwen3-30B-A3B-Instruct-2507')

def verify(p, entry):
    assert p.stat().st_size == entry['size'], str(p)
    h = W.sha(p)
    if entry.get('lfs'):
        assert h == entry['lfs']['sha256'], str(p)
    else:
        data = p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() == entry['blobId'], str(p)
    return h

def deploy():
    info = W.load(C/'a3b_locked_metadata.json')
    assert info['sha'] == REV and info['id'] == REPO
    owner = W.load(W.RUN/'qwen_a3b_download_owner.json')
    assert owner == dict(repo=REPO, revision=REV, path=str(DEST))
    ms = {x['Path']:x for x in W.load(W.RUN/'qwen_a3b_modelscope_metadata.json')['Data']['Files']}
    hashes, downloaded = {}, []
    for e in info['siblings']:
        n = e['rfilename']
        if n == '.gitattributes': continue
        p = DEST/n
        if not p.exists():
            assert not n.endswith('.safetensors'), 'Missing weights: stop rather than redownload'
            tmp = p.with_name(p.name+'.continuation02.partial')
            assert not tmp.exists(), 'Interrupted download needs review'
            url = f'https://huggingface.co/{REPO}/resolve/{REV}/{n}'
            print('DOWNLOAD_MISSING', n, flush=True)
            args = ['curl','-fLsS','--connect-timeout','20','--max-time','180','--retry','0']
            ret = subprocess.run(args+[url,'-o',str(tmp)])
            if ret.returncode:
                if tmp.exists(): shutil.copy2(tmp, C/(n+'.hf_failed.partial'))
                item = ms[n]
                url = f'https://modelscope.cn/models/{REPO}/resolve/{item["Revision"]}/{n}'
                subprocess.run(args+['--noproxy','*',url,'-o',str(tmp)],check=True)
            verify(tmp,e)  # Includes exact pinned HF Git blob identity for small files.
            assert not p.exists()
            tmp.rename(p)
            downloaded.append(dict(name=n,source=url))
        hashes[n] = verify(p,e)
        print('VERIFIED',n,flush=True)
    idx = W.load(DEST/'model.safetensors.index.json')
    assert set(idx['weight_map'].values()) <= set(hashes)
    assert len([n for n in hashes if n.endswith('.safetensors')]) == 16
    receipt = dict(status='complete',repo=REPO,revision=REV,path=str(DEST),sha256=hashes,
                   official_lfs_verified=True,official_git_blobs_verified=True,
                   downloaded=downloaded,weight_bytes=sum((DEST/n).stat().st_size for n in hashes if n.endswith('.safetensors')),
                   reviewed_continuation=True,time=W.now())
    old = W.RUN/'qwen_a3b_deployment.json'
    archive = C/'previous_failed_deployment.json'
    assert not archive.exists(), 'Continuation already attempted; inspect before restart'
    shutil.copy2(old, archive)
    W.save(C/'deployment_verified.json',receipt)
    W.save(old,receipt)
    return receipt

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    W.check_sources()
    for p,h in W.load(W.RUN/'cpu_ready.json')['code_sha256'].items(): assert W.sha(Path(p))==h,p
    W.save(C/'authorization.json',dict(approved=True,time=W.now(),physical_gpu=0,
        scope='User approved missing-file completion, original A3B longest-3 smoke then 705 total; offline common citation diagnostics',
        generation=W.GEN,max_new_generations=705,unchanged_runner_sha=W.sha(W.HERE/'run_overnight_qwen.py')))
    W.status(C/'status.json','deployment_verification')
    deploy()
    out = W.RUN/'qwen_a3b'
    out.mkdir(exist_ok=True)
    W.status(C/'status.json','running_a3b')
    with (C/'worker.log').open('x') as log:
        p = subprocess.Popen([sys.executable,'-B','-u',str(W.HERE/'run_overnight_qwen.py'),
                              'worker','--model','qwen_a3b','--resume-reviewed'],
                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        W.save(C/'process.json',dict(parent_pid=os.getpid(),worker_pid=p.pid,physical_gpu=0,time=W.now()))
        try: rc=p.wait(timeout=24*3600)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM)
            try: p.wait(timeout=30)
            except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL);p.wait()
            rc=124
    W.status(C/'status.json','inference_finished' if rc==0 else 'inference_failed',returncode=rc)
    # CPU diagnostics are independently prepared while GPU inference runs.
    deadline=time.monotonic()+3600
    while not (C/'diagnostics_ready.json').exists():
        if time.monotonic()>deadline: raise TimeoutError('CPU diagnostics readiness deadline')
        time.sleep(10)
    ready=W.load(C/'diagnostics_ready.json')
    for path,h in ready['code_sha256'].items(): assert W.sha(Path(path))==h,path
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    score=subprocess.run([sys.executable,'-B',str(W.HERE/'diagnose_reasoner_citations.py'),
                          '--output',str(C/'final_diagnostics'),'--update-report'],env=env)
    W.status(C/'status.json','complete' if rc==0 and score.returncode==0 else 'stopped_with_failure',
             inference_returncode=rc,scoring_returncode=score.returncode)

if __name__=='__main__':
    try: main()
    except BaseException as exc:
        W.status(C/'status.json','failed',error=repr(exc))
        raise
