#!/usr/bin/env python3
"""Official HF metadata; identical LFS bytes from Qwen's official ModelScope repo."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
import requests
from huggingface_hub import HfApi, hf_hub_download
from deploy_overnight_qwen import ROOT, RUN, MODELS, SPECS, save, digest

def deploy(key,repo,revision):
    started=time.monotonic()
    dest=MODELS/repo.split('/')[-1]
    receipt=RUN/f'{key}_deployment.json'
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['status']!='complete': raise RuntimeError('Previous failed deployment requires explicit review')
        assert old['repo']==repo and old['revision']==revision
        for name,h in old['sha256'].items(): assert digest(dest/name)==h
        return old
    # Only the exact directories created by this batch may be continued.
    owner=RUN/f'{key}_download_owner.json'
    identity=dict(repo=repo,revision=revision,path=str(dest))
    if owner.exists(): assert json.loads(owner.read_text())==identity
    elif dest.exists() and any(dest.iterdir()):
        previous=json.loads((RUN/'deployment_status.json').read_text())
        assert previous.get('model')==repo and previous.get('stage')=='downloading', 'Unowned model path'
        save(owner,identity)
    else:
        save(owner,identity)
    dest.mkdir(exist_ok=True)
    info=HfApi().model_info(repo,revision=revision,files_metadata=True)
    assert info.sha==revision
    session=requests.Session();session.trust_env=False
    response=session.get(f'https://modelscope.cn/api/v1/models/{repo}/repo/files',
                         params={'Revision':'master','Recursive':'true'},timeout=60)
    response.raise_for_status()
    mirror=response.json();assert mirror['Success']
    save(RUN/f'{key}_modelscope_metadata.json',mirror)
    ms={x['Path']:x for x in mirror['Data']['Files']}
    save(RUN/'deployment_status.json',dict(stage='downloading',model=repo,transport='official ModelScope direct, HF SHA locked'))
    print(f'DIRECT_DOWNLOAD {repo}@{revision} -> {dest}',flush=True)
    entries=[e for e in info.siblings if e.rfilename!='.gitattributes']
    def download(entry):
        name=entry.rfilename;p=dest/name
        if entry.lfs:
            expected=entry.lfs.sha256
            if p.exists():
                assert p.stat().st_size==entry.size and digest(p)==expected, f'Existing file mismatch: {p}'
                return name,expected,'existing HF-verified'
            item=ms[name]
            assert item['Sha256']==expected and item['Size']==entry.size, f'Mirror identity mismatch: {name}'
            url=f'https://modelscope.cn/models/{repo}/resolve/{item["Revision"]}/{name}'
            tmp=p.with_name(p.name+'.official-download.partial')
            print(f'FILE_START {name} bytes={entry.size}',flush=True)
            subprocess.run(['curl','--noproxy','*','-fL','--connect-timeout','30','--max-time','7200',
                            '--retry','0','--silent','--show-error',url,'-o',str(tmp)],check=True)
            assert tmp.stat().st_size==entry.size and digest(tmp)==expected, f'Download identity mismatch: {name}'
            assert not p.exists()
            tmp.rename(p)
            print(f'FILE_VERIFIED {name}',flush=True)
            return name,expected,url
        # Tiny config/tokenizer/license files come from the exact pinned HF revision.
        downloaded=Path(hf_hub_download(repo,filename=name,revision=revision,local_dir=dest))
        assert downloaded.stat().st_size==entry.size
        return name,digest(downloaded),f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    hashes={};sources={}
    # Bound download concurrency; this does not create model/GPU concurrency.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for name,h,url in pool.map(download,entries):
            hashes[name]=h;sources[name]=url
    idx=json.loads((dest/'model.safetensors.index.json').read_text())
    assert all(name in hashes for name in set(idx['weight_map'].values()))
    result=dict(status='complete',repo=repo,revision=revision,path=str(dest),sha256=hashes,
                sources=sources,official_lfs_verified=True,elapsed_seconds=time.monotonic()-started,
                weight_bytes=sum(p.stat().st_size for p in dest.glob('*.safetensors')))
    save(receipt,result)
    print('DEPLOYMENT_COMPLETE',repo,flush=True)
    return result

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    state={}
    for key,repo,revision in SPECS:
        try: state[key]=deploy(key,repo,revision)
        except Exception as exc:
            state[key]=dict(status='failed',repo=repo,revision=revision,error=repr(exc))
            save(RUN/f'{key}_deployment.json',state[key])
            print('DEPLOYMENT_FAILED',repo,repr(exc),flush=True)
    save(RUN/'deployment_status.json',dict(stage='finished',models=state))

if __name__=='__main__': main()
