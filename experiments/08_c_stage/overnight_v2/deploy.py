"""Download pinned public weights only; verify LFS SHA or Git blob before publication."""
import hashlib,json,subprocess,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'artifacts/runs/08_c_stage/c_dual_20261208_01'
META=json.loads((RUN/'hf35.json').read_text())
REV='2508b2437e382c605eb0fc52b83f5545960f6b4a'
assert META['sha']==REV
MODEL=ROOT/'artifacts/models/qwen35_35b_a3b'/REV
def fetch(x):
    n=x['rfilename'];assert Path(n).name==n
    p=MODEL/n;t=p.with_suffix(p.suffix+'.partial')
    if not p.exists():
        url='https://huggingface.co/Qwen/Qwen3.5-35B-A3B/resolve/'+REV+'/'+n
        subprocess.run(['curl','--fail','--location','--silent','--show-error','--retry','2','--connect-timeout','20','--max-time','5400','-C','-','-o',str(t),url],check=True)
    f=p if p.exists() else t
    assert f.stat().st_size==x['size'],n
    h=hashlib.sha256() if 'lfs' in x else hashlib.sha1(f'blob {x["size"]}\0'.encode())
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(8388608),b''):h.update(b)
    assert h.hexdigest()==(x['lfs']['sha256'] if 'lfs' in x else x['blobId']),n
    if f==t:t.rename(p)
    print('verified',n,flush=True)
if __name__=='__main__':
    MODEL.mkdir(parents=True,exist_ok=True)
    files=[x for x in META['siblings'] if x['rfilename']!='.gitattributes']
    with ThreadPoolExecutor(3) as ex:list(ex.map(fetch,sorted(files,key=lambda x:x['size'])))
    (RUN/'35b_ready.json').write_text(json.dumps(dict(path=str(MODEL),revision=REV,files=len(files))))
