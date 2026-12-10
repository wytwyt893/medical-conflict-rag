"""Single-model, serial, local Oracle-Claim smoke. Requires a separately approved manifest."""
from inputs import *
import argparse,fcntl,os,signal,subprocess,time,uuid
from contextlib import contextmanager
ROOT_REPO=ROOT.parents[2]
def locked(path):
    path.parent.mkdir(exist_ok=True,parents=True)
    f=path.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f
def atomic(p,x):
    tmp=p.with_name(p.name+'.tmp.'+str(os.getpid()));dump(tmp,x);os.replace(tmp,p)
def exclusive(p,x):
    with p.open('x') as f:json.dump(x,f);f.flush();os.fsync(f.fileno())
def keysig(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def idle(i):
    def sm(*args):return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=15).strip()
    uuid,name,used,util=sm('-i',str(i),'--query-gpu=uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits').split(', ')
    processes=sm('-i',str(i),'--query-compute-apps=pid','--format=csv,noheader')
    return uuid if 'A100' in name and '80GB' in name and used=='0' and util=='0' and not processes else None
def checked_scope(model,gpu):
    manifest=ROOT/'configs/smoke_manifest.json';a=read(ROOT/'configs/gpu_approval.json')
    if a.get('approved') is not True or a.get('manifest_sha256')!=digest(manifest) or a.get('gpu_by_model',{}).get(model)!=gpu:
        raise PermissionError('GPU batch requires explicit fresh approval bound to manifest and physical GPU')
    m=read(manifest)
    for f,h in m['hashes'].items():
        if digest(ROOT/f)!=h:raise ValueError('scope changed: '+f)
    return m
def run(model,gpu):
    m=checked_scope(model,gpu)
    import sys
    spec=read(S1/'configs/run_config.json')['models'][model]
    if Path(sys.prefix)!=Path(spec['python']).parent.parent:raise RuntimeError('wrong interpreter')
    base=ROOT/'outputs'/model;base.mkdir(exist_ok=True)
    batch=locked(base/'worker.lock');gpu_lock=locked(ROOT_REPO/f'artifacts/tmux/tree04_parallel_gpu_locks/gpu{gpu}.lock')
    flag=base/'critical_stop.json'
    if flag.exists():raise RuntimeError('critical stop needs review')
    tasks_list=list(tasks(lines(ROOT/'data/oracle_blind.jsonl')))
    assert [key for t,key,p in tasks_list]==m['pair_ids']
    def status(stage,**options):atomic(base/'status.json',dict(stage=stage,model=model,gpu=gpu,pid=os.getpid(),total=len(tasks_list),**options))
    def interrupted(*_):raise TimeoutError('call time budget exceeded')
    signal.signal(signal.SIGALRM,interrupted)
    try:
        finished={};todo=[]
        for t,k,p in tasks_list:
            dest=base/filename(k);sig=keysig([model,spec['revision'],digest(ROOT/'configs/smoke_manifest.json'),k,messages(p)])
            if dest.exists():
                r=read(dest)
                if r['task_hash']!=sig or r['pair_id']!=k or r['model']!=model or r['revision']!=spec['revision'] or not isinstance(r['raw_text'],str):raise ValueError('resume identity')
                finished[k]=r
            else:todo.append((t,k,p,sig))
        if list(base.glob('*.inflight')):raise RuntimeError('unresolved attempt; review before resume')
        if not todo:status('complete',done=len(finished));return
        status('idle_check',done=len(finished))
        u=idle(gpu)
        if not u:raise RuntimeError('GPU busy')
        time.sleep(30)
        if idle(gpu)!=u:raise RuntimeError('GPU no longer idle or UUID changed')
        os.environ['CUDA_VISIBLE_DEVICES']=u
        import torch,transformers
        if torch.cuda.device_count()!=1 or idle(gpu)!=u:raise RuntimeError('visibility/occupancy')
        for f,st in spec['file_stats'].items():
            path=Path(spec['path'])/f;actual=path.stat()
            if [actual.st_size,actual.st_mtime_ns,actual.st_ino]!=st:
                from hashlib import file_digest
                with path.open('rb') as fp:
                    if file_digest(fp,'sha256').hexdigest()!=spec['files_sha256'][f]:raise ValueError('model identity')
        status('loading',done=len(finished))
        tk=transformers.AutoTokenizer.from_pretrained(spec['path'],local_files_only=True)
        cfg=transformers.AutoConfig.from_pretrained(spec['path'],local_files_only=True)
        net=getattr(transformers,cfg.architectures[0]).from_pretrained(spec['path'],local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
        sys.path.insert(0,str(S1/'scripts'))
        from worker import generate
        errors=sum(not v['wire_ok'] for v in finished.values())
        stop=time.monotonic()+m['worker_time_limit_s'][model]
        for t,k,p,sig in todo:
            if time.monotonic()>=stop:raise TimeoutError('worker deadline')
            tokens=tokenize(tk,p)
            if len(tokens)!=m['input_lengths'][model][k] or len(tokens)>16384 or len(tokens)+2048>min(20480,spec['native_context']):raise ValueError('token budget')
            dest=base/filename(k);marker=dest.with_suffix('.inflight')
            exclusive(marker,dict(pair=k,task_hash=sig,start=time.time()))
            status('generating',topic=t,pair=k,done=len(finished),ordinary_errors=errors)
            signal.alarm(min(600,max(1,int(stop-time.monotonic()))))
            try:raw=generate(net,tk,tokens,torch)
            finally:signal.alarm(0)
            # The shared generator's legacy claims parser is inapplicable. Score its untouched raw text.
            for f in ('claims','parse_ok','parse_error'):raw.pop(f,None)
            try:
                z=json.loads(raw['raw_text']);issues=schema_errors(z,SCHEMA)
                if not issues:
                    cs={c['claim_id']:c for c in p['claims']}
                    for r in z['relations']:issues+=validate_rel(r,cs,{cmpkey(*cs)})
                    if len(z['relations'])>1:issues.append('duplicate in one-pair response')
            except ValueError as e:issues=[str(e)]
            raw.update(pair_id=k,topic=t,task_hash=sig,manifest_sha256=digest(ROOT/'configs/smoke_manifest.json'),model=model,revision=spec['revision'],wire_ok=not issues,issues=issues)
            exclusive(dest,raw);marker.unlink();finished[k]=raw;errors+=bool(issues)
            print(model,t,k,len(finished),'/',len(tasks_list),'errors',errors,flush=True)
        status('complete',done=len(finished),ordinary_errors=errors)
    except BaseException as e:
        atomic(flag,dict(error=repr(e),time=time.time()));status('stopped',error=repr(e));raise
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('model',choices=('8B','27B'));ap.add_argument('gpu',type=int,choices=(0,1));args=ap.parse_args();run(args.model,args.gpu)
