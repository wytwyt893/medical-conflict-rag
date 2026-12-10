"""Only blind manifests, Evidence texts, prompts, models. No reference input."""
import argparse
import fcntl
import os
import signal
import subprocess
import time
from util import *
from pipeline import process

def cmd(*args):
    return subprocess.check_output(args,text=True).strip()
def idle(gpu,uuid):
    result=cmd("nvidia-smi","-i",str(gpu),"--query-gpu=uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits").split(", ")
    processes=cmd("nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader")
    return result==[uuid,"0","0"] and uuid not in processes
def messages(prompt,row):
    return [{"role":"system","content":prompt},{"role":"user","content":row["evidence"]}]
def generate(model,tok,ids,torch):
    import time
    start=time.monotonic()
    inp=torch.tensor([ids],device="cuda:0")
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        out=model.generate(input_ids=inp,attention_mask=torch.ones_like(inp),max_new_tokens=2048,
            do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    torch.cuda.synchronize()
    new=out[0,len(ids):].tolist()
    text=tok.decode(new,skip_special_tokens=True)
    eos=model.generation_config.eos_token_id
    stop=new and new[-1] in (eos if isinstance(eos,list) else [eos])
    record=dict(input_tokens=len(ids),output_tokens=len(new),raw_text=text,seconds=time.monotonic()-start,
                peak_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                finish_reason="stop" if stop else "length" if len(new)==2048 else "other",claims=[],parse_ok=False)
    try:
        obj=json.loads(text)
        if not isinstance(obj,dict) or not isinstance(obj.get("claims"),list): raise ValueError("claims must be an array")
        record.update(parse_ok=True,claims=obj["claims"])
    except ValueError as exc: record["parse_error"]=str(exc)
    return record
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=["8B","27B"]);ap.add_argument("phase",choices=["dev","new"])
    args=ap.parse_args();m=args.model
    lockset=read(ROOT/"configs/frozen_pipeline.json")
    for file,digest in lockset.items():
        if sha(ROOT/file)!=digest:raise ValueError("Pipeline identity changed: "+file)
    manifest=read(ROOT/"run_manifest.json"); gpu=CFG["gpu_assignment"][m]
    uuid=next(s.split(", ")[1] for s in manifest["gpu"].splitlines() if s.startswith(str(gpu)+","))
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    d=ROOT/"outputs"/m; d.mkdir(exist_ok=True)
    end=manifest["generation_deadline"]
    def state(status,**extra): save(d/"status.json",dict(model=m,phase=args.phase,status=status,pid=os.getpid(),gpu=gpu,time=time.time(),**extra))
    repo=ROOT.parents[2]
    lk=(repo/f"artifacts/tmux/tree04_parallel_gpu_locks/gpu{gpu}.lock").open("a+")
    state("waiting_for_idle")
    while time.time()+120<end:
        try: fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: time.sleep(30);continue
        if idle(gpu,uuid):
            time.sleep(30)
            if idle(gpu,uuid):break
        fcntl.flock(lk,fcntl.LOCK_UN);time.sleep(30)
    else:state("budget_closed");return
    import torch,transformers
    from hashlib import sha256
    spec=CFG["models"][m]
    for f,stat in spec["file_stats"].items():
        actual=(Path(spec["path"])/f).stat()
        if [actual.st_size,actual.st_mtime_ns,actual.st_ino]!=stat and sha(Path(spec["path"])/f)!=spec["files_sha256"][f]:raise RuntimeError("weight identity")
    assert torch.cuda.device_count()==1 and idle(gpu,uuid)
    state("loading")
    tk=transformers.AutoTokenizer.from_pretrained(spec["path"],local_files_only=True)
    config=transformers.AutoConfig.from_pretrained(spec["path"],local_files_only=True)
    model=getattr(transformers,config.architectures[0]).from_pretrained(spec["path"],local_files_only=True,
            torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    planpath=ROOT/"data"/(args.phase+"_plan.json")
    assert sha(planpath)==read(ROOT/"configs/input_lock.json")[planpath.name]
    plan=read(planpath)
    def timeout(*args): raise TimeoutError("per-call time limit")
    signal.signal(signal.SIGALRM,timeout)
    for i,job in enumerate(plan):
        eid=job["evidence_id"]; arm=job["prompt"]; dest=d/arm/(eid+".json"); marker=dest.with_suffix(".inflight")
        prompt=(ROOT/f"prompts/extraction_{arm.lower()}.txt").read_text()
        fingerprint=sha256((json.dumps(job,sort_keys=True)+spec["revision"]+prompt+json.dumps(lockset,sort_keys=True)).encode()).hexdigest()
        if dest.exists():
            r=read(dest)
            if r["fingerprint"]!=fingerprint or "variants" not in r:raise RuntimeError("invalid existing commit")
            continue
        if marker.exists():raise RuntimeError("uncommitted attempt: "+str(marker))
        if time.time()+60>=end: state("budget_closed",completed=i,total=len(plan));return
        ids=tk.apply_chat_template(messages(prompt,job),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        if len(ids)>16384 or len(ids)+2048>min(20480,spec["native_context"]):raise ValueError("input budget")
        save(marker,{"fingerprint":fingerprint,"start":time.time()})
        state("generating",evidence_id=eid,prompt=arm,completed=i,total=len(plan))
        signal.alarm(min(600,max(1,int(end-time.time()))))
        try:r=generate(model,tk,ids,torch)
        finally:signal.alarm(0)
        r.update(evidence_id=eid,fingerprint=fingerprint,model=m,prompt=arm,
                 variants={str(int(b)):process(r,job,b) for b in (False,True)})
        save(dest,r);marker.unlink()
        rate=sum(1 for p in d.glob("*/*.json"))
        print(time.strftime("%F %T"),m,args.phase,i+1,"/",len(plan),arm,eid,"seconds",round(r["seconds"],2),"parsed",r["parse_ok"],"total",rate,flush=True)
        state("committed",completed=i+1,total=len(plan),evidence_id=eid)
    state("complete",completed=len(plan),total=len(plan))
if __name__=="__main__":
    main()

