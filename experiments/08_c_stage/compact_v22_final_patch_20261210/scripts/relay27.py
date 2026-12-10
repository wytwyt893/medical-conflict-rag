"""Cooperate with the already-loaded sequential worker, without restarting it.

The primary checks for a result before generation, but does not take per-job
flocks. A private FIFO exposed by an exclusive symlink makes that check a
read-through rendezvous. Only the frozen worker is a consumer of an unfinished
slot. Progress/reporting count regular files only. A completed slot becomes a
regular file by atomic rename in the helper's own directory.
"""
import argparse
import errno
import fcntl
import hashlib
import json
import multiprocessing
import os
import signal
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

from util import CFG, ROOT, read, save, sha
from worker import generate, idle, messages, process

MAIN = ROOT / "outputs/27B"
PRIVATE = ROOT / "outputs/27B_gpu0"
META = ROOT / "relay27"
LOG = ROOT / "logs/27B_gpu0_new.log"
PLAN = ROOT / "data/new_plan.json"
PROTOCOL = ROOT / "configs/frozen_pipeline.json"
SCOPE = META / "authorization.json"


def path(base, job):
    return base / job["prompt"] / (job["evidence_id"] + ".json")


def fingerprint(job, model, lock):
    prompt = (ROOT / f"prompts/extraction_{job['prompt'].lower()}.txt").read_text()
    return hashlib.sha256((json.dumps(job, sort_keys=True) + CFG["models"][model]["revision"]
                           + prompt + json.dumps(lock, sort_keys=True)).encode()).hexdigest()


def validate(p, job, model, lock):
    if not p.is_file():
        raise ValueError(f"Missing regular result {p}")
    r = read(p)
    if (r["fingerprint"] != fingerprint(job, model, lock) or r["model"] != model
            or r["prompt"] != job["prompt"] or r["evidence_id"] != job["evidence_id"]
            or set(r["variants"]) != {"0", "1"} or not isinstance(r["raw_text"], str)
            or not 0 < r["output_tokens"] <= 2048 or r["input_tokens"] > 16384):
        raise ValueError(f"Result identity or budget mismatch: {p}")
    return r


def verify(complete=True, model="27B"):
    jobs, lock = read(PLAN), read(PROTOCOL)
    expected = {path(ROOT / "outputs" / model, j) for j in jobs}
    assert len(jobs) == len(expected) == 480
    base = ROOT / "outputs" / model
    actual = {p for p in base.glob("P*/N*.json") if p.is_file()}
    if actual - expected or (complete and (actual != expected or list(base.glob("P*/N*.inflight")))):
        raise ValueError(f"{model} incomplete or unexpected records: {len(actual)}/480")
    records = []
    for job in jobs:
        p = path(base, job)
        if p not in actual:
            continue
        validate(p, job, model, lock)
        private = path(PRIVATE, job)
        helper = model == "27B" and p.is_symlink()
        if helper and (p.resolve() != private.resolve() or not private.is_file()):
            raise ValueError(f"Unrecognized worker source: {p}")
        if model == "27B" and private.is_file() != helper:
            raise ValueError(f"Duplicate/unpublished helper result: {private}")
        records.append(dict(prompt=job["prompt"], evidence_id=job["evidence_id"],
                            gpu=0 if model=="8B" or helper else 1, file=str(p.resolve()), sha256=sha(p)))
    if model == "27B" and complete:
        original = read(SCOPE)["original_results"]
        by_path = {r["file"]: r["sha256"] for r in records}
        if any(by_path.get(name) != digest for name,digest in original.items()):
            raise ValueError("A pre-relay result changed")
        receipts = list((META/"attempts").glob("*/*.json"))
        attempts = {(r.parent.name,r.stem) for r in receipts}
        owned = {(r["prompt"],r["evidence_id"]) for r in records if r["gpu"]==0}
        primary_ids = {(r["prompt"],r["evidence_id"]) for r in records if r["gpu"]==1}
        # Primary prints exactly once after generating and committing; cached skips do not print.
        import re
        text = (ROOT/"logs/27B_new.log").read_text()
        primary_calls = re.findall(r"27B new \d+ / 480 (P[23]) (N\d+) seconds ",text)
        if attempts != owned or len(primary_calls)!=len(primary_ids) or set(primary_calls)!=primary_ids:
            raise ValueError("Attempt receipts and committed task ownership differ")
        merged=dict(total=len(records),gpu0=len(owned),gpu1=len(primary_ids),
             distinct_evidence=len({r["evidence_id"] for r in records}),attempts=len(receipts)+len(primary_calls),
             protocol_sha256=sha(PROTOCOL),plan_sha256=sha(PLAN),records=records)
        with (META/"merge.lock").open("a+") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            out=META/"merged_480.json"
            if out.exists():
                if read(out)!=merged:raise ValueError("A previously verified merge changed")
            else:save(out,merged)
    return records


def verify_setup():
    a=read(SCOPE)
    if not a["approved"] or a["revision"] != CFG["models"]["27B"]["revision"]:
        raise RuntimeError("Relay authorization mismatch")
    for name,h in a["files"].items():
        if sha(ROOT/name)!=h: raise RuntimeError(f"Relay dependency changed: {name}")
    for lockfile in (PROTOCOL, ROOT/"configs/new_data_frozen.json"):
        for name,h in read(lockfile).items():
            if sha(ROOT/name)!=h: raise RuntimeError(f"Frozen file changed: {name}")
    assert sha(PLAN)==read(ROOT/"configs/input_lock.json")["new_plan.json"]


def infer(connection, uuid):
    # The parent holds the project GPU0 lock until this child has exited.
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    try:
        import torch, transformers
        spec=CFG["models"]["27B"]
        for name,expected in spec["file_stats"].items():
            p=Path(spec["path"])/name
            s=p.stat()
            if [s.st_size,s.st_mtime_ns,s.st_ino]!=expected and sha(p)!=spec["files_sha256"][name]:
                raise RuntimeError("Model identity mismatch: "+name)
        if torch.cuda.device_count()!=1 or not idle(0,uuid):
            raise RuntimeError("GPU0 no longer idle at load")
        tk=transformers.AutoTokenizer.from_pretrained(spec["path"],local_files_only=True)
        config=transformers.AutoConfig.from_pretrained(spec["path"],local_files_only=True)
        model=getattr(transformers,config.architectures[0]).from_pretrained(
            spec["path"],local_files_only=True,torch_dtype=torch.bfloat16,device_map={"":0},
            attn_implementation="sdpa").eval()
        lock=read(PROTOCOL)
        def expired(*args): raise TimeoutError("Generation deadline")
        signal.signal(signal.SIGALRM,expired)
        connection.send(("ready",os.getpid()))
        while True:
            job=connection.recv()
            if job is None: break
            prompt=(ROOT/f"prompts/extraction_{job['prompt'].lower()}.txt").read_text()
            ids=tk.apply_chat_template(messages(prompt,job),tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
            if len(ids)>16384 or len(ids)+2048>min(20480,spec["native_context"]):
                raise ValueError("Input budget")
            end=read(ROOT/"run_manifest.json")["generation_deadline"]
            if time.time()+60>=end:raise TimeoutError("Generation window closed")
            signal.alarm(min(600,max(1,int(end-time.time()))))
            try: r=generate(model,tk,ids,torch)
            finally: signal.alarm(0)
            r.update(evidence_id=job["evidence_id"],model="27B",prompt=job["prompt"],
                     fingerprint=fingerprint(job,"27B",lock),
                     variants={str(int(b)):process(r,job,b) for b in (False,True)})
            dest=path(PRIVATE/"commits",job)
            if dest.exists():raise FileExistsError(dest)
            save(dest,r)
            connection.send(("committed",str(dest)))
    except BaseException as exc:
        traceback.print_exc()
        connection.send(("error",repr(exc)))
        raise
    finally:
        connection.close()


class Slot:
    """The helper never replaces an entry in the primary output directory."""
    def __init__(self, public, private):
        self.public,self.private=public,private
        private.parent.mkdir(parents=True,exist_ok=True)
        public.parent.mkdir(parents=True,exist_ok=True)
        os.mkfifo(private,0o600)
        self.fd=os.open(private,os.O_PATH)
        self.payload=None
        self.waiting_writer=None
        self.delivered=False
        try: os.symlink(os.path.relpath(private,public.parent),public)
        except BaseException:
            os.close(self.fd);private.unlink();raise

    def publish(self, commit):
        # Hard link the complete, validated worker output and switch only our own FIFO inode.
        if not stat.S_ISFIFO(self.private.lstat().st_mode) or not self.public.is_symlink():
            raise RuntimeError("Reservation ownership lost")
        staged=self.private.with_suffix(".publish")
        os.link(commit,staged)
        self.payload=commit.read_bytes()
        os.replace(staged,self.private)

    def serve(self):
        # A legacy reader that opened the reservation just before publication must
        # receive the same immutable JSON. An O_PATH fd keeps the old inode alive.
        if self.payload is None or self.delivered:return
        w=self.waiting_writer
        self.waiting_writer=None
        if w is None:
            try: w=os.open(f"/proc/self/fd/{self.fd}",os.O_WRONLY|os.O_NONBLOCK)
            except OSError as e:
                if e.errno==errno.ENXIO:return
                raise
        try:
            import select
            remaining=memoryview(self.payload)
            while remaining:
                if not select.select([], [w], [], 10)[1]: raise TimeoutError("Rendezvous reader stalled")
                remaining=remaining[os.write(w,remaining):]
            self.delivered=True
        except BrokenPipeError:
            pass
        finally: os.close(w)

    def close(self):
        if self.waiting_writer is not None:os.close(self.waiting_writer)
        os.close(self.fd)


def run():
    import contextlib
    verify_setup()
    manifest=read(ROOT/"run_manifest.json")
    end=manifest["generation_deadline"]
    q=read(ROOT/"outputs/queue_status.json")
    pids=q["workers"]
    uuid=next(row.split(", ")[1] for row in manifest["gpu"].splitlines() if row.startswith("0,"))
    jobs=read(PLAN)
    lockset=read(PROTOCOL)
    slots={}
    def status(stage,**kw):
        save(META/"status.json",dict(stage=stage,pid=os.getpid(),time=time.time(),**kw))
        print(time.strftime("%F %T"),stage,kw,flush=True)
    def primary_alive():
        return read(ROOT/"outputs/queue_status.json").get("stage")=="new" and Path(f"/proc/{pids['27B']}").exists()
    status("waiting_for_8B_completion",original_workers=pids)
    with contextlib.ExitStack() as stack:
        lk=stack.enter_context((META/"controller.lock").open("a+"))
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()+120<end:
            st=read(ROOT/"outputs/8B/status.json")
            if not primary_alive():status("primary_ended");return
            if st["status"]=="complete" and not Path(f"/proc/{pids['8B']}").exists(): break
            time.sleep(15)
        else:status("budget_closed");return
        verify(model="8B")
        gpu=stack.enter_context((ROOT.parents[2]/"artifacts/tmux/tree04_parallel_gpu_locks/gpu0.lock").open("a+"))
        status("waiting_for_idle_gpu0")
        while time.time()+120<end and primary_alive():
            try: fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:time.sleep(15);continue
            if idle(0,uuid):
                time.sleep(30)
                if idle(0,uuid): break
            fcntl.flock(gpu,fcntl.LOCK_UN);time.sleep(15)
        else:status("no_work_or_time");return
        if all(path(MAIN,j).is_file() for j in jobs):status("already_complete");return
        ctx=multiprocessing.get_context("spawn")
        conn,other=ctx.Pipe()
        child=ctx.Process(target=infer,args=(other,uuid))
        child.start();other.close()
        status("loading_27B",worker_pid=child.pid,gpu=0,revision=CFG["models"]["27B"]["revision"])
        active=None
        def poll():
            for slot in slots.values():slot.serve()
            if time.time()>=end:raise TimeoutError("Generation window closed")
            apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True,timeout=10)
            if any(s.startswith(uuid+", ") and int(s.split(", ")[1])!=child.pid for s in apps.splitlines()):
                raise RuntimeError("Foreign process on GPU0")
        def receive():
            while not conn.poll(2):
                poll()
                if not child.is_alive():raise RuntimeError("GPU0 worker exited")
            tag,data=conn.recv()
            if tag=="error": raise RuntimeError(data)
            return tag,data
        try:
            if receive()[0]!="ready":raise RuntimeError("GPU0 load failed")
            while primary_alive() and time.time()+60<end:
                poll()
                missing=[i for i,j in enumerate(jobs) if not path(MAIN,j).is_file()]
                if not missing:break
                head=missing[0]
                upper=next(limit for limit in (96,288,480) if head<limit)
                options=[i for i in missing if head+6<=i<upper]
                if not options:
                    if upper==480:break
                    time.sleep(3);continue
                i=options[-1];job=jobs[i];public=path(MAIN,job)
                marker=public.with_suffix(".inflight")
                if marker.exists() or os.path.lexists(public):
                    raise RuntimeError("Unexpected existing claim on tail job")
                slot=Slot(public,path(PRIVATE,job))
                slots[i]=slot
                # After installing the exclusive reservation, prove the forward-only
                # primary could not already have passed its exists() check for i.
                # If it raced all the way here, wait for its own marker/result or a
                # waiting reader before allowing any GPU0 invocation.
                while not any(not path(MAIN,j).exists() for j in jobs[:i]):
                    if marker.exists() or public.is_file() or not primary_alive():break
                    try:w=os.open(f"/proc/self/fd/{slot.fd}",os.O_WRONLY|os.O_NONBLOCK)
                    except OSError as e:
                        if e.errno!=errno.ENXIO:raise
                        time.sleep(.1);continue
                    # Keep the reader open until its immutable result can be delivered.
                    slot.waiting_writer=w;break
                if marker.exists() or public.is_file() or not primary_alive():
                    slot.private.unlink();slot.close();del slots[i]
                    if primary_alive() and not marker.exists() and not public.is_file():raise RuntimeError("Reservation race")
                    continue
                active=(job,slot)
                receipt=path(META/"attempts",job)
                receipt.parent.mkdir(parents=True,exist_ok=True)
                with receipt.open("x") as f:
                    json.dump(dict(model="27B",gpu=0,worker_pid=child.pid,start=time.time(),
                                   fingerprint=fingerprint(job,"27B",lockset)),f)
                status("generating",worker_pid=child.pid,plan_position=i+1,prompt=job["prompt"],evidence_id=job["evidence_id"])
                conn.send(job)
                tag,filename=receive()
                commit=path(PRIVATE/"commits",job)
                if tag!="committed" or Path(filename)!=commit:raise ValueError("Worker reply mismatch")
                validate(commit,job,"27B",lockset)
                slot.publish(commit);slot.serve()
                active=None
            conn.send(None);child.join(30)
            if child.is_alive() or child.exitcode!=0:raise RuntimeError("GPU0 worker did not exit cleanly")
            fcntl.flock(gpu,fcntl.LOCK_UN)
            status("GPU0_released")
            while primary_alive() and time.time()<manifest["close_deadline"]:
                for slot in slots.values():slot.serve()
                if read(MAIN/"status.json")["status"]=="complete":break
                time.sleep(2)
            verify()
            status("verified_480")
        except BaseException:
            if active:
                job,slot=active
                if not slot.private.is_file():
                    # Preserve the attempted job as unresolved, never re-infer it silently.
                    marker=slot.public.with_suffix(".inflight")
                    with marker.open("x") as f:json.dump({"failed_helper_attempt":str(path(META/"attempts",job))},f)
                    slot.private.unlink()
                    slot.payload=b'{"error":"GPU0 relay failed; inspect its attempt receipt"}'
                    slot.serve()
            status("stopped",error=traceback.format_exc())
            raise
        finally:
            if child.is_alive():child.terminate();child.join()
            conn.close()
            for slot in slots.values():slot.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if args.verify:verify()
    else:run()
