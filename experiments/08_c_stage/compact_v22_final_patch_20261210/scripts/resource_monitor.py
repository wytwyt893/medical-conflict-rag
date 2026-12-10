"""Read physical telemetry; stop only a verified child from this experiment if GPU ownership changes."""
import signal
import subprocess
from util import *
def smi(field,app=False):
    return subprocess.check_output(["nvidia-smi","--query-"+("compute-apps=" if app else "gpu=")+field,"--format=csv,noheader,nounits"],text=True,timeout=10).strip().splitlines()
def identified(pid,parent):
    try:
        argv=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        status=Path(f"/proc/{pid}/status").read_text().splitlines()
        return str(ROOT/"scripts/worker.py").encode() in argv and f"PPid:\t{parent}" in status
    except (FileNotFoundError,PermissionError):return False
def main():
    manifest=read(ROOT/"run_manifest.json")
    uuid={int(r.split(", ")[0]):r.split(", ")[1] for r in manifest["gpu"].splitlines()}
    while True:
        q=read(ROOT/"outputs/queue_status.json")
        if q['stage'] in ('closed','stopped'):
            save(ROOT/"logs/monitor_exit.json",dict(time=time.time(),stage=q['stage']))
            return
        try:
            resources=smi("index,uuid,memory.used,utilization.gpu")
            apps=smi("gpu_uuid,pid",True)
            telemetry=dict(time=time.time(),gpu=resources,apps=apps)
            with (ROOT/"logs/gpu_resources.jsonl").open("a") as f:f.write(json.dumps(telemetry)+"\n")
            for m,pid in q.get("workers",{}).items():
                uuid_m=uuid[CFG['gpu_assignment'][m]]
                pids={int(line.split(", ")[1]) for line in apps if line.startswith(uuid_m+", ")}
                if pid not in pids or not identified(pid,q['pid']):continue
                if len(pids)>1 or time.time()>manifest["generation_deadline"]+60:
                    reason="shared_gpu_conflict" if len(pids)>1 else "generation_deadline"
                    save(ROOT/f"logs/{m}_safety_stop.json",dict(pid=pid,reason=reason,**telemetry))
                    os.kill(pid,signal.SIGTERM)
        except subprocess.SubprocessError as exc:
            with (ROOT/"logs/monitor_warnings.log").open("a") as f:f.write(f"{time.time()} {exc}\n")
        time.sleep(20)
if __name__=="__main__":main()

