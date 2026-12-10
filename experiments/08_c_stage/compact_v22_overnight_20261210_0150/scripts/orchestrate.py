import os
import subprocess
import sys
import time
import traceback
from util import *
import fcntl
def child(script,*args,log):
    return subprocess.Popen([sys.executable,"-B",str(ROOT/"scripts"/(script+".py")),*args],stdout=log,stderr=subprocess.STDOUT)
def main():
    lock=(ROOT/"logs/queue.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=read(ROOT/"run_manifest.json")["generation_deadline"]
    def status(stage,**extra):
        save(ROOT/"outputs/queue_status.json",dict(stage=stage,time=time.time(),pid=os.getpid(),**extra))
        print(time.strftime("%F %T"),stage,extra,flush=True)
    def workers(phase,models):
        workers={}
        for m in models:
            f=(ROOT/f"logs/{m}_{phase}.log").open("a")
            workers[m]=child("worker",m,phase,log=f);f.close()
        status(phase,workers={m:p.pid for m,p in workers.items()})
        codes={m:p.wait() for m,p in workers.items()}
        save(ROOT/f"logs/{phase}_exit.json",codes)
        return [m for m,code in codes.items() if code==0 and read(ROOT/f"outputs/{m}/status.json")["status"]=="complete"]
    try:
        if not (ROOT/"data/dev_plan.json").exists():subprocess.run([sys.executable,"-B",str(ROOT/"scripts/development.py")],check=True)
        active=workers("dev",list(CFG["models"]))
        if not active: raise RuntimeError("no completed dev model")
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/report.py"),"--dev-gate",*active],check=True)
        if time.time()<deadline:
            status("preparing_heldout")
            subprocess.run([sys.executable,"-B",str(ROOT/"scripts/dataset.py")],check=True)
            active=workers("new",active)
        status("scoring",completed_models=active)
        subprocess.run([sys.executable,"-B",str(ROOT/"scripts/report.py"),"--close"],check=True)
        status("closed",completed_models=active);save(ROOT/"logs/queue_exit.json",{"exit_code":0})
    except Exception as exc:
        status("stopped",error=repr(exc));save(ROOT/"logs/queue_exit.json",{"exit_code":1,"error":repr(exc)})
        traceback.print_exc();sys.exit(1)
if __name__=="__main__":main()

