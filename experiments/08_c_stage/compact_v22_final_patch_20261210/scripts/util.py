import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT.parent / "compact_v22_synthetic/outputs/smoke_a_20261209_190502"
CFG = json.loads((ROOT/"configs/run_config.json").read_text())
def read(path):
    return json.loads(Path(path).read_text())
def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def save(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    os.replace(tmp,p)
def jsonl(path, rows):
    p=Path(path)
    tmp=p.with_suffix(".tmp."+str(os.getpid()))
    with tmp.open("w") as out:
        for row in rows:
            out.write(json.dumps(row,ensure_ascii=False)+"\n")
    os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for buf in iter(lambda:f.read(4*1024*1024),b""):
            h.update(buf)
    return h.hexdigest()
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def checkpoint(task,status,inputs,outputs,validation,decisions,issues,next_task):
    p=ROOT/f"stage{task[0]}_status.json"
    data=read(p) if p.exists() else {}
    data[task]=dict(task_id=task,status=status,inputs=inputs,outputs=outputs,files_changed=outputs,
                    validation_results=validation,decisions=decisions,unresolved_issues=issues,next_task=next_task,time=time.time())
    save(p,data)

