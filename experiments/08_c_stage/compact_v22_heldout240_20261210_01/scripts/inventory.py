import shutil
import subprocess
import sys
import time
from util import *
import transformers, torch

def command(*args):
    return subprocess.check_output(args,text=True).strip()
def main():
    if (ROOT/"run_manifest.json").exists():
        raise RuntimeError("Inventory is already frozen")
    models={}
    for key,s in CFG["models"].items():
        p=Path(s["path"])
        checks={f:sha(p/f)==v for f,v in s["files_sha256"].items()}
        assert all(checks.values()),key
        models[key]={"path":str(p),"revision":s["revision"],"architecture":read(p/"config.json")["architectures"],"verified_files":checks}
    for k,p in [("30B","/data/setr_repro/models/Qwen3-30B-A3B-Instruct-2507"),("35B","/data/wyt/medical_conflict_rag/artifacts/models/qwen35_35b_a3b/2508b2437e382c605eb0fc52b83f5545960f6b4a")]:
        idx=Path(p)/"model.safetensors.index.json"
        models[k]={"path":p,"architecture":read(Path(p)/"config.json").get("architectures") if idx.exists() else None,
            "all_indexed_shards_present":idx.exists() and all((idx.parent/f).is_file() for f in set(read(idx)["weight_map"].values())),
            "revision_verified_for_generation":False}
    gold=lines(ROOT/"data/dev_gold.jsonl")
    art=[*HIST.glob("data/*.jsonl"),*HIST.glob("configs/*"),*HIST.glob("*/raw/*.json"),*HIST.glob("*B/predictions.jsonl")]
    assert len(gold)==24 and sum(len(x['claims']) for x in gold)==34
    for m in CFG['models']:
        assert {p.stem for p in (HIST/m/"raw").glob("*.json")}=={r['evidence_id'] for r in gold}
    now=time.time()
    inv=dict(start=now, generation_deadline=now+8*3600, close_deadline=now+9*3600,
             models=models,old_hashes={str(p):sha(p) for p in art},python=sys.executable,
             transformers=transformers.__version__,torch=torch.__version__,disk_free=shutil.disk_usage(ROOT).free,
             gpu=command("nvidia-smi","--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu","--format=csv,noheader"),
             processes=command("nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader"),
             git=command("git","rev-parse","HEAD"),budget=CFG['semantic'],generation=CFG['generation'])
    save(ROOT/"run_manifest.json",inv)
    checkpoint("1.1","passed",[str(HIST)],["run_manifest.json"],["24 Evidence/34 references/48 raw files","extractor file digests verified"],
               ["8h generation including preparation, 1h closeout"],[],"1.2")
if __name__=="__main__":
    main()

