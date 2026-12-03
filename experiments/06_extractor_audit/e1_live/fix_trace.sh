#!/usr/bin/env bash
set -euo pipefail

S=experiments/06_extractor_audit/e1_live
PY=artifacts/envs/inference/bin/python

"$PY" - <<'PY'
from pathlib import Path
import json, hashlib, shutil, time

p = Path("experiments/06_extractor_audit/e1_live/run.py")
r = Path("artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01")
m = r / "manifest.json"

assert json.loads((r/"status.json").read_text())["stage"] == "stopped"
assert not list((r/"questions").rglob("commit.json"))

manifest = json.loads(m.read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["script_sha256"]

s = p.read_text()

old = "t['retrieval_hits']==first['retrieval_hits'] and t['setr_selected_ids']==first['setr_selected_ids']"

new = """json.dumps(t['retrieval_hits'],sort_keys=True,ensure_ascii=False)==json.dumps(first['retrieval_hits'],sort_keys=True,ensure_ascii=False) and t['setr_selected_ids']==first['setr_selected_ids']"""

assert old in s

stamp = time.strftime("%Y%m%d_%H%M%S")
shutil.copy2(p, p.with_name("run.py.bak_trace_"+stamp))
shutil.copy2(m, r/("manifest.before_trace_"+stamp+".json"))

s = s.replace(old, new)
compile(s, str(p), "exec")
p.write_text(s)

manifest["script_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
manifest["engineering_patch_trace"] = "Normalize JSON tuple/list representation for strict first-round identity comparison"
m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

print("TRACE_PATCH=PASS")
PY

CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/test_run.py"

CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/run.py" queue --resume-reviewed

echo "OVERNIGHT_QUEUE=PASS"
