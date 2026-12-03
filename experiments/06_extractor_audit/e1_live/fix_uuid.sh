#!/usr/bin/env bash
set -euo pipefail

cd /data/wyt/medical_conflict_rag

S=experiments/06_extractor_audit/e1_live
PY=artifacts/envs/inference/bin/python

echo "===== GPU IDENTITY CHECK ====="

for GPU in 0 1; do
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" - "$GPU" <<'PY'
import sys, subprocess, torch, uuid

gpu = sys.argv[1]
assert torch.cuda.device_count() == 1

a = str(torch.cuda.get_device_properties(0).uuid)
b = subprocess.check_output([
    "nvidia-smi", "-i", gpu, "--query-gpu=uuid",
    "--format=csv,noheader"
], text=True).strip()

print("GPU:", gpu)
print("PyTorch:", repr(a))
print("NVIDIA:", repr(b))

assert uuid.UUID(a.removeprefix("GPU-")) == \
       uuid.UUID(b.removeprefix("GPU-")), "Physical GPU mismatch"

print("UUID_IDENTITY=PASS")
PY
done

echo "===== PATCH RUNNER ====="

"$PY" - <<'PY'
from pathlib import Path
import json, hashlib, shutil, time

p = Path("experiments/06_extractor_audit/e1_live/run.py")
r = Path("artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01")
m = r / "manifest.json"

assert not list((r/"questions").rglob("commit.json"))
assert json.loads((r/"cpu_acceptance.json").read_text())["passed"]

manifest = json.loads(m.read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["script_sha256"]

s = p.read_text()
old = "str(torch.cuda.get_device_properties(0).uuid)==uuid"
new = "str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==str(uuid).lower().removeprefix('gpu-')"

assert s.count(old) == 1

stamp = time.strftime("%Y%m%d_%H%M%S")
shutil.copy2(p, p.with_name("run.py.bak_uuid_"+stamp))
shutil.copy2(m, r/("manifest.before_uuid_"+stamp+".json"))

s = s.replace(old, new)
compile(s, str(p), "exec")
p.write_text(s)

manifest["script_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
manifest["engineering_patch"] = "GPU UUID prefix normalization only; physical identity verified on both GPUs"
m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

print("UUID_PATCH=PASS")
PY

echo "===== CPU REGRESSION ====="
CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/test_run.py"

echo "===== RESUME SMOKE -> FULL -> SCORE ====="
CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/run.py" queue --resume-reviewed

echo "OVERNIGHT_QUEUE=PASS"
