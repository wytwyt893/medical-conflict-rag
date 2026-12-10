#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PY="../../../artifacts/envs/treerag_qwen38/bin/python"
STAMP=$(date +%Y%m%d_%H%M%S)
BACKUP="backups/final_alignment_$STAMP"
LOG="logs/final_alignment_$STAMP.log"

mkdir -p "$BACKUP"
cp -a scripts configs data reports "$BACKUP/"

trap 'echo "FAILED: restoring backup"; for d in scripts configs data reports; do cp -a "$BACKUP/$d/." "$d/"; done' ERR

exec > >(tee "$LOG") 2>&1

echo "========== 1. Gold最终修正 =========="

"$PY" -B - <<'PYCODE'
import json
from pathlib import Path

assert json.loads(Path(
    "configs/gpu_approval.json"
).read_text())["approved"] is False

p=Path("scripts/fixtures.py")
s=p.read_text()

patches=[
    (
        "11:('dagm','da','dagm')",
        "11:('dam','da','dam')"
    ),
    (
        "'substantially increased','biomarker U',10",
        "'substantially increased','biomarker U',8"
    ),
    (
        "'may substantially increase','biomarker U',10",
        "'may substantially increase','biomarker U',8"
    )
]

for old,new in patches:
    assert s.count(old)==1,old
    s=s.replace(old,new,1)

p.write_text(s)

print("PASS: G11 degree label corrected")
print("PASS: G23 polarity aligned with Stage1")
print("G22: conservative uncertainty retained")
PYCODE

echo "========== 2. 重建Gold =========="
"$PY" -B scripts/build.py

echo "========== 3. CPU回归测试 =========="
"$PY" -B scripts/test_cpu.py

echo "========== 4. CPU预检及Manifest冻结 =========="
"$PY" -B scripts/preflight.py

echo "========== 5. 最终一致性检查 =========="

"$PY" -B - <<'PYCODE'
import sys,json
sys.path.insert(0,"scripts")
from protocol import *

b=lines(ROOT/'data/oracle_blind.jsonl')
g=lines(ROOT/'data/gold_relations.jsonl')

assert len(b)==len(g)==24
assert sum(len(x['evidence']) for x in b)==72
assert sum(len(e['claims']) for x in b
           for e in x['evidence'])==84
assert sum(len(x['relations']) for x in g)==100
assert sum(len(x['positive_ids']) for x in g)==45

m=read(ROOT/'configs/smoke_manifest.json')
a=read(ROOT/'configs/gpu_approval.json')

assert a['approved'] is False
assert a['manifest_sha256']==digest(
    ROOT/'configs/smoke_manifest.json')

for f,h in m['hashes'].items():
    assert digest(ROOT/f)==h,f

print("PASS: 24 groups / 72 Evidence / 84 Claims")
print("PASS: 100 pairs / 45 conflicts / 55 non-conflicts")
print("PASS: manifest hashes")
print("PASS: GPU remains unauthorized")

print("\n========== CPU PREFLIGHT ==========")
print(json.dumps(
    read(ROOT/'reports/cpu_preflight.json'),
    indent=2,ensure_ascii=False))

print("\n========== ACTUAL MANIFEST PARAMETERS ==========")
print(json.dumps(
    {k:v for k,v in m.items() if k!='hashes'},
    indent=2,ensure_ascii=False))

print("\n========== GPU APPROVAL ==========")
print(json.dumps(a,indent=2))
PYCODE

echo "========== 6. GPU当前资源 =========="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

trap - ERR

echo "========== FINAL_CPU_PASS =========="
echo "Backup: $BACKUP"
echo "Log: $LOG"
