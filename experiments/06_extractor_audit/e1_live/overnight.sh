#!/usr/bin/env bash
set -euo pipefail

cd /data/wyt/medical_conflict_rag

S=experiments/06_extractor_audit/e1_live
R=artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01
PY=artifacts/envs/inference/bin/python

check_gpu() {
    BUSY=$(nvidia-smi --query-compute-apps=pid \
        --format=csv,noheader,nounits)
    if [ -n "$BUSY" ]; then
        echo "GPU_BUSY: $BUSY"
        exit 1
    fi
}

check_gpu

echo "===== STAGE 1: CPU UNIT TEST ====="
CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/test_run.py"

echo "===== STAGE 2: COMPLETE PREPARATION ====="

if [ ! -f "$R/cpu_acceptance.json" ]; then

    if [ -d "$R/questions" ]; then
        if [ -n "$(find "$R/questions" -name commit.json -print -quit)" ]; then
            echo "Existing committed results; stop for review"
            exit 1
        fi
    fi

    if [ -d "$R" ]; then
        BACKUP="${R}_incomplete_$(date +%Y%m%d_%H%M%S)"
        mv "$R" "$BACKUP"
        echo "BACKUP: $BACKUP"
    fi

    CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/run.py" prepare
fi

"$PY" -c "
import json
from pathlib import Path
p = Path('$R/cpu_acceptance.json')
assert json.loads(p.read_text())['passed'] is True
print(p.read_text())
"

echo "CPU_ACCEPTANCE=PASS"

check_gpu

echo "===== STAGE 3: SMOKE -> FULL -> SCORE ====="

CUDA_VISIBLE_DEVICES="" "$PY" -u "$S/run.py" queue

echo "OVERNIGHT_QUEUE=PASS"
