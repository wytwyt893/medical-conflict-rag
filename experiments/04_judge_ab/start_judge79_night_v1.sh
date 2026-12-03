#!/usr/bin/env bash
set -o pipefail

cd /data/wyt/medical_conflict_rag || exit 1

DIR=experiments/04_judge_ab
PY=/data/wyt/S2G-finetune/.venv/bin/python

export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$PY" -u "$DIR/run_judge79_night_v1.py" run \
  2>&1 | tee "$DIR/judge79_night_v1.log"

code=${PIPESTATUS[0]}
echo "$code" > "$DIR/judge79_night_v1.exitcode"
exit "$code"
