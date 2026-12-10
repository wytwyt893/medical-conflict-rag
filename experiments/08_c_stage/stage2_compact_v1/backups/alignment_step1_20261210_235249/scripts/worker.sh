#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
py=../../../artifacts/envs/treerag_qwen38/bin/python
exec >>"logs/${1}.log" 2>&1
"$py" -u -B scripts/run_oracle.py "$1" "$2"
CUDA_VISIBLE_DEVICES='' "$py" -B scripts/score.py "$1" --out "reports/${1}_$(date +%Y%m%dT%H%M%S)"
