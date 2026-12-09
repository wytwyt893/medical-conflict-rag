#!/usr/bin/env bash
set -eu
cd /data/wyt/medical_conflict_rag
r=artifacts/runs/08_c_stage/c_dual_20261208_01
while tmux has-session -t mcr_c_dual_1208 2>/dev/null; do
    date -Is
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits
    tail -n 1 "$r/run.log"
    if [ ! -s "$r/run.log" ]; then echo 'CPU verifying frozen files and local weights'; fi
    sleep 30
done
if [ -f "$r/status.json" ]; then cat "$r/status.json"; fi
