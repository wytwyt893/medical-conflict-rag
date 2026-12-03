#!/usr/bin/env bash
set -euo pipefail
cd /data/wyt/medical_conflict_rag
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=180
export PYTHONUNBUFFERED=1
PY=artifacts/envs/treerag_qwen38/bin/python
RUN=artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01
exec 9>"$RUN/queue.lock"
flock -n 9 || exit 2
echo "QUEUE_PID=$$"
echo "$$" > "$RUN/queue.pid"
"$PY" -B -u experiments/05_reasoner_ablation/deploy_overnight_qwen_direct.py
# CPU implementation/test gate: only the audited script hash enables GPU work.
for ((n=0;n<360;n++)); do
    if [[ -f "$RUN/cpu_ready.json" ]]; then
        exec "$PY" -B -u experiments/05_reasoner_ablation/run_overnight_qwen.py queue
    fi
    sleep 10
done
echo "CPU_READY_TIMEOUT: no GPU/model inference was launched"
exit 3
