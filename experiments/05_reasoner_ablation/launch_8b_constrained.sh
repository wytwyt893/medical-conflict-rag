#!/usr/bin/env bash
set -euo pipefail
cd /data/wyt/medical_conflict_rag
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
exec 9>artifacts/runs/05_reasoner_ablation/g1_reasoner8b_constrained_20261202_01/queue.lock
flock -n 9
exec artifacts/envs/treerag_qwen38/bin/python -B -u experiments/05_reasoner_ablation/run_8b_constrained.py queue
