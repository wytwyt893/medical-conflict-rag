#!/usr/bin/env bash
set -euo pipefail

cd /data/wyt/medical_conflict_rag
export PYTHONPATH=src:experiments/03_benchmark/common

A_NAME="full_joint_parallel_20261126_02"
B_NAME="full_document_wise_parallel_20261126_02"

DIR="experiments/03_benchmark/healthcontradict"
OUT="artifacts/runs/03_benchmark/healthcontradict"

A_CFG="$DIR/$A_NAME.toml"
B_CFG="$DIR/$B_NAME.toml"
A_RUN="$OUT/$A_NAME"
B_RUN="$OUT/$B_NAME"

A_LOG="/tmp/hc_full_joint_parallel.log"
B_LOG="/tmp/hc_full_docwise_parallel.log"

# 1. CPU 预检
python - <<'PY'
from pathlib import Path
import run_classification as rc

specs = [
    ("full_joint_parallel_20261126_02", 0, "joint"),
    ("full_document_wise_parallel_20261126_02", 1, "document_wise"),
]
frozen_ref = None

for name, gpu, mode in specs:
    cfg_path = (
        "experiments/03_benchmark/healthcontradict/"
        + name + ".toml"
    )
    run_dir = (
        "artifacts/runs/03_benchmark/healthcontradict/"
        + name
    )
    cfg, _, frozen = rc.load_config(cfg_path)

    assert cfg["dataset"] == "healthcontradict"
    assert cfg["question_count"] == 81
    assert cfg["physical_gpu"] == gpu
    assert cfg.get("physical_gpus") is None
    assert cfg["extractor_mode"] == mode
    assert cfg["extractor_ab_protocol"] == "independent_full_ab_v1"
    assert cfg["reuse_index"] is True
    assert cfg["runtime"]["approved_config"] == cfg_path
    assert cfg["runtime"]["approved_run"] == run_dir
    assert cfg["runtime"]["planned_run"] == run_dir
    assert not (rc.ROOT / run_dir).exists()

    if frozen_ref is None:
        frozen_ref = frozen
    else:
        assert frozen == frozen_ref

    print(f"[PASS] {mode}: GPU {gpu}, 81题")

print("[PASS] A/B 冻结配置相同")
PY

# 2. 检查两张 GPU
nvidia-smi \
  --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader

for gpu in 0 1; do
    STATE=$(nvidia-smi --id="$gpu" \
      --query-gpu=memory.used,utilization.gpu \
      --format=csv,noheader,nounits)

    IFS=',' read -r USED UTIL <<< "$STATE"
    USED="${USED//[[:space:]]/}"
    UTIL="${UTIL//[[:space:]]/}"

    if [[ "$USED" != "0" || "$UTIL" != "0" ]]; then
        echo "GPU $gpu 不空闲，停止"
        exit 1
    fi
done

# 3. 本次明确授权
echo
echo "A: GPU 0 / Joint / 完整81题"
echo "B: GPU 1 / Document-wise / 完整81题"
echo "不训练、不覆盖、不自动重试"
echo

read -r -p "确认授权两项 GPU 实验？输入 APPROVE BOTH：" APPROVAL

if [[ "$APPROVAL" != "APPROVE BOTH" ]]; then
    echo "未授权，不启动"
    exit 0
fi

# 4. 写入本批专属审批
A_CFG="$A_CFG" B_CFG="$B_CFG" \
A_RUN="$A_RUN" B_RUN="$B_RUN" \
python - <<'PY'
import os
import re
import run_classification as rc

for config_key, run_key in (
    ("A_CFG", "A_RUN"),
    ("B_CFG", "B_RUN"),
):
    config = os.environ[config_key]
    run = os.environ[run_key]

    cfg, _, _ = rc.load_config(config)
    assert cfg["runtime"]["approved_run"] == run
    assert cfg["runtime"]["approved_config"] == config

    path = rc.ROOT / config
    text = path.read_text(encoding="utf-8")

    if not cfg["runtime"]["gpu_execution_approved"]:
        text, n = re.subn(
            r"(?m)^([ \t]*gpu_execution_approved"
            r"[ \t]*=[ \t]*)false[ \t]*$",
            r"\g<1>true",
            text,
        )
        assert n == 1
        path.write_text(text, encoding="utf-8")

    cfg, _, _ = rc.load_config(config)
    rc.baseline.shared.require_gpu_approval(
        cfg["runtime"], run, config
    )

print("[PASS] A/B 两组审批通过")
PY

# 5. 日志防覆盖
if [[ -e "$A_LOG" || -e "$B_LOG" ]]; then
    echo "日志文件已存在，为防止覆盖，停止"
    exit 1
fi

# 6. 两个 GPU 同时运行完整81题
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
python -u experiments/03_benchmark/common/run_classification.py \
    --config "$A_CFG" \
    --run-dir "$A_RUN" \
    --extractor-mode joint \
    > "$A_LOG" 2>&1 &
PID_A=$!

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src \
python -u experiments/03_benchmark/common/run_classification.py \
    --config "$B_CFG" \
    --run-dir "$B_RUN" \
    --extractor-mode document_wise \
    > "$B_LOG" 2>&1 &
PID_B=$!

echo
echo "[START] A: GPU0 PID=$PID_A"
echo "[START] B: GPU1 PID=$PID_B"
echo "两个实验已独立启动。"

# 7. 在同一终端查看进度
while kill -0 "$PID_A" 2>/dev/null || kill -0 "$PID_B" 2>/dev/null; do
    sleep 45
    echo "===== A/B 实时进度 ====="
    echo "[A] $(grep -E '^\[(question|stage|score)\]' "$A_LOG" | tail -1 || true)"
    echo "[B] $(grep -E '^\[(question|stage|score)\]' "$B_LOG" | tail -1 || true)"
done

set +e
wait "$PID_A"
CODE_A=$?
wait "$PID_B"
CODE_B=$?
set -e

echo
echo "===== 运行结束 ====="
echo "A exit=$CODE_A，日志=$A_LOG"
echo "B exit=$CODE_B，日志=$B_LOG"
echo "A 结果=$A_RUN"
echo "B 结果=$B_RUN"

if [[ "$CODE_A" != "0" || "$CODE_B" != "0" ]]; then
    echo "至少一组失败，请检查日志；不会自动重试"
    exit 1
fi

echo "A/B 全量81题均完成"
