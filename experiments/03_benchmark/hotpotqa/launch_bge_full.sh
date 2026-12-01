#!/usr/bin/env bash
# Explicit manual launch only; no automatic retries or follow-on QA.
set -euo pipefail
root=/data/wyt/medical_conflict_rag
run="$root/artifacts/runs/03_benchmark/hotpotqa/bge_full_gpu1_20261130_01"
logs="$root/artifacts/tmux/hotpot_bge_full_gpu1_20261130_01"
socket="$logs/tmux.sock"
session=hotpot_bge_full_gpu1_20261130_01
script="$root/experiments/03_benchmark/hotpotqa/build_bge_full.py"
launcher="$root/experiments/03_benchmark/hotpotqa/launch_bge_full.sh"
python="$root/artifacts/envs/inference/bin/python"
action="${1:-start}"
case "$action" in
  _run)
    shift
    cd "$root"
    exec "$python" -u -B "$script" --run "$run" "$@" >> "$logs/run.log" 2>&1
    ;;
  start) flags=(--execute) ;;
  resume) flags=(--resume) ;;
  resume-reviewed) flags=(--resume --review-partial) ;;
  *) echo 'Usage: bash launch_bge_full.sh [start|resume|resume-reviewed]' >&2; exit 2 ;;
esac
test -f "$run/manifest.json"
mkdir -p "$logs"
exec 9>"$logs/launch.lock"
flock -n 9 || { echo 'Another launcher is active.' >&2; exit 1; }
if tmux -S "$socket" has-session -t "$session" 2>/dev/null; then
  echo "Session already exists: $session; no duplicate launch." >&2
  exit 1
fi
tmux -S "$socket" new-session -d -s "$session" -c "$root" bash "$launcher" _run "${flags[@]}"
echo "tmux started: $session"
echo "Parent log: $logs/run.log"
echo "Detailed progress: $run/attempts/<attempt>/worker.log"
echo "Live state: $run/status.json"
