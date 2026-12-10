#!/usr/bin/env bash
set -euo pipefail
base="$(cd "$(dirname "$0")/.." && pwd)"
model="${1:?8B or 27B}"; gpu="${2:?physical GPU index}"
[[ "$model" == 8B || "$model" == 27B ]] && [[ "$gpu" == 0 || "$gpu" == 1 ]] || exit 2
py="$base/../../../artifacts/envs/treerag_qwen38/bin/python"
"$py" -B -c 'import sys;sys.path.insert(0,sys.argv[1]);from run_oracle import checked_scope;checked_scope(sys.argv[2],int(sys.argv[3]))' "$base/scripts" "$model" "$gpu"
printf -v cmd '%q ' bash "$base/scripts/worker.sh" "$model" "$gpu"
tmux new-session -d -s "stage2_compact_${model}" "$cmd"
