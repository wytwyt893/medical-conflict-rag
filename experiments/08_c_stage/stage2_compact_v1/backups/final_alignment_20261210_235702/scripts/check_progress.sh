#!/usr/bin/env bash

EXP="$(cd "$(dirname "$0")/.." && pwd)"
export EXP
LOG="$EXP/logs/progress_$(date +%Y%m%d_%H%M%S).log"

python3 - <<'PY' | tee "$LOG"
import os, ast, json
from pathlib import Path
from collections import Counter

root = Path(os.environ["EXP"])

print("========== 文件盘点 ==========")
for d in ["configs", "prompts", "data", "scripts", "reports", "outputs"]:
    files = sorted(p for p in (root/d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    print(f"\n[{d}] {len(files)} files")
    for p in files:
        print(f"  {p.relative_to(root)} ({p.stat().st_size} bytes)")

print("\n========== 数据检查 ==========")
for p in sorted(root.rglob("*.json*")):
    try:
        if p.suffix == ".jsonl":
            obj = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        elif p.suffix == ".json":
            obj = json.loads(p.read_text())
        else:
            continue

        print(f"{p.name}: PASS, {len(obj)} items")
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            print("  Keys:", list(obj[0]))
            for k in ["comparability", "is_conflict", "is_positive",
                      "label", "relation_role"]:
                c = Counter(str(r[k]) for r in obj if k in r)
                if c:
                    print(f"  {k}: {dict(c)}")
    except Exception as e:
        print(f"{p.name}: FAIL {e}")

print("\n========== Python语法检查 ==========")
ok = fail = 0
for p in sorted(root.rglob("*.py")):
    try:
        tree = ast.parse(p.read_text())
        funcs = [n.name for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)]
        print(f"{p.name}: PASS | {len(funcs)} functions")
        ok += 1
    except Exception as e:
        print(f"{p.name}: FAIL {e}")
        fail += 1
print(f"TOTAL: {ok} PASS / {fail} FAIL")

print("\n========== Prompt核心字段检查 ==========")
fields = ["comparability", "conclusion_relations",
          "differences", "relation_basis"]
for p in sorted((root/"prompts").rglob("*")):
    if p.is_file():
        text = p.read_text(errors="replace")
        print(p.name, {k: k in text for k in fields})

print("\n========== 最近日志 ==========")
logs = sorted(
    [p for p in root.rglob("*.log")
     if not p.name.startswith("progress_")],
    key=lambda p: p.stat().st_mtime, reverse=True
)
for p in logs[:3]:
    print(f"\n--- {p.name} ---")
    print("\n".join(p.read_text(errors="replace").splitlines()[-10:]))
PY

RC=${PIPESTATUS[0]}

{
    echo "========== Shell语法检查 =========="
    find "$EXP/scripts" -name '*.sh' | while read -r f; do
        bash -n "$f" && echo "PASS: $(basename "$f")"
    done

    echo "========== GPU =========="
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

    echo "========== TMUX =========="
    tmux ls 2>/dev/null || true

    echo "========== EXIT CODE: $RC =========="
} | tee -a "$LOG"

echo "完整日志: $LOG"
exit "$RC"
