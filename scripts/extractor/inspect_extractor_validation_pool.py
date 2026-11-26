import json
import re
from collections import Counter, defaultdict
from pathlib import Path

root = Path("/data/wyt/medical_conflict_rag")
src = root / (
    "artifacts/runs/02_research/"
    "18_extractor_failure_attribution/"
    "audit_20261120_01/"
    "extractor_failure_cases.jsonl"
)

assert src.is_file(), f"找不到审计文件: {src}"

rows = []
with src.open(encoding="utf-8") as f:
    for lineno, line in enumerate(f, 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        assert isinstance(obj, dict), lineno
        rows.append(obj)

assert rows, "审计文件为空"

print("审计文件:", src)
print("记录条数:", len(rows))

top_keys = Counter()
for obj in rows:
    top_keys.update(obj.keys())

print("\n===== 顶层字段 =====")
for key, count in top_keys.most_common():
    print(f"{key}: {count}/{len(rows)}")

pattern = re.compile(
    r"qid|question_id|dataset|correct|wrong|"
    r"fail|error|status|answer|selected|"
    r"extract|document|source|round|"
    r"candidate|retained|reason",
    re.I
)

paths = Counter()
examples = defaultdict(list)

def inspect(obj, prefix="", depth=0):
    if depth > 3:
        return

    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key

            if pattern.search(path):
                paths[path] += 1

                if isinstance(value, (dict, list)):
                    sample = (
                        f"{type(value).__name__}"
                        f"(len={len(value)})"
                    )
                else:
                    sample = repr(value)[:130]

                if sample not in examples[path]:
                    if len(examples[path]) < 2:
                        examples[path].append(sample)

            if isinstance(value, dict):
                inspect(value, path, depth + 1)
            elif isinstance(value, list) and value:
                inspect(value[0], path + "[]", depth + 1)

for obj in rows[:min(50, len(rows))]:
    inspect(obj)

print("\n===== 与错题/漏摘相关的字段路径 =====")
for path, count in paths.most_common(75):
    print(f"{path} ({count})")
    print("  示例:", " | ".join(examples[path]))

print("\n===== 前三条记录的结构 =====")
for i, obj in enumerate(rows[:3], 1):
    print(f"\n记录 {i}")
    for key, value in obj.items():
        if isinstance(value, dict):
            print(key, "=> dict keys:", list(value)[:20])
        elif isinstance(value, list):
            first = value[0] if value else None
            if isinstance(first, dict):
                print(
                    key, "=> list",
                    len(value),
                    "first keys:", list(first)[:20]
                )
            else:
                print(
                    key, "=> list",
                    len(value)
                )
        elif pattern.search(key):
            print(key, "=>", repr(value)[:150])

out = root / "reports/extractor_validation_pool_schema.json"
report = {
    "source": str(src),
    "record_count": len(rows),
    "top_keys": dict(top_keys),
    "relevant_paths": {
        path: {
            "occurrences_in_first_50": count,
            "examples": examples[path]
        }
        for path, count in paths.items()
    }
}
out.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n结构报告:", out)
print("未抽样、未运行模型、未修改历史文件")
