#!/usr/bin/env python3
"""Bridge Oracle O0: read-only project inventory. No imports from project."""
import os, json, sys, re, hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path("/data/wyt/medical_conflict_rag")
OUTBASE = ROOT / "artifacts/oracle_audits"
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = OUTBASE / ("o0_" + STAMP)
if OUT.exists():
    sys.exit("Refusing to overwrite: " + str(OUT))
OUT.mkdir(parents=True, exist_ok=False)

PRUNE = {
    ".git", ".venv", "venv", "env", "__pycache__",
    "node_modules", ".cache", "checkpoints", "models",
    "huggingface", "wandb", "tensorboard", "site-packages",
    "oracle_audits", "retrieved_v1_bge_m3_bf16"
}
MATCH = re.compile(
    r"bridge|hotpot|oracle|gold|supporting.fact|"
    r"trace|prediction|replay|benchmark|evaluation|"
    r"retrieval|setr", re.I
)
DATA_EXT = {".jsonl", ".json", ".yaml", ".yml", ".toml"}
CODE_EXT = {".py", ".sh"}
MAX_WALK = 30000
MAX_RECORD_BYTES = 2 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024

files = []
walked = 0
truncated = False

for base, dirs, names in os.walk(ROOT):
    dirs[:] = sorted(
        d for d in dirs
        if d not in PRUNE and not d.startswith(".")
    )
    for name in sorted(names):
        walked += 1
        if walked > MAX_WALK:
            truncated = True
            break
        p = Path(base) / name
        rel = str(p.relative_to(ROOT))
        if not MATCH.search(rel):
            continue
        if p.suffix.lower() not in DATA_EXT | CODE_EXT | {".md", ".csv"}:
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue
        files.append({
            "path": rel,
            "bytes": size,
            "type": p.suffix.lower()
        })
    if truncated:
        break

# Prefer trace files, Bridge/Hotpot data, then related configurations.
def priority(item):
    p = item["path"].lower()
    score = 0
    if "bridge" in p: score += 100
    if "hotpot" in p: score += 60
    if "trace" in p: score += 45
    if "gold" in p or "supporting" in p: score += 35
    if "oracle" in p: score += 30
    if "prediction" in p: score += 20
    if item["type"] in {".jsonl", ".json"}: score += 10
    return -score, p

files.sort(key=priority)

def shape(obj, depth=0):
    if isinstance(obj, dict):
        if depth >= 2:
            return {"type": "object", "key_count": len(obj)}
        return {
            str(k): shape(v, depth + 1)
            for k, v in list(obj.items())[:65]
        }
    if isinstance(obj, list):
        return {
            "type": "list",
            "length": len(obj),
            "first": shape(obj[0], depth + 1) if obj else None
        }
    return type(obj).__name__

def inspect_jsonl(path):
    schemas = []
    n = 0
    bad = 0
    with path.open("rb") as f:
        for raw in f:
            if not raw.strip():
                continue
            n += 1
            if n <= 3:
                if len(raw) > MAX_RECORD_BYTES:
                    schemas.append({"error": "oversized record"})
                else:
                    try:
                        schemas.append(shape(json.loads(raw)))
                    except Exception as e:
                        bad += 1
                        schemas.append({"error": type(e).__name__})
            if n >= 100000:
                return {"rows_at_least": n, "capped": True,
                        "sample_shapes": schemas, "sample_errors": bad}
    return {"rows": n, "capped": False,
            "sample_shapes": schemas, "sample_errors": bad}

def inspect_json(path):
    if path.stat().st_size > MAX_JSON_BYTES:
        return {"skipped": "JSON file too large"}
    try:
        return {"shape": shape(json.loads(path.read_text("utf-8")))}
    except Exception as e:
        return {"error": type(e).__name__}

# Avoid walking all large JSONL content.
# Sample only high-priority candidates; cap total inspection.
candidates = [
    f for f in files
    if f["type"] in {".jsonl", ".json"}
    and re.search(r"bridge|hotpot|oracle|trace|gold|prediction",
                  f["path"], re.I)
]
inspected = []
for f in candidates[:60]:
    p = ROOT / f["path"]
    try:
        result = (
            inspect_jsonl(p) if p.suffix == ".jsonl"
            else inspect_json(p)
        )
    except Exception as e:
        result = {"error": str(e)[:200]}
    inspected.append({"path": f["path"], **result})

# Search filenames only: no execution, no config import, no model calls.
entrypoints = [
    f for f in files if f["type"] in CODE_EXT
    and re.search(
        r"oracle|bridge|hotpot|replay|eval|score|benchmark",
        f["path"], re.I
    )
]

report = {
    "phase": "O0",
    "utc": STAMP,
    "root": str(ROOT),
    "files_walked": walked,
    "walk_truncated": truncated,
    "matching_files": len(files),
    "file_inventory": files[:1000],
    "inventory_truncated": len(files) > 1000,
    "data_inspection": inspected,
    "candidate_entrypoints": entrypoints[:150],
    "policy": {
        "gpu": False, "api_calls": False,
        "project_modules_imported": False,
        "existing_artifacts_overwritten": False
    }
}
(OUT / "inventory.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

lines = [
    "# Bridge Oracle O0 Inventory",
    "",
    f"- UTC: {STAMP}",
    f"- Files walked: {walked}",
    f"- Walk truncated: {truncated}",
    f"- Matching files: {len(files)}",
    f"- Structured data inspected: {len(inspected)}",
    "- GPU / API: none",
    "",
    "## Priority files",
    ""
]
for f in files[:70]:
    lines.append(f"- `{f['path']}` ({f['bytes']} bytes)")
lines += ["", "## Data schemas", ""]
for item in inspected[:35]:
    lines.append(f"### `{item['path']}`")
    lines.append("```json")
    lines.append(json.dumps(
        {k: v for k, v in item.items() if k != "path"},
        ensure_ascii=False, indent=2
    )[:4500])
    lines.append("```")
lines += ["", "## Candidate entrypoints", ""]
for e in entrypoints[:60]:
    lines.append(f"- `{e['path']}`")
lines += [
    "", "## Limitations",
    "- Schema inspection is not evidence correctness verification.",
    "- Gold evidence and trace alignment remain unverified.",
    "- No Oracle injection or model replay has been performed.",
    "- If walk is truncated, inventory is incomplete."
]
(OUT / "REPORT.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print("\n=== ORACLE O0 SUMMARY ===")
print("Audit:", OUT)
print("Walk truncated:", truncated)
print("Matching files:", len(files))
print("Data files inspected:", len(inspected))
print("\nTop candidates:")
for f in files[:25]:
    print(" ", f["path"])
print("\nCandidate execution/evaluation scripts:")
for f in entrypoints[:20]:
    print(" ", f["path"])
print("\n=== RETURN THIS REPORT ===")
print(OUT / "REPORT.md")
print("=== MACHINE-READABLE INVENTORY ===")
print(OUT / "inventory.json")
