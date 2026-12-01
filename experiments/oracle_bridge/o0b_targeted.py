#!/usr/bin/env python3
import os, re, json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "artifacts/oracle_audits" / ("o0b_" + STAMP)
OUT.mkdir(parents=True, exist_ok=False)

# Exclude downloaded dependencies, models, caches and huge chunk exports.
SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__",
    "node_modules", ".cache", "cache", "archive-v0",
    "checkpoints", "models", "wandb", "site-packages",
    "oracle_audits", "huggingface"
}
SKIP_PATHS = (
    "artifacts/data/exports/partner_rag/",
    "artifacts/data/raw/",
)
EXTS = {".json", ".jsonl", ".csv", ".md", ".yaml",
        ".yml", ".toml", ".py", ".sh", ".log", ".txt"}
KEYWORDS = re.compile(
    r"bridge|hotpot|oracle|gold|supporting|"
    r"trace|replay|prediction|eval|judge|setr",
    re.I
)
FOCUS = re.compile(r"bridge|oracle|hotpot.*(eval|trace|run)|"
                   r"(eval|trace|run).*hotpot", re.I)
CODE_TERMS = re.compile(
    r"bridge|oracle|supporting_facts|gold_docs|"
    r"retriever_oracle|setr_oracle", re.I
)

items = []
code_hits = []
visited = 0

for base, dirs, names in os.walk(ROOT, followlinks=False):
    parent = Path(base)
    dirs[:] = sorted(
        d for d in dirs
        if d not in SKIP_DIRS
        and not d.startswith(".")
        and not any(
            (str((parent / d).relative_to(ROOT)) + "/").startswith(x)
            for x in SKIP_PATHS
        )
    )

    for name in sorted(names):
        visited += 1
        p = parent / name
        if p.is_symlink() or p.suffix.lower() not in EXTS:
            continue

        rel = str(p.relative_to(ROOT))
        if not KEYWORDS.search(rel):
            continue

        try:
            size = p.stat().st_size
        except OSError:
            continue

        if size > 2 * 1024**3:
            continue

        score = 0
        low = rel.lower()

        if "bridge" in low: score += 100
        if "oracle" in low: score += 90
        if "trace" in low: score += 50
        if "gold" in low or "supporting" in low: score += 40
        if "eval" in low or "prediction" in low: score += 25
        if "hotpot" in low: score += 10
        if "/runs/" in low or "/results/" in low: score += 15
        if p.suffix == ".jsonl": score += 10

        item = {
            "path": rel,
            "bytes": size,
            "score": score,
            "extension": p.suffix
        }
        items.append(item)

        # Search likely source scripts, without executing/importing them.
        if p.suffix in {".py", ".sh"} and size < 500_000:
            try:
                matches = []
                with p.open(encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, 1):
                        if CODE_TERMS.search(line):
                            matches.append(lineno)
                        if len(matches) >= 12:
                            break
                if matches:
                    code_hits.append({
                        "path": rel,
                        "matching_lines": matches
                    })
            except OSError:
                pass

items.sort(key=lambda x: (-x["score"], x["path"]))
code_hits.sort(key=lambda x: x["path"])

def inspect(p):
    result = {}
    try:
        if p.suffix == ".jsonl":
            shapes = []
            count = 0
            with p.open("rb") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    count += 1
                    if len(shapes) < 2 and len(raw) < 2_000_000:
                        obj = json.loads(raw)
                        shapes.append(schema(obj))
                    if count >= 100_001:
                        break
            result = {
                "rows": count if count <= 100000 else ">=100001",
                "sample_schemas": shapes
            }
        elif p.suffix == ".json" and p.stat().st_size < 8_000_000:
            obj = json.loads(p.read_text(encoding="utf-8"))
            result = {"schema": schema(obj)}
        elif p.suffix == ".csv":
            with p.open(encoding="utf-8", errors="replace") as f:
                result = {"csv_header": f.readline().strip()[:500]}
    except Exception as e:
        result = {"inspection_error": str(e)[:180]}
    return result

def schema(obj, depth=0):
    if isinstance(obj, dict):
        if depth >= 2:
            return {"object_keys": list(obj.keys())[:35]}
        return {str(k): schema(v, depth+1)
                for k, v in list(obj.items())[:35]}
    if isinstance(obj, list):
        return {
            "type": "list",
            "length": len(obj),
            "first": schema(obj[0], depth+1) if obj else None
        }
    return type(obj).__name__

# Inspect small, high-priority artifacts only.
selected = []
for x in items:
    if len(selected) >= 35:
        break
    if x["extension"] not in {".jsonl", ".json", ".csv"}:
        continue
    if not FOCUS.search(x["path"]):
        continue
    if x["bytes"] > 30_000_000:
        continue
    selected.append({
        **x,
        "inspection": inspect(ROOT / x["path"])
    })

report = {
    "phase": "O0b",
    "timestamp_utc": STAMP,
    "files_visited": visited,
    "matching_files": len(items),
    "priority_files": items[:300],
    "selected_schemas": selected,
    "script_matches": code_hits[:100],
    "restrictions": {
        "gpu_calls": 0,
        "api_calls": 0,
        "original_files_modified": False
    }
}
(OUT / "inventory.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

lines = [
    "# O0b Targeted Bridge Oracle Inventory",
    "",
    f"Files visited: {visited}",
    f"Matching files: {len(items)}",
    "",
    "## Priority files",
]
lines += [f"- {x['path']} ({x['bytes']} bytes)"
          for x in items[:100]]

lines += ["", "## Selected data schemas"]
for x in selected:
    lines += [
        "", f"### {x['path']}", "```json",
        json.dumps(x["inspection"], ensure_ascii=False, indent=2),
        "```"
    ]

lines += ["", "## Relevant code references"]
for x in code_hits[:60]:
    lines.append(
        f"- {x['path']} (lines {x['matching_lines']})"
    )

(OUT / "REPORT.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print("\n=== O0b BRIDGE ORACLE AUDIT ===")
print("Files visited:", visited)
print("Matching files:", len(items))

print("\n=== TOP 35 FILES ===")
for x in items[:35]:
    print(x["score"], x["path"])

print("\n=== STRUCTURED DATA ===")
for x in selected[:12]:
    print("\n", x["path"])
    print(json.dumps(
        x["inspection"], ensure_ascii=False
    )[:1400])

print("\n=== CODE REFERENCES ===")
for x in code_hits[:25]:
    print(x["path"], x["matching_lines"])

print("\nREPORT_PATH=" + str(OUT / "REPORT.md"))
print("JSON_PATH=" + str(OUT / "inventory.json"))
