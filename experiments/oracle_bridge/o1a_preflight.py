#!/usr/bin/env python3
"""O1a: Bridge Oracle provenance / Gold alignment preflight.
Read-only for existing assets. No project imports, GPU or network.
"""
import os, json, re, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
RUNS = ROOT / "artifacts/runs/03_benchmark"
DATA = ROOT / "artifacts/data/derived/hotpotqa"
G2 = RUNS / (
    "hotpotqa/g2_diagnostic_24_20261128_01/"
    "live_full_24/traces.jsonl"
)
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = ROOT / "artifacts/oracle_audits" / ("o1a_" + STAMP)
OUT.mkdir(parents=True, exist_ok=False)

def load_jsonl(path, limit=150000):
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(rows) >= limit:
                break
    return rows

def keys(obj):
    return list(obj.keys()) if isinstance(obj, dict) else []

def hashfile(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def pid(obj):
    if not isinstance(obj, dict):
        return None
    for k in ("question_id", "id", "_id", "qid"):
        v = obj.get(k)
        if isinstance(v, (str, int)) and str(v):
            return str(v)
    return None

def summarize_trace(path):
    rows = load_jsonl(path, limit=100000)
    grouped = defaultdict(list)
    for r in rows:
        q = pid(r)
        if q:
            grouped[q].append(r)

    summary = {}
    for q, rr in grouped.items():
        turns = sorted(
            x.get("turn") for x in rr
            if isinstance(x.get("turn"), int)
        )
        pool_ids, selected, extracted = set(), set(), set()
        statuses = []
        for r in rr:
            for c in r.get("candidate_pool", []) or []:
                if isinstance(c, dict) and c.get("candidate_id"):
                    pool_ids.add(str(c["candidate_id"]))
            selected.update(
                str(x) for x in r.get("setr_selected_ids", []) or []
            )
            for e in r.get("extracted_evidence", []) or []:
                if isinstance(e, dict) and e.get("candidate_id"):
                    extracted.add(str(e["candidate_id"]))
            statuses.append({
                "turn": r.get("turn"),
                "sufficiency": r.get("sufficiency"),
                "gap_count": len(r.get("gap_items", []) or [])
            })
        summary[q] = {
            "trace_rows": len(rr),
            "turns": turns,
            "retriever_unique_candidates": len(pool_ids),
            "setr_unique_selected": len(selected),
            "extractor_unique_sources": len(extracted),
            "judge_timeline": statuses
        }
    return rows, summary

rows, g2_summary = summarize_trace(G2)
ids = set(g2_summary)

# Inventory nearby benchmark artifacts, no data content export.
run_files = []
if RUNS.exists():
    for base, dirs, files in os.walk(RUNS, followlinks=False):
        dirs[:] = sorted(
            d for d in dirs
            if d not in {".cache", "__pycache__", "cache"}
        )
        for name in files:
            p = Path(base) / name
            if p.is_symlink():
                continue
            rel = str(p.relative_to(ROOT))
            low = rel.lower()
            if not re.search(
                r"g1|g2|bridge|diagnostic|oracle|gold|"
                r"manifest|config|summary|prediction|score|metrics",
                low
            ):
                continue
            if p.suffix.lower() not in {
                ".json", ".jsonl", ".md", ".yaml", ".yml",
                ".toml", ".csv", ".txt"
            }:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > 50_000_000:
                continue
            run_files.append({"path": rel, "bytes": size})

def file_rank(x):
    s = x["path"].lower()
    score = 0
    for term, val in (
        ("g1", 100), ("diagnostic_24", 90),
        ("bridge", 80), ("gold", 50),
        ("manifest", 40), ("summary", 35),
        ("config", 30), ("prediction", 30),
        ("oracle", 25)
    ):
        if term in s:
            score += val
    return -score, s

run_files.sort(key=file_rank)

# Locate derived Hotpot labels and query files.
label_files = []
if DATA.exists():
    for p in DATA.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix not in {".json", ".jsonl"}:
            continue
        if re.search(
            r"labels|queries|manifest|eval.*ids",
            str(p), re.I
        ):
            label_files.append(p)

label_files.sort(key=lambda p: str(p))
gold_checks = []
for path in label_files[:40]:
    try:
        if path.stat().st_size > 250_000_000:
            gold_checks.append({
                "path": str(path.relative_to(ROOT)),
                "status": "skipped_large"
            })
            continue

        if path.suffix == ".jsonl":
            matches, count = [], 0
            first_keys = []
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    count += 1
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if count == 1:
                        first_keys = keys(obj)
                    q = pid(obj)
                    if q in ids:
                        matches.append({
                            "id": q,
                            "keys": keys(obj),
                            "has_supporting_facts":
                                "supporting_facts" in obj,
                            "has_answer": "answer" in obj,
                            "has_context": "context" in obj
                        })
                    if count >= 150000:
                        break
            gold_checks.append({
                "path": str(path.relative_to(ROOT)),
                "rows_scanned": count,
                "first_keys": first_keys,
                "matched_count": len(matches),
                "matches": matches[:30]
            })
        else:
            obj = json.loads(path.read_text(encoding="utf-8"))
            gold_checks.append({
                "path": str(path.relative_to(ROOT)),
                "top_type": type(obj).__name__,
                "top_keys": keys(obj)[:40],
                "length": len(obj) if hasattr(obj, "__len__") else None
            })
    except Exception as e:
        gold_checks.append({
            "path": str(path.relative_to(ROOT)),
            "error": type(e).__name__
        })

# Scan only relevant code entrypoints; output nearby code for review.
source_paths = [
    ROOT / "experiments/03_benchmark/hotpotqa/run_g2_full.py",
    ROOT / "experiments/03_benchmark/hotpotqa/run_g2_hotpotqa.py",
]
code_review = []
pattern = re.compile(
    r"argparse|add_argument|candidate_pool|"
    r"setr_selected_ids|extracted_evidence|"
    r"judge_evidence_view|supporting_facts|"
    r"replay|oracle|gold",
    re.I
)
for p in source_paths:
    if not p.is_file():
        continue
    hits = []
    for i, line in enumerate(
        p.read_text(encoding="utf-8", errors="replace").splitlines(),
        1
    ):
        if pattern.search(line):
            hits.append({"line": i, "text": line.strip()[:160]})
    code_review.append({
        "path": str(p.relative_to(ROOT)),
        "hits": hits[:65]
    })

report = {
    "phase": "O1a",
    "generated_utc": STAMP,
    "g2_trace": str(G2.relative_to(ROOT)),
    "g2_trace_sha256": hashfile(G2) if G2.exists() else None,
    "g2_rows": len(rows),
    "g2_unique_questions": len(ids),
    "g2_question_ids": sorted(ids),
    "g2_first_row_keys": keys(rows[0]) if rows else [],
    "g2_question_summary": g2_summary,
    "candidate_run_files": run_files[:180],
    "gold_file_checks": gold_checks,
    "code_review": code_review,
    "original_artifacts_modified": False,
    "model_calls": 0
}

(OUT / "preflight.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

lines = [
    "# O1a Bridge Oracle Preflight",
    "",
    f"- G2 trace rows: {len(rows)}",
    f"- G2 unique questions: {len(ids)}",
    f"- G2 SHA256: {report['g2_trace_sha256']}",
    "- No model/API calls",
    "",
    "## Per-question trace summary",
    "",
    "| Question ID | Rows | Turns | Retriever IDs | SetR IDs | Extractor sources |",
    "|---|---:|---|---:|---:|---:|"
]
for q, s in sorted(g2_summary.items()):
    lines.append(
        f"| {q} | {s['trace_rows']} | {s['turns']} | "
        f"{s['retriever_unique_candidates']} | "
        f"{s['setr_unique_selected']} | "
        f"{s['extractor_unique_sources']} |"
    )

lines += ["", "## Candidate prior runs", ""]
lines += [f"- `{x['path']}`" for x in run_files[:80]]
lines += ["", "## Gold / query alignment", ""]
for x in gold_checks:
    lines.append(
        f"- `{x['path']}`: "
        f"matched={x.get('matched_count', 'not_checked')}, "
        f"keys={x.get('first_keys', x.get('top_keys', []))}"
    )
lines += ["", "## Entrypoint references", ""]
for x in code_review:
    lines.append(f"### {x['path']}")
    for h in x["hits"][:45]:
        lines.append(f"- L{h['line']}: `{h['text']}`")

(OUT / "REPORT.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print("=== O1a ORACLE PREFLIGHT ===")
print("G2 trace rows:", len(rows))
print("G2 unique question IDs:", len(ids))
print("G2 turns per question:",
      dict(Counter(s["trace_rows"] for s in g2_summary.values())))
print("\n=== GOLD MATCHES ===")
for x in gold_checks:
    print(x["path"],
          "matches:", x.get("matched_count", "n/a"),
          "keys:", x.get("first_keys", x.get("top_keys", []))[:12])
print("\n=== PRIOR RUN CANDIDATES ===")
for x in run_files[:35]:
    print(x["path"])
print("\n=== CODE REFERENCES ===")
for x in code_review:
    print(x["path"])
    for h in x["hits"][:12]:
        print(" ", h["line"], h["text"])
print("\nREPORT_PATH=" + str(OUT / "REPORT.md"))
print("JSON_PATH=" + str(OUT / "preflight.json"))
