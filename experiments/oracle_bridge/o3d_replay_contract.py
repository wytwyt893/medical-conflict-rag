#!/usr/bin/env python3
"""O3d: span alignment + replay interface review. CPU only."""
import json, re, difflib, hashlib, ast
from pathlib import Path
from datetime import datetime, timezone

R = Path("/data/wyt/medical_conflict_rag")
B = R / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
L = B / "live_full_24"
OUT = R / "artifacts/oracle_audits" / (
    "o3d_contract_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
OUT.mkdir(parents=True, exist_ok=False)

def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compact(s):
    return " ".join(str(s).split()).casefold()

def aligned_span(needle, haystack):
    """Whitespace-only normalization, preserving original offsets."""
    def transform(s):
        chars, offsets = [], []
        in_space = False
        for i, c in enumerate(s):
            if c.isspace():
                if not in_space:
                    chars.append(" ")
                    offsets.append(i)
                in_space = True
            else:
                chars.append(c.casefold())
                offsets.append(i)
                in_space = False
        return "".join(chars), offsets

    n, _ = transform(needle)
    h, offsets = transform(haystack)
    positions = []
    start = h.find(n)
    while start >= 0:
        end = start + len(n)
        positions.append({
            "start": offsets[start],
            "end": offsets[end - 1] + 1
        })
        start = h.find(n, start + 1)
    return positions

qid = "5ab296a6554299194fa93415"
gold = next(x for x in read(B / "gold_offline_24.jsonl")
            if x["question_id"] == qid)
retrieval = read(L / "retrieval/retrieval_results.jsonl")

candidate = [
    hit["candidate"]
    for r in retrieval
    if r["question_id"] == qid and r["turn"] == 2
    for hit in r.get("retrieval_hits", [])
    if str(hit["candidate"].get("candidate_id")) == "5134"
]

if len(candidate) != 1:
    raise SystemExit("STOP: Candidate identity mismatch")

body = candidate[0]["text"]
fact = gold["supporting_texts"][1]
matches = aligned_span(fact, body)

span_result = {
    "question_id": qid,
    "candidate_id": "5134",
    "gold_fact_index": 1,
    "gold_sentence": fact,
    "candidate_text": body,
    "candidate_sha256": hashlib.sha256(
        body.encode("utf-8")
    ).hexdigest(),
    "exact_match": body.find(fact) >= 0,
    "whitespace_only_matches": matches,
    "candidate_source": candidate[0].get("source"),
    "gold_title": gold["supporting_facts"][1][0],
    "candidate_title": candidate[0].get(
        "structure_refs", {}
    ).get("title")
}

if len(matches) == 1:
    a, b = matches[0]["start"], matches[0]["end"]
    span_result["original_candidate_span"] = {
        "start": a,
        "end": b,
        "text": body[a:b]
    }
    span_result["alignment_verified"] = (
        compact(body[a:b]) == compact(fact)
    )
else:
    span_result["alignment_verified"] = False

(OUT / "chess_span.json").write_text(
    json.dumps(span_result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

# Collect actual interfaces without importing project modules.
files = [
    R / "src/medical_conflict_rag/pipeline.py",
    R / "src/medical_conflict_rag/contracts.py",
    R / "src/medical_conflict_rag/model_ports.py",
    R / "experiments/03_benchmark/hotpotqa/g2_qa_adapter.py",
]

# Locate the actual gap-selection adapter.
files += sorted(
    (R / "experiments/03_benchmark").rglob(
        "run_gap_selection.py"
    )
)

source_info = {}
for p in files:
    if not p.is_file():
        continue

    src = p.read_text(encoding="utf-8")
    rel = str(p.relative_to(R))
    (OUT / (p.name + ".snapshot.txt")).write_text(
        src, encoding="utf-8"
    )

    tree = ast.parse(src)
    definitions = []
    for node in ast.walk(tree):
        if isinstance(node, (
            ast.FunctionDef, ast.AsyncFunctionDef,
            ast.ClassDef
        )):
            definitions.append({
                "name": node.name,
                "start": node.lineno,
                "end": node.end_lineno
            })

    source_info[rel] = {
        "sha256": digest(p),
        "line_count": len(src.splitlines()),
        "definitions": definitions
    }

(OUT / "interfaces.json").write_text(
    json.dumps(source_info, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=== CHESS GOLD ALIGNMENT ===")
print(json.dumps(span_result, ensure_ascii=False, indent=2))

print("\n=== PROJECT INTERFACES ===")
for name, info in source_info.items():
    print("\nFILE", name,
          "LINES", info["line_count"])
    for d in info["definitions"]:
        print(
            d["name"],
            d["start"], d["end"]
        )

# Show specific implementation sections needed to design replay.
for p in files:
    if not p.exists():
        continue
    lines = p.read_text(encoding="utf-8").splitlines()
    name = str(p.relative_to(R))

    if p.name == "pipeline.py":
        ranges = [(1, min(240, len(lines)))]
    elif p.name == "g2_qa_adapter.py":
        ranges = [(80, min(115, len(lines)))]
    elif p.name == "contracts.py":
        ranges = [(65, min(115, len(lines)))]
    elif p.name == "run_gap_selection.py":
        ranges = [
            (d["start"], min(d["end"], d["start"] + 95))
            for d in source_info[name]["definitions"]
            if d["name"] == "ExtractorGapPorts"
        ]
    else:
        ranges = []

    for a, b in ranges:
        print(f"\n=== SOURCE {name}:{a}-{b} ===")
        for i in range(a-1, b):
            print(f"{i+1:4}: {lines[i]}")

print("\nOUTPUT_DIR=", OUT)
