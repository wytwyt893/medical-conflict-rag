#!/usr/bin/env python3
"""O2c: joint error attribution and Oracle case selection.
Existing artifacts only. No network, GPU, or project imports.
"""
import json, csv, re
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
AUDIT = ROOT / "artifacts/oracle_audits"
RUN = ROOT / (
    "artifacts/runs/03_benchmark/hotpotqa/"
    "g2_diagnostic_24_20261128_01/live_full_24"
)

def latest(pattern):
    files = sorted(AUDIT.glob(pattern))
    if not files:
        raise SystemExit("STOP: missing " + pattern)
    return files[-1]

def read(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(s) for s in f if s.strip()]
    return json.loads(path.read_text(encoding="utf-8"))

format_path = latest("o2b_format_*/cases.json")
facts_path = latest("o1e_*/facts.json")
trace_path = RUN / "traces.jsonl"
calls_path = RUN / "model_calls.jsonl"

cases = read(format_path)
facts = read(facts_path)
traces = read(trace_path)

by_fact = defaultdict(list)
by_trace = defaultdict(list)
for x in facts:
    by_fact[str(x["question_id"])].append(x)
for x in traces:
    by_trace[str(x["question_id"])].append(x)

if len(cases) != 24 or len({x["question_id"] for x in cases}) != 24:
    raise SystemExit("STOP: expected exactly 24 unique cases")

if set(x["question_id"] for x in cases) != set(by_fact):
    raise SystemExit("STOP: O1e and O2b question IDs mismatch")

rows = []
for c in cases:
    q = str(c["question_id"])
    ff = by_fact[q]
    tt = sorted(by_trace[q], key=lambda x:x.get("turn", 0))

    retrieved = all(x["title_quote_found"] for x in ff)
    selected = all(x["title_quote_selected_same_turn"] for x in ff)
    extracted_source = all(
        x["quote_extracted_source_same_turn"] for x in ff
    )
    extracted_quote = all(
        x["quote_extracted_full_same_turn"] for x in ff
    )

    if not retrieved:
        route = "R_ORACLE_CANDIDATE"
    elif not selected:
        route = "S_ORACLE_CANDIDATE"
    elif not extracted_source:
        route = "E_ORACLE_CANDIDATE"
    elif not extracted_quote:
        route = "EXTRACTOR_SEMANTIC_REVIEW"
    else:
        route = "JUDGE_REASONER_REVIEW"

    if c["stop_reason"] == "invalid_reasoner_output":
        route = "REASONER_OUTPUT_FAILURE"

    rows.append({
        "question_id": q,
        "turns": c["turns"],
        "stop_reason": c["stop_reason"],
        "gold_fact_count": len(ff),
        "all_retrieved_proxy": retrieved,
        "all_selected_proxy": selected,
        "all_extracted_source_proxy": extracted_source,
        "all_extracted_full_quote_proxy": extracted_quote,
        "original_em": c["em_before"],
        "original_f1": c["f1_before"],
        "formatted_em": c["em_after"],
        "formatted_f1": c["f1_after"],
        "format_recovered": (
            c["em_before"] == 0 and c["em_after"] == 1
        ),
        "route": route,
        "judge_sufficiency_timeline": [
            {"turn": t.get("turn"),
             "sufficiency": t.get("sufficiency"),
             "gap_count": len(t.get("gap_items") or [])}
            for t in tt
        ]
    })

# Candidate groups, not confirmed causal attributions.
wrong = [x for x in rows if x["formatted_em"] == 0]
groups = defaultdict(list)
for x in wrong:
    groups[x["route"]].append(x)

# Select a small number per group for explicit approval.
priority = [
    "REASONER_OUTPUT_FAILURE",
    "JUDGE_REASONER_REVIEW",
    "EXTRACTOR_SEMANTIC_REVIEW",
    "E_ORACLE_CANDIDATE",
    "S_ORACLE_CANDIDATE",
    "R_ORACLE_CANDIDATE"
]
selection = []
for group in priority:
    ordered = sorted(
        groups[group],
        key=lambda x: (x["turns"], x["question_id"])
    )
    selection.extend(ordered[:2])

# Read only metadata about model calls relevant to invalid outputs.
invalid_ids = {
    x["question_id"] for x in rows
    if x["route"] == "REASONER_OUTPUT_FAILURE"
}
call_diag = []
if calls_path.exists():
    for item in read(calls_path):
        if not isinstance(item, dict):
            continue
        qid = str(
            item.get("question_id")
            or item.get("qid")
            or item.get("sample_id")
            or ""
        )
        if qid in invalid_ids:
            call_diag.append({
                "question_id": qid,
                "keys": list(item),
                "role": item.get("role", item.get("stage")),
                "status": item.get("status"),
                "error": str(item.get("error", ""))[:300]
            })

out = AUDIT / (
    "o2c_joint_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)
out.mkdir(parents=True, exist_ok=False)

summary = {
    "phase": "O2c",
    "total": len(rows),
    "original_em_correct": sum(x["original_em"] for x in rows),
    "format_em_correct": sum(x["formatted_em"] for x in rows),
    "remaining_wrong_after_format": len(wrong),
    "candidate_group_counts": dict(Counter(x["route"] for x in wrong)),
    "proposed_sample_count": len(selection),
    "source_files": [str(format_path), str(facts_path),
                     str(trace_path), str(calls_path)],
    "interpretation": (
        "Categories indicate diagnostic priority, not proven "
        "module causality; full quote is not semantic sufficiency."
    ),
    "model_calls": 0,
    "api_calls": 0
}

def save(name, data):
    (out / name).write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

save("summary.json", summary)
save("joint_cases.json", rows)
save("oracle_approval_candidates.json", selection)
save("invalid_output_call_diagnostics.json", call_diag)

with (out / "joint_cases.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    fields = [
        "question_id", "turns", "stop_reason",
        "gold_fact_count", "all_retrieved_proxy",
        "all_selected_proxy", "all_extracted_source_proxy",
        "all_extracted_full_quote_proxy", "original_em",
        "original_f1", "formatted_em", "formatted_f1",
        "format_recovered", "route"
    ]
    writer = csv.DictWriter(
        f, fieldnames=fields, extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(rows)

print("=== O2c JOINT ATTRIBUTION ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\n=== ROUTE DISTRIBUTION ===")
for k, v in sorted(groups.items()):
    print(k, len(v))

print("\n=== PROPOSED ORACLE CASES ===")
for x in selection:
    print(
        x["question_id"],
        "route=", x["route"],
        "turns=", x["turns"],
        "EM=", x["formatted_em"],
        "R/S/E=", (
            x["all_retrieved_proxy"],
            x["all_selected_proxy"],
            x["all_extracted_source_proxy"]
        )
    )

print("\n=== INVALID OUTPUT CALL METADATA ===")
print(json.dumps(call_diag[:12], indent=2, ensure_ascii=False))

print("\nREPORT_DIR=", out)
print("APPROVAL_CANDIDATES=", out / "oracle_approval_candidates.json")
