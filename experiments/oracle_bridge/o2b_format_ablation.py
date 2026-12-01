#!/usr/bin/env python3
"""Offline answer-format ablation; gold-blind transformation."""
import json, re, string, csv
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
OUT = ROOT / "artifacts/oracle_audits" / (
    "o2b_format_" +
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)

def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def normalize(s):
    s = str(s).lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def score(pred, gold):
    p, g = normalize(pred), normalize(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    special = {"yes", "no", "noanswer"}
    if ((set(pt) | set(gt)) & special) and pt != gt:
        return em, 0.0
    if not pt or not gt:
        return em, float(pt == gt)
    common = sum((Counter(pt) & Counter(gt)).values())
    if not common:
        return em, 0.0
    precision = common / len(pt)
    recall = common / len(gt)
    return em, 2 * precision * recall / (precision + recall)

def multi_score(pred, golds):
    if not golds:
        raise ValueError("Empty gold answer list")
    scored = [score(pred, g) for g in golds]
    return max(x[0] for x in scored), max(x[1] for x in scored)

def canonicalize(pred):
    """No question, gold, evidence, or label is available here."""
    pred = pred.strip()
    match = re.match(r"^(yes|no)\s*[,;:]\s+\S", pred, re.I)
    if match:
        return match.group(1).lower(), "leading_yes_no"
    return pred, "unchanged"

gold_rows = read(BASE / "gold_offline_24.jsonl")
pred_rows = read(BASE / "live_full_24/predictions.jsonl")
gold = {str(x["question_id"]): x for x in gold_rows}
preds = {str(x["question_id"]): x for x in pred_rows}

if (len(gold_rows) != 24 or len(pred_rows) != 24
        or len(gold) != 24 or len(preds) != 24
        or set(gold) != set(preds)):
    raise SystemExit("STOP: dataset identity/size check failed")

rows = []
for q, g in gold.items():
    p = preds[q]
    obj = p.get("answer")
    original = obj.get("answer") if isinstance(obj, dict) else obj
    if original is None:
        original = ""
    if not isinstance(original, str):
        raise SystemExit("STOP: unsupported answer type " + q)

    transformed, action = canonicalize(original)
    golds = g["answers"]

    em0, f10 = multi_score(original, golds)
    em1, f11 = multi_score(transformed, golds)

    rows.append({
        "question_id": q,
        "gold": golds,
        "original": original,
        "transformed": transformed,
        "transformation": action,
        "em_before": em0,
        "f1_before": f10,
        "em_after": em1,
        "f1_after": f11,
        "turns": p.get("turns"),
        "stop_reason": p.get("stop_reason"),
        "sample_error": p.get("sample_error")
    })

def aggregate(data, suffix):
    return {
        "em": round(100 * sum(x["em_"+suffix] for x in data)/len(data), 4),
        "f1": round(100 * sum(x["f1_"+suffix] for x in data)/len(data), 4),
        "correct": int(sum(x["em_"+suffix] for x in data))
    }

before = aggregate(rows, "before")
after = aggregate(rows, "after")
recovered = [
    x for x in rows if x["em_before"] == 0 and x["em_after"] == 1
]
regressed = [
    x for x in rows if x["em_before"] == 1 and x["em_after"] == 0
]
invalid = [
    x for x in rows if x["stop_reason"] == "invalid_reasoner_output"
]

summary = {
    "phase": "O2b",
    "sample_count": len(rows),
    "baseline": before,
    "gold_blind_format_rule": after,
    "delta_em_pp": round(after["em"]-before["em"], 4),
    "delta_f1_pp": round(after["f1"]-before["f1"], 4),
    "changed_predictions": sum(
        x["transformation"] != "unchanged" for x in rows
    ),
    "recovered_em": len(recovered),
    "regressed_em": len(regressed),
    "invalid_reasoner_outputs": len(invalid),
    "by_stop_reason": {
        reason: {
            "n": len(group),
            "before": aggregate(group, "before"),
            "after": aggregate(group, "after")
        }
        for reason, group in (
            (reason, [x for x in rows if x["stop_reason"] == reason])
            for reason in sorted(set(x["stop_reason"] for x in rows))
        )
    },
    "important": [
        "Transform uses prediction only; gold is used for scoring.",
        "This is a post-processing ablation, NOT an official S2G result.",
        "The rule assumes leading yes/no is the intended final answer.",
        "It cannot establish semantic correctness for arbitrary entities.",
        "No model calls or Oracle intervention."
    ],
    "gpu_calls": 0,
    "api_calls": 0
}

OUT.mkdir(parents=True, exist_ok=False)
for name, data in [
    ("summary.json", summary),
    ("cases.json", rows)
]:
    (OUT/name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

with (OUT/"cases.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("=== O2b FORMAT ABLATION ===")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\n=== RECOVERED EM ===")
for x in recovered:
    print(x["question_id"], "gold=", x["gold"],
          "new=", repr(x["transformed"]))
print("\n=== REGRESSIONS ===")
for x in regressed:
    print(x["question_id"], x["gold"])
print("\n=== INVALID REASONER OUTPUTS ===")
for x in invalid:
    print(x["question_id"],
          "prediction=",repr(x["original"]),
          "sample_error=",repr(x["sample_error"]))
print("\nOUTPUT_DIR=", OUT)
