#!/usr/bin/env python3
"""G2 Diagnostic-24 answer EM/F1 scoring. Offline only."""
import json, re, string, collections, csv
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path("/data/wyt/medical_conflict_rag")
BASE = ROOT / "artifacts/runs/03_benchmark/hotpotqa/g2_diagnostic_24_20261128_01"
GOLD = BASE / "gold_offline_24.jsonl"
PRED = BASE / "live_full_24/predictions.jsonl"
OUT = ROOT / "artifacts/oracle_audits" / (
    "g2_score_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
)

def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def normalize(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def em_score(pred, gold):
    return float(normalize(pred) == normalize(gold))

def f1_score(pred, gold):
    p = normalize(pred).split()
    g = normalize(gold).split()
    special = {"yes", "no", "noanswer"}
    if (set(p) & special or set(g) & special) and p != g:
        return 0.0
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if not p or not g:
        return float(p == g)
    if n == 0:
        return 0.0
    precision = n / len(p)
    recall = n / len(g)
    return 2 * precision * recall / (precision + recall)

def score_answer(pred, answers):
    if not isinstance(answers, list):
        answers = [answers]
    if not answers:
        raise ValueError("Missing Gold answers")
    return (
        max(em_score(pred, x) for x in answers),
        max(f1_score(pred, x) for x in answers)
    )

gold_rows = read_jsonl(GOLD)
pred_rows = read_jsonl(PRED)
gold = {str(r["question_id"]): r for r in gold_rows}
preds = {str(r["question_id"]): r for r in pred_rows}

if len(gold) != 24 or len(gold_rows) != 24:
    raise SystemExit("STOP: Expected 24 unique Gold questions")
if len(preds) != 24 or len(pred_rows) != 24:
    raise SystemExit("STOP: Expected 24 unique predictions")
if set(gold) != set(preds):
    raise SystemExit("STOP: Gold/prediction question IDs mismatch")

rows = []
for qid, g in gold.items():
    p = preds[qid]
    if p.get("sample_error") is not None:
        raise SystemExit(
            f"STOP: Sample error in {qid}; evaluate failure policy first"
        )

    ans = p.get("answer")
    answer = ans.get("answer") if isinstance(ans, dict) else ans

    # Missing answers count as incorrect, never stringify None.
    if answer is None:
        answer = ""
    elif not isinstance(answer, str):
        raise SystemExit(
            f"STOP: Unexpected non-string answer for {qid}: "
            f"type={type(answer).__name__}, value={repr(answer)[:300]}"
        )

    em, f1 = score_answer(answer, g.get("answers", []))
    rows.append({
        "question_id": qid,
        "prediction": answer,
        "gold_answers": g["answers"],
        "em": em,
        "f1": f1,
        "turns": p.get("turns"),
        "stop_reason": p.get("stop_reason")
    })

def aggregate(group):
    return {
        "n": len(group),
        "correct": sum(r["em"] for r in group),
        "em_pct": round(
            100 * sum(r["em"] for r in group) / len(group), 4
        ) if group else None,
        "f1_pct": round(
            100 * sum(r["f1"] for r in group) / len(group), 4
        ) if group else None
    }

overall = aggregate(rows)
by_turn = {}
for t in sorted({str(r["turns"]) for r in rows}):
    by_turn[t] = aggregate(
        [r for r in rows if str(r["turns"]) == t]
    )

paper = {
    "S2G_BM25_Llama8B": {"em":43.3, "f1":56.5},
    "S2G_E5_Llama8B": {"em":42.0, "f1":53.5},
    "S2G_BM25_GPT4omini": {"em":51.0, "f1":65.4},
    "S2G_E5_GPT4omini": {"em":51.5, "f1":65.3}
}
comparison = {}
for name, ref in paper.items():
    comparison[name] = {
        "reference_em": ref["em"],
        "reference_f1": ref["f1"],
        "g2_minus_reference_em_pp": round(
            overall["em_pct"] - ref["em"], 2
        ),
        "g2_minus_reference_f1_pp": round(
            overall["f1_pct"] - ref["f1"], 2
        )
    }

report = {
    "dataset": "HotpotQA Bridge Diagnostic-24",
    "method": "G2 / partner retriever + SetR + Qwen pipeline",
    "scope": "24 Bridge questions only; not full validation",
    "overall": overall,
    "by_turn": by_turn,
    "paper_comparison_descriptive_only": comparison,
    "scorer": "HotpotQA-style normalized answer EM/token-F1",
    "gpu_calls": 0,
    "api_calls": 0
}

OUT.mkdir(parents=True, exist_ok=False)
(OUT / "scores.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)
(OUT / "per_question.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

with (OUT / "per_question.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=[
        "question_id", "prediction", "gold_answers",
        "em", "f1", "turns", "stop_reason"
    ])
    w.writeheader()
    for r in rows:
        w.writerow(r)

print("=== G2 DIAGNOSTIC-24 EM/F1 ===")
print(json.dumps(overall, indent=2))
print("\n=== BY RETRIEVAL TURNS ===")
print(json.dumps(by_turn, indent=2))
print("\n=== VS S2G PAPER (DESCRIPTIVE ONLY) ===")
print(json.dumps(comparison, indent=2))
print("\n=== WRONG ANSWERS ===")
for r in rows:
    if r["em"] == 0:
        print(
            r["question_id"],
            "F1=", round(r["f1"], 3),
            "turns=", r["turns"],
            "pred=", repr(r["prediction"][:120]),
            "gold=", repr(r["gold_answers"])
        )
print("\nRESULT_PATH=", OUT / "scores.json")
print("PER_QUESTION_PATH=", OUT / "per_question.csv")
