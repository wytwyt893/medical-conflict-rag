#!/usr/bin/env python3
"""Persist manually reviewed Judge-S states; CPU/API free."""
import json
from pathlib import Path
from collections import Counter

R = Path("/data/wyt/medical_conflict_rag")
P = R / "artifacts/oracle_audits/bridge24_judge_s_oracle_v3"
O = R / "artifacts/oracle_audits/bridge24_judge_s_review_v1"
O.mkdir(parents=True, exist_ok=True)

def readl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

audit = {
    (x["question_id"], int(x["turn"])): x
    for x in readl(P / "all_67_audit.jsonl")
}

# Human-reviewed evidence sufficiency, not answer-string matching.
labels = [
    ("5a7108fa5542994082a3e4ef", 1, "TP", "Both battle dates visible"),
    ("5a7b2c9155429927d897bf51", 1, "TP", "Both identities and birth dates visible"),
    ("5a884adb5542996e4f308938", 1, "TP", "Both explicitly flowering plants"),
    ("5a88a42f554299206df2b317", 1, "FP", "Literary style not evidenced"),
    ("5a8ae0ae55429950cd6afbc2", 1, "FP", "Historical monopoly relation not evidenced"),
    ("5ab2c6d955429916697740c3", 1, "TP", "Both explicitly musicians"),
    ("5ab930655542991b5579f12a", 1, "TP", "Both explicitly film professionals"),
    ("5ac401bb55429919431738f4", 1, "TP", "Mickey Mouse and Oswald creation attributed to Ub Iwerks"),
    ("5adbf44355429944faac23ce", 2, "TP", "Brigade to barracks to Honolulu county chain complete"),
    ("5ae3d0bb5542990afbd1e1e5", 1, "TP", "Both explicitly singers songwriters musicians"),
    ("5adf8c375542995534e8c7dd", 2, "FN", "1965 MVP identity and 1972 election both evidenced"),
]

out = []
for qid, turn, label, reason in labels:
    a = audit[(qid, turn)]
    j = a["original_judge"]
    assert j is not None
    assert j["sufficient"] == (label in ("TP", "FP"))

    gold_sufficient = label in ("TP", "FN")

    out.append({
        "question_id": qid,
        "turn": turn,
        "question": a["question"],
        "original_sufficient": j["sufficient"],
        "reviewed_sufficient": gold_sufficient,
        "confusion_label": label,
        "evidence_sha256": a["evidence_sha256"],
        "original_judge_sha256": a["original_judge_sha256"],
        "reason": reason,
        "review_basis": "question_and_frozen_judge_evidence",
        "runtime_oracle_ready": label == "FN",
        "review_status": "semantic_review_v1",
    })

path = O / "reviewed_11_states.jsonl"
with path.open("w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

counts = Counter(x["confusion_label"] for x in out)
print("=== JUDGE-S REVIEW V1 ===")
print("REVIEWED:", len(out))
for label in ("TP", "FP", "FN", "TN"):
    print(label, counts[label])
print("RUNTIME_ORACLE_READY:", sum(x["runtime_oracle_ready"] for x in out))
print("OUTPUT:", path)
print("GPU_CALLS=0 API_CALLS=0")
