#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter
from statistics import mean

R = Path("/data/wyt/medical_conflict_rag")

G1 = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

PILOT = R / (
    "artifacts/ablation_audits/"
    "reasoner_tempomed_pilot30_v1"
)

RUN = R / (
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_pilot30_20261202_011451"
)

def readl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def letter(x):
    if isinstance(x, dict):
        x = x.get("answer")
    if isinstance(x, str):
        x = x.strip().upper()
        if x in ("A", "B", "C", "D", "E"):
            return x
    return None

def flatten(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, prefix + "." + k if prefix else k)
    else:
        yield prefix, x

m = json.loads((G1/"manifest.json").read_text())
run_m = json.loads((RUN/"manifest.json").read_text())

assert run_m["status"] == "complete"

base = {
    x["question_id"]: x
    for x in readl(PILOT/"offline_baseline_30.jsonl")
}

new = {
    x["question_id"]: x
    for x in readl(RUN/"reasoner_outputs.jsonl")
}

assert len(base) == len(new) == 30
assert set(base) == set(new)

for qid in base:
    assert (
        base[qid]["messages_sha256"]
        == new[qid]["messages_sha256"]
    )

preds = {
    x["question_id"]: letter(x.get("answer"))
    for x in readl(G1/"predictions.jsonl")
}

assert len(preds) == 721, len(preds)

print("=== 1. MATCHED INPUTS ===")
print("PAIRED_QUESTIONS:", len(base))
print("MESSAGE_HASH_MATCH: 30/30")

print("\n=== 2. ANSWER CHANGES ===")

changes = []

for qid in sorted(base):
    a4 = letter(base[qid]["original_prediction"]["answer"])
    a27 = letter(new[qid]["parsed_diagnostic"])

    assert a4 == preds[qid], ("Baseline mismatch", qid)

    if a4 != a27:
        changes.append((qid, a4, a27))
        print(qid, a4, "->", a27)

print("CHANGED_ANSWERS:", len(changes))

print("\n=== 3. LOCATE FROZEN GOLD LABELS ===")

data_root = R / m["config"]["prepared_data"]
print("DATA_ROOT:", data_root)

allowed_fields = {
    "gold_answer",
    "gold_option",
    "gold_label",
    "gold",
    "correct_answer",
    "correct_option",
    "correct_label",
    "correct_shuffled_option",
    "shuffled_correct_option",
    "correct_display_option",
    "answer_key",
    "answer_label",
    "correct_choice",
    "target_answer",
    "label",
    "answer"
}

valid_maps = []

for p in sorted(data_root.rglob("*.jsonl")):
    with p.open(encoding="utf-8") as f:
        first = next((s for s in f if s.strip()), None)

    if first is None:
        continue

    sample = json.loads(first)

    if not isinstance(sample, dict):
        continue

    if "question_id" not in sample:
        continue

    fields = [
        k for k, v in flatten(sample)
        if k.split(".")[-1].lower() in allowed_fields
        and "original" not in k.lower()
        and letter(v) is not None
    ]

    print("FILE:", p)
    print("KEYS:", list(sample))
    print("CANDIDATE_FIELDS:", fields)

    if not fields:
        continue

    rows = readl(p)

    for field in fields:
        gold = {}
        duplicate_conflict = False

        for x in rows:
            qid = x.get("question_id")

            if qid not in preds:
                continue

            value = letter(dict(flatten(x)).get(field))

            if value is None:
                continue

            if qid in gold and gold[qid] != value:
                duplicate_conflict = True

            gold[qid] = value

        if duplicate_conflict or set(gold) != set(preds):
            continue

        correct = sum(
            preds[qid] == gold[qid]
            for qid in preds
        )

        print(
            "FULL_BASELINE_CHECK:",
            field, f"{correct}/721"
        )

        if correct == 546:
            valid_maps.append((str(p), field, gold))

if not valid_maps:
    print("DATA_OUTPUTS:", m.get("data_outputs"))
    raise SystemExit(
        "STOP: Could not verify frozen gold mapping "
        "against historical 546/721 baseline."
    )

gold = valid_maps[0][2]

assert all(x[2] == gold for x in valid_maps), (
    "Ambiguous gold mappings"
)

print("GOLD_SOURCE:", valid_maps[0][0])
print("GOLD_FIELD:", valid_maps[0][1])
print("FULL_BASELINE_RECHECK: 546/721")
print("BASELINE_CHECK=PASS")

print("\n=== 4. PAIRED PILOT SCORING ===")

counts = Counter()
results = []

for qid in sorted(base):
    a4 = letter(base[qid]["original_prediction"]["answer"])
    a27 = letter(new[qid]["parsed_diagnostic"])
    g = gold[qid]

    c4 = a4 == g
    c27 = a27 == g

    counts[(c4, c27)] += 1

    results.append({
        "question_id": qid,
        "gold": g,
        "answer_4b": a4,
        "answer_27b": a27,
        "correct_4b": c4,
        "correct_27b": c27
    })

n4 = sum(x["correct_4b"] for x in results)
n27 = sum(x["correct_27b"] for x in results)

gain = counts[(False, True)]
loss = counts[(True, False)]
net = n27 - n4

print(f"4B:  {n4}/30 = {100*n4/30:.2f}%")
print(f"27B: {n27}/30 = {100*n27/30:.2f}%")
print(f"DELTA: {100*net/30:+.2f} percentage points")

print("BOTH_CORRECT:", counts[(True, True)])
print("WRONG_TO_CORRECT:", gain)
print("CORRECT_TO_WRONG:", loss)
print("BOTH_WRONG:", counts[(False, False)])
print("NET_GAIN:", net)

print("\n=== 5. INFERENCE COST ===")

for label, seconds in [
    ("4B", [
        x["elapsed_seconds_4b"]
        for x in base.values()
    ]),
    ("27B", [
        x["elapsed_seconds"]
        for x in new.values()
    ])
]:
    print(
        label,
        "MEAN_SECONDS:", round(mean(seconds), 3),
        "TOTAL_SECONDS:", round(sum(seconds), 3)
    )

print("\n=== 6. SAVE RESULTS ===")

out = {
    "n": 30,
    "correct_4b": n4,
    "correct_27b": n27,
    "accuracy_4b": n4/30,
    "accuracy_27b": n27/30,
    "delta_accuracy": net/30,
    "wrong_to_correct": gain,
    "correct_to_wrong": loss,
    "net_gain": net,
    "gold_source": valid_maps[0][0],
    "gold_field": valid_maps[0][1],
    "full_baseline_recheck": "546/721",
    "cases": results
}

p = RUN/"paired_accuracy.json"
p.write_text(
    json.dumps(out, ensure_ascii=False, indent=2)
)

print("RESULT:", p)

print("\n=== 7. FULL RUN RECOMMENDATION ===")

if net >= 2:
    print("RECOMMENDATION=EXPAND_FULL")
elif net == 1:
    print("RECOMMENDATION=REVIEW_CHANGED_CASES")
else:
    print("RECOMMENDATION=DIAGNOSE_BEFORE_EXPANDING")

print("GPU_CALLS=0")
print("RETRIEVAL_CALLS=0")
