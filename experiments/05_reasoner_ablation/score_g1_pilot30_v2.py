import json
import hashlib
from pathlib import Path
from collections import Counter
from statistics import mean

R = Path.cwd()

G = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

P = R / (
    "artifacts/ablation_audits/"
    "reasoner_tempomed_pilot30_v1"
)

O = R / (
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_pilot30_20261202_011451"
)

L = R / (
    "artifacts/data/derived/tempomed/"
    "mcq_v1/evaluation/labels.jsonl"
)

def readl(p):
    return [
        json.loads(s)
        for s in p.read_text().splitlines()
        if s.strip()
    ]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def answer(x):
    if isinstance(x, dict):
        x = x.get("answer")
    if isinstance(x, str):
        x = x.strip().upper()
        if x in list("ABCDE"):
            return x
    return None

def index(rows):
    result = {}
    for x in rows:
        qid = x["question_id"]
        assert qid not in result, ("duplicate", qid)
        result[qid] = x
    return result

print("=== 1. VERIFY FROZEN GOLD ===")

m = json.loads((G/"manifest.json").read_text())

assert sha(L) == m["data_outputs"][
    "evaluation/labels.jsonl"
]["sha256"]

labels = index([
    x for x in readl(L)
    if x["variant"] == "shuffle_1"
])

assert len(labels) == 721

for qid, x in labels.items():
    assert qid.endswith(":view:shuffle_1")
    assert x["correct_display_option"] in list("ABCDE")
    assert (
        x["display_to_original"][x["correct_display_option"]]
        == x["correct_original_option"]
    )

gold = {
    qid: x["correct_display_option"]
    for qid, x in labels.items()
}

print("GOLD_SHA256=PASS")
print("OPTION_MAPPING=PASS")
print("GOLD_QUESTIONS:", len(gold))

print("\n=== 2. RECHECK G1 FULL BASELINE ===")

preds = index(readl(G/"predictions.jsonl"))

assert set(preds) == set(gold)

n_full = sum(
    answer(preds[qid].get("answer")) == gold[qid]
    for qid in gold
)

print(f"G1 FULL: {n_full}/721 = {100*n_full/721:.2f}%")

assert n_full == 546, (
    "Historical accuracy mismatch; inspect original score_rows",
    n_full
)

print("BASELINE_RECHECK=PASS")

print("\n=== 3. VERIFY PAIRED PILOT ===")

pm = json.loads((P/"manifest.json").read_text())
rm = json.loads((O/"manifest.json").read_text())

assert rm["status"] == "complete"
assert sha(P/"offline_baseline_30.jsonl") == pm["baseline_sha256"]
assert sha(O/"reasoner_outputs.jsonl") == rm["output_sha256"]

base = index(readl(P/"offline_baseline_30.jsonl"))
new = index(readl(O/"reasoner_outputs.jsonl"))

assert len(base) == len(new) == 30
assert set(base) == set(new)
assert set(base) == set(pm["selected_questions"])

results = []
counts = Counter()

for qid in sorted(base):
    b = base[qid]
    n = new[qid]

    assert b["messages_sha256"] == n["messages_sha256"]

    a4 = answer(b["original_prediction"]["answer"])
    a27 = answer(n["parsed_diagnostic"])

    assert a4 == answer(preds[qid]["answer"])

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

print("PAIRED_INPUT_HASH=PASS")

print("\n=== 4. ACCURACY COMPARISON ===")

n4 = sum(x["correct_4b"] for x in results)
n27 = sum(x["correct_27b"] for x in results)

gain = counts[(False, True)]
loss = counts[(True, False)]
net = gain - loss

print(f"G1-4B:  {n4}/30 = {100*n4/30:.2f}%")
print(f"G1-27B: {n27}/30 = {100*n27/30:.2f}%")
print(f"DELTA:  {100*net/30:+.2f} pp")

print("BOTH_CORRECT:", counts[(True, True)])
print("WRONG_TO_CORRECT:", gain)
print("CORRECT_TO_WRONG:", loss)
print("BOTH_WRONG:", counts[(False, False)])
print("NET_GAIN:", net)

print("\n=== 5. CHANGED ANSWERS ===")

for x in results:
    if x["answer_4b"] != x["answer_27b"]:
        if not x["correct_4b"] and x["correct_27b"]:
            status = "GAIN"
        elif x["correct_4b"] and not x["correct_27b"]:
            status = "LOSS"
        else:
            status = "STILL_WRONG"

        idx = x["question_id"].split(":idx:")[1].split(":")[0]

        print(
            f"idx={idx:>3} "
            f"gold={x['gold']} "
            f"4B={x['answer_4b']} "
            f"27B={x['answer_27b']} "
            f"{status}"
        )

print("\n=== 6. INFERENCE COST ===")

t4 = [x["elapsed_seconds_4b"] for x in base.values()]
t27 = [x["elapsed_seconds"] for x in new.values()]

print(f"4B_MEAN_SECONDS={mean(t4):.3f}")
print(f"27B_MEAN_SECONDS={mean(t27):.3f}")
print(f"27B_TOTAL_SECONDS={sum(t27):.3f}")
print(f"27B_SLOWDOWN={mean(t27)/mean(t4):.2f}x")

summary = {
    "n": 30,
    "correct_4b": n4,
    "correct_27b": n27,
    "accuracy_4b": n4/30,
    "accuracy_27b": n27/30,
    "delta_accuracy": net/30,
    "both_correct": counts[(True, True)],
    "wrong_to_correct": gain,
    "correct_to_wrong": loss,
    "both_wrong": counts[(False, False)],
    "net_gain": net,
    "mean_seconds_4b": mean(t4),
    "mean_seconds_27b": mean(t27),
    "gold_path": str(L),
    "gold_sha256": sha(L),
    "gold_field": "correct_display_option",
    "full_baseline_recheck": "546/721",
    "cases": results
}

output = O/"paired_accuracy_v2.json"

output.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2)
)

print("\n=== 7. RECOMMENDATION ===")

if net >= 2:
    print("EXPAND_FULL=YES")
elif net == 1:
    print("EXPAND_FULL=CONSIDER")
else:
    print("EXPAND_FULL=REVIEW_FIRST")

print("OUTPUT:", output)
print("SCORING=PASS")
print("GPU_CALLS=0")
print("RETRIEVAL_CALLS=0")
