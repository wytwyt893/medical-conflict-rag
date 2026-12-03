import json
import copy
from pathlib import Path
from collections import defaultdict

from medical_conflict_rag.generation import (
    TransformersChatBackend,
    GenerationConfig
)

P = Path(
    "artifacts/ablation_audits/"
    "extractor_e1_docwise_pilot50_20261202_01"
)

M = Path(
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

O = P/"repair_v1"

def readl(p):
    return [
        json.loads(s)
        for s in p.read_text().splitlines()
        if s.strip()
    ]

def writel(p, rows):
    with p.open("w") as f:
        for x in rows:
            f.write(json.dumps(
                x, ensure_ascii=False
            )+"\n")

def key(x):
    return x["key"], x["candidate_id"]

inputs = {key(x):x for x in readl(
    P/"docwise_inputs.jsonl"
)}

rows = readl(P/"docwise_results.jsonl")

bad = [x for x in rows if not x["valid"]]

assert len(inputs) == len(rows) == 466
assert len({key(x) for x in rows}) == 466
assert len(bad) == 2
assert not O.exists()

O.mkdir()

cfg = GenerationConfig(
    input_limit=32768,
    context_limit=36864,
    max_new_tokens=1024
)

backend = None
calls = []
repaired = []
replacement = {}

for x in bad:
    inp = inputs[key(x)]
    allowed = set(inp["allowed_ids"])

    print("\n=== FAILED CHUNK ===")
    print("KEY:", key(x))
    print("ERRORS:", x["errors"])
    print("RAW:", x["raw"])
    print("ALLOWED_IDS:", sorted(allowed))

    ids = x["selected_ids"]
    raw = x["raw"] or {}

    # Only remove duplicates if the original IDs are all legal.
    can_dedup = (
        isinstance(ids, list)
        and bool(ids)
        and raw.get("finish_reason") == "stop"
        and all(type(i) is int and i in allowed for i in ids)
        and len(ids) != len(set(ids))
    )

    if can_dedup:
        obj = json.loads(raw["text"])
        can_dedup = set(obj) == {"evidence_global_ids"}

    if can_dedup:
        ids = list(dict.fromkeys(ids))
        method = "deduplicate_only"
        valid = True
        new_raw = raw

    else:
        if backend is None:
            backend = TransformersChatBackend.from_local(
                M,
                asset_id="qwen3_4b_instruct_2507",
                model_type="qwen3",
                device="cuda:0",
                compute_dtype="bfloat16",
                call_sink=calls.append
            )

        messages = copy.deepcopy(inp["messages"])

        messages[0]["content"] += (
            "\nReturn at least one original sentence ID "
            "from this exact allowed list: "
            + json.dumps(sorted(allowed))
            + ". Do not return an empty list."
        )

        result = backend.generate(
            messages,
            role="extractor",
            config=cfg
        )

        new_raw = {
            "text": result.text,
            "finish_reason": result.finish_reason
        }

        method = "targeted_retry"
        valid = False
        ids = []

        try:
            obj = json.loads(result.text)
            ids = obj["evidence_global_ids"]

            valid = (
                result.finish_reason == "stop"
                and set(obj) == {"evidence_global_ids"}
                and isinstance(ids, list)
                and bool(ids)
                and all(
                    type(i) is int and i in allowed
                    for i in ids
                )
                and len(ids) == len(set(ids))
            )
        except Exception:
            valid = False

    out = {
        **x,
        "original_raw": x["raw"],
        "original_errors": x["errors"],
        "raw": new_raw,
        "selected_ids": ids,
        "valid": valid,
        "repair_method": method
    }

    repaired.append(out)
    replacement[key(x)] = out

    print("METHOD:", method)
    print("REPAIRED_IDS:", ids)
    print("VALID:", valid)

final = [
    replacement.get(key(x), x)
    for x in rows
]

by_turn = defaultdict(list)

for x in final:
    by_turn[x["key"]].append(x)

merged = []

for k, rs in by_turn.items():
    valid = [x for x in rs if x["valid"]]

    ids = sorted({
        i for x in valid
        for i in x["selected_ids"]
    })

    missing = [
        x["candidate_id"] for x in rs
        if not x["valid"]
    ]

    merged.append({
        "key": k,
        "question_id": rs[0]["question_id"],
        "input_chunks": len(rs),
        "selected_chunks": len(valid),
        "selected_sentence_ids": ids,
        "missing_chunks": missing,
        "full_coverage": not missing
    })

assert len(merged) == 116

writel(O/"repaired_cases.jsonl", repaired)
writel(O/"model_calls.jsonl", calls)
writel(O/"docwise_results.jsonl", final)
writel(O/"merged_results.jsonl", merged)

n = sum(x["valid"] for x in final)

summary = {
    "questions": 50,
    "input_chunks": 466,
    "covered_chunks": n,
    "coverage_pct": 100*n/466,
    "selected_sentences": sum(
        len(x["selected_sentence_ids"]) for x in merged
    ),
    "original_valid_results_reused": 464,
    "extra_gpu_calls": len(calls)
}

(O/"summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== FINAL EXTRACTION ===")
print(json.dumps(summary, indent=2))
print("REPAIR=" + ("PASS" if n == 466 else "REVIEW"))
