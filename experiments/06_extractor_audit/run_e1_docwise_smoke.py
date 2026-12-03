import json
import copy
from pathlib import Path
from collections import Counter

import torch

from medical_conflict_rag.generation import (
    TransformersChatBackend,
    GenerationConfig
)

S = Path(
    "artifacts/ablation_audits/"
    "extractor_e1_smoke_20261202_01"
)

M = Path(
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

O = S / "gpu_docwise_v1"

def readl(p):
    with p.open() as f:
        return [json.loads(s) for s in f if s.strip()]

def append(p, x):
    with p.open("a") as f:
        f.write(json.dumps(x, ensure_ascii=False)+"\n")

assert not O.exists()
assert torch.cuda.device_count() == 1

cases = readl(S/"smoke_inputs.jsonl")
previous = {
    x["key"]: x
    for x in readl(S/"gpu_smoke_v1/results.jsonl")
}

assert len(cases) == len(previous) == 12
assert all(x["valid"] for x in previous.values())

reused = readl(
    S/"gpu_repair_v1/repair_results.jsonl"
)

assert len(reused) == 58
assert all(x["valid"] for x in reused)

reuse_map = {
    (x["key"], x["candidate_id"]): x
    for x in reused
}

assert len(reuse_map) == 58

used_reuse = set()
plan = []
merged = {}

for x in cases:
    key = x["key"]
    old = previous[key]

    payload = json.loads(x["e1_messages"][1]["content"])

    smap = {
        s["id"]: s["candidate_id"]
        for s in payload["SENTENCES"]
    }

    merged[key] = []

    for cid in set(smap.values()):
        rk = (key, cid)

        if rk not in reuse_map:
            continue

        ids = reuse_map[rk]["selected_ids"]

        assert ids
        assert len(ids) == len(set(ids))
        assert all(
            type(i) is int and smap.get(i) == cid
            for i in ids
        )

        merged[key].extend(ids)
        used_reuse.add(rk)

    selected = {smap[i] for i in merged[key]}

    assert selected == set(old["missing_chunks"])

    missing = set(smap.values()) - selected

    for cid in sorted(missing):
        messages = copy.deepcopy(x["e1_messages"])
        data = copy.deepcopy(payload)

        data["SENTENCES"] = [
            s for s in payload["SENTENCES"]
            if s["candidate_id"] == cid
        ]

        # Keep only metadata belonging to this chunk.
        meta = data.get("SOURCE_METADATA")

        if meta:
            meta["candidate_sources"] = [
                s for s in meta["candidate_sources"]
                if s["candidate_id"] == cid
            ]

            docs = {
                s["document_id"]
                for s in meta["candidate_sources"]
            }

            meta["documents"] = [
                d for d in meta["documents"]
                if d["document_id"] in docs
            ]

        messages[1]["content"] = json.dumps(
            data, ensure_ascii=False
        )

        messages[0]["content"] += (
            "\nThis call contains exactly one chunk. "
            "Extract its core information using one or "
            "more supplied original sentence IDs. "
            "Do not reject the chunk based on relevance."
        )

        plan.append({
            "key": key,
            "candidate_id": cid,
            "messages": messages,
            "allowed_ids": [
                s["id"] for s in data["SENTENCES"]
            ]
        })

assert len(used_reuse) == 58
assert len(plan) == 25

O.mkdir(parents=True, exist_ok=False)

print("REPAIR_CALLS:", len(plan))
print("REUSED_DOCWISE_RESULTS: 58/83")
print("=== LOADING ORIGINAL 4B ===", flush=True)

calls = []

def sink(record):
    calls.append(record)
    append(O/"model_calls.jsonl", record)

backend = TransformersChatBackend.from_local(
    M,
    asset_id="qwen3_4b_instruct_2507",
    model_type="qwen3",
    device="cuda:0",
    compute_dtype="bfloat16",
    call_sink=sink
)

cfg = GenerationConfig(
    input_limit=32768,
    context_limit=36864,
    max_new_tokens=1024
)

torch.cuda.reset_peak_memory_stats()

results = []

for i, x in enumerate(plan, 1):
    errors = []
    ids = []
    before = len(calls)

    try:
        raw = backend.generate(
            x["messages"],
            role="extractor",
            config=cfg
        )

        obj = json.loads(raw.text)

        assert raw.finish_reason == "stop", "abnormal_finish"
        assert set(obj) == {"evidence_global_ids"}

        ids = obj["evidence_global_ids"]

        assert isinstance(ids, list)
        assert ids, "empty_selection"
        assert all(
            type(n) is int and n in x["allowed_ids"]
            for n in ids
        ), "invalid_sentence_id"

        assert len(ids) == len(set(ids)), "duplicate_ids"

    except Exception as e:
        errors.append(repr(e))

    valid = not errors

    if valid:
        merged[x["key"]].extend(ids)

    record = calls[-1] if len(calls) > before else {}

    row = {
        "key": x["key"],
        "candidate_id": x["candidate_id"],
        "valid": valid,
        "selected_ids": ids,
        "errors": errors,
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "elapsed_seconds": record.get("elapsed_seconds"),
        "raw": record.get("raw")
    }

    results.append(row)
    append(O/"repair_results.jsonl", row)

    print(
        f"[{i:02d}/25] "
        f"valid={valid} "
        f"sentences={len(ids)} "
        f"seconds={row['elapsed_seconds']}",
        flush=True
    )

final = []

for x in cases:
    key = x["key"]

    payload = json.loads(x["messages"][1]["content"])

    smap = {
        s["id"]: s["candidate_id"]
        for s in payload["SENTENCES"]
    }

    ids = sorted(set(merged[key]))

    selected = {smap[n] for n in ids}
    missing = sorted(set(smap.values()) - selected)

    row = {
        "key": key,
        "question_id": x["question_id"],
        "input_chunks": len(set(smap.values())),
        "selected_chunks": len(selected),
        "selected_sentence_ids": ids,
        "missing_chunks": missing,
        "full_coverage": not missing
    }

    final.append(row)
    append(O/"merged_results.jsonl", row)

covered = sum(x["selected_chunks"] for x in final)
total = sum(x["input_chunks"] for x in final)

summary = {
    "historical_turn_calls": 12,
    "reused_docwise_calls": 58,
    "new_docwise_calls": len(results),
    "total_docwise_calls": 58 + len(results),
    "successful_new_calls": sum(
        x["valid"] for x in results
    ),
    "input_chunks": total,
    "e0_selected_chunks": 16,
    "e1_docwise_selected_chunks": covered,
    "global_extraction_outputs_used": 0,
    "final_coverage_pct": 100*covered/total,
    "missing_chunks": total-covered,
    "fully_covered_calls": sum(
        x["full_coverage"] for x in final
    ),
    "final_selected_sentences": sum(
        len(x["selected_sentence_ids"]) for x in final
    ),
    "extra_input_tokens": sum(
        x["input_tokens"] or 0 for x in results
    ),
    "extra_output_tokens": sum(
        x["output_tokens"] or 0 for x in results
    ),
    "extra_generation_seconds": sum(
        x["elapsed_seconds"] or 0 for x in results
    ),
    "peak_allocated_gib":
        torch.cuda.max_memory_allocated()/1024**3,
    "peak_reserved_gib":
        torch.cuda.max_memory_reserved()/1024**3,
    "errors": dict(Counter(
        e for x in results for e in x["errors"]
    ))
}

(O/"summary.json").write_text(
    json.dumps(summary, indent=2)
)

previous_summary = json.loads(
    (S/"gpu_repair_v1/summary.json").read_text()
)

summary["total_docwise_generation_seconds"] = (
    previous_summary["extra_generation_seconds"]
    + summary["extra_generation_seconds"]
)

summary["total_docwise_input_tokens"] = (
    previous_summary["extra_input_tokens"]
    + summary["extra_input_tokens"]
)

summary["total_docwise_output_tokens"] = (
    previous_summary["extra_output_tokens"]
    + summary["extra_output_tokens"]
)

summary["mean_docwise_generation_seconds"] = (
    summary["total_docwise_generation_seconds"] / 83
)

summary["docwise_peak_reserved_gib"] = max(
    previous_summary["peak_reserved_gib"],
    summary["peak_reserved_gib"]
)

(O/"summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== DOCWISE SUMMARY ===")
print(json.dumps(summary, indent=2))

passed = (
    covered == total
    and summary["successful_new_calls"] == 25
)

print("DOCWISE_SMOKE=" + ("PASS" if passed else "REVIEW"))
print("OUTPUT:", O)
