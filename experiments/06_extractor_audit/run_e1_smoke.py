import json
import hashlib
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

G = Path(
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

M = Path(
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

O = S / "gpu_smoke_v1"

def readl(p):
    with p.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

assert torch.cuda.device_count() == 1
assert not O.exists()

cases = list(readl(S/"smoke_inputs.jsonl"))
assert len(cases) == 12

original = {}

for shard in ("gpu0", "gpu1"):
    for i, x in enumerate(
        readl(G/shard/"model_calls.jsonl"), 1
    ):
        if x.get("role") == "extractor":
            original[f"{shard}:{i}"] = x

assert len(original) == 1649

cfg = GenerationConfig(
    input_limit=32768,
    context_limit=36864,
    max_new_tokens=1024
)

O.mkdir(parents=True, exist_ok=False)

call_records = []

def sink(record):
    call_records.append(record)

    with (O/"model_calls.jsonl").open("a") as f:
        f.write(json.dumps(
            record, ensure_ascii=False
        )+"\n")

print("=== LOADING ORIGINAL EXTRACTOR ===", flush=True)

backend = TransformersChatBackend.from_local(
    M,
    asset_id="qwen3_4b_instruct_2507",
    model_type="qwen3",
    device="cuda:0",
    compute_dtype="bfloat16",
    call_sink=sink
)

print("\n=== PREFLIGHT ===")

for x in cases:
    orig = original[x["key"]]

    assert orig["messages"] == x["messages"]

    assert orig["config"] == {
        "input_limit": 32768,
        "context_limit": 36864,
        "max_new_tokens": 1024
    }

    assert orig["do_sample"] is False

    prompt = backend.tokenizer.apply_chat_template(
        x["messages"],
        tokenize=False,
        add_generation_prompt=True
    )

    sha = hashlib.sha256(prompt.encode()).hexdigest()

    assert sha == orig["prompt_sha256"], (
        "Original prompt hash mismatch", x["key"]
    )

    ids = backend.tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    assert len(ids) == orig["input_tokens"]

    new_prompt = backend.tokenizer.apply_chat_template(
        x["e1_messages"],
        tokenize=False,
        add_generation_prompt=True
    )

    new_count = len(backend.tokenizer(
        new_prompt,
        add_special_tokens=False,
        truncation=False
    )["input_ids"])

    assert new_count <= cfg.input_limit
    assert new_count + cfg.max_new_tokens <= cfg.context_limit

    print(
        x["key"],
        "E0_tokens=", len(ids),
        "E1_tokens=", new_count
    )

print("PREFLIGHT=PASS", flush=True)

torch.cuda.reset_peak_memory_stats()

results = []

print("\n=== E1 SMOKE ===")

for i, x in enumerate(cases, 1):
    payload = json.loads(
        x["messages"][1]["content"]
    )

    smap = {
        s["id"]: s["candidate_id"]
        for s in payload["SENTENCES"]
    }

    all_chunks = set(smap.values())

    errors = []
    selected = set()
    ids = []

    before = len(call_records)

    try:
        raw = backend.generate(
            x["e1_messages"],
            role="extractor",
            config=cfg
        )

        if raw.finish_reason != "stop":
            errors.append("abnormal_finish")

        obj = json.loads(raw.text)

        if set(obj) != {"evidence_global_ids"}:
            errors.append("unexpected_fields")

        ids = obj["evidence_global_ids"]

        if not isinstance(ids, list):
            raise ValueError("IDs must be a list")

        valid = [
            n for n in ids
            if type(n) is int and n in smap
        ]

        if len(valid) != len(ids):
            errors.append("invalid_sentence_ids")

        if len(set(valid)) != len(valid):
            errors.append("duplicate_sentence_ids")

        selected = {smap[n] for n in valid}

    except Exception as e:
        errors.append(repr(e))

    missing = sorted(all_chunks-selected)

    record = (
        call_records[-1]
        if len(call_records) > before else {}
    )

    row = {
        "key": x["key"],
        "question_id": x["question_id"],
        "group": x["smoke_group"],
        "input_chunks": len(all_chunks),
        "e0_selected_chunks": x["e0_selected_chunks"],
        "e1_selected_chunks": len(selected),
        "missing_chunks": missing,
        "selected_sentence_ids": ids,
        "errors": errors,
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "elapsed_seconds": record.get("elapsed_seconds"),
        "raw": record.get("raw"),
        "full_coverage": not missing,
        "valid": not errors
    }

    results.append(row)

    with (O/"results.jsonl").open("a") as f:
        f.write(json.dumps(
            row, ensure_ascii=False
        )+"\n")

    print(
        f"[{i:02d}/12] {x['smoke_group']} "
        f"E0={x['e0_selected_chunks']}/{len(all_chunks)} "
        f"E1={len(selected)}/{len(all_chunks)} "
        f"valid={not errors} "
        f"seconds={row['elapsed_seconds']}",
        flush=True
    )

total = sum(x["input_chunks"] for x in results)
e0 = sum(x["e0_selected_chunks"] for x in results)
e1 = sum(x["e1_selected_chunks"] for x in results)

summary = {
    "calls": len(results),
    "valid_calls": sum(x["valid"] for x in results),
    "fully_covered_calls": sum(
        x["full_coverage"] for x in results
    ),
    "input_chunks": total,
    "e0_selected_chunks": e0,
    "e1_selected_chunks": e1,
    "e0_coverage_pct": 100*e0/total,
    "e1_coverage_pct": 100*e1/total,
    "missing_chunks": total-e1,
    "input_tokens": sum(
        x["input_tokens"] or 0 for x in results
    ),
    "output_tokens": sum(
        x["output_tokens"] or 0 for x in results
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

print("\n=== SMOKE SUMMARY ===")
print(json.dumps(summary, indent=2))

passed = (
    summary["valid_calls"] == 12
    and summary["fully_covered_calls"] == 12
)

print("SMOKE=" + ("PASS" if passed else "REVIEW"))
print("OUTPUT:", O)
