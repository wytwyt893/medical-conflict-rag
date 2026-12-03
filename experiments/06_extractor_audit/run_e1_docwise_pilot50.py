import json
import copy
import random
import hashlib
from pathlib import Path

import torch

from medical_conflict_rag.generation import (
    TransformersChatBackend,
    GenerationConfig
)

G = Path(
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

S = Path(
    "artifacts/ablation_audits/"
    "extractor_e1_smoke_20261202_01"
)

F = Path(
    "artifacts/ablation_audits/"
    "reasoner_g1_full_replay_v1/runtime_inputs.jsonl"
)

P = Path(
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_full_replay_20261202_01/"
    "paired_cases_full.jsonl"
)

M = Path(
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

O = Path(
    "artifacts/ablation_audits/"
    "extractor_e1_docwise_pilot50_20261202_01"
)

SEED = 20261202
N = 50

def readl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def append(p, row):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False)+"\n")

assert not O.exists()
assert torch.cuda.device_count() == 1

# 1. Verify successful docwise smoke.
smoke = json.loads(
    (S/"gpu_docwise_v1/summary.json").read_text()
)

assert smoke["total_docwise_calls"] == 83
assert smoke["final_coverage_pct"] == 100
assert smoke["global_extraction_outputs_used"] == 0

smoke_cases = readl(S/"smoke_inputs.jsonl")

e0_systems = {
    x["messages"][0]["content"] for x in smoke_cases
}

e1_systems = {
    x["e1_messages"][0]["content"] for x in smoke_cases
}

assert len(e0_systems) == len(e1_systems) == 1

E0_SYSTEM = next(iter(e0_systems))

E1_SYSTEM = next(iter(e1_systems)) + (
    "\nThis call contains exactly one chunk. "
    "Extract its core information using one or "
    "more supplied original sentence IDs. "
    "Do not reject the chunk based on relevance."
)

# 2. Sample questions without using gold/correctness.
runtime = {
    x["question_id"]: x for x in readl(F)
}

assert len(runtime) == 705

rng = random.Random(SEED)
chosen = set(rng.sample(sorted(runtime), N))

pairs = {
    x["question_id"]: x for x in readl(P)
}

assert len(pairs) == 721
assert sum(x["correct_4b"] for x in pairs.values()) == 546

# 3. Recover every historical extractor call.
records = []

for shard in ("gpu0", "gpu1"):
    for line, x in enumerate(
        readl(G/shard/"model_calls.jsonl"), 1
    ):
        if x.get("role") != "extractor":
            continue

        if x["question_id"] not in chosen:
            continue

        records.append({
            **x,
            "key": f"{shard}:{line}",
            "shard": shard
        })

assert {x["question_id"] for x in records} == chosen

plan = []
turns = {}

e0_chunks = 0
e0_sentences = 0
input_sentences = 0

for x in records:
    key = x["key"]
    messages = x["messages"]

    assert messages[0]["content"] == E0_SYSTEM
    assert x["asset_id"] == "qwen3_4b_instruct_2507"
    assert x["do_sample"] is False

    assert x["config"] == {
        "input_limit": 32768,
        "context_limit": 36864,
        "max_new_tokens": 1024
    }

    payload = json.loads(messages[1]["content"])

    sentences = payload["SENTENCES"]

    smap = {
        s["id"]: s["candidate_id"] for s in sentences
    }

    assert len(smap) == len(sentences)

    chunks = list(dict.fromkeys(smap.values()))

    old_ids = json.loads(
        x["raw"]["text"]
    )["evidence_global_ids"]

    old_valid = {
        i for i in old_ids
        if type(i) is int and i in smap
    }

    e0_chunks += len({smap[i] for i in old_valid})
    e0_sentences += len(old_valid)
    input_sentences += len(sentences)

    turns[key] = {
        "question_id": x["question_id"],
        "input_chunks": chunks,
        "sentence_map": smap,
        "e0_sentence_ids": sorted(old_valid),
        "e1_sentence_ids": [],
        "failed_chunks": []
    }

    for cid in chunks:
        data = copy.deepcopy(payload)

        data["SENTENCES"] = [
            s for s in sentences
            if s["candidate_id"] == cid
        ]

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

        new_messages = [
            {"role": "system", "content": E1_SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    data, ensure_ascii=False
                )
            }
        ]

        plan.append({
            "key": key,
            "question_id": x["question_id"],
            "candidate_id": cid,
            "messages": new_messages,
            "allowed_ids": [
                s["id"] for s in data["SENTENCES"]
            ]
        })

total = len(plan)

assert total == sum(
    len(x["input_chunks"]) for x in turns.values()
)

O.mkdir(parents=True, exist_ok=False)

# Preserve the frozen sample and original answers.
for qid in sorted(chosen):
    append(O/"e0_reasoner_inputs.jsonl", runtime[qid])

    append(O/"offline_e0_results.jsonl", {
        "question_id": qid,
        "correct_4b": pairs[qid]["correct_4b"]
    })

for x in plan:
    append(O/"docwise_inputs.jsonl", x)

e0_correct = sum(
    pairs[qid]["correct_4b"] for qid in chosen
)

manifest = {
    "seed": SEED,
    "questions": N,
    "sampling_pool": 705,
    "question_ids": sorted(chosen),
    "historical_extractor_calls": len(records),
    "docwise_calls": total,
    "e0_selected_chunks": e0_chunks,
    "e0_selected_sentences": e0_sentences,
    "input_sentences": input_sentences,
    "e0_correct": e0_correct,
    "e0_accuracy_pct": 100*e0_correct/N,
    "extractor": str(M),
    "reasoner": "original_G1_4B",
    "retrieval_calls": 0,
    "judge_calls": 0
}

(O/"manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("=== PILOT50 PLAN ===")

print(json.dumps(
    {k:v for k,v in manifest.items()
     if k != "question_ids"},
    indent=2
))

# 4. Load the original G1 extractor.
active = {}
last = {}

def sink(record):
    last.clear()
    last.update(record)

    append(O/"model_calls.jsonl", {
        **record,
        "replay_key": active["key"],
        "question_id": active["question_id"],
        "candidate_id": active["candidate_id"]
    })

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

# Verify original tokenizer and chat template.
for x in records:
    prompt = backend.tokenizer.apply_chat_template(
        x["messages"],
        tokenize=False,
        add_generation_prompt=True
    )

    assert hashlib.sha256(
        prompt.encode()
    ).hexdigest() == x["prompt_sha256"]

    ids = backend.tokenizer(
        prompt,
        add_special_tokens=False,
        truncation=False
    )["input_ids"]

    assert len(ids) == x["input_tokens"]

print("PREFLIGHT=PASS", flush=True)

torch.cuda.reset_peak_memory_stats()

valid_calls = 0
total_input = 0
total_output = 0
total_seconds = 0

# 5. Every selected chunk is extracted independently.
for i, x in enumerate(plan, 1):
    active = x

    raw = backend.generate(
        x["messages"],
        role="extractor",
        config=cfg
    )

    errors = []
    ids = []

    try:
        assert raw.finish_reason == "stop"

        obj = json.loads(raw.text)

        assert set(obj) == {"evidence_global_ids"}

        ids = obj["evidence_global_ids"]

        assert isinstance(ids, list)
        assert ids, "empty_selection"

        assert all(
            type(n) is int and n in x["allowed_ids"]
            for n in ids
        ), "invalid_sentence_id"

        assert len(ids) == len(set(ids))

    except Exception as e:
        errors.append(repr(e))

    valid = not errors

    if valid:
        valid_calls += 1
        turns[x["key"]]["e1_sentence_ids"].extend(ids)
    else:
        turns[x["key"]]["failed_chunks"].append(
            x["candidate_id"]
        )

    row = {
        "key": x["key"],
        "question_id": x["question_id"],
        "candidate_id": x["candidate_id"],
        "selected_ids": ids,
        "valid": valid,
        "errors": errors,
        "raw": last["raw"],
        "input_tokens": last["input_tokens"],
        "output_tokens": last["output_tokens"],
        "elapsed_seconds": last["elapsed_seconds"]
    }

    append(O/"docwise_results.jsonl", row)

    total_input += row["input_tokens"]
    total_output += row["output_tokens"]
    total_seconds += row["elapsed_seconds"]

    print(
        f"[{i}/{total}] "
        f"valid={valid} "
        f"sentences={len(ids)} "
        f"seconds={row['elapsed_seconds']:.2f}",
        flush=True
    )

# 6. Reassemble sentence IDs within each historical turn.
covered = 0
e1_sentences = 0

for key, t in turns.items():
    ids = sorted(set(t["e1_sentence_ids"]))
    selected = {t["sentence_map"][i] for i in ids}
    missing = sorted(set(t["input_chunks"])-selected)

    covered += len(selected)
    e1_sentences += len(ids)

    append(O/"merged_results.jsonl", {
        "key": key,
        "question_id": t["question_id"],
        "input_chunks": len(t["input_chunks"]),
        "selected_chunks": len(selected),
        "selected_sentence_ids": ids,
        "missing_chunks": missing,
        "full_coverage": not missing,
        "failed_chunks": t["failed_chunks"]
    })

summary = {
    "questions": N,
    "historical_extractor_calls": len(records),
    "input_chunks": total,
    "docwise_calls": total,
    "valid_docwise_calls": valid_calls,
    "e0_selected_chunks": e0_chunks,
    "e1_selected_chunks": covered,
    "e0_coverage_pct": 100*e0_chunks/total,
    "e1_coverage_pct": 100*covered/total,
    "e0_selected_sentences": e0_sentences,
    "e1_selected_sentences": e1_sentences,
    "e0_sentence_selection_pct":
        100*e0_sentences/input_sentences,
    "e1_sentence_selection_pct":
        100*e1_sentences/input_sentences,
    "missing_chunks": total-covered,
    "e0_historical_correct": e0_correct,
    "e0_historical_accuracy_pct": 100*e0_correct/N,
    "e1_accuracy_pct": None,
    "e1_input_tokens": total_input,
    "e1_output_tokens": total_output,
    "e1_generation_seconds": total_seconds,
    "mean_seconds_per_chunk": total_seconds/total,
    "peak_allocated_gib":
        torch.cuda.max_memory_allocated()/1024**3,
    "peak_reserved_gib":
        torch.cuda.max_memory_reserved()/1024**3,
    "retrieval_calls": 0,
    "judge_calls": 0,
    "reasoner_calls": 0
}

(O/"summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n=== PILOT50 EXTRACTION SUMMARY ===")
print(json.dumps(summary, indent=2))

passed = covered == total and valid_calls == total

print("PILOT50_EXTRACTION=" + (
    "PASS" if passed else "REVIEW"
))

print("OUTPUT:", O)
