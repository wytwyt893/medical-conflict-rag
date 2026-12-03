#!/usr/bin/env python3

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import random
import hashlib
from pathlib import Path
from collections import Counter
from statistics import median

R = Path("/data/wyt/medical_conflict_rag")
B = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)
O = R / "artifacts/ablation_audits/reasoner_tempomed_pilot30_v1"
MODEL = Path("/data/setr_repro/models/Qwen3.8-27B")

N = 30
SEED = 20261202

def readl(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]

def writel(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def canonical(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")
    )

def fingerprint(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def sha_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def describe(xs):
    return {
        "min": min(xs),
        "median": median(xs),
        "max": max(xs),
        "mean": round(sum(xs) / len(xs), 2)
    } if xs else None

assert not O.exists(), f"Frozen output already exists: {O}"

print("=== 1. G1 SOURCE MANIFEST ===")
print("SOURCE:", B)

manifest_path = B / "manifest.json"
assert manifest_path.exists()

source_manifest = json.loads(manifest_path.read_text())
print("MANIFEST_KEYS:", list(source_manifest))

for k, v in source_manifest.items():
    if any(s in k.lower() for s in (
        "retriev", "asset", "model", "checkpoint",
        "judge", "loop", "config", "variant"
    )) and not any(s in k.lower() for s in (
        "secret", "password", "credential", "api_key"
    )):
        print(k, "=", json.dumps(v, ensure_ascii=False)[:2000])

print("\n=== 2. LOAD G1 HISTORICAL CALLS ===")

pool = {}
preds = {}
source_files = {
    str(manifest_path): sha_file(manifest_path)
}

for shard in ("gpu0", "gpu1"):
    cp = B / shard / "model_calls.jsonl"
    pp = B / shard / "predictions.jsonl"

    source_files[str(cp)] = sha_file(cp)
    source_files[str(pp)] = sha_file(pp)

    calls = [
        x for x in readl(cp)
        if x.get("role") == "reasoner"
    ]

    print(shard, "REASONER_CALLS:", len(calls))

    for x in calls:
        qid = x["question_id"]
        assert qid not in pool, ("Duplicate call", qid)
        pool[qid] = (x, str(cp))

    for x in readl(pp):
        qid = x.get("question_id")
        if qid is not None:
            if qid in preds:
                assert preds[qid] == x
            preds[qid] = x

print("UNIQUE_REASONER_CALLS:", len(pool))
print("UNIQUE_PREDICTIONS:", len(preds))

print("\n=== 3. ELIGIBILITY AND RANDOM SAMPLING ===")

eligible = []
excluded = []

for qid, (x, source) in sorted(pool.items()):
    reasons = []
    messages = x.get("messages")
    raw = x.get("raw")
    cfg = x.get("config")

    if not isinstance(messages, list) or not messages:
        reasons.append("missing_messages")
    elif not all(
        isinstance(m, dict)
        and isinstance(m.get("role"), str)
        and isinstance(m.get("content"), str)
        for m in messages
    ):
        reasons.append("invalid_messages")

    if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
        reasons.append("missing_raw_output")

    if not isinstance(cfg, dict):
        reasons.append("missing_config")

    if qid not in preds:
        reasons.append("missing_prediction")

    if reasons:
        excluded.append({
            "question_id": qid,
            "reasons": reasons
        })
    else:
        eligible.append(qid)

assert len(eligible) >= N

selected = sorted(random.Random(SEED).sample(eligible, N))

print("ELIGIBLE:", len(eligible))
print("EXCLUDED:", len(excluded))
print("EXCLUSION_REASONS:", dict(Counter(
    reason for x in excluded for reason in x["reasons"]
)))
print("SELECTED:", len(selected))
print("SEED:", SEED)

runtime = []
baseline = []

for qid in selected:
    x, source = pool[qid]

    assert x.get("do_sample") is False
    assert x["config"]["max_new_tokens"] == 1024

    digest = fingerprint(x["messages"])

    runtime.append({
        "question_id": qid,
        "messages": x["messages"],
        "messages_sha256": digest,
        "generation_config": x["config"],
        "do_sample": False
    })

    baseline.append({
        "question_id": qid,
        "source_file": source,
        "asset_id": x.get("asset_id"),
        "original_prompt_sha256": x.get("prompt_sha256"),
        "messages_sha256": digest,
        "input_tokens_4b": x.get("input_tokens"),
        "output_tokens_4b": x.get("output_tokens"),
        "elapsed_seconds_4b": x.get("elapsed_seconds"),
        "raw_4b": x["raw"],
        "original_prediction": preds[qid]
    })

print("REASONER_ASSETS:", dict(Counter(
    x["asset_id"] for x in baseline
)))
print("GENERATION_CONFIGS:", dict(Counter(
    canonical(x["generation_config"]) for x in runtime
)))

print("\n=== 4. TOKEN LENGTH AUDIT ===")

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL),
    local_files_only=True
)

lengths27 = []

for x in runtime:
    ids = tokenizer.apply_chat_template(
        x["messages"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False
    )

    assert isinstance(ids, list), type(ids)

    x["input_tokens_27b"] = len(ids)
    lengths27.append(len(ids))

lengths4 = [
    x["input_tokens_4b"] for x in baseline
    if isinstance(x["input_tokens_4b"], int)
]

off = tokenizer.apply_chat_template(
    runtime[0]["messages"],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

on = tokenizer.apply_chat_template(
    runtime[0]["messages"],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True
)

print("4B_INPUT_TOKENS:", describe(lengths4))
print("27B_INPUT_TOKENS:", describe(lengths27))
print("THINKING_TEMPLATE_DIFFERENT:", off != on)
print("NON_THINKING_SUFFIX:", repr(off[-150:]))

print("\n=== 5. ORIGINAL OUTPUT FORMAT ===")

print("PREDICTION_KEYS:", list(
    baseline[0]["original_prediction"]
))
print("EXAMPLE_RAW_4B:", baseline[0]["raw_4b"])
print("EXAMPLE_PREDICTION:", json.dumps(
    baseline[0]["original_prediction"],
    ensure_ascii=False
)[:2500])

print("\n=== 6. SAVE FROZEN PILOT ===")

O.mkdir(parents=True, exist_ok=False)

writel(O / "runtime_inputs_30.jsonl", runtime)
writel(O / "offline_baseline_30.jsonl", baseline)
writel(O / "excluded.jsonl", excluded)

manifest = {
    "experiment": "BGE_G1_REASONER_ONLY_ABLATION",
    "source_run": str(B),
    "source_files_sha256": source_files,
    "source_reasoner_questions": len(pool),
    "eligible_questions": len(eligible),
    "excluded_questions": len(excluded),
    "sampling_seed": SEED,
    "sampling_method": "uniform_random_without_correctness_filter",
    "selected_questions": selected,
    "n": N,
    "model_27b_path": str(MODEL),
    "model_config_sha256": sha_file(MODEL / "config.json"),
    "input_tokens_4b": describe(lengths4),
    "input_tokens_27b": describe(lengths27),
    "thinking_template_different": off != on,
    "runtime_sha256": sha_file(O / "runtime_inputs_30.jsonl"),
    "baseline_sha256": sha_file(O / "offline_baseline_30.jsonl"),
    "gpu_model_loads": 0,
    "generation_calls": 0,
    "retrieval_calls": 0
}

(O / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("OUTPUT:", O)
print("PREPARE_STATUS=PASS")
print("GPU_MODEL_LOADS=0")
print("GENERATION_CALLS=0")
print("RETRIEVAL_CALLS=0")
