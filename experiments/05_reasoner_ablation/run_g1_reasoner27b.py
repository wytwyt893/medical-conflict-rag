#!/usr/bin/env python3
"""G1 Reasoner-only ablation on frozen TempoMed Pilot-30."""

import os
import time
import json
import hashlib
from pathlib import Path
from datetime import datetime

import torch
import transformers
from transformers import AutoTokenizer, AutoConfig

R = Path("/data/wyt/medical_conflict_rag")

DATA = R / (
    "artifacts/ablation_audits/"
    "reasoner_tempomed_pilot30_v1"
)

MODEL = Path("/data/setr_repro/models/Qwen3.8-27B")

RUN_ID = os.environ["REASONER_RUN_ID"]

OUT = R / (
    "artifacts/runs/05_reasoner_ablation/"
    + RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)

def canonical(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")
    )

def fingerprint(x):
    return hashlib.sha256(
        canonical(x).encode()
    ).hexdigest()

def sha_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def save_json(p, x):
    p.write_text(
        json.dumps(x, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def append_jsonl(p, x):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def inspect_output(text):
    # Diagnostic only; final scoring uses original evaluator.
    try:
        x = json.loads(text)
        valid = (
            isinstance(x, dict)
            and x.get("answer") in list("ABCDE")
            and isinstance(x.get("citation_ids"), list)
        )
        return valid, x
    except Exception:
        return False, None

print("=== G1 REASONER-ONLY ABLATION ===", flush=True)
print("RUN_ID:", RUN_ID, flush=True)
print("OUTPUT:", OUT, flush=True)

print("\n=== 1. FROZEN DATA VERIFICATION ===", flush=True)

manifest = json.loads(
    (DATA/"manifest.json").read_text()
)

input_file = DATA/"runtime_inputs_30.jsonl"

assert sha_file(input_file) == manifest["runtime_sha256"]

assert sha_file(MODEL/"config.json") == (
    manifest["model_config_sha256"]
)

rows = [
    json.loads(s)
    for s in input_file.read_text().splitlines()
    if s.strip()
]

assert len(rows) == 30
assert len({x["question_id"] for x in rows}) == 30

assert {x["question_id"] for x in rows} == set(
    manifest["selected_questions"]
)

for x in rows:
    assert fingerprint(x["messages"]) == x["messages_sha256"]
    assert x["do_sample"] is False
    assert x["generation_config"]["max_new_tokens"] == 1024

# Longest input first: validate the highest input-memory demand.
rows.sort(
    key=lambda x: (-x["input_tokens_27b"], x["question_id"])
)

print("FROZEN_INPUTS=PASS", flush=True)
print("QUESTIONS:", len(rows), flush=True)

print("\n=== 2. GPU AND MODEL CONFIG ===", flush=True)

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

device = torch.device("cuda:0")
free, total = torch.cuda.mem_get_info(device)

print("GPU:", torch.cuda.get_device_name(device), flush=True)
print("FREE_GiB:", round(free/2**30, 2), flush=True)
print("TOTAL_GiB:", round(total/2**30, 2), flush=True)
print("TORCH:", torch.__version__, flush=True)
print("TRANSFORMERS:", transformers.__version__, flush=True)

weight_bytes = sum(
    p.stat().st_size for p in MODEL.glob("*.safetensors")
)

assert weight_bytes > 0
assert free > weight_bytes, "Insufficient free GPU memory for weights"

config = AutoConfig.from_pretrained(
    str(MODEL),
    local_files_only=True
)

architecture = config.architectures[0]

print("MODEL_TYPE:", config.model_type, flush=True)
print("ARCHITECTURE:", architecture, flush=True)
print("WEIGHT_GiB:", round(weight_bytes/2**30, 2), flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL),
    local_files_only=True
)

# Use the architecture actually declared by the local checkpoint.
model_cls = getattr(transformers, architecture)

run_manifest = {
    "run_id": RUN_ID,
    "experiment": "G1_REASONER_ONLY_ABLATION",
    "source_run": manifest["source_run"],
    "frozen_input_sha256": manifest["runtime_sha256"],
    "model_path": str(MODEL),
    "model_config_sha256": manifest["model_config_sha256"],
    "architecture": architecture,
    "model_type": config.model_type,
    "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "dtype": "bfloat16",
    "attention": "sdpa",
    "enable_thinking": False,
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 1024,
    "batch_size": 1,
    "question_ids": [x["question_id"] for x in rows],
    "retrieval_calls": 0,
    "gold_files_read": False,
    "automatic_retry": False,
    "status": "loading_model"
}

save_json(OUT/"manifest.json", run_manifest)

print("\n=== 3. LOAD 27B BF16 ===", flush=True)

t0 = time.perf_counter()

model = model_cls.from_pretrained(
    str(MODEL),
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa"
)

model.eval()
torch.cuda.synchronize()

load_seconds = time.perf_counter() - t0

print("MODEL_LOAD=PASS", flush=True)
print("LOAD_SECONDS:", round(load_seconds, 2), flush=True)
print(
    "ALLOCATED_GiB:",
    round(torch.cuda.memory_allocated()/2**30, 2),
    flush=True
)
print(
    "EOS_TOKEN_IDS:",
    model.generation_config.eos_token_id,
    flush=True
)

run_manifest["load_seconds"] = load_seconds
run_manifest["eos_token_id"] = model.generation_config.eos_token_id
run_manifest["status"] = "running"

save_json(OUT/"manifest.json", run_manifest)

results = OUT/"reasoner_outputs.jsonl"

def generate_one(x):
    assert fingerprint(x["messages"]) == x["messages_sha256"]

    ids = tokenizer.apply_chat_template(
        x["messages"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False
    )

    assert len(ids) == x["input_tokens_27b"]

    max_new_tokens = x["generation_config"]["max_new_tokens"]

    input_ids = torch.tensor(
        [ids], dtype=torch.long, device=device
    )

    attention_mask = torch.ones_like(input_ids)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            use_cache=True
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    new_ids = generated[0, len(ids):].tolist()

    text = tokenizer.decode(
        new_ids,
        skip_special_tokens=True
    ).strip()

    eos = model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, list) else [eos])

    if new_ids and new_ids[-1] in eos_set:
        finish_reason = "stop"
    elif len(new_ids) >= max_new_tokens:
        finish_reason = "length"
    else:
        finish_reason = "unknown"

    json_valid, parsed = inspect_output(text)

    return {
        "question_id": x["question_id"],
        "messages_sha256": x["messages_sha256"],
        "raw": {
            "text": text,
            "finish_reason": finish_reason
        },
        "parsed_diagnostic": parsed,
        "json_valid": json_valid,
        "input_tokens": len(ids),
        "output_tokens": len(new_ids),
        "output_token_ids": new_ids,
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated()
        ),
        "peak_reserved_bytes": (
            torch.cuda.max_memory_reserved()
        )
    }

print("\n=== 4. SMOKE + FULL PILOT ===", flush=True)

valid_count = 0

for i, x in enumerate(rows, 1):
    print(
        f"START [{i}/30] "
        f"input_tokens={x['input_tokens_27b']}",
        flush=True
    )

    try:
        result = generate_one(x)
    except Exception as e:
        run_manifest["status"] = "failed"
        run_manifest["completed"] = i-1
        run_manifest["error"] = repr(e)
        save_json(OUT/"manifest.json", run_manifest)
        raise

    append_jsonl(results, result)

    valid_count += int(result["json_valid"])

    print(
        f"DONE [{i}/30] "
        f"json_valid={result['json_valid']} "
        f"finish={result['raw']['finish_reason']} "
        f"output_tokens={result['output_tokens']} "
        f"elapsed={result['elapsed_seconds']:.2f}s "
        f"peak_GiB={result['peak_reserved_bytes']/2**30:.2f}",
        flush=True
    )

    run_manifest["completed"] = i
    run_manifest["valid_json_outputs"] = valid_count

    if i == 1:
        print("SMOKE_RAW:", result["raw"], flush=True)

        if not result["json_valid"]:
            run_manifest["status"] = "smoke_format_failed"
            save_json(OUT/"manifest.json", run_manifest)
            raise RuntimeError(
                "Smoke output format invalid; inspect saved raw output"
            )

        print("SMOKE_TEST=PASS", flush=True)

    save_json(OUT/"manifest.json", run_manifest)

run_manifest["status"] = "complete"
run_manifest["output_sha256"] = sha_file(results)

save_json(OUT/"manifest.json", run_manifest)

print("\n=== COMPLETE ===", flush=True)
print("COMPLETED:", len(rows), flush=True)
print("VALID_JSON:", valid_count, flush=True)
print("RETRIEVAL_CALLS=0", flush=True)
print("GOLD_FILES_READ=0", flush=True)
print("OUTPUT:", OUT, flush=True)
