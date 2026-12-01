#!/usr/bin/env python3
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
S2G = Path("/data/wyt/S2G-finetune")

PILOT = ROOT / (
    "experiments/04_judge_ab/"
    "pilot_candidates_20261201_01"
)

INPUT = PILOT / (
    "controlled_oracle_context_80_v2/replay_inputs.jsonl"
)

OUT = PILOT / "judge_controlled_80x4_20261201_01_v2"

BASE = ROOT / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

ADAPTERS = {
    "V1": S2G / "checkpoint/qwen_full_gpu1_20261116/adapter",
    "Stage1": S2G / "checkpoint/qwen_round2_stage1_drugcon_20261130_01/adapter",
    "V2-A": S2G / "checkpoint/qwen_round2_stage2_A_20261130_01/adapter",
    "V2-B": S2G / "checkpoint/qwen_round2_stage2_B_20261130_01/adapter",
}

SEED = 20261201
MAX_INPUT_TOKENS = 16384
MAX_NEW_TOKENS = 512

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_obj(obj):
    return sha_bytes(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    )

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def strict_schema(obj):
    if type(obj) is not dict:
        return False
    if set(obj) != {"sufficient", "gap_items"}:
        return False
    if type(obj["sufficient"]) is not bool:
        return False
    if type(obj["gap_items"]) is not list:
        return False
    if obj["sufficient"] and obj["gap_items"]:
        return False

    categories = {
        "bridge_entity", "attribute",
        "relation", "evidence_span", "other"
    }

    for gap in obj["gap_items"]:
        if type(gap) is not dict:
            return False
        if set(gap) != {
            "category", "target", "slot", "description"
        }:
            return False
        if gap["category"] not in categories:
            return False
        if any(
            type(gap[k]) is not str
            for k in ("target", "slot", "description")
        ):
            return False
    return True

# 读取已保存的真实历史证据
rows = read_jsonl(INPUT)
assert len(rows) == 80

# 固定选证据最少和最多的两条，避免按模型结果选题
ordered = sorted(
    rows,
    key=lambda r: (
        len(r["judge_evidence_view"]),
        r["state_id"],
    )
)
selected = ordered
assert len(selected) == 80 and len({x["state_id"] for x in selected}) == 80

# 使用实际医疗微调中的 Prompt Renderer
sys.path.insert(0, str(S2G))
from scripts.medical_data import render

def prepare_messages(row):
    evidence = []

    for item in row["judge_evidence_view"]:
        source = item["source"]

        evidence.append({
            "evidence_id": item["evidence_id"],
            "candidate_id": item["candidate_id"],
            "document_id": source["document_id"],
            "text": item["text"],
            "version": source.get("version"),
            "date": source.get("date"),
            "section_path": list(
                source.get("section_path") or []
            ),
        })

    result = render(
        row["question"],
        evidence,
        source_metadata=None,
    )
    messages = result["messages"]

    assert [m["role"] for m in messages] == [
        "system", "user"
    ]

    # 不把任何 Gold 或历史 Judge 输出送入模型
    return messages

prepared = [
    {
        "row": row,
        "messages": prepare_messages(row),
    }
    for row in selected
]

print("========== INPUT PREFLIGHT ==========", flush=True)
for item in prepared:
    r = item["row"]
    print(
        r["question_id"].split(":")[-1],
        "evidence_count=", len(r["judge_evidence_view"]),
        "message_hash=", sha_obj(item["messages"])[:16],
        flush=True,
    )

for name, path in ADAPTERS.items():
    assert (path / "adapter_config.json").is_file(), name
    assert (path / "adapter_model.safetensors").is_file(), name

assert (BASE / "config.json").is_file()

# 推理环境
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, (
    "Set CUDA_VISIBLE_DEVICES=1 before running"
)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("\n========== ENVIRONMENT ==========", flush=True)
print("Python:", sys.executable, flush=True)
print("Torch:", torch.__version__, flush=True)
print("Visible GPU:", torch.cuda.get_device_name(0), flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(BASE),
    local_files_only=True,
    trust_remote_code=False,
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# 预先检查真实输入 Token 长度，不截断
for item in prepared:
    ids = tokenizer.apply_chat_template(
        item["messages"],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    item["input_ids"] = ids
    item["input_tokens"] = int(ids.shape[-1])

    print(
        "Input tokens:",
        item["row"]["question_id"].split(":")[-1],
        item["input_tokens"],
        flush=True,
    )

    if item["input_tokens"] > MAX_INPUT_TOKENS:
        raise ValueError(
            "Input exceeds Smoke safety limit; "
            "no truncation allowed"
        )

manifest = {
    "purpose": "controlled_oracle_context_pilot_unscored",
    "selected_state_ids": [
        x["row"]["state_id"] for x in prepared
    ],
    "seed": SEED,
    "model_base": str(BASE),
    "adapters": {
        k: str(v) for k, v in ADAPTERS.items()
    },
    "prompt_renderer": str(
        S2G / "scripts/medical_data.py"
    ),
    "prompt_sha256": sha_obj(
        [x["messages"][0] for x in prepared]
    ),
    "input_tokens": {
        x["row"]["state_id"]: x["input_tokens"]
        for x in prepared
    },
    "max_input_tokens": MAX_INPUT_TOKENS,
    "max_new_tokens": MAX_NEW_TOKENS,
    "precision": "bfloat16",
    "attention": "sdpa",
    "do_sample": False,
    "num_beams": 1,
    "physical_gpu": 1,
    "visible_gpu": 0,
    "gold_verified": False,
    "final_metric_eligible": False,
}

OUT.mkdir(parents=True, exist_ok=False)

(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

results = []
result_path = OUT / "results.jsonl"

for arm, adapter in ADAPTERS.items():
    print(f"\n========== MODEL {arm} ==========", flush=True)

    load_start = time.perf_counter()

    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter),
        is_trainable=False,
        local_files_only=True,
    )

    model.eval()
    model.config.use_cache = True

    print(
        "Model loaded, seconds:",
        round(time.perf_counter() - load_start, 2),
        flush=True,
    )

    for index, item in enumerate(prepared, 1):
        row = item["row"]
        input_ids = item["input_ids"].to("cuda:0")

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize()

        start = time.perf_counter()
        error = None
        raw = ""
        output_tokens = 0

        try:
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            output_ids = generated[0, input_ids.shape[-1]:]
            output_tokens = len(output_ids)
            raw = tokenizer.decode(
                output_ids,
                skip_special_tokens=True,
            ).strip()

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        parsed = None
        valid = False

        if error is None:
            try:
                parsed = json.loads(raw)
                valid = strict_schema(parsed)
            except (ValueError, TypeError):
                pass

        result = {
            "model": arm,
            "state_id": row["state_id"],
            "question_id": row["question_id"],
            "evidence_count": len(row["judge_evidence_view"]),
            "input_tokens": item["input_tokens"],
            "output_tokens": output_tokens,
            "seconds": round(elapsed, 3),
            "peak_gpu_mib": round(
                torch.cuda.max_memory_allocated(0) / 2**20, 1
            ),
            "strict_schema_valid": valid,
            "predicted_sufficient": (
                parsed["sufficient"] if valid else None
            ),
            "predicted_gap_items": (
                parsed["gap_items"] if valid else []
            ),
            "raw": raw,
            "error": error,
            "gold_verified": False,
        }

        with result_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

        results.append(result)

        print(
            f"[{arm}] {index}/{len(prepared)} "
            f"valid={valid} "
            f"sufficient={result['predicted_sufficient']} "
            f"gap_count={len(result['predicted_gap_items'])} "
            f"time={elapsed:.1f}s "
            f"peak={result['peak_gpu_mib']}MiB",
            flush=True,
        )

        if error:
            print("ERROR:", error, flush=True)

        del input_ids
        if "generated" in locals():
            del generated

    del model, base_model
    gc.collect()
    torch.cuda.empty_cache()

print("\n========== SMOKE SUMMARY ==========", flush=True)

for arm in ADAPTERS:
    subset = [r for r in results if r["model"] == arm]
    valid = sum(r["strict_schema_valid"] for r in subset)
    errors = sum(r["error"] is not None for r in subset)

    print(
        f"{arm}: valid={valid}/{len(prepared)} "
        f"errors={errors} "
        f"total_seconds={sum(r['seconds'] for r in subset):.1f}",
        flush=True,
    )

print("Total generations:", len(results), flush=True)
print("Output:", OUT, flush=True)
print("No Gold accuracy computed.", flush=True)
print("SMOKE FINISHED", flush=True)
