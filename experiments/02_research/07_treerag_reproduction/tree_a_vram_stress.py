import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
T = ROOT / "experiments/02_research/07_treerag_reproduction"
BASE = ROOT / "artifacts/runs/02_research/07_treerag_reproduction"
SOURCE = BASE / "tree_a_27b_fixed_full_20261127_01/section_requests.jsonl"
MODEL = ROOT / "artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
OUT = BASE / "tree_a_27b_vram_4tiers_20261127_01"

TIERS = (6500, 8192, 16384, 32768)
DOCUMENT_ID = "pubmed:25511081"
MAX_NEW = 512

sys.path[:0] = [str(ROOT / "src"), str(T), str(T / "qwen38_local")]

import tree_index as TI
from backend import render
from transformers import AutoTokenizer

def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def gpu_status():
    raw = subprocess.check_output([
        "nvidia-smi", "-i", "1",
        "--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"
    ], text=True).strip()
    mem, util = (int(x.strip()) for x in raw.split(","))
    return mem, util

def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    assert SOURCE.is_file() and (MODEL / "config.json").is_file()

    full = None
    for line in SOURCE.open(encoding="utf-8"):
        row = json.loads(line)
        if row["source_key"][0] == DOCUMENT_ID:
            full = row
            break

    assert full is not None
    assert len(full["chunks"]) == 54

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL),
        local_files_only=True,
        trust_remote_code=False
    )

    def prepare(count):
        req = dict(full)
        req["chunks"] = [
            {
                "position": i,
                "candidate_id": c["candidate_id"],
                "text": c["text"]
            }
            for i, c in enumerate(full["chunks"][:count], 1)
        ]

        messages = TI.boundary_grouping_messages(req)
        prompt = render(tokenizer, messages, thinking=False)
        length = len(tokenizer(
            prompt, add_special_tokens=False
        )["input_ids"])

        return req, prompt, length

    samples = []
    for limit in TIERS:
        best = None

        for n in range(1, len(full["chunks"]) + 1):
            req, prompt, tokens = prepare(n)
            if tokens > limit:
                break
            best = dict(
                tier=limit,
                document_id=DOCUMENT_ID,
                chunk_count=n,
                input_tokens=tokens,
                request=req,
                prompt=prompt
            )

        assert best is not None, f"{limit}档无法容纳Chunk"
        samples.append(best)

    print("========== 四档实际输入 ==========", flush=True)
    for s in samples:
        print(
            f"上限={s['tier']:>5} "
            f"实际输入={s['input_tokens']:>5} "
            f"Chunk={s['chunk_count']:>2} "
            f"生成上限={MAX_NEW}",
            flush=True
        )

    if args.plan:
        print("\n仅CPU预览，未加载模型或使用GPU")
        return

    assert not OUT.exists(), "压力测试目录已存在，拒绝覆盖"

    # 防止原全库任务仍在GPU1运行。
    for i in range(2):
        mem, util = gpu_status()
        print(f"GPU1空闲检查{i+1}: {mem}MiB, {util}%", flush=True)
        if mem > 16 or util != 0:
            raise RuntimeError(
                "GPU1未空闲；请先确认原6500任务已停止"
            )
        if i == 0:
            time.sleep(3)

    OUT.mkdir(parents=True, exist_ok=False)

    plan = {
        "purpose": "VRAM pressure test only",
        "model": str(MODEL.relative_to(ROOT)),
        "model_config_sha256": sha(MODEL / "config.json"),
        "source_sha256": sha(SOURCE),
        "tiers": list(TIERS),
        "document_id": DOCUMENT_ID,
        "max_new_tokens": MAX_NEW,
        "thinking": False,
        "do_sample": False,
        "batch_size": 1,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "physical_gpu": 1,
        "samples": [
            {k: v for k, v in s.items()
             if k not in ("request", "prompt")}
            for s in samples
        ],
        "tree_modified": False,
        "retrieval_evaluated": False
    }
    write(OUT / "plan.json", plan)

    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)

    print("\n========== 加载27B ==========", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(MODEL),
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa"
    ).to("cuda:0").eval()

    stop = set()
    for obj in (
        model.generation_config,
        model.config.text_config,
        tokenizer
    ):
        value = getattr(obj, "eos_token_id", None)
        if isinstance(value, (list, tuple)):
            stop.update(x for x in value if x is not None)
        elif value is not None:
            stop.add(value)
    assert stop

    config_limit = getattr(
        model.config.text_config,
        "max_position_embeddings", None
    )
    print("模型配置的最大位置数:", config_limit, flush=True)

    baseline = torch.cuda.memory_allocated() / 2**20
    print(f"模型常驻Allocated: {baseline:.1f} MiB", flush=True)

    with (OUT / "results.jsonl").open(
        "x", encoding="utf-8"
    ) as f:

        for s in samples:
            limit = s["tier"]
            print(
                f"\n========== 测试 {limit} Token ==========",
                flush=True
            )

            result = {
                "tier": limit,
                "input_tokens": s["input_tokens"],
                "chunk_count": s["chunk_count"],
                "max_new_tokens": MAX_NEW,
                "status": "started"
            }

            if (
                isinstance(config_limit, int)
                and s["input_tokens"] + MAX_NEW > config_limit
            ):
                result["status"] = "exceeds_model_context"
                f.write(json.dumps(result) + "\n")
                f.flush()
                print("超过模型配置上下文，停止", flush=True)
                break

            started = time.monotonic()

            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                inputs = tokenizer(
                    s["prompt"],
                    add_special_tokens=False,
                    return_tensors="pt",
                    truncation=False
                )
                assert inputs["input_ids"].shape[1] == s["input_tokens"]

                inputs = {
                    k: v.to("cuda:0")
                    for k, v in inputs.items()
                }

                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=MAX_NEW,
                        eos_token_id=sorted(stop),
                        pad_token_id=(
                            tokenizer.pad_token_id
                            if tokenizer.pad_token_id is not None
                            else tokenizer.eos_token_id
                        )
                    )

                torch.cuda.synchronize()

                output_ids = output[
                    0, s["input_tokens"]:
                ].tolist()

                raw = tokenizer.decode(
                    output_ids, skip_special_tokens=True
                )

                result.update(
                    status="completed",
                    output_tokens=len(output_ids),
                    output_hit_limit=len(output_ids) == MAX_NEW,
                    output_preview=raw[:300]
                )

            except torch.cuda.OutOfMemoryError as e:
                result.update(
                    status="oom",
                    error=str(e)[:1200]
                )

            except Exception as e:
                result.update(
                    status="error",
                    error_type=type(e).__name__,
                    error=str(e)[:1200]
                )

            finally:
                result["elapsed_seconds"] = round(
                    time.monotonic() - started, 2
                )
                result["peak_allocated_mib"] = round(
                    torch.cuda.max_memory_allocated() / 2**20, 1
                )
                result["peak_reserved_mib"] = round(
                    torch.cuda.max_memory_reserved() / 2**20, 1
                )

                f.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                f.flush()

                print(
                    json.dumps(
                        {k: v for k, v in result.items()
                         if k not in ("output_preview", "error")},
                        ensure_ascii=False,
                        indent=2
                    ),
                    flush=True
                )

            if result["status"] != "completed":
                print("遇到异常，停止后续更高档位", flush=True)
                break

    print("\n压力测试结束，结果目录:", OUT, flush=True)

if __name__ == "__main__":
    main()
