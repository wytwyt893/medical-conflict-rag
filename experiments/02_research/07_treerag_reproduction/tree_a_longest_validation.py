import json, sys, time, hashlib, subprocess
from pathlib import Path

ROOT = Path.cwd()
T = ROOT / "experiments/02_research/07_treerag_reproduction"
BASE = ROOT / "artifacts/runs/02_research/07_treerag_reproduction"
SOURCE = BASE / "tree_a_27b_fixed_full_20261127_01/section_requests.jsonl"
MODEL = ROOT / "artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
CORPUS = ROOT / "artifacts/data/derived/medevidence/retrieved_v1/inputs/corpus.jsonl"
OUT = BASE / "tree_a_27b_longest_validation_20261127_01"

DOCUMENT_ID = "pubmed:25511081"
MAX_NEW = 512

sys.path[:0] = [str(ROOT / "src"), str(T), str(T / "qwen38_local")]

import tree_index as TI
from backend import render
from transformers import AutoTokenizer

def save(name, value):
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

def gpu_status():
    raw = subprocess.check_output([
        "nvidia-smi", "-i", "1",
        "--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"
    ], text=True).strip()
    return tuple(map(int, raw.split(",")))

assert SOURCE.is_file()
assert CORPUS.is_file()
assert (MODEL / "config.json").is_file()
assert not OUT.exists(), "独立结果目录已经存在，拒绝覆盖"

# 读取原始的完整文献建树请求
request = None
for line in SOURCE.open(encoding="utf-8"):
    row = json.loads(line)
    if row["source_key"][0] == DOCUMENT_ID:
        request = row
        break

assert request is not None
assert len(request["chunks"]) == 54

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL), local_files_only=True,
    trust_remote_code=False
)

messages = TI.boundary_grouping_messages(request)
prompt = render(tokenizer, messages, thinking=False)

inputs_cpu = tokenizer(
    prompt,
    add_special_tokens=False,
    return_tensors="pt",
    truncation=False
)

input_tokens = int(inputs_cpu["input_ids"].shape[1])

print("========== CPU输入验证 ==========", flush=True)
print("文献:", DOCUMENT_ID, flush=True)
print("Chunk数:", len(request["chunks"]), flush=True)
print("实际输入Token:", input_tokens, flush=True)
print("最大输出Token:", MAX_NEW, flush=True)

# 发现输入与此前统计不符时，拒绝继续。
assert input_tokens == 33088, (
    f"输入长度变化：{input_tokens}，"
    "请先核对Tokenizer和Prompt"
)

# 检查GPU1，避免与已有任务争抢显存
for i in range(2):
    mem, util = gpu_status()
    print(
        f"GPU1检查{i+1}: {mem}MiB, {util}%",
        flush=True
    )
    assert mem <= 16 and util == 0, "GPU1尚未空闲"
    if i == 0:
        time.sleep(3)

OUT.mkdir(parents=True, exist_ok=False)

save("plan.json", {
    "experiment": "TreeRAG_A_longest_document_validation",
    "document_id": DOCUMENT_ID,
    "original_chunks": 54,
    "input_tokens": input_tokens,
    "max_new_tokens": MAX_NEW,
    "model": str(MODEL.relative_to(ROOT)),
    "thinking": False,
    "decoding": "greedy",
    "dtype": "bfloat16",
    "attention": "sdpa",
    "batch_size": 1,
    "physical_gpu": 1,
    "original_chunking_frozen": True,
    "full_document_input": True,
    "retrieval_evaluated": False
})

import torch
from transformers import Qwen3_5ForConditionalGeneration

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1

print("========== 加载27B ==========", flush=True)

model = Qwen3_5ForConditionalGeneration.from_pretrained(
    str(MODEL),
    local_files_only=True,
    trust_remote_code=False,
    dtype=torch.bfloat16,
    attn_implementation="sdpa"
).to("cuda:0").eval()

context_limit = model.config.text_config.max_position_embeddings
assert input_tokens + MAX_NEW <= context_limit

stop = set()
for obj in (
    model.generation_config,
    model.config.text_config,
    tokenizer
):
    eos = getattr(obj, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        stop.update(x for x in eos if x is not None)
    elif eos is not None:
        stop.add(eos)
assert stop

torch.cuda.reset_peak_memory_stats()

result = {
    "input_tokens": input_tokens,
    "max_new_tokens": MAX_NEW,
    "model_context_limit": context_limit,
    "document_id": DOCUMENT_ID
}

started = time.monotonic()

try:
    print("========== 完整54 Chunk生成 ==========", flush=True)

    inputs = {
        k: v.to("cuda:0")
        for k, v in inputs_cpu.items()
    }

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            eos_token_id=sorted(stop),
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
        )

    torch.cuda.synchronize()

    ids = output[0, input_tokens:].tolist()
    raw = tokenizer.decode(ids, skip_special_tokens=True)

    result["output_tokens"] = len(ids)
    result["output_hit_limit"] = len(ids) == MAX_NEW
    result["raw_output"] = raw

    # 首先保存完整原始模型输出
    save("raw_output.json", {
        "output_token_ids": ids,
        "decoded_text": raw
    })

    try:
        payload = json.loads(raw.strip())
        normalized = TI.boundary_groups_to_positions(
            request, payload
        )

        # 进一步在真正的TreeIndex上核对原Chunk
        chunks = tuple(
            c for c in TI.load_corpus(CORPUS)
            if c.source.document_id == DOCUMENT_ID
        )
        assert len(chunks) == 54

        tree = TI.TreeIndex.native(chunks)
        section_ids = [
            n["node_id"]
            for n in tree.nodes.values()
            if n["kind"] == "section"
        ]
        assert len(section_ids) == 1

        canonical = tree.grouping_request(section_ids[0])
        assert canonical == request, (
            "原始TreeIndex请求与测试输入不一致"
        )

        grouped = tree.grouped(request, normalized)

        assert len(grouped.leaf_by_chunk) == 54
        assert set(grouped.candidates) == {
            c.candidate_id for c in chunks
        }

        result["structure_valid"] = True
        result["group_count"] = len(normalized["groups"])
        result["groups"] = normalized["groups"]

        save("groups.json", normalized)

        print("结构验收：通过", flush=True)

    except Exception as e:
        result["structure_valid"] = False
        result["validation_error"] = str(e)
        print("结构验收：失败", str(e), flush=True)

    result["status"] = "completed"

except Exception as e:
    result["status"] = "error"
    result["error_type"] = type(e).__name__
    result["error"] = str(e)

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
    save("summary.json", result)
    del model
    torch.cuda.empty_cache()

print("========== 最终结果 ==========", flush=True)
print(json.dumps({
    k: v for k, v in result.items()
    if k not in ("raw_output", "groups")
}, ensure_ascii=False, indent=2), flush=True)

print("结果目录:", OUT, flush=True)
