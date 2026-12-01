import json, sys, time, hashlib, shutil, subprocess
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path.cwd()
T = ROOT / "experiments/02_research/07_treerag_reproduction"
CORPUS = ROOT / "artifacts/data/derived/medevidence/retrieved_v1/inputs/corpus.jsonl"
MODEL = ROOT / "artifacts/models/qwen3_8_27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
OUT = ROOT / "artifacts/runs/02_research/07_treerag_reproduction/tree_a_27b_fixed_full_20261127_01"

sys.path[:0] = [
    str(ROOT / "src"), str(T), str(T / "qwen38_local")
]

import tree_index as TI
from backend import render
from transformers import AutoTokenizer

MAX_INPUT = 6500
MAX_NEW = 512
GPU = 1

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

assert CORPUS.is_file()
assert (MODEL / "config.json").is_file()
assert not OUT.exists(), "运行目录已存在；拒绝覆盖或自动重跑"

print("========== 1. 原始Chunk与TreeIndex ==========", flush=True)
chunks = tuple(TI.load_corpus(CORPUS))
assert len(chunks) == 2709
assert len({c.source.document_id for c in chunks}) == 329

tree = TI.TreeIndex.native(chunks)
sections = [
    node for node in tree.nodes.values()
    if node["kind"] == "section"
]

assert len(sections) == 329, (
    f"预期329篇文献对应329个section，实际{len(sections)}"
)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL), local_files_only=True, trust_remote_code=False
)

# 对长文献按输入预算分窗；只改变模型每次阅读范围，
# 不改变任何原始Chunk边界、ID或正文。
def make_window_request(full_req, subset):
    req = dict(full_req)
    req["chunks"] = [
        dict(position=i,
             candidate_id=c["candidate_id"],
             text=c["text"])
        for i, c in enumerate(subset, 1)
    ]
    return req

def token_count(req):
    messages = TI.boundary_grouping_messages(req)
    prompt = render(tokenizer, messages, thinking=False)
    return len(tokenizer(
        prompt, add_special_tokens=False
    )["input_ids"])

jobs = []
section_requests = []
max_tokens = 0

for sec in sections:
    full = tree.grouping_request(sec["node_id"])
    original = full["chunks"]
    assert original

    section_requests.append(full)
    start = 0

    while start < len(original):
        end = start
        best_req = None
        best_tokens = None

        while end < len(original):
            candidate = make_window_request(
                full, original[start:end + 1]
            )
            count = token_count(candidate)

            if count > MAX_INPUT:
                break

            best_req = candidate
            best_tokens = count
            end += 1

        if best_req is None:
            raise RuntimeError(
                f"单个Chunk超出输入预算："
                f"{sec['document_id']} position={start+1}"
            )

        jobs.append(dict(
            job_id=len(jobs) + 1,
            parent_node_id=sec["node_id"],
            document_id=sec["document_id"],
            window_offset=start,
            window_chunk_count=end-start,
            request=best_req,
            input_tokens=best_tokens
        ))

        max_tokens = max(max_tokens, best_tokens)
        start = end

assert sum(j["window_chunk_count"] for j in jobs) == 2709

OUT.mkdir(parents=True, exist_ok=False)
shutil.copy2(__file__, OUT / "run_script.py")
write_jsonl(OUT / "section_requests.jsonl", section_requests)
write_jsonl(OUT / "prepared_jobs.jsonl", jobs)

plan = dict(
    experiment="TreeRAG_A_fixed_chunk_27B",
    corpus_sha256=sha(CORPUS),
    model=str(MODEL.relative_to(ROOT)),
    documents=329,
    original_chunks=2709,
    grouping_calls=len(jobs),
    max_input_tokens=MAX_INPUT,
    max_new_tokens=MAX_NEW,
    max_observed_input_tokens=max_tokens,
    device="physical_gpu_1",
    original_chunks_immutable=True,
    reranker_executed=False,
    retrieval_evaluated=False
)
write_json(OUT / "plan.json", plan)

print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)

# 只使用物理GPU1，禁止误占GPU0
def check_gpu():
    raw = subprocess.check_output([
        "nvidia-smi", "-i", str(GPU),
        "--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"
    ], text=True).strip()
    mem, util = map(int, (x.strip() for x in raw.split(",")))
    print("GPU1:", raw, flush=True)
    if mem != 0 or util != 0:
        raise RuntimeError("GPU1正在被使用，停止加载")

check_gpu()
time.sleep(10)
check_gpu()

import torch
from transformers import Qwen3_5ForConditionalGeneration

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1, "只允许暴露GPU1"

print("========== 2. 加载本地27B ==========", flush=True)

model = Qwen3_5ForConditionalGeneration.from_pretrained(
    str(MODEL),
    local_files_only=True,
    trust_remote_code=False,
    dtype=torch.bfloat16,
    attn_implementation="sdpa"
).to("cuda:0").eval()

stop = set()
for obj in (model.generation_config, model.config.text_config, tokenizer):
    value = getattr(obj, "eos_token_id", None)
    if isinstance(value, (list, tuple)):
        stop.update(x for x in value if x is not None)
    elif value is not None:
        stop.add(value)

assert stop

results = []
failure = None

print("========== 3. 27B全库语义分组 ==========", flush=True)

try:
    with (OUT / "results.jsonl").open("x", encoding="utf-8") as f:
        for job in jobs:
            started = time.monotonic()
            req = job["request"]
            prompt = render(
                tokenizer, TI.boundary_grouping_messages(req),
                thinking=False
            )
            inputs = tokenizer(
                prompt, add_special_tokens=False,
                return_tensors="pt", truncation=False
            )
            n = int(inputs["input_ids"].shape[1])
            assert n <= MAX_INPUT

            inputs = {k:v.to("cuda:0") for k,v in inputs.items()}

            record = {
                "job_id":job["job_id"],
                "parent_node_id":job["parent_node_id"],
                "window_offset":job["window_offset"],
                "document_id":job["document_id"],
                "accepted":False
            }

            try:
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

                ids = output[0,n:].tolist()
                raw = tokenizer.decode(ids, skip_special_tokens=True)
                record["raw"] = raw
                record["output_tokens"] = len(ids)

                payload = json.loads(raw.strip())
                normalized = TI.boundary_groups_to_positions(
                    req, payload
                )
                record["groups"] = normalized["groups"]
                record["accepted"] = True

            except Exception as exc:
                record["error_type"] = type(exc).__name__
                record["error"] = str(exc)
                failure = record

            record["elapsed_seconds"] = round(
                time.monotonic()-started, 2
            )

            f.write(json.dumps(record, ensure_ascii=False)+"\n")
            f.flush()
            results.append(record)

            print(
                f"[{len(results)}/{len(jobs)}]",
                job["document_id"],
                "chunks=",job["window_chunk_count"],
                "accepted=",record["accepted"],
                "seconds=",record["elapsed_seconds"],
                flush=True
            )

            if failure is not None:
                break

finally:
    del model
    torch.cuda.empty_cache()

if failure is not None:
    write_json(OUT / "failure.json", failure)
    print("生成或结构验收失败，已保留全部原始输出。")
    print("不自动修复、不重试、不生成假树。")
    raise SystemExit(2)

assert len(results) == len(jobs)

# GPU推理完成后，CPU合并全部分组
print("========== 4. CPU合并语义树 ==========", flush=True)

groups_by_parent = defaultdict(list)

for job, result in zip(jobs, results):
    assert job["job_id"] == result["job_id"]
    assert result["accepted"]

    offset = job["window_offset"]
    for g in result["groups"]:
        groups_by_parent[job["parent_node_id"]].append({
            "title":g["title"],
            "positions":[p+offset for p in g["positions"]]
        })

for req in section_requests:
    groups = groups_by_parent[req["parent_node_id"]]
    positions = [
        p for g in groups for p in g["positions"]
    ]

    assert positions == list(range(1,len(req["chunks"])+1)), (
        f"分组未完整覆盖：{req['parent_node_id']}"
    )

    tree = tree.grouped(req, {"groups":groups})

assert set(tree.candidates) == {c.candidate_id for c in chunks}
assert len(tree.leaf_by_chunk) == 2709

write_jsonl(OUT / "tree_nodes.jsonl", tree.nodes.values())

augmented = []
prefix_count = 0

for c in chunks:
    text = tree.index_text(c.candidate_id)
    assert text.endswith(c.text), "Prefix不得改写原文"
    prefix_count += int(text != c.text)

    augmented.append({
        "candidate_id":c.candidate_id,
        "document_id":c.source.document_id,
        "augmented_text":text
    })

write_jsonl(OUT / "augmented_corpus.jsonl", augmented)

summary = {
    "status":"full_semantic_tree_built",
    "documents":329,
    "original_chunks":2709,
    "accepted_calls":len(results),
    "planned_calls":len(jobs),
    "generated_group_nodes":sum(
        n["kind"]=="generated_group"
        for n in tree.nodes.values()
    ),
    "total_tree_nodes":len(tree.nodes),
    "chunks_with_prefix":prefix_count,
    "original_corpus_sha256":sha(CORPUS),
    "chunking_frozen":True,
    "new_embeddings_computed":False,
    "reranker_executed":False,
    "qa_executed":False
}

write_json(OUT / "summary.json", summary)
print("========== 全库语义建树完成 ==========", flush=True)
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
print("目录:",OUT,flush=True)
