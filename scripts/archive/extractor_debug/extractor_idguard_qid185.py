import copy
import json
import itertools
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

root = Path("/data/wyt/medical_conflict_rag")
base_dir = root / (
    "artifacts/runs/02_research/"
    "extractor_docwise_full_ab_20261125_01"
)
src = json.loads(
    (base_dir / "qid185_doc02.json").read_text(encoding="utf-8")
)

assert src["document_id"] == "pubmed:17964881"
assert src["selected_ids"] is None

allowed = sorted(src["allowed_ids"])
messages = copy.deepcopy(src["messages"])

# 本次唯一干预：明确列出合法的全局句子编号。
guard = (
    "\nFor this call, the ONLY valid sentence IDs are: "
    + json.dumps(allowed)
    + ". Never return an ID outside this list."
)

assert messages[0]["role"] == "system"
messages[0]["content"] += guard

case = json.loads(
    (root / "reports/qid185_full_case.json")
    .read_text(encoding="utf-8")
)
ref = case["rounds"][0]["judge_actual_call"]["call_ref"]

with (root / ref["path"]).open(encoding="utf-8") as f:
    call = json.loads(
        next(itertools.islice(
            f, src["source_extractor_line"] - 1, None
        ))
    )

assert call["role"] == "extractor"
assert call["do_sample"] is False

outdir = root / (
    "artifacts/runs/02_research/"
    "extractor_idguard_qid185_20261125_01"
)
outdir.mkdir(parents=True, exist_ok=True)
outfile = outdir / "result.json"

if outfile.exists():
    raise SystemExit("结果已存在，未覆盖")

model_path = root / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

tok = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype="auto",
    device_map="auto",
    local_files_only=True
).eval()

batch = tok.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

n = batch["input_ids"].shape[1]
batch = {k: v.to(model.device) for k, v in batch.items()}

with torch.inference_mode():
    output = model.generate(
        **batch,
        do_sample=False,
        max_new_tokens=call["config"]["max_new_tokens"],
        pad_token_id=tok.eos_token_id
    )

raw = tok.decode(
    output[0][n:],
    skip_special_tokens=True
).strip()

ids = None
error = None

try:
    obj = json.loads(raw)
    assert isinstance(obj, dict)
    assert set(obj) == {"evidence_global_ids"}
    candidate_ids = obj["evidence_global_ids"]
    assert isinstance(candidate_ids, list)
    assert all(type(x) is int for x in candidate_ids)
    assert len(candidate_ids) == len(set(candidate_ids))
    assert set(candidate_ids) <= set(allowed)
    ids = sorted(candidate_ids)
except (ValueError, TypeError, KeyError, AssertionError) as e:
    error = f"{type(e).__name__}: {e}"

record = {
    "test": "qid185_documentwise_with_id_guard",
    "allowed_ids": allowed,
    "original_raw": src["raw_output"],
    "new_raw": raw,
    "selected_ids": ids,
    "validation_error": error,
    "input_tokens": n,
    "output_tokens": int(output.shape[1] - n),
    "added_system_instruction": guard,
}

with outfile.open("x", encoding="utf-8") as f:
    json.dump(record, f, ensure_ascii=False, indent=2)

print("\n历史逐篇输出:", src["raw_output"])
print("增加约束后输出:", raw)
print("是否合法:", error is None)
print("提取结果:", ids)

if ids is not None:
    for s in case["rounds"][0]["sentence_registry"]:
        if s["extractor_local_id"] in ids:
            print(f"S{s['extractor_local_id']}: {s['quote'].strip()}")

print("\n结果文件:", outfile)
