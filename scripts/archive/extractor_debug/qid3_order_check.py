import copy
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

root = Path("artifacts/runs/02_research/qid3_ab_replay_20261125_01")
out = root / "order_check.json"

if out.exists():
    raise SystemExit("结果文件已存在，不覆盖旧结果。")

data = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
original = data["B_repaired_messages"]
user = json.loads(original[-1]["content"])

assert [x["evidence_id"] for x in user["EVIDENCE"]] == [
    "E1", "E2", "E3", "E4"
]

model_path = (
    "/data/wyt/medical_conflict_rag/artifacts/models/"
    "qwen3_4b_instruct_2507/modelscope_20261030_01"
)

tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype="auto", device_map="auto",
    local_files_only=True
).eval()

results = {}
for name, reverse in [
    ("B_original_order", False),
    ("C_reverse_order", True)
]:
    messages = copy.deepcopy(original)
    content = copy.deepcopy(user)

    if reverse:
        content["EVIDENCE"].reverse()

    messages[-1]["content"] = json.dumps(content, ensure_ascii=False)

    batch = tok.apply_chat_template(
        messages, tokenize=True,
        add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    )
    batch = {k: v.to(model.device) for k, v in batch.items()}

    with torch.inference_mode():
        tokens = model.generate(
            **batch, do_sample=False, max_new_tokens=1024,
            pad_token_id=tok.eos_token_id
        )

    raw = tok.decode(
        tokens[0][batch["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        answer = {"raw": raw}

    results[name] = answer
    print(f"\n=== {name} ===")
    print(json.dumps(answer, ensure_ascii=False, indent=2))

out.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print("\n结果保存到：", out)
