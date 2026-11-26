import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/wyt/medical_conflict_rag")
INPUT = ROOT / "reports/extractor_prompt_v2_qid174_inputs.json"
CASE = ROOT / "reports/qid174_full_case.json"
OUT = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_factorial_qid174_20261125_01"
)
MODEL = ROOT / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

# 每一项都是独立实验变量。
FACTORS = {
    "A": (
        "Evaluate each selected document independently. "
        "Do not skip relevant findings because another document "
        "already appears to answer the question. "
        "Do not force selection from irrelevant documents."
    ),
    "B": (
        "Preserve directly relevant positive, negative, "
        "nonsignificant, uncertain, and conflicting findings, "
        "including findings that disagree with other studies."
    ),
    "C": (
        "Preserve minimal necessary context such as comparison "
        "groups, outcome definitions, measurement time, patient "
        "population, guideline version, and applicable conditions."
    ),
}

COMBINATIONS = [
    ("BASE", ""),
    ("A", "A"),
    ("B", "B"),
    ("C", "C"),
    ("AB", "AB"),
    ("AC", "AC"),
    ("BC", "BC"),
    ("ABC", "ABC"),
]

data = json.loads(INPUT.read_text(encoding="utf-8"))
case = json.loads(CASE.read_text(encoding="utf-8"))

assert case["official_id"] == 174
assert data["asset_id"] == "qwen3_4b_instruct_2507"
assert data["do_sample"] is False

base = data["A_messages"]
assert base[0]["role"] == "system"
assert base[-1]["role"] == "user"

payload = json.loads(base[-1]["content"])
sentences = payload["SENTENCES"]
assert len(sentences) == 22

id_to_doc = {
    s["id"]: s["candidate_id"].split(":chunk:")[0]
    for s in sentences
}
valid_ids = set(id_to_doc)

historical_ids = sorted(
    s["extractor_local_id"]
    for s in case["rounds"][0]["sentence_registry"]
    if s["retained_this_round"]
)
assert historical_ids == [2, 6, 7, 8, 11, 13]

ANCHOR = "Do not infer, rewrite or generate"
assert base[0]["content"].count(ANCHOR) == 1

OUT.mkdir(parents=True, exist_ok=True)

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def make_messages(factors):
    messages = copy.deepcopy(base)
    additions = "\n".join(
        FACTORS[k] for k in factors
    )
    if additions:
        messages[0]["content"] = (
            messages[0]["content"].replace(
                ANCHOR,
                additions + "\n" + ANCHOR,
                1,
            )
        )
    assert messages[1:] == base[1:]
    return messages

def parse_result(raw):
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None, "Not a JSON object"
        if set(obj) != {"evidence_global_ids"}:
            return None, "Unexpected JSON keys"
        ids = obj["evidence_global_ids"]
        if not isinstance(ids, list):
            return None, "IDs are not a list"
        if any(type(x) is not int for x in ids):
            return None, "Non-integer ID"
        if len(ids) != len(set(ids)):
            return None, "Duplicate IDs"
        if not set(ids) <= valid_ids:
            return None, "Unknown IDs"
        return sorted(ids), None
    except json.JSONDecodeError:
        return None, "Invalid JSON"

if not torch.cuda.is_available():
    raise SystemExit("没有检测到 CUDA GPU，停止运行")

print("历史 Extractor IDs:", historical_ids)
print("模型:", MODEL)
print("实验目录:", OUT)
print("加载模型...")

tok = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype="auto",
    device_map="auto",
    local_files_only=True,
).eval()

results = []

for index, (name, factors) in enumerate(COMBINATIONS):
    messages = make_messages(factors)
    prompt_hash = sha(messages[0]["content"])
    save = OUT / f"{index:02d}_{name}.json"

    if save.exists():
        record = json.loads(save.read_text(encoding="utf-8"))
        assert record["prompt_sha256"] == prompt_hash, (
            "已有结果对应不同 Prompt，不可复用"
        )
        print(f"\n{name}: 使用已保存的结果")
    else:
        batch = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = batch["input_ids"].shape[1]
        batch = {
            k: v.to(model.device)
            for k, v in batch.items()
        }

        start = time.time()
        with torch.inference_mode():
            generated = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=data["config"]["max_new_tokens"],
                pad_token_id=tok.eos_token_id,
            )

        new_tokens = generated[0][input_tokens:]
        raw = tok.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        ids, error = parse_result(raw)

        record = {
            "name": name,
            "factors": factors,
            "prompt_sha256": prompt_hash,
            "system_prompt": messages[0]["content"],
            "input_tokens": input_tokens,
            "output_tokens": len(new_tokens),
            "seconds": round(time.time() - start, 2),
            "raw_output": raw,
            "selected_ids": ids,
            "parse_error": error,
        }

        with save.open("x", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    ids = record["selected_ids"]
    print(f"\n===== {name or 'BASE'} =====")
    print("选中 IDs:", ids)
    print("输出 Token:", record["output_tokens"])

    if ids is None:
        print("解析错误:", record["parse_error"])
        print("原始输出:", record["raw_output"][:1500])
    else:
        by_doc = {}
        for sid in ids:
            by_doc.setdefault(id_to_doc[sid], []).append(sid)
        for doc, selected in by_doc.items():
            print(f"  {doc}: {selected}")

    results.append(record)

    # A 必须先验证历史复现，才能继续其他实验。
    if index == 0 and ids != historical_ids:
        raise SystemExit(
            "\nBASE 未复现历史提取结果！"
            "\n已保存原始输出。请先排查推理配置，"
            "暂时不要继续消融。"
        )

print("\n========== 最终对照 ==========")
print(
    f"{'版本':<8} {'数量':<6} "
    f"{'2018研究':<18} {'2014研究':<18} "
    f"{'S19':<5} {'S21':<5}"
)

for r in results:
    ids = r["selected_ids"]
    if ids is None:
        print(r["name"], "JSON ERROR")
        continue
    older = [
        i for i in ids
        if id_to_doc[i] == "pubmed:25166623"
    ]
    newer = [
        i for i in ids
        if id_to_doc[i] == "pubmed:29866595"
    ]
    print(
        f"{r['name']:<8} {len(ids):<6} "
        f"{str(newer):<18} {str(older):<18} "
        f"{str(19 in ids):<5} {str(21 in ids):<5}"
    )

print("\n历史必保留结果句：S11")
print("重点观察遗漏句：S19、S21")
print("注意：选中数量增加不等于质量提高。")
print("结果目录：", OUT)
