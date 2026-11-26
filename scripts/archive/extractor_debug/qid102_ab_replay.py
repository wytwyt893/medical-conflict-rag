import copy, itertools, json, time
from pathlib import Path

case = json.loads(
    Path("reports/qid102_full_case.json").read_text(encoding="utf-8")
)
assert case["dataset"] == "medevidence"
assert case["official_id"] == 102

rd = case["rounds"][-1]
ref = rd["reasoner_actual_call"]["call_ref"]

with Path(ref["path"]).open(encoding="utf-8") as f:
    call = json.loads(
        next(itertools.islice(f, ref["line"] - 1, None))
    )

assert call["role"] == "reasoner"
assert call["question_id"] == case["question_id"]
assert call["do_sample"] is False

A = copy.deepcopy(call["messages"])
user = json.loads(A[-1]["content"])

original = rd["reasoner_actual_call"]["actual_input_evidence"]
assert len(user["EVIDENCE"]) == len(original)
assert [
    (e["evidence_id"], e["text"]) for e in user["EVIDENCE"]
] == [
    (e["evidence_id"], e["text"]) for e in original
]

chunk = next(
    c for c in rd["selected_chunks"]
    if c["document_id"] == "pubmed:23531885" and ":chunk:ddafe2c504f54d" in c["candidate_id"]
)

registry = {
    s["extractor_local_id"]: s
    for s in rd["sentence_registry"]
    if s["candidate_id"] == chunk["candidate_id"]
}

B = copy.deepcopy(A)
buser = copy.deepcopy(user)

existing_ids = {
    x["evidence_id"] for x in buser["EVIDENCE"]
}

for sid in (89, 92, 93, 95):
    s = registry[sid]

    assert s["quote"] == chunk["text"][s["start"]:s["end"]]
    assert not s["retained_this_round"]

    eid = f"E{len(buser['EVIDENCE']) + 1}"
    assert eid not in existing_ids

    buser["EVIDENCE"].append({
        "evidence_id": eid,
        "text": s["quote"],
        "candidate_id": chunk["candidate_id"],
        "document_id": chunk["document_id"],
        "version": chunk["source"].get("version"),
        "date": chunk["source"].get("date"),
        "section_path": chunk["source"]["section_path"]
    })
    existing_ids.add(eid)

meta = buser["SOURCE_METADATA"]
source = chunk["source"]

if not any(
    x["document_id"] == chunk["document_id"]
    for x in meta["documents"]
):
    meta["documents"].append({
        "document_id": chunk["document_id"],
        "title": source["section_path"][0],
        "publication_date_as_released": source["date"],
        "publication_year_as_released": source["date"][:4],
        "confirmed_guideline_version": None,
        "effective_date": None,
        "version_relationship": None
    })

if not any(
    x["candidate_id"] == chunk["candidate_id"]
    for x in meta["candidate_sources"]
):
    meta["candidate_sources"].append({
        "candidate_id": chunk["candidate_id"],
        "document_id": chunk["document_id"],
        "section_path": source["section_path"]
    })

B[-1]["content"] = json.dumps(buser, ensure_ascii=False)

out = Path(
    "artifacts/runs/02_research/qid102_ab_replay_20261125_01"
)
out.mkdir(parents=True, exist_ok=True)

inputs_path = out / "inputs.json"
results_path = out / "results.json"

if results_path.exists():
    raise SystemExit("已有实验结果，不覆盖")

inputs_path.write_text(
    json.dumps({
        "A_messages": A,
        "B_messages": B,
        "added_sentence_ids": [89, 92, 93, 95]
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = (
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

results = {}

for name, messages in [
    ("A_original", A),
    ("B_repaired", B)
]:
    batch = tok.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    batch = {
        k: v.to(model.device)
        for k, v in batch.items()
    }

    start = time.time()

    with torch.inference_mode():
        output = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=call["config"]["max_new_tokens"],
            pad_token_id=tok.eos_token_id
        )

    raw = tok.decode(
        output[0][batch["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"raw": raw}

    results[name] = parsed

    print(f"\n=== {name} ({time.time()-start:.1f}s) ===")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))

results_path.write_text(
    json.dumps({
        "historical": case["answer"],
        "gold": case["gold_offline"],
        "runs": results
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n结果文件：", results_path)

if results["A_original"].get("answer") != case["answer"]:
    print("警告：A未复现历史答案，不能直接归因B的变化")
