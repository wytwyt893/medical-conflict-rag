#!/usr/bin/env python3
"""MedEvidence qid3: exact Reasoner prompt replay (A) vs evidence repair (B).
Read-only inputs; creates separate experiment files and never changes existing QA runs.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

QID = "medevidence:8eb2af0d9c26f70c9cdf123bf071c2341c09f60c:qid:3"
ROLES = ("extractor", "reasoner")

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def assemble(records):
    same = [r for r in records if r.get("question_id") == QID]
    selected = {}
    for role in ROLES:
        candidates = [r for r in same if r.get("role") == role]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one {role} call for qid3, got {len(candidates)}")
        selected[role] = candidates[0]
    extract, reason = selected["extractor"], selected["reasoner"]
    if reason.get("asset_id") != "qwen3_4b_instruct_2507":
        raise ValueError("Unexpected Reasoner model; inspect before running")
    if reason.get("do_sample") is not False:
        raise ValueError("Original Reasoner was not greedy; stop and inspect")
    ext_user = json.loads(extract["messages"][-1]["content"])
    original_user = json.loads(reason["messages"][-1]["content"])
    sentences = {s["id"]: s for s in ext_user["SENTENCES"]}
    assert len(sentences) == 26 and len(original_user["EVIDENCE"]) == 1
    assert original_user["EVIDENCE"][0]["text"] == sentences[9]["text"]
    assert json.loads(extract["raw"]["text"])["evidence_global_ids"] == [9]

    a = copy.deepcopy(reason["messages"])  # A: exact original message strings, unchanged
    b = copy.deepcopy(a)
    new_user = copy.deepcopy(original_user)
    second_id = sentences[19]["candidate_id"]
    assert all(sentences[i]["candidate_id"] == second_id for i in (19, 22, 25))
    assert second_id in original_user["document_selection_history"][0]["selected_candidate_ids"]
    source_info = {c["candidate_id"]: c for c in ext_user["SOURCE_METADATA"]["candidate_sources"]}
    docs = {d["document_id"]: d for d in ext_user["SOURCE_METADATA"]["documents"]}
    second_doc = source_info[second_id]["document_id"]
    source = source_info[second_id]
    for id_, sid in enumerate((19, 22, 25), start=2):
        s = sentences[sid]
        new_user["EVIDENCE"].append({
            "evidence_id": f"E{id_}",
            "text": s["text"],  # exact original Extractor input, no paraphrasing
            "candidate_id": second_id,
            "document_id": second_doc,
            "version": None,
            "date": docs[second_doc]["publication_date_as_released"],
            "section_path": source["section_path"],
        })
    meta = new_user["SOURCE_METADATA"]
    assert second_doc not in {d["document_id"] for d in meta["documents"]}
    meta["documents"].append(copy.deepcopy(docs[second_doc]))
    meta["candidate_sources"].append(copy.deepcopy(source))
    b[-1]["content"] = json.dumps(new_user, ensure_ascii=False)
    assert a == reason["messages"]
    assert len(json.loads(b[-1]["content"])["EVIDENCE"]) == 4
    return a, b, reason

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calls", default="qid3_calls_review.json", help="Exact 4-call JSON file in project root")
    p.add_argument("--out", default="artifacts/runs/02_research/qid3_ab_replay_20261125_01")
    p.add_argument("--run", action="store_true", help="Load local Qwen and actually infer A and B")
    p.add_argument("--model", default=None, help="Local model directory or cached HF model ID")
    args = p.parse_args()
    rows = json.loads(Path(args.calls).read_text(encoding="utf-8"))
    a, b, old = assemble(rows)
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    inputs = folder / "inputs.json"
    payload = {"question_id": QID, "original_role": "reasoner", "A_original_messages": a,
               "B_repaired_messages": b, "repair_sentence_ids": [19, 22, 25]}
    if inputs.exists() and json.loads(inputs.read_text(encoding="utf-8")) != payload:
        raise SystemExit("Existing inputs.json differs; choose another --out to avoid overwrite")
    if not inputs.exists():
        dump(inputs, payload)
    print("准备成功：A=原始 S9，B=S9+S19/S22/S25；A 原始 Prompt 完全不变")
    print("原始记录：", old["raw"]["text"])
    print("输入文件：", inputs.resolve())
    if not args.run:
        print("未调用模型。如需重放，添加 --run --model <本地模型路径或已缓存模型ID>")
        return
    if not args.model:
        raise SystemExit("--run 需要 --model，请指定 Qwen3-4B-Instruct-2507 的路径或已缓存的 HF ID")
    result_file = folder / "results.json"
    if result_file.exists():
        raise SystemExit("results.json 已存在；为防覆盖，请使用新的 --out")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("加载模型：", args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map="auto", local_files_only=True
    ).eval()
    output = {"question_id": QID, "model": args.model, "backend": "transformers",
              "do_sample": False, "max_new_tokens": old["config"]["max_new_tokens"],
              "original_historical_output": old["raw"]["text"], "runs": {}}
    for case_name, msgs in [("A_original", a), ("B_repaired", b)]:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(model.device)
        t0 = time.time()
        with torch.inference_mode():
            generated = model.generate(ids, max_new_tokens=old["config"]["max_new_tokens"], do_sample=False,
                                       pad_token_id=tok.eos_token_id)
        answer = tok.decode(generated[0][ids.shape[1]:], skip_special_tokens=True).strip()
        try:
            parsed = json.loads(answer)
            answer_cat = parsed.get("answer", "<missing>")
        except json.JSONDecodeError:
            answer_cat = "<invalid JSON>"
        output["runs"][case_name] = {"answer_category": answer_cat, "raw": answer,
                                     "input_tokens": ids.shape[1], "output_tokens": generated.shape[1]-ids.shape[1],
                                     "elapsed_seconds": round(time.time()-t0, 3)}
        print(f"{case_name}: {answer_cat} | {output['runs'][case_name]['elapsed_seconds']:.1f}s")
    dump(result_file, output)
    print("结果文件：", result_file.resolve())
    if output["runs"]["A_original"]["answer_category"] != "higher":
        print("提醒：A 没有复现历史 higher。先核对模型版本/运行后端，不要直接把 B 当作严格原实验修复效果。")
    else:
        print("A 已复现原答案 higher。B 的变化只支持此单题的 Reasoner 受控对照。")

if __name__ == "__main__":
    main()
