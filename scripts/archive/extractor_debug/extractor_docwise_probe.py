import copy
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

root = Path("/data/wyt/medical_conflict_rag")
outdir = root / (
    "artifacts/runs/02_research/"
    "extractor_docwise_probe_20261125_01"
)
model_path = root / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

tests = [
    ("qid185", "reports/qid185_full_case.json",
     0, "pubmed:17964881", [17, 20, 21, 22, 23]),
    ("idx7", "reports/idx7_full_case.json",
     -1, "pubmed:37063635", [63, 64, 65]),
]

prepared = []

for name, case_path, round_idx, doc, targets in tests:
    case = json.loads(
        (root / case_path).read_text(encoding="utf-8")
    )
    rd = case["rounds"][round_idx]
    judge_ref = rd["judge_actual_call"]["call_ref"]

    # 找到该轮 Judge 之前最近一次对应的 Extractor 调用。
    extractor = None
    with (root / judge_ref["path"]).open(
        encoding="utf-8"
    ) as f:
        for lineno, line in enumerate(f, 1):
            if lineno >= judge_ref["line"]:
                break
            row = json.loads(line)
            if (row.get("question_id") == case["question_id"]
                    and row.get("role") == "extractor"):
                extractor = (lineno, row)

    assert extractor is not None, name
    lineno, call = extractor
    assert call["asset_id"] == "qwen3_4b_instruct_2507"
    assert call["do_sample"] is False

    messages = copy.deepcopy(call["messages"])
    assert messages[0]["role"] == "system"
    payload = json.loads(messages[-1]["content"])

    # 使用历史记录中的明确映射，不假定 candidate_id 格式。
    candidate_to_doc = {}

    for c in rd["selected_chunks"]:
        candidate_to_doc[c["candidate_id"]] = c["document_id"]

    for s in rd["sentence_registry"]:
        cid = s["candidate_id"]
        did = s["document_id"]
        if cid in candidate_to_doc:
            assert candidate_to_doc[cid] == did
        candidate_to_doc[cid] = did

    for item in payload.get("SOURCE_METADATA", {}).get(
        "candidate_sources", []
    ):
        cid = item["candidate_id"]
        did = item["document_id"]
        if cid in candidate_to_doc:
            assert candidate_to_doc[cid] == did
        candidate_to_doc[cid] = did

    selected = [
        s for s in payload["SENTENCES"]
        if candidate_to_doc.get(s["candidate_id"]) == doc
    ]

    if not selected:
        print("\n文献匹配失败:", name, doc)
        print("历史本轮 Selected Chunk:")
        for c in rd["selected_chunks"]:
            print(c["document_id"], repr(c["candidate_id"]))

        print("\n实际 Extractor 输入候选:")
        for s in payload["SENTENCES"]:
            cid = s["candidate_id"]
            print(
                "ID=", s["id"],
                "document=", candidate_to_doc.get(cid),
                "candidate=", repr(cid)[:180]
            )

        raise SystemExit(
            "目标文献未匹配；请检查历史调用轮次与 ID 格式"
        )

    ids_available = {s["id"] for s in selected}
    assert set(targets) <= ids_available, (
        name, "目标句不在本轮 Extractor 输入中",
        sorted(set(targets) - ids_available)
    )

    # 只过滤当前文献，保留原来的编号和原文。
    payload["SENTENCES"] = selected
    meta = payload["SOURCE_METADATA"]
    meta["documents"] = [
        x for x in meta["documents"]
        if x["document_id"] == doc
    ]
    meta["candidate_sources"] = [
        x for x in meta["candidate_sources"]
        if x["document_id"] == doc
    ]
    messages[-1]["content"] = json.dumps(
        payload, ensure_ascii=False
    )

    historical = sorted(
        s["extractor_local_id"]
        for s in rd["sentence_registry"]
        if s["document_id"] == doc
        and s["retained_this_round"]
    )

    prepared.append((
        name, doc, targets, messages,
        ids_available, historical, call, lineno
    ))

outdir.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype="auto", device_map="auto",
    local_files_only=True
).eval()

for name, doc, targets, messages, valid, historical, call, lineno in prepared:
    outfile = outdir / f"{name}.json"
    digest = hashlib.sha256(
        json.dumps(messages, ensure_ascii=False).encode()
    ).hexdigest()

    if outfile.exists():
        result = json.loads(
            outfile.read_text(encoding="utf-8")
        )
        assert result["input_sha256"] == digest
    else:
        batch = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        n = batch["input_ids"].shape[1]
        batch = {
            k: v.to(model.device) for k, v in batch.items()
        }

        with torch.inference_mode():
            output = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=call["config"]["max_new_tokens"],
                pad_token_id=tok.eos_token_id
            )

        new_tokens = output[0][n:]
        raw = tok.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        try:
            ids = json.loads(raw)["evidence_global_ids"]
            assert isinstance(ids, list)
            assert all(type(i) is int for i in ids)
            assert len(ids) == len(set(ids))
            assert set(ids) <= valid
        except (ValueError, KeyError, TypeError, AssertionError):
            ids = None

        result = {
            "case": name,
            "document": doc,
            "source_extractor_line": lineno,
            "input_sha256": digest,
            "input_tokens": n,
            "output_tokens": len(new_tokens),
            "raw_output": raw,
            "selected_ids": ids,
            "historical_ids": historical
        }
        with outfile.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    ids = result["selected_ids"]
    print(f"\n========== {name} ==========")
    print("文献:", doc)
    print("历史从该文献提取:", historical)
    print("逐篇提取结果:", ids)
    print("重点观察:", targets)

    if ids is not None:
        print("新增句子:", sorted(set(ids) - set(historical)))
        print("恢复的目标句:", sorted(set(ids) & set(targets)))
    else:
        print("解析失败，原始输出:", result["raw_output"])

print("\n实验目录:", outdir)
