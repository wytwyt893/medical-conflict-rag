import copy
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/data/wyt/medical_conflict_rag")
MODEL_PATH = ROOT / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)
OUT = ROOT / (
    "artifacts/runs/02_research/"
    "extractor_docwise_full_ab_20261125_01"
)

SPECS = [
    ("qid174", "reports/qid174_full_case.json", 0),
    ("qid185", "reports/qid185_full_case.json", 0),
    ("idx7", "reports/idx7_full_case.json", -1),
]

def source_map(rd, payload):
    mapping = {}
    rows = (
        [(c["candidate_id"], c["document_id"])
         for c in rd["selected_chunks"]]
        + [(s["candidate_id"], s["document_id"])
           for s in rd["sentence_registry"]]
        + [(c["candidate_id"], c["document_id"])
           for c in payload["SOURCE_METADATA"]["candidate_sources"]]
    )

    for cid, doc in rows:
        if cid in mapping and mapping[cid] != doc:
            raise ValueError(f"来源冲突: {cid}")
        mapping[cid] = doc
    return mapping

def get_extractor_call(case, rd):
    ref = rd["judge_actual_call"]["call_ref"]
    located = None

    with (ROOT / ref["path"]).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if lineno >= ref["line"]:
                break

            row = json.loads(line)
            if (
                row.get("question_id") == case["question_id"]
                and row.get("role") == "extractor"
            ):
                located = (lineno, row)

    assert located is not None, "未找到 Extractor 调用"
    return located

def input_hash(messages, call):
    obj = {
        "messages": messages,
        "asset_id": call["asset_id"],
        "config": call["config"],
        "do_sample": call.get("do_sample"),
    }
    return hashlib.sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

def validate(raw, allowed):
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None, "JSON parse error", [], []

    if (
        not isinstance(obj, dict)
        or set(obj) != {"evidence_global_ids"}
    ):
        return None, "Wrong JSON schema", [], []

    ids = obj["evidence_global_ids"]

    if (
        not isinstance(ids, list)
        or any(type(x) is not int for x in ids)
    ):
        return None, "IDs are not integer list", [], []

    valid_subset = sorted(set(ids) & allowed)
    invalid = sorted(set(ids) - allowed)

    if len(ids) != len(set(ids)):
        return None, "Duplicate IDs", valid_subset, invalid

    if invalid:
        return None, "Out-of-group IDs", valid_subset, invalid

    return sorted(ids), None, valid_subset, []

# ---------- 先做 CPU 预检 ----------

prepared = []

for name, file, round_idx in SPECS:
    case = json.loads(
        (ROOT / file).read_text(encoding="utf-8")
    )
    rd = case["rounds"][round_idx]

    line, call = get_extractor_call(case, rd)

    assert call["asset_id"] == "qwen3_4b_instruct_2507"
    assert call["do_sample"] is False

    base_messages = call["messages"]
    assert base_messages[0]["role"] == "system"
    assert base_messages[-1]["role"] == "user"

    payload = json.loads(base_messages[-1]["content"])
    sentences = payload["SENTENCES"]

    ids = [s["id"] for s in sentences]
    assert len(ids) == len(set(ids))

    mapping = source_map(rd, payload)

    # 按 document_id 分组，不依赖 candidate_id 的字符串格式。
    groups = OrderedDict()
    for s in sentences:
        cid = s["candidate_id"]
        assert cid in mapping
        groups.setdefault(mapping[cid], []).append(s)

    historical = sorted(
        s["extractor_local_id"]
        for s in rd["sentence_registry"]
        if s["retained_this_round"]
    )
    assert set(historical) <= set(ids)

    prepared.append((
        name, line, call, base_messages,
        payload, groups, historical
    ))

    print(
        f"预检 {name}: "
        f"{len(sentences)} 句, "
        f"{len(groups)} 篇文献, "
        f"历史 IDs={historical}"
    )

# ---------- 加载模型 ----------

OUT.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(
    MODEL_PATH, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype="auto",
    device_map="auto",
    local_files_only=True
).eval()

summary = []

# ---------- 逐篇提取 ----------

for (
    name, line, call, base_messages,
    payload, groups, historical
) in prepared:

    base_batch = tok.apply_chat_template(
        base_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    base_tokens = base_batch["input_ids"].shape[1]

    results = []

    for group_idx, (doc, group_sentences) in enumerate(
        groups.items(), start=1
    ):
        p = copy.deepcopy(payload)
        p["SENTENCES"] = copy.deepcopy(group_sentences)

        meta = p["SOURCE_METADATA"]
        meta["documents"] = [
            x for x in meta["documents"]
            if x["document_id"] == doc
        ]
        meta["candidate_sources"] = [
            x for x in meta["candidate_sources"]
            if x["document_id"] == doc
        ]

        assert meta["documents"]
        assert meta["candidate_sources"]

        messages = copy.deepcopy(base_messages)
        messages[-1]["content"] = json.dumps(
            p, ensure_ascii=False
        )

        digest = input_hash(messages, call)
        allowed = {s["id"] for s in group_sentences}
        outfile = OUT / f"{name}_doc{group_idx:02d}.json"

        if outfile.exists():
            r = json.loads(
                outfile.read_text(encoding="utf-8")
            )
            assert r["input_sha256"] == digest
        else:
            batch = tok.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

            n_in = batch["input_ids"].shape[1]
            assert n_in <= call["config"]["input_limit"]

            batch = {
                k: v.to(model.device)
                for k, v in batch.items()
            }

            t0 = time.time()

            with torch.inference_mode():
                output = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=call["config"]["max_new_tokens"],
                    pad_token_id=tok.eos_token_id
                )

            new_tokens = output[0][n_in:]
            raw = tok.decode(
                new_tokens,
                skip_special_tokens=True
            ).strip()

            chosen, error, diagnostic, invalid = validate(
                raw, allowed
            )

            r = {
                "case": name,
                "document_id": doc,
                "source_extractor_line": line,
                "input_sha256": digest,
                "messages": messages,
                "allowed_ids": sorted(allowed),
                "selected_ids": chosen,
                "parse_error": error,
                "diagnostic_valid_subset_not_accepted": (
                    diagnostic if error else []
                ),
                "invalid_ids": invalid,
                "raw_output": raw,
                "input_tokens": n_in,
                "output_tokens": len(new_tokens),
                "seconds": round(time.time() - t0, 2)
            }

            with outfile.open("x", encoding="utf-8") as f:
                json.dump(
                    r, f,
                    ensure_ascii=False,
                    indent=2
                )

        # 即使从缓存读取，也重新严格校验。
        chosen, error, diagnostic, invalid = validate(
            r["raw_output"], allowed
        )
        assert r["selected_ids"] == chosen

        r["parse_error"] = error
        r["invalid_ids"] = invalid

        results.append(r)

        hist_doc = [
            sid for sid in historical
            if sid in allowed
        ]

        print(f"\n{name} | {doc}")
        print("历史:", hist_doc)
        print("逐篇:", chosen)
        print("校验:", "通过" if error is None else error)

        if error:
            print("原始输出:", r["raw_output"][:400])
            print("仅供诊断的有效编号:", diagnostic)
            print("非法编号:", invalid)

    # ---------- 严格合并 ----------

    strict_ok = all(
        r["parse_error"] is None
        for r in results
    )

    if strict_ok:
        merged = sorted({
            sid
            for r in results
            for sid in r["selected_ids"]
        })
        added = sorted(set(merged) - set(historical))
        lost = sorted(set(historical) - set(merged))
    else:
        merged = None
        added = None
        lost = None

    total_input = sum(
        r["input_tokens"] for r in results
    )

    item = {
        "case": name,
        "historical_ids": historical,
        "document_count": len(results),
        "baseline_input_tokens": base_tokens,
        "docwise_input_tokens_total": total_input,
        "docwise_output_tokens_total": sum(
            r["output_tokens"] for r in results
        ),
        "all_documents_valid": strict_ok,
        "strict_merged_ids": merged,
        "new_vs_history": added,
        "lost_vs_history": lost,
        "documents": [
            {
                "document_id": r["document_id"],
                "selected_ids": r["selected_ids"],
                "error": r["parse_error"],
                "invalid_ids": r["invalid_ids"]
            }
            for r in results
        ]
    }

    summary.append(item)

    print(f"\n===== {name} 汇总 =====")
    print("是否全部合法:", strict_ok)
    print("严格合并:", merged)
    print("新增句子:", added)
    print("丢失句子:", lost)
    print("调用次数: 1 ->", len(results))
    print(
        "输入 Tokens:",
        base_tokens, "->", total_input
    )

# ---------- 保存汇总 ----------

summary_path = OUT / "summary.json"

if summary_path.exists():
    assert json.loads(
        summary_path.read_text(encoding="utf-8")
    ) == summary
else:
    with summary_path.open("x", encoding="utf-8") as f:
        json.dump(
            summary, f,
            ensure_ascii=False,
            indent=2
        )

print("\n全部完成")
print("报告:", summary_path)
print("本实验没有运行 Judge 或 Reasoner")
