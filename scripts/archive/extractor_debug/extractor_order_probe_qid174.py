import copy
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

root = Path("/data/wyt/medical_conflict_rag")
data = json.loads((
    root / "reports/extractor_prompt_v2_qid174_inputs.json"
).read_text(encoding="utf-8"))

base = data["A_messages"]
payload = json.loads(base[-1]["content"])
sentences = payload["SENTENCES"]

assert len(sentences) == 22
assert data["do_sample"] is False

doc2014 = "pubmed:25166623"
doc2018 = "pubmed:29866595"

def get_doc(sentence):
    return sentence["candidate_id"].split(":chunk:")[0]

def build(doc=None, reverse=False, renumber=False):
    p = copy.deepcopy(payload)

    if doc:
        p["SENTENCES"] = [
            s for s in sentences if get_doc(s) == doc
        ]
        meta = p["SOURCE_METADATA"]
        meta["documents"] = [
            x for x in meta["documents"]
            if x["document_id"] == doc
        ]
        meta["candidate_sources"] = [
            x for x in meta["candidate_sources"]
            if x["document_id"] == doc
        ]

    if reverse:
        p["SENTENCES"] = sorted(
            p["SENTENCES"],
            key=lambda x: 0 if get_doc(x) == doc2014 else 1
        )

    if renumber:
        for i, s in enumerate(p["SENTENCES"], start=1):
            s["id"] = i

    m = copy.deepcopy(base)
    m[-1]["content"] = json.dumps(p, ensure_ascii=False)
    return m, p["SENTENCES"]

cases = [
    ("T1_2014_first", build(reverse=True)),
    ("T2_2014_only", build(doc=doc2014)),
    ("T3_2014_renumbered", build(
        doc=doc2014, renumber=True
    )),
    ("T4_2018_only", build(doc=doc2018)),
]

outdir = root / (
    "artifacts/runs/02_research/"
    "extractor_order_probe_qid174_20261125_01"
)
outdir.mkdir(parents=True, exist_ok=True)

model_path = root / (
    "artifacts/models/qwen3_4b_instruct_2507/"
    "modelscope_20261030_01"
)

tok = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True,
    dtype="auto",
    device_map="auto"
).eval()

for name, (messages, candidates) in cases:
    outfile = outdir / f"{name}.json"
    source = json.dumps(messages, ensure_ascii=False)
    digest = hashlib.sha256(source.encode()).hexdigest()

    if outfile.exists():
        result = json.loads(outfile.read_text(encoding="utf-8"))
        assert result["input_sha256"] == digest
    else:
        batch = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        n_input = batch["input_ids"].shape[1]
        batch = {k: v.to(model.device) for k, v in batch.items()}

        with torch.inference_mode():
            generated = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=data["config"]["max_new_tokens"],
                pad_token_id=tok.eos_token_id
            )

        tokens = generated[0][n_input:]
        raw = tok.decode(
            tokens, skip_special_tokens=True
        ).strip()

        try:
            ids = json.loads(raw)["evidence_global_ids"]
            valid_ids = {s["id"] for s in candidates}
            assert (
                isinstance(ids, list)
                and all(type(i) is int for i in ids)
                and len(ids) == len(set(ids))
                and set(ids) <= valid_ids
            )
        except (ValueError, KeyError, TypeError, AssertionError):
            ids = None

        result = {
            "test": name,
            "input_sha256": digest,
            "messages": messages,
            "selected_ids": ids,
            "raw_output": raw,
            "input_tokens": n_input,
            "output_tokens": len(tokens),
        }

        with outfile.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n===== {name} =====")
    print("选中 IDs:", result["selected_ids"])

    if result["selected_ids"] is None:
        print("原始输出:", result["raw_output"][:1000])
    else:
        lookup = {s["id"]: s for s in candidates}
        for sid in result["selected_ids"]:
            s = lookup[sid]
            print(
                f"  [{sid}] {get_doc(s)}: "
                f"{s['text'][:180].strip()}"
            )

print("\n结果目录:", outdir)
