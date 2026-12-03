import sys, json, time, importlib.util, subprocess
from pathlib import Path
from collections import Counter

O = Path("experiments/07_e1_cross_benchmark")
R = Path("artifacts/runs/07_e1_cross_benchmark/tempomed100_v1")
R.mkdir(parents=True, exist_ok=True)

p = Path("experiments/05_reasoner_ablation/run_overnight_qwen.py")
spec = importlib.util.spec_from_file_location("historical", p)
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

load, save = W.load, W.save

def rows(path):
    return list(W.readl(path))

plan = load(O/"tempomed_sample100.json")
ids = plan["question_ids"]
assert len(ids) == len(set(ids)) == 100
jobs = rows(O/"tempomed_e1_reasoner_inputs.jsonl")
assert len(jobs) == 96

deploy = load(W.RUN/"qwen8_deployment.json")
model_path = Path(deploy["path"])

def prepare():
    assert deploy["status"] == "complete"
    for name, digest in deploy["sha256"].items():
        assert W.sha(model_path/name) == digest, name

    original = W.index(rows(W.OLD.D/"runtime_inputs.jsonl"))
    historical = W.index(rows(W.RUN/"qwen8/reasoner_outputs.jsonl"))
    assert len(original) == len(historical) == 705
    assert set(original) == set(historical)

    for q in ids:
        if q in historical:
            assert historical[q]["messages_sha256"] == \
                   W.fingerprint(original[q]["messages"])

    print("E0_8B_REUSABLE:", sum(q in historical for q in ids))
    print("E1_8B_JOBS:", len(jobs))
    print("PREPARE=PASS", flush=True)

def run(gpu):
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoConfig

    assert torch.cuda.device_count() == 1
    expected = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=uuid",
        "--format=csv,noheader"
    ], text=True).strip()
    actual = str(torch.cuda.get_device_properties(0).uuid)
    assert actual.lower().removeprefix("gpu-") == \
           expected.lower().removeprefix("gpu-")

    tok = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True
    )
    cfg = AutoConfig.from_pretrained(
        model_path, local_files_only=True
    )
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(
        model_path, local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"":0}, attn_implementation="sdpa"
    ).eval()

    context = getattr(cfg, "text_config", cfg).max_position_embeddings
    out = R/f"gpu{gpu}"
    out.mkdir(exist_ok=True)

    shard = jobs[gpu::2]
    for i, j in enumerate(shard, 1):
        q = j["question_id"]
        key = q.replace(":", "_")
        target = out/f"{key}.json"

        if target.exists():
            assert load(target)["messages_sha256"] == \
                   W.fingerprint(j["messages"])
            continue

        t = time.monotonic()
        tokens = tok.apply_chat_template(
            j["messages"], tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False, return_dict=False
        )
        assert len(tokens)+1024 <= context

        x = torch.tensor([tokens], device="cuda:0")
        with torch.inference_mode():
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False, num_beams=1,
                max_new_tokens=1024, use_cache=True
            )

        new = y[0,len(tokens):].tolist()
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos,list) else [eos])

        raw = {
            "text": tok.decode(new, skip_special_tokens=True).strip(),
            "finish_reason": (
                "stop" if new and new[-1] in eos
                else "length" if len(new)>=1024
                else "unknown"
            )
        }

        checked = W.validate(raw, j["messages"])
        save(target, {
            "question_id":q,
            "messages_sha256":W.fingerprint(j["messages"]),
            "raw":raw,
            "validation":checked,
            "input_tokens":len(tokens),
            "output_tokens":len(new),
            "elapsed_seconds":time.monotonic()-t
        })

        print(f"GPU{gpu} {i}/{len(shard)} "
              f"valid={checked['valid']} "
              f"time={time.monotonic()-t:.2f}s", flush=True)
        del x,y

    print(f"GPU{gpu}=PASS", flush=True)

def score():
    gold = {
        x["question_id"]:x["correct_display_option"]
        for x in rows(Path(
            "artifacts/data/derived/tempomed/mcq_v1/evaluation/labels.jsonl"
        )) if x["question_id"] in set(ids)
    }
    assert len(gold) == 100

    old8 = W.index(rows(W.RUN/"qwen8/reasoner_outputs.jsonl"))
    new8 = W.index([
        load(p) for p in R.glob("gpu*/*.json")
    ])
    assert set(new8) == {j["question_id"] for j in jobs}

    result = {}
    for name, root in [
        ("E0",Path(plan["e0_run"])),
        ("E1",Path(plan["e1_run"]))
    ]:
        pred = W.index(rows(root/"predictions.jsonl"))
        eight = old8 if name == "E0" else new8

        for size in [4,8]:
            correct = {}
            errors = Counter()
            for q in ids:
                if size == 4:
                    a = (pred[q].get("answer") or {}).get("answer")
                elif q not in eight:
                    a = None
                    errors["upstream_or_missing_input"] += 1
                else:
                    v = eight[q]["validation"]
                    a = v["answer"] if v["valid"] else None
                    if not v["valid"]:
                        errors[v["error"]] += 1

                correct[q] = a == gold[q] and a != "E"

            key = f"{name}+{size}B"
            result[key] = {
                "correct":sum(correct.values()),
                "n":100,
                "acc_pct":sum(correct.values()),
                "errors":dict(errors)
            }
            save(R/f"{name}_{size}B_correctness.json",correct)

    save(R/"summary.json", result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("SCORE=PASS")

if __name__ == "__main__":
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="run":
        run(int(sys.argv[2]))
    elif sys.argv[1]=="score":
        score()
