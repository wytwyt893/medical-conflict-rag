#!/usr/bin/env python3
"""G1 frozen Reasoner ablation: prepare, generate, score."""

import os
import sys
import json
import time
import hashlib
from pathlib import Path
from collections import Counter
from statistics import mean, median

R = Path("/data/wyt/medical_conflict_rag")

G = R / (
    "artifacts/runs/03_benchmark/tempomed/"
    "frozen_shuffle_A_20261108_01"
)

P = R / (
    "artifacts/ablation_audits/"
    "reasoner_tempomed_pilot30_v1"
)

P_RUN = R / (
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_pilot30_20261202_011451"
)

D = R / (
    "artifacts/ablation_audits/"
    "reasoner_g1_full_replay_v1"
)

O = R / (
    "artifacts/runs/05_reasoner_ablation/"
    "g1_reasoner27b_full_replay_20261202_01"
)

MODEL = Path("/data/setr_repro/models/Qwen3.8-27B")

LABELS = R / (
    "artifacts/data/derived/tempomed/"
    "mcq_v1/evaluation/labels.jsonl"
)

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def readl(p):
    with p.open(encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)

def index(rows):
    d = {}
    for x in rows:
        qid = x["question_id"]
        assert qid not in d, ("Duplicate question", qid)
        d[qid] = x
    return d

def save(p, x):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(x, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    tmp.replace(p)

def writel(p, rows):
    with p.open("w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def append(p, x):
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def fingerprint(x):
    s = json.dumps(
        x, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")
    )
    return hashlib.sha256(s.encode()).hexdigest()

def describe(xs):
    return {
        "min": min(xs),
        "median": median(xs),
        "mean": round(mean(xs), 3),
        "max": max(xs)
    } if xs else None

def answer(x):
    if isinstance(x, dict):
        x = x.get("answer")
    if isinstance(x, str):
        x = x.strip().upper()
        if x in list("ABCDE"):
            return x
    return None

def parse_raw(raw):
    try:
        parsed = json.loads(raw["text"])
        valid = (
            isinstance(parsed, dict)
            and parsed.get("answer") in list("ABCDE")
            and isinstance(parsed.get("citation_ids"), list)
        )
        return parsed, valid
    except Exception:
        return None, False

def prepare():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from transformers import AutoTokenizer, AutoConfig

    assert not D.exists(), f"Frozen data already exists: {D}"

    pm = load(P/"manifest.json")
    prm = load(P_RUN/"manifest.json")
    gm = load(G/"manifest.json")

    assert prm["status"] == "complete"
    assert gm["config"]["baseline_version"] == "bge_frozen_v2"
    assert gm["config"]["variants"] == ["shuffle_1"]
    assert gm["config"]["question_count"] == 721

    assert sha(MODEL/"config.json") == pm["model_config_sha256"]

    # Verify that original G1 files have not changed.
    for filename, digest in pm["source_files_sha256"].items():
        assert sha(Path(filename)) == digest, filename

    assert sha(P/"runtime_inputs_30.jsonl") == pm["runtime_sha256"]
    assert sha(P_RUN/"reasoner_outputs.jsonl") == prm["output_sha256"]

    preds = index(readl(G/"predictions.jsonl"))
    assert len(preds) == 721

    pilot_inputs = index(readl(P/"runtime_inputs_30.jsonl"))
    pilot_outputs = index(readl(P_RUN/"reasoner_outputs.jsonl"))

    assert len(pilot_inputs) == len(pilot_outputs) == 30
    assert set(pilot_inputs) == set(pilot_outputs)

    print("=== 1. LOAD ORIGINAL G1 CALLS ===", flush=True)

    calls = {}
    source_hashes = {}

    for shard in ("gpu0", "gpu1"):
        p = G/shard/"model_calls.jsonl"
        source_hashes[str(p)] = sha(p)

        n = 0

        for x in readl(p):
            if x.get("role") != "reasoner":
                continue

            qid = x["question_id"]
            assert qid not in calls
            assert qid in preds

            calls[qid] = x
            n += 1

        print(shard, "REASONER_CALLS:", n, flush=True)

    print("TOTAL_CALLS:", len(calls), flush=True)
    assert len(calls) == 705

    print("=== 2. CHECK REPLAY ELIGIBILITY ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL), local_files_only=True
    )

    config = AutoConfig.from_pretrained(
        str(MODEL), local_files_only=True
    )

    tc = getattr(config, "text_config", config)
    model_context = tc.max_position_embeddings

    runtime = []
    skipped = []
    missing_raw = 0

    for qid in sorted(preds):
        x = calls.get(qid)

        if x is None:
            skipped.append({
                "question_id": qid,
                "reason": "no_historical_reasoner_call",
                "original_stop_reason": preds[qid].get("stop_reason")
            })
            continue

        messages = x.get("messages")
        cfg = x.get("config")

        valid_messages = (
            isinstance(messages, list)
            and bool(messages)
            and all(
                isinstance(m, dict)
                and isinstance(m.get("role"), str)
                and isinstance(m.get("content"), str)
                for m in messages
            )
        )

        if not valid_messages:
            skipped.append({
                "question_id": qid,
                "reason": "missing_or_invalid_messages"
            })
            continue

        assert x.get("asset_id") == "qwen3_4b_instruct_2507"
        assert x.get("do_sample") is False
        assert isinstance(cfg, dict)
        assert cfg["max_new_tokens"] == 1024

        raw = x.get("raw")

        if not isinstance(raw, dict) or not isinstance(
            raw.get("text"), str
        ):
            missing_raw += 1

        ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False
        )

        assert isinstance(ids, list)

        assert len(ids) + 1024 <= model_context

        row = {
            "question_id": qid,
            "messages": messages,
            "messages_sha256": fingerprint(messages),
            "generation_config": cfg,
            "input_tokens_27b": len(ids),
            "input_tokens_4b": x.get("input_tokens"),
            "do_sample": False
        }

        if qid in pilot_inputs:
            p = pilot_inputs[qid]
            y = pilot_outputs[qid]

            assert row["messages_sha256"] == p["messages_sha256"]
            assert row["messages_sha256"] == y["messages_sha256"]
            assert len(ids) == p["input_tokens_27b"]
            assert cfg == p["generation_config"]

        runtime.append(row)

    replay_ids = {x["question_id"] for x in runtime}

    assert set(pilot_outputs).issubset(replay_ids)

    assert replay_ids.isdisjoint(
        {x["question_id"] for x in skipped}
    )

    assert len(runtime) + len(skipped) == 721

    runtime.sort(
        key=lambda x: (
            -x["input_tokens_27b"],
            x["question_id"]
        )
    )

    lengths = [x["input_tokens_27b"] for x in runtime]

    remaining = [
        x for x in runtime
        if x["question_id"] not in pilot_outputs
    ]

    print("REPLAYABLE:", len(runtime), flush=True)
    print("PILOT_REUSE:", len(pilot_outputs), flush=True)
    print("NEW_GENERATIONS:", len(remaining), flush=True)
    print("SKIPPED:", len(skipped), flush=True)

    print(
        "SKIP_REASONS:",
        dict(Counter(x["reason"] for x in skipped)),
        flush=True
    )

    print("REPLAY_WITH_MISSING_4B_RAW:", missing_raw, flush=True)
    print("27B_INPUT_TOKENS:", describe(lengths), flush=True)
    print("MAX_TOTAL_TOKENS:", max(lengths)+1024, flush=True)

    above_old_limit = sum(
        x["input_tokens_27b"] >
        x["generation_config"]["input_limit"]
        for x in runtime
    )

    print(
        "ABOVE_ORIGINAL_INPUT_TOKEN_LIMIT:",
        above_old_limit,
        flush=True
    )

    # Preserve message content, do not truncate on tokenizer differences.

    D.mkdir(parents=True, exist_ok=False)

    writel(D/"runtime_inputs.jsonl", runtime)
    writel(D/"skipped_questions.jsonl", skipped)

    save(D/"manifest.json", {
        "experiment": "G1_REASONER_ONLY_FULL_REPLAY",
        "source_run": str(G),
        "full_questions": 721,
        "replayable": len(runtime),
        "pilot_reuse": len(pilot_outputs),
        "new_generations": len(remaining),
        "skipped": len(skipped),
        "missing_4b_raw_replayable": missing_raw,
        "source_hashes": source_hashes,
        "original_predictions_sha256": sha(G/"predictions.jsonl"),
        "runtime_sha256": sha(D/"runtime_inputs.jsonl"),
        "pilot_output_sha256": sha(P_RUN/"reasoner_outputs.jsonl"),
        "model_config_sha256": sha(MODEL/"config.json"),
        "token_lengths": describe(lengths),
        "max_total_tokens": max(lengths)+1024,
        "above_original_input_token_limit": above_old_limit,
        "enable_thinking": False,
        "max_new_tokens": 1024,
        "retrieval_calls": 0,
        "gpu_calls": 0,
        "gold_files_read": False
    })

    print("PREPARE_FULL=PASS", flush=True)


def run():
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoConfig

    dm = load(D/"manifest.json")

    assert sha(D/"runtime_inputs.jsonl") == dm["runtime_sha256"]
    assert sha(MODEL/"config.json") == dm["model_config_sha256"]
    assert sha(P_RUN/"reasoner_outputs.jsonl") == dm["pilot_output_sha256"]

    rows = list(readl(D/"runtime_inputs.jsonl"))
    rowmap = index(rows)

    assert len(rows) == dm["replayable"]

    O.mkdir(parents=True, exist_ok=True)

    output = O/"reasoner_outputs.jsonl"
    manifest_path = O/"manifest.json"

    run_config = {
        "runtime_sha256": dm["runtime_sha256"],
        "pilot_output_sha256": dm["pilot_output_sha256"],
        "model_config_sha256": dm["model_config_sha256"],
        "physical_gpu": "0",
        "dtype": "bfloat16",
        "attention": "sdpa",
        "enable_thinking": False,
        "do_sample": False,
        "max_new_tokens": 1024,
        "batch_size": 1,
        "automatic_retry": False,
        "retrieval_calls": 0,
        "gold_files_read": False
    }

    if manifest_path.exists():
        old = load(manifest_path)
        assert old["config"] == run_config
    else:
        assert not output.exists()

    save(manifest_path, {
        "config": run_config,
        "status": "preparing"
    })

    completed = index(readl(output)) if output.exists() else {}

    # Verify every saved result before manual resume.
    for qid, x in completed.items():
        assert qid in rowmap
        assert x["messages_sha256"] == rowmap[qid]["messages_sha256"]

    # Reuse the 30 completed pilot outputs exactly.
    for x in readl(P_RUN/"reasoner_outputs.jsonl"):
        qid = x["question_id"]

        assert x["messages_sha256"] == rowmap[qid]["messages_sha256"]

        if qid in completed:
            assert completed[qid]["raw"] == x["raw"]
        else:
            y = dict(x, generation_source="pilot_reuse")
            append(output, y)
            completed[qid] = y

    pending = [
        x for x in rows
        if x["question_id"] not in completed
    ]

    print("ALREADY_COMPLETED:", len(completed), flush=True)
    print("PENDING:", len(pending), flush=True)

    def status(state, **kwargs):
        save(manifest_path, {
            "config": run_config,
            "status": state,
            "completed": len(completed),
            "target": len(rows),
            **kwargs
        })

    if not pending:
        status("complete", output_sha256=sha(output))
        print("FULL_GENERATION_ALREADY_COMPLETE", flush=True)
        return

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    free, total = torch.cuda.mem_get_info()

    weight_bytes = sum(
        p.stat().st_size for p in MODEL.glob("*.safetensors")
    )

    assert free > weight_bytes

    print("GPU_FREE_GiB:", round(free/2**30, 2), flush=True)

    config = AutoConfig.from_pretrained(
        str(MODEL), local_files_only=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL), local_files_only=True
    )

    model_cls = getattr(transformers, config.architectures[0])

    status("loading_model")

    model = model_cls.from_pretrained(
        str(MODEL),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa"
    )

    model.eval()

    print("MODEL_LOAD=PASS", flush=True)
    print("LONGEST_PENDING:", pending[0]["input_tokens_27b"], flush=True)

    status("running")

    for x in pending:
        qid = x["question_id"]

        try:
            assert fingerprint(x["messages"]) == x["messages_sha256"]

            ids = tokenizer.apply_chat_template(
                x["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False
            )

            assert len(ids) == x["input_tokens_27b"]

            input_ids = torch.tensor(
                [ids], dtype=torch.long, device="cuda:0"
            )

            attention_mask = torch.ones_like(input_ids)

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            t0 = time.perf_counter()

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=1024,
                    use_cache=True
                )

            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t0

            new_ids = generated[0, len(ids):].tolist()

            text = tokenizer.decode(
                new_ids, skip_special_tokens=True
            ).strip()

            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])

            finish = (
                "stop" if new_ids and new_ids[-1] in eos
                else "length" if len(new_ids) >= 1024
                else "unknown"
            )

            raw = {"text": text, "finish_reason": finish}
            parsed, valid = parse_raw(raw)

            result = {
                "question_id": qid,
                "messages_sha256": x["messages_sha256"],
                "raw": raw,
                "parsed_diagnostic": parsed,
                "json_valid": valid,
                "input_tokens": len(ids),
                "output_tokens": len(new_ids),
                "output_token_ids": new_ids,
                "elapsed_seconds": elapsed,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "generation_source": "full_run"
            }

            append(output, result)
            completed[qid] = result

            print(
                f"DONE [{len(completed)}/{len(rows)}] "
                f"input={len(ids)} "
                f"output={len(new_ids)} "
                f"valid={valid} "
                f"time={elapsed:.2f}s "
                f"peak={result['peak_reserved_bytes']/2**30:.2f}GiB",
                flush=True
            )

            status("running")

        except Exception as e:
            status("failed", error=repr(e), failed_qid=qid)
            raise

    assert set(completed) == set(rowmap)

    status("complete", output_sha256=sha(output))

    print("FULL_GENERATION=PASS", flush=True)
    print("COMPLETED:", len(completed), flush=True)
    print("RETRIEVAL_CALLS=0", flush=True)


def score():
    # Separate CPU-only stage. Gold is never read during generation.
    dm = load(D/"manifest.json")
    rm = load(O/"manifest.json")
    gm = load(G/"manifest.json")

    assert rm["status"] == "complete"

    assert sha(O/"reasoner_outputs.jsonl") == rm["output_sha256"]
    assert sha(G/"predictions.jsonl") == dm["original_predictions_sha256"]

    assert sha(LABELS) == gm["data_outputs"][
        "evaluation/labels.jsonl"
    ]["sha256"]

    labels = index(
        x for x in readl(LABELS)
        if x["variant"] == "shuffle_1"
    )

    preds = index(readl(G/"predictions.jsonl"))
    new = index(readl(O/"reasoner_outputs.jsonl"))
    inputs = index(readl(D/"runtime_inputs.jsonl"))

    assert len(labels) == len(preds) == 721
    assert set(labels) == set(preds)
    assert set(new) == set(inputs)

    counts = Counter()
    cases = []
    full4 = 0
    full27 = 0

    for qid in sorted(labels):
        label = labels[qid]
        gold = label["correct_display_option"]

        assert label["display_to_original"][gold] == (
            label["correct_original_option"]
        )

        a4 = answer(preds[qid].get("answer"))
        c4 = a4 == gold
        full4 += int(c4)

        if qid in new:
            n = new[qid]

            assert n["messages_sha256"] == (
                inputs[qid]["messages_sha256"]
            )

            parsed, valid = parse_raw(n["raw"])
            a27 = answer(parsed)
            c27 = a27 == gold

            counts[(c4, c27)] += 1
            source = "27b_replay"

        else:
            # Explicit carry-forward, not a new 27B result.
            a27 = a4
            c27 = c4
            source = "original_4b_carry_forward"

        full27 += int(c27)

        cases.append({
            "question_id": qid,
            "gold": gold,
            "answer_4b": a4,
            "answer_new": a27,
            "correct_4b": c4,
            "correct_new": c27,
            "source": source
        })

    assert full4 == 546, ("Baseline mismatch", full4)

    n = len(new)

    c4 = counts[(True, True)] + counts[(True, False)]
    c27 = counts[(True, True)] + counts[(False, True)]

    gain = counts[(False, True)]
    loss = counts[(True, False)]
    net = gain-loss

    summary = {
        "replayable_n": n,
        "paired_correct_4b": c4,
        "paired_correct_27b": c27,
        "paired_accuracy_4b": c4/n,
        "paired_accuracy_27b": c27/n,
        "paired_delta": net/n,
        "both_correct": counts[(True, True)],
        "wrong_to_correct": gain,
        "correct_to_wrong": loss,
        "both_wrong": counts[(False, False)],
        "net_gain": net,
        "full_n": 721,
        "full_4b_correct": full4,
        "full_hybrid_correct": full27,
        "full_4b_accuracy": full4/721,
        "full_hybrid_accuracy": full27/721,
        "full_hybrid_delta": net/721,
        "carry_forward_n": 721-n,
        "valid_json": sum(
            int(parse_raw(x["raw"])[1])
            for x in new.values()
        ),
        "mean_27b_seconds": mean(
            x["elapsed_seconds"] for x in new.values()
        )
    }

    save(O/"paired_accuracy_full.json", summary)
    writel(O/"paired_cases_full.jsonl", cases)

    print("\n=== PAIRED REPLAY RESULTS ===")
    print(f"4B:  {c4}/{n} = {100*c4/n:.2f}%")
    print(f"27B: {c27}/{n} = {100*c27/n:.2f}%")
    print(f"DELTA: {100*net/n:+.2f} pp")

    print("WRONG_TO_CORRECT:", gain)
    print("CORRECT_TO_WRONG:", loss)
    print("NET_GAIN:", net)

    print("\n=== FULL 721 HYBRID RESULTS ===")
    print(f"ORIGINAL_G1: {full4}/721 = {100*full4/721:.2f}%")
    print(f"HYBRID_G1: {full27}/721 = {100*full27/721:.2f}%")
    print(f"DELTA: {100*net/721:+.2f} pp")
    print("CARRY_FORWARD:", 721-n)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("SCORING=PASS")
    print("OUTPUT:", O)


if __name__ == "__main__":
    modes = {
        "prepare": prepare,
        "run": run,
        "score": score
    }
    modes[sys.argv[1]]()
