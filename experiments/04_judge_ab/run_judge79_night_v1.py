#!/usr/bin/env python3
"""79 frozen questions x four LoRA Judges with shared Qwen Reasoner."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import tomllib
import traceback
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/data/wyt/medical_conflict_rag")
S2G = Path("/data/wyt/S2G-finetune")
BASE = ROOT / "experiments/04_judge_ab/pilot_candidates_20261201_01"
FROZEN = BASE / "frozen_judge79_rankpages_v1"
SRC = FROZEN / "judge_inputs.jsonl"
OUT = BASE / "judge79_four_arm_stop_replay_v1"
CFG = ROOT / "experiments/03_benchmark/tempomed/frozen_shuffle.toml"

MAX_JUDGE_INPUT = 32768
MAX_JUDGE_NEW = 512

ADAPTERS = {
    "V1": S2G / "checkpoint/qwen_full_gpu1_20261116/adapter",
    "Stage1": S2G / "checkpoint/qwen_round2_stage1_drugcon_20261130_01/adapter",
    "V2-A": S2G / "checkpoint/qwen_round2_stage2_A_20261130_01/adapter",
    "V2-B": S2G / "checkpoint/qwen_round2_stage2_B_20261130_01/adapter",
}


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception as exc:
                    raise RuntimeError(
                        f"Bad JSONL {path}:{i}: {exc}"
                    ) from exc


def prepare():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(S2G))

    from scripts.medical_data import render
    from medical_conflict_rag.contracts import Evidence, SourceRef
    from medical_conflict_rag.adapters import parse_verdict, parse_answer
    from medical_conflict_rag.generation import (
        TransformersChatBackend, generation_configs
    )
    from medical_conflict_rag.model_ports import QwenRoles
    import peft
    import transformers

    check(SRC.is_file(), f"Missing frozen file: {SRC}")

    manifest = json.loads((FROZEN / "manifest.json").read_text())
    check(
        sha(SRC) == manifest["judge_inputs_sha256"],
        "Frozen SHA256 mismatch"
    )
    check(
        manifest["frozen_question_count"] == 79
        and manifest["frozen_turn_count"] == 316,
        "Wrong frozen manifest counts"
    )

    sources = {
        "original_v2": BASE / "upstream80_force4_rankpages_v1",
        "rescue_v3": BASE / "upstream18_force4_rescue_v1",
    }

    for source, folder in sources.items():
        record = manifest["source_checksums"][source]

        for filename, field in (
            ("traces.jsonl", "traces_sha256"),
            ("question_results.jsonl", "question_results_sha256"),
        ):
            check(
                sha(folder / filename) == record[field],
                f"Source changed: {source}/{filename}"
            )

    rows = list(read_jsonl(SRC))

    check(
        len(rows) == 79
        and len({x["question_id"] for x in rows}) == 79,
        "Expected 79 unique questions"
    )

    counts = Counter()

    for q in rows:
        seq = q["upstream_turns"]

        check(
            len(seq) == 4
            and [x["turn"] for x in seq] == [1, 2, 3, 4],
            f"Four turns required: {q['question_id']}"
        )

        check(
            q["source_run"] in sources,
            "Unexpected upstream provenance"
        )

        for t in seq:
            check(
                t["question_id"] == q["question_id"]
                and t["benchmark"] == q["benchmark"],
                "Trace identity mismatch"
            )
            check(
                t["status"] == "complete"
                and t.get("judge_called") is False
                and t.get("reasoner_called") is False,
                "Invalid upstream trace"
            )
            check(
                isinstance(t.get("judge_evidence_view"), list),
                "Missing evidence view"
            )
            check(
                isinstance(t.get("setr_selected_ids"), list),
                "Missing SetR selection history"
            )
            check(
                t["retrieval_policy"]
                == "original_question_bge_stable_global_rank_pages_20x4_v1",
                "Retrieval policy mismatch"
            )

        counts[q["benchmark"]] += 1

    check(
        dict(counts) == {
            "HealthContradict": 20,
            "TempoMed": 19,
            "HotpotQA": 20,
            "2WikiMultiHopQA": 20,
        },
        f"Wrong benchmark counts: {counts}"
    )

    local = tomllib.loads(
        (ROOT / "configs/local.toml").read_text()
    )

    base = Path(local["models"]["qwen3_4b_instruct_2507"])
    if not base.is_absolute():
        base = ROOT / base
    base = base.resolve()

    check(
        (base / "config.json").is_file(),
        f"Missing Qwen base: {base}"
    )

    for name, path in ADAPTERS.items():
        check(
            (path / "adapter_config.json").is_file(),
            f"Missing adapter {name}: {path}"
        )

    cfg = tomllib.loads(CFG.read_text())
    generation = generation_configs(cfg["generation"])

    print("[PREFLIGHT PASS] 79 questions; 316 frozen turns", flush=True)
    print("[BENCHMARKS]", dict(counts), flush=True)
    print("[FROZEN SHA256]", sha(SRC), flush=True)
    print("[BASE MODEL]", base, flush=True)
    print("[JUDGE ARMS]", list(ADAPTERS), flush=True)
    print(
        "[REASONER CONFIG]",
        asdict(generation["reasoner"]),
        flush=True
    )

    return (
        rows, base, generation, render,
        Evidence, SourceRef,
        parse_verdict, parse_answer,
        TransformersChatBackend, QwenRoles
    )


def to_evidence(view, Evidence, SourceRef):
    out = []

    for e in view:
        src = dict(e["source"])
        src["section_path"] = tuple(src.get("section_path") or ())

        out.append(Evidence(
            e["evidence_id"],
            e["candidate_id"],
            e["start"],
            e["end"],
            e["text"],
            SourceRef(**src)
        ))

    check(
        len({e.evidence_id for e in out}) == len(out),
        "Duplicate evidence IDs"
    )
    return tuple(out)


def judge_messages(render, question, view):
    payload = []

    for e in view:
        s = e["source"]
        payload.append({
            "evidence_id": e["evidence_id"],
            "candidate_id": e["candidate_id"],
            "document_id": s["document_id"],
            "text": e["text"],
            "version": s.get("version"),
            "date": s.get("date"),
            "section_path": list(s.get("section_path") or ()),
        })

    return render(
        question, payload, source_metadata=None
    )["messages"]


def judge_generate(judge, tokenizer, messages):
    import torch

    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    inp = int(ids.shape[1])

    check(
        inp <= MAX_JUDGE_INPUT,
        f"Judge context too long: {inp}>{MAX_JUDGE_INPUT}"
    )

    eos = judge.generation_config.eos_token_id
    eos_ids = set(
        eos if isinstance(eos, (list, tuple)) else [eos]
    ) - {None}

    extra = judge.config.eos_token_id
    eos_ids.update(
        extra if isinstance(extra, (list, tuple)) else [extra]
    )

    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    eos_ids.discard(None)
    check(bool(eos_ids), "Missing EOS tokens")

    ids = ids.to("cuda:0")

    with torch.inference_mode():
        generated = judge.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            do_sample=False,
            max_new_tokens=MAX_JUDGE_NEW,
            eos_token_id=sorted(eos_ids),
            pad_token_id=(
                tokenizer.pad_token_id
                or tokenizer.eos_token_id
            ),
            use_cache=True,
        )

    suffix = generated[0, inp:].tolist()
    finish = (
        "stop"
        if suffix and suffix[-1] in eos_ids
        else "length"
    )

    return (
        tokenizer.decode(suffix, skip_special_tokens=True),
        finish,
        inp,
        len(suffix),
    )


def run():
    parts = prepare()

    (
        rows, base, generation, render,
        Evidence, SourceRef,
        parse_verdict, parse_answer,
        Backend, QwenRoles,
    ) = parts

    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1",
        "Use CUDA_VISIBLE_DEVICES=1"
    )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from medical_conflict_rag.contracts import (
        RawOutput, OutputFormatError
    )

    check(
        torch.cuda.is_available()
        and torch.cuda.device_count() == 1,
        "Expected exactly one visible CUDA GPU"
    )

    OUT.mkdir(parents=True, exist_ok=True)

    frozen_hash = sha(SRC)
    manifest_path = OUT / "run_manifest.json"

    settings = {
        "schema": "judge79_stop_replay_v1",
        "frozen_sha256": frozen_hash,
        "retrieval_policy": "fixed_global_BGE_rank_pages_not_gap_adaptive",
        "arms": {k: str(v) for k, v in ADAPTERS.items()},
        "base": str(base),
        "judge_max_input": MAX_JUDGE_INPUT,
        "judge_max_new": MAX_JUDGE_NEW,
        "reasoner_config": asdict(generation["reasoner"]),
        "no_gold_or_oracle": True,
        "judge_gap_not_used_for_retrieval": True,
    }

    if manifest_path.exists():
        check(
            json.loads(manifest_path.read_text()) == settings,
            "Cannot resume: configuration changed"
        )
    else:
        check(
            not (OUT / "results.jsonl").exists(),
            "Existing results without manifest"
        )
        manifest_path.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2) + "\n"
        )

    completed = {}

    if (OUT / "results.jsonl").exists():
        for record in read_jsonl(OUT / "results.jsonl"):
            key = (record["model"], record["question_id"])
            check(key not in completed, f"Duplicate result: {key}")
            completed[key] = record

    print(
        f"[RESUME] {len(completed)}/316 records saved",
        flush=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def call_sink(record):
        with (
            OUT / "reasoner_model_calls.jsonl"
        ).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    reason_backend = Backend.from_local(
        base,
        asset_id="qwen3_4b_instruct_2507",
        model_type="qwen3",
        device="cuda:0",
        compute_dtype="bfloat16",
        call_sink=call_sink,
    )

    reasoner = QwenRoles(
        reason_backend,
        {
            k: generation[k]
            for k in ("extractor", "judge", "reasoner")
        },
        citation_id_mode="call_local",
        document_order_mode="per_turn",
    )

    for arm, adapter in ADAPTERS.items():
        remaining = [
            q for q in rows
            if (arm, q["question_id"]) not in completed
        ]

        if not remaining:
            print(f"[SKIP ARM] {arm} complete", flush=True)
            continue

        print(
            f"[LOAD ARM] {arm}; remaining {len(remaining)}",
            flush=True
        )

        judge_base = AutoModelForCausalLM.from_pretrained(
            str(base),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
            device_map={"": 0},
        )

        judge = PeftModel.from_pretrained(
            judge_base,
            str(adapter),
            is_trainable=False,
        ).eval()

        for number, q in enumerate(remaining, 1):
            start = time.monotonic()
            seq = q["upstream_turns"]

            record = {
                "model": arm,
                "question_id": q["question_id"],
                "benchmark": q["benchmark"],
                "source_run": q["source_run"],
                "frozen_sha256": frozen_hash,
                "question_sha256": hashlib.sha256(
                    q["question"].encode()
                ).hexdigest(),
                "turn_decisions": [],
                "stop_turn": None,
                "stop_reason": None,
                "reasoner": None,
                "status": "running",
            }

            try:
                decided = False

                for step in seq:
                    j = {
                        "turn": step["turn"],
                        "evidence_count": len(
                            step["judge_evidence_view"]
                        ),
                        "evidence_sha256": digest(
                            step["judge_evidence_view"]
                        ),
                    }

                    raw, finish, inp, out = judge_generate(
                        judge,
                        tokenizer,
                        judge_messages(
                            render,
                            q["question"],
                            step["judge_evidence_view"],
                        ),
                    )

                    j.update({
                        "judge_raw": raw,
                        "finish_reason": finish,
                        "input_tokens": inp,
                        "output_tokens": out,
                    })

                    try:
                        verdict = parse_verdict(
                            RawOutput(raw, finish)
                        )
                        j.update({
                            "valid": True,
                            "sufficient": bool(
                                verdict.sufficient
                            ),
                            "gap_items": [
                                asdict(x)
                                for x in verdict.gap_items
                            ],
                            "parse_error": None,
                        })
                    except OutputFormatError as exc:
                        j.update({
                            "valid": False,
                            "sufficient": None,
                            "gap_items": None,
                            "parse_error": str(exc),
                        })

                    record["turn_decisions"].append(j)

                    if (
                        j["valid"]
                        and j["sufficient"]
                        and j["evidence_count"] > 0
                    ):
                        record["stop_turn"] = step["turn"]
                        record["stop_reason"] = "sufficient"
                        decided = True
                        break

                if not decided:
                    record["stop_turn"] = 4
                    invalid = sum(
                        not x["valid"]
                        for x in record["turn_decisions"]
                    )
                    record["stop_reason"] = (
                        "max_turns_with_invalid_judge"
                        if invalid
                        else "max_turns_insufficient"
                    )

                stop = record["stop_turn"]
                view = seq[stop - 1]["judge_evidence_view"]

                evidence = to_evidence(
                    view, Evidence, SourceRef
                )

                history = [
                    {
                        "turn": t["turn"],
                        "selected_candidate_ids":
                            t["setr_selected_ids"],
                    }
                    for t in seq[:stop]
                ]

                try:
                    reason_raw = reasoner.answer(
                        q["question"],
                        evidence,
                        document_selection_history=history,
                    )

                    try:
                        answer = parse_answer(
                            reason_raw,
                            evidence,
                            citation_id_map=(
                                reasoner.answer_citation_id_map(
                                    evidence
                                )
                            ),
                        )

                        record["reasoner"] = {
                            "valid": True,
                            "answer": answer.answer,
                            "citation_ids": list(
                                answer.citation_ids
                            ),
                            "raw": reason_raw.text,
                            "finish_reason":
                                reason_raw.finish_reason,
                        }
                    except OutputFormatError as exc:
                        record["reasoner"] = {
                            "valid": False,
                            "error": str(exc),
                            "raw": reason_raw.text,
                            "finish_reason":
                                reason_raw.finish_reason,
                        }
                except Exception as exc:
                    record["reasoner"] = {
                        "valid": False,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(
                            limit=5
                        ),
                    }

                record["status"] = "complete"

            except torch.cuda.OutOfMemoryError:
                record["status"] = "gpu_oom"
                with (
                    OUT / "crash.jsonl"
                ).open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(record, ensure_ascii=False)
                        + "\n"
                    )
                raise

            except Exception as exc:
                record["status"] = "error"
                record["error"] = repr(exc)
                record["traceback"] = traceback.format_exc(
                    limit=7
                )

            record["elapsed_seconds"] = round(
                time.monotonic() - start, 2
            )

            with (
                OUT / "results.jsonl"
            ).open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(record, ensure_ascii=False)
                    + "\n"
                )
                f.flush()
                os.fsync(f.fileno())

            completed[(arm, q["question_id"])] = record

            print(
                f'[{arm}] {number}/{len(remaining)} '
                f'status={record["status"]} '
                f'stop={record["stop_turn"]} '
                f'answer_valid={bool((record["reasoner"] or {}).get("valid"))}',
                flush=True
            )

        del judge, judge_base
        gc.collect()
        torch.cuda.empty_cache()

    final = {
        "status": (
            "complete"
            if len(completed) == 316
            else "partial"
        ),
        "records": len(completed),
        "by_arm_status": {
            k: dict(Counter(
                r["status"]
                for r in completed.values()
                if r["model"] == k
            ))
            for k in ADAPTERS
        },
        "reasoner_valid": sum(
            bool((r["reasoner"] or {}).get("valid"))
            for r in completed.values()
        ),
        "results_sha256": sha(OUT / "results.jsonl"),
        "finished_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "gold_accuracy_not_scored": True,
    }

    (OUT / "final_manifest.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2)
        + "\n"
    )

    print(
        "[DONE]",
        json.dumps(final, ensure_ascii=False),
        flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["preflight", "run"],
    )
    args = parser.parse_args()

    if args.action == "preflight":
        prepare()
    else:
        run()
