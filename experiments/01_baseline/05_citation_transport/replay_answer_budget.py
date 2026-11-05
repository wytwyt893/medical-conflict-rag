#!/usr/bin/env python3
"""Replay one length-limited answer with larger explicit output budgets.

Keeps the exact recorded model messages and evidence. New outputs are diagnostics;
the source prediction is never modified or replaced. No retrieval or label access.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.adapters import parse_answer
from medical_conflict_rag.contracts import Evidence, IdentityError, OutputFormatError, SourceRef
from medical_conflict_rag.data import fingerprint
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_A_20261105_01")
    parser.add_argument("--question-id", default="cpgqa:q:9")
    parser.add_argument("--output", required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--cpu-prepare-only", action="store_true")
    args = parser.parse_args()
    source, output = (ROOT / args.source_run).resolve(), (ROOT / args.output).resolve()
    if not source.is_relative_to(ROOT / "artifacts/runs") or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use project run directories")
    if output.exists():
        raise FileExistsError("Do not overwrite a replay")
    calls = [json.loads(line) for line in (source / "model_calls.jsonl").read_text().splitlines()]
    calls = [row for row in calls if row["question_id"] == args.question_id and row["role"] == "reasoner"]
    if len(calls) != 1:
        raise IdentityError("Expected exactly one original answer call")
    original = calls[0]
    trace = [json.loads(line) for line in (source / "traces.jsonl").read_text().splitlines()]
    final = [row for row in trace if row["question_id"] == args.question_id][-1]
    if final["reasoner_raw"]["finish_reason"] != "length":
        raise ValueError("This diagnostic only replays a recorded length-limit failure")
    evidence = []
    for raw in final["reasoner_evidence_view"]:
        item, ref = dict(raw), dict(raw["source"])
        ref["section_path"] = tuple(ref["section_path"])
        item["source"] = SourceRef(**ref)
        evidence.append(Evidence(**item))
    output.mkdir(parents=True)
    manifest = {"purpose": "answer_output_budget_diagnostic_not_prediction_replacement",
        "source_run": str(source.relative_to(ROOT)), "question_id": args.question_id,
        "source_calls_sha256": fingerprint(source / "model_calls.jsonl")["sha256"],
        "source_traces_sha256": fingerprint(source / "traces.jsonl")["sha256"],
        "messages_unchanged": True, "evidence_unchanged": True, "original_max_new_tokens": original["config"]["max_new_tokens"],
        "new_max_new_tokens": [2048, 4096], "source_predictions_overwritten": False,
        "physical_gpu": args.physical_gpu, "precision": "bfloat16", "training": False,
        "reference_labels_read": False, "entry_sha256": fingerprint(Path(__file__))["sha256"]}
    write(output / "manifest.json", manifest)
    write(output / "original_call.json", original)
    if args.cpu_prepare_only:
        write(output / "status.json", {"state": "cpu_prepared_only", "gpu_used": False})
        print("Prepared one frozen answer input, two budgets; no model/GPU loaded")
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise ValueError("Explicit single physical GPU mapping required")
    status = {"state": "running", "pid": os.getpid(), "gpu_used": False, "completed_calls": 0,
              "automatic_retry": False, "training": False, "started_at": datetime.now(timezone.utc).isoformat()}
    write(output / "status.json", status)
    (output / "pid").write_text(str(os.getpid()) + "\n")
    started = time.monotonic()
    try:
        probe = subprocess.run(["nvidia-smi", "--id=" + str(args.physical_gpu), "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        if int(probe.stdout.strip()) != 0:
            raise RuntimeError("Selected GPU occupied; stop without displacement/retry")
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        certificate = json.loads((ROOT / assets["qwen3_4b_instruct_2507"]["identity_certificate"]).read_text())
        if certificate["status"] != "hf_runtime_identity_verified":
            raise IdentityError("Qwen runtime identity is not verified")
        local = tomllib.loads((ROOT / "configs/local.toml").read_text())
        model = Path(local["models"]["qwen3_4b_instruct_2507"])
        if not model.is_absolute():
            model = ROOT / model
        for check in certificate["checks"]:
            if fingerprint(model / check["path"]) != {key: check[key] for key in ("bytes", "sha256")}:
                raise IdentityError("Qwen model differs from verified source")
        with (output / "model_calls.jsonl").open("x") as stream:
            def sink(call):
                stream.write(json.dumps(call, ensure_ascii=False) + "\n"); stream.flush()
            backend = TransformersChatBackend.from_local(model, asset_id="qwen3_4b_instruct_2507", model_type="qwen3",
                        device="cuda:0", compute_dtype="bfloat16", call_sink=sink)
            status["gpu_used"] = True
            results = []
            for budget in manifest["new_max_new_tokens"]:
                config = GenerationConfig(original["config"]["input_limit"], original["config"]["context_limit"], budget)
                raw = backend.generate(original["messages"], role="reasoner", config=config)
                row = {"max_new_tokens": budget, "raw": asdict(raw)}
                try:
                    row.update(status="valid", answer=asdict(parse_answer(raw, evidence)))
                except OutputFormatError as exc:
                    row.update(status="invalid_retained", error=str(exc))
                results.append(row)
                status["completed_calls"] = len(results); write(output / "status.json", status)
                print("budget", budget, row["status"], "finish", raw.finish_reason, flush=True)
        if fingerprint(source / "model_calls.jsonl")["sha256"] != manifest["source_calls_sha256"]:
            raise IdentityError("Source call record changed")
        write(output / "result.json", {"status": "completed_budget_diagnostic", "calls": results,
            "qa_correctness_evaluated": False, "original_predictions_changed": False,
            "elapsed_seconds": time.monotonic() - started})
        status["state"] = "completed"
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        write(output / "status.json", status)


if __name__ == "__main__":
    main()
