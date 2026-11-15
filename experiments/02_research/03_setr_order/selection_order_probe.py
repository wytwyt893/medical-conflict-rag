#!/usr/bin/env python3
"""Exploratory SetR order sensitivity on frozen first-turn candidate pools.

Same question/text/20 candidates/weights/prompt/budgets; only display order changes.
This is an engineering/research diagnostic, not TreeRAG reproduction, a new method,
clinical correctness evaluation, or evidence of generalization.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.adapters import parse_selection
from medical_conflict_rag.contracts import IdentityError, OutputFormatError
from medical_conflict_rag.data import fingerprint, load_inputs
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
from medical_conflict_rag.model_ports import SetRSelector


def permutations(ids):
    result = [("original_replay", list(ids)), ("reverse", list(reversed(ids)))]
    for seed in (0, 1):
        order = list(ids)
        random.Random(seed).shuffle(order)
        result.append(("shuffle_seed_" + str(seed), order))
    for _, order in result:
        if len(order) != len(ids) or set(order) != set(ids):
            raise IdentityError("A presentation perturbation changed candidate membership")
    return result


def compare(expected, selected):
    left, right = set(expected), set(selected)
    return {"exact_set_match": left == right,
            "jaccard": len(left & right) / len(left | right) if left | right else 1.0,
            "added": [key for key in selected if key not in left],
            "removed": [key for key in expected if key not in right]}


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="artifacts/runs/01_baseline/04_pipeline_qa/pipeline_smoke_20261105_01")
    parser.add_argument("--output", required=True)
    parser.add_argument("--physical-gpu", type=int, default=1)
    parser.add_argument("--selector-asset", choices=("setr_round3_epoch1", "setr_round2_epoch1"), default="setr_round3_epoch1")
    parser.add_argument("--selector-receipt", help="Complete CPU fingerprint receipt required for a different checkpoint")
    parser.add_argument("--cpu-prepare-only", action="store_true")
    args = parser.parse_args()
    source, output = (ROOT / args.source_run).resolve(), (ROOT / args.output).resolve()
    if not source.is_relative_to(ROOT / "artifacts/runs") or not output.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Use project run directories")
    if output.exists():
        raise FileExistsError("Never overwrite a probe run")
    manifest = json.loads((source / "manifest.json").read_text())
    if json.loads((source / "status.json").read_text())["state"] != "completed":
        raise ValueError("Source run is not complete")
    items, questions = load_inputs(resolve_data_path(manifest["config"]["prepared_data"], ROOT) / "inputs")
    corpus = {key: item.candidate for key, item in items.items()}
    question_map = {row.question_id: row.question for row in questions}
    originals = [json.loads(line) for line in (source / "traces.jsonl").read_text().splitlines()]
    originals = [row for row in originals if row["turn"] == 1]
    if [row["question_id"] for row in originals] != manifest["question_ids"]:
        raise IdentityError("Frozen first-turn cases do not match source manifest")
    jobs = []
    for row in originals:
        ids = [item["candidate_id"] for item in row["candidate_pool"]]
        for variant, order in permutations(ids):
            jobs.append({"question_id": row["question_id"], "question": question_map[row["question_id"]],
                "variant": variant, "candidate_ids": order, "source_selected_ids": row["setr_selected_ids"]})
    output.mkdir(parents=True)
    source_files = [*sorted((ROOT / "src/medical_conflict_rag").glob("*.py")), Path(__file__).resolve()]
    receipt = {"purpose": "exploratory_order_sensitivity_not_new_method", "source_run": str(source.relative_to(ROOT)),
        "source_manifest_sha256": fingerprint(source / "manifest.json")["sha256"],
        "source_traces_sha256": fingerprint(source / "traces.jsonl")["sha256"],
        "cases": len(originals), "calls": len(jobs), "physical_gpu": args.physical_gpu,
        "max_candidates": 20, "generation": asdict(GenerationConfig(16384, 20480, 4096)),
        "precision": "bfloat16", "decoding": "greedy_engineering", "reference_labels_read": False,
        "tested_selector_asset": args.selector_asset, "source_run_selector_asset": manifest["setr_asset"],
        "training": False, "final_research_design": False,
        "source_sha256": {str(p.relative_to(ROOT)): fingerprint(p)["sha256"] for p in source_files}}
    write(output / "manifest.json", receipt)
    write(output / "jobs.json", jobs)
    if args.cpu_prepare_only:
        write(output / "status.json", {"state": "cpu_prepared_only", "gpu_used": False, "weights_loaded": False})
        print("Prepared", len(jobs), "jobs; no weights loaded; no GPU used")
        return
    for p in source_files:
        archived = output / "source_snapshot" / p.relative_to(ROOT)
        archived.parent.mkdir(parents=True, exist_ok=True)
        archived.write_bytes(p.read_bytes())
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
        raise ValueError("Launcher must explicitly map exactly the selected physical GPU")
    status = {"state": "running", "pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(),
              "completed_calls": 0, "gpu_used": False, "training": False, "automatic_retry": False}
    (output / "pid").write_text(str(os.getpid()) + "\n")
    write(output / "status.json", status)
    started = time.monotonic()
    try:
        probe = subprocess.run(["nvidia-smi", "--id=" + str(args.physical_gpu), "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        if int(probe.stdout.strip()) != 0:
            raise RuntimeError("Selected GPU is occupied; stop without displacement or retry")
        with (output / "model_calls.jsonl").open("x") as calls, (output / "predictions.jsonl").open("x") as predictions:
            current = {}
            def sink(call):
                call.update(current)
                calls.write(json.dumps(call, ensure_ascii=False) + "\n"); calls.flush()
            local = tomllib.loads((ROOT / "configs/local.toml").read_text())
            model = Path(local["models"][args.selector_asset])
            if not model.is_absolute():
                model = ROOT / model
            if args.selector_asset == manifest["setr_asset"]:
                checked_files = manifest["setr_files"]
            else:
                if not args.selector_receipt:
                    raise IdentityError("A different checkpoint requires an explicit audited fingerprint receipt")
                audited = json.loads((ROOT / args.selector_receipt).read_text())
                if audited["asset"] != args.selector_asset:
                    raise IdentityError("Checkpoint receipt asset mismatch")
                checked_files = audited["checks"]
                write(output / "selector_receipt.json", audited)
            for file in checked_files:
                p = Path(file["path"])
                if p.parent != model or fingerprint(p) != {key: file[key] for key in ("bytes", "sha256")}:
                    raise IdentityError("SetR model differs from the frozen source run")
            backend = TransformersChatBackend.from_local(model, asset_id=args.selector_asset, model_type="llama",
                        device="cuda:0", compute_dtype="bfloat16", call_sink=sink)
            selector = SetRSelector(backend, GenerationConfig(16384, 20480, 4096))
            status["gpu_used"] = True
            records, baselines = [], {}
            for job in jobs:
                current.update(question_id=job["question_id"], variant=job["variant"])
                record = dict(job)
                raw = selector.select(job["question"], [corpus[key] for key in job["candidate_ids"]])
                record["raw"] = asdict(raw)
                try:
                    selected, audit = parse_selection(raw, len(job["candidate_ids"]))
                    record["selected_ids"] = [job["candidate_ids"][index - 1] for index in selected]
                    record["parser_audit"] = audit
                    record["status"] = "valid"
                    record["versus_source_run"] = compare(job["source_selected_ids"], record["selected_ids"])
                    if job["variant"] == "original_replay":
                        baselines[job["question_id"]] = record["selected_ids"]
                    if job["question_id"] in baselines:
                        record["versus_same_model_original"] = compare(baselines[job["question_id"]], record["selected_ids"])
                except OutputFormatError as exc:
                    record.update(status="invalid_model_format_retained", error=str(exc))
                predictions.write(json.dumps(record, ensure_ascii=False) + "\n"); predictions.flush()
                records.append(record)
                status["completed_calls"] = len(records); write(output / "status.json", status)
                print(job["question_id"], job["variant"], record["status"], flush=True)
        by_variant = {}
        for variant, _ in permutations(["placeholder"]):
            group = [record for record in records if record["variant"] == variant]
            valid = [record for record in group if record["status"] == "valid" and "versus_same_model_original" in record]
            by_variant[variant] = {"total_cases": len(group), "valid_cases": len(valid),
                "invalid_cases": len(group) - len(valid),
                "exact_set_match_count": sum(record["versus_same_model_original"]["exact_set_match"] for record in valid),
                "mean_jaccard_valid_cases_only": sum(record["versus_same_model_original"]["jaccard"] for record in valid) / len(valid) if valid else None}
        for rel, sha in receipt["source_sha256"].items():
            if fingerprint(ROOT / rel)["sha256"] != sha:
                raise IdentityError("Probe source changed during execution")
        result = {"status": "completed_exploratory_probe", "variants": by_variant,
                  "clinical_accuracy_evaluated": False, "tree_graph_invariance_evaluated": False,
                  "new_method_tested": False, "gpu_used": True, "elapsed_seconds": time.monotonic() - started}
        write(output / "result.json", result)
        status["state"] = "completed"
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        write(output / "status.json", status)


if __name__ == "__main__":
    main()
