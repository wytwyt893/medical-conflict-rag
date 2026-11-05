#!/usr/bin/env python3
"""Opt-in engineering diagnostic for short, call-local citation identifiers.

Original quotes and source metadata stay identical; E1/E2 map explicitly to stable
evidence IDs. Native output/map/canonical answer are separate artifacts. No unknown
ID or malformed output is repaired, and no source prediction is overwritten.
The main pipeline keeps its existing stable-ID interface until separately adopted.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.adapters import parse_answer
from medical_conflict_rag.contracts import Evidence, IdentityError, OutputFormatError, RawOutput, SourceRef
from medical_conflict_rag.data import fingerprint
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend


def alias_messages(messages):
    result = copy.deepcopy(messages)
    payload = json.loads(result[1]["content"])
    ids = [row["evidence_id"] for row in payload["EVIDENCE"]]
    if len(ids) != len(set(ids)):
        raise IdentityError("Evidence view contains duplicate stable IDs")
    mapping = {"E" + str(index): key for index, key in enumerate(ids, 1)}
    for alias, row in zip(mapping, payload["EVIDENCE"]):
        row["evidence_id"] = alias
    result[1]["content"] = json.dumps(payload, ensure_ascii=False)
    return result, mapping


def resolve(raw, mapping, evidence):
    return parse_answer(raw, evidence, citation_id_map=mapping)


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
        raise FileExistsError("Never replace an alias diagnostic")
    calls = [json.loads(line) for line in (source / "model_calls.jsonl").read_text().splitlines()]
    original = [row for row in calls if row["question_id"] == args.question_id and row["role"] == "reasoner"]
    if len(original) != 1:
        raise IdentityError("Expected one frozen answer call")
    original = original[0]
    messages, mapping = alias_messages(original["messages"])
    traces = [json.loads(line) for line in (source / "traces.jsonl").read_text().splitlines()]
    final = [row for row in traces if row["question_id"] == args.question_id][-1]
    evidence = []
    for row in final["reasoner_evidence_view"]:
        raw, ref = dict(row), dict(row["source"])
        ref["section_path"] = tuple(ref["section_path"])
        raw["source"] = SourceRef(**ref)
        evidence.append(Evidence(**raw))
    output.mkdir(parents=True)
    manifest = {"purpose": "short_citation_identifier_engineering_prototype_not_main_pipeline_change",
        "source_calls": fingerprint(source / "model_calls.jsonl"), "question_id": args.question_id,
        "citation_id_mode": "call_local_E_to_stable_SHA", "map": mapping,
        "evidence_text_and_sources_unchanged": True, "native_output_rewritten": False,
        "original_predictions_changed": False, "training": False, "reference_labels_read": False,
        "physical_gpu": args.physical_gpu, "max_new_tokens": original["config"]["max_new_tokens"],
        "entry_sha256": fingerprint(Path(__file__))["sha256"]}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (output / "messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2) + "\n")
    if args.cpu_prepare_only:
        print("Prepared explicit aliases:", len(mapping), "; no model/GPU loaded")
        return
    status = {"state": "running", "pid": os.getpid(), "gpu_used": False, "automatic_retry": False}
    def save_status():
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    save_status(); (output / "pid").write_text(str(os.getpid()) + "\n")
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu):
            raise ValueError("Require an explicit single physical GPU")
        probe = subprocess.run(["nvidia-smi", "--id=" + str(args.physical_gpu), "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        if int(probe.stdout.strip()) != 0:
            raise RuntimeError("Selected GPU occupied; stop without displacement or retry")
        local = tomllib.loads((ROOT / "configs/local.toml").read_text())
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        model = Path(local["models"]["qwen3_4b_instruct_2507"])
        if not model.is_absolute():
            model = ROOT / model
        certificate = json.loads((ROOT / assets["qwen3_4b_instruct_2507"]["identity_certificate"]).read_text())
        if certificate["status"] != "hf_runtime_identity_verified":
            raise IdentityError("Qwen content identity is not verified")
        for row in certificate["checks"]:
            if fingerprint(model / row["path"]) != {key: row[key] for key in ("bytes", "sha256")}:
                raise IdentityError("Qwen model differs from the verified asset")
        with (output / "model_calls.jsonl").open("x") as stream:
            def sink(call):
                stream.write(json.dumps(call, ensure_ascii=False) + "\n"); stream.flush()
            backend = TransformersChatBackend.from_local(model, asset_id="qwen3_4b_instruct_2507", model_type="qwen3",
                        device="cuda:0", compute_dtype="bfloat16", call_sink=sink)
            status["gpu_used"] = True; save_status()
            raw = backend.generate(messages, role="reasoner", config=GenerationConfig(**original["config"]))
            result = {"native_raw": asdict(raw), "citation_id_map": mapping,
                      "original_predictions_changed": False, "qa_correctness_evaluated": False}
            try:
                result.update(status="valid_alias_output_resolved", canonical_answer=asdict(resolve(raw, mapping, evidence)))
            except OutputFormatError as exc:
                result.update(status="invalid_native_output_retained", error=str(exc))
            (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            status["state"] = "completed"
            print(result["status"], "finish", raw.finish_reason, flush=True)
    except Exception as exc:
        status.update(state="failed_stopped_no_retry", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save_status()


if __name__ == "__main__":
    main()
