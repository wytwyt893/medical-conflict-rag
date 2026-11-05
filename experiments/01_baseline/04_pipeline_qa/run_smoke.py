#!/usr/bin/env python3
"""One unattended, explicitly configured real-model engineering smoke queue.

No training, reference-label access, fallback selection, output repair or retries.
Format/length anomalies keep their question and continue; critical errors stop.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.contracts import IdentityError, LoopConfig
from medical_conflict_rag.data import fingerprint, load_inputs, verify_prepared
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
from medical_conflict_rag.model_ports import (ANSWER_SYSTEM_PROMPT, EXTRACTOR_SYSTEM_PROMPT, ModelPorts,
                                             QwenRoles, S2G_COMMIT, SUFF_SYSTEM_PROMPT, SetRSelector,
                                             answer_system_prompt)
from medical_conflict_rag.pipeline import run_pipeline
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def path_below(value, parent):
    path = (ROOT / value).resolve()
    if path == parent or not path.is_relative_to(parent):
        raise ValueError("Output path is outside the expected project directory")
    return path


def model_path(local, key):
    value = local["models"][key]
    if not value:
        raise IdentityError("Required model is not registered: " + key)
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def require_gpu_approval(runtime, run_id, config_path):
    """A future GPU batch requires user approval recorded for this exact run/config."""
    if (runtime.get("gpu_execution_approved") is not True
            or runtime.get("authorization_scope") != "per_run_explicit_approval_required"
            or runtime.get("approved_run") != run_id
            or runtime.get("approved_config") != config_path):
        raise ValueError("Explicit user approval for this exact GPU run/config is required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Existing empty/launcher-only project run directory")
    parser.add_argument("--config", default="experiments/01_baseline/04_pipeline_qa/smoke.toml")
    args = parser.parse_args()
    run = path_below(args.run_dir, ROOT / "artifacts/runs")
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run / "status.json").exists():
        raise FileExistsError("Refusing to repeat an already recorded run")
    started = time.monotonic()
    status = {"state": "running", "stage": "preflight", "pid": os.getpid(),
              "started_at": datetime.now(timezone.utc).isoformat(), "questions_completed": 0,
              "training": False, "automatic_retry": False, "gpu_used": False}
    results, call_counts, role_seconds = [], Counter(), Counter()

    def stage(name):
        status["stage"] = name
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(run / "status.json", status)
        print("[stage] " + name, flush=True)

    stage("preflight")
    try:
        cfg_path = ROOT / args.config
        cfg = tomllib.loads(cfg_path.read_text())
        pipeline = tomllib.loads((ROOT / "configs/pipeline.toml").read_text())
        assets = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
        local = tomllib.loads((ROOT / "configs/local.toml").read_text())
        require_gpu_approval(pipeline["runtime"], str(run.relative_to(ROOT)), args.config)
        count, start = cfg["question_count"], cfg.get("question_start", 0)
        if (cfg["purpose"] != "engineering_integration_not_research_comparison"
                or type(count) is not int or not 1 <= count <= 100
                or type(start) is not int or start < 0):
            raise ValueError("Unreviewed smoke task scope")
        # Run before torch creates a context. Never displace another process or choose a different card silently.
        gpu_probe = subprocess.run(["nvidia-smi", "--id=" + str(cfg["physical_gpu"]),
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
            check=True, capture_output=True, text=True).stdout.strip()
        if int(gpu_probe.split(",")[3].strip().split()[0]) != 0:
            raise RuntimeError("Selected GPU is no longer empty; stop without touching any process")
        version = path_below(cfg["prepared_data"], ROOT / "artifacts/data/prepared")
        expected_data = tomllib.loads((ROOT / "configs/data.toml").read_text())["prepared"]["cpgqa_engineering_v1"]
        if fingerprint(version / "manifest.json")["sha256"] != expected_data["manifest_sha256"]:
            raise IdentityError("Prepared data manifest changed")
        verify_prepared(version)
        corpus, questions = load_inputs(version / "inputs")
        questions = questions[start:start + count]
        if len(questions) != count or any(row.language != "en" for row in questions):
            raise IdentityError("Unexpected smoke question pool or language")
        qwen_certificate = json.loads((ROOT / assets["qwen3_4b_instruct_2507"]["identity_certificate"]).read_text())
        if (qwen_certificate["status"] != "hf_runtime_identity_verified"
                or qwen_certificate["revision"] != assets["qwen3_4b_instruct_2507"]["revision"]):
            raise IdentityError("Qwen pinned runtime identity is not verified")
        qwen_path = model_path(local, "qwen3_4b_instruct_2507")
        for row in qwen_certificate["checks"]:
            path = (qwen_path / row["path"]).resolve()
            if not path.is_relative_to(qwen_path) or fingerprint(path) != {key: row[key] for key in ("bytes", "sha256")}:
                raise IdentityError("Qwen file changed after identity verification")
        selector_path = model_path(local, "setr_round3_epoch1")
        pinned = [json.loads(line) for line in (ROOT / "artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/checksums.jsonl").read_text().splitlines()]
        selector_files = [row for row in pinned if row["scope"] == "setr_round3_engineering_baseline"]
        if len(selector_files) != 8:
            raise IdentityError("Missing selected SetR complete-file inventory")
        for row in selector_files:
            path = Path(row["path"])
            if path.parent != selector_path or fingerprint(path) != {key: row[key] for key in ("bytes", "sha256")}:
                raise IdentityError("SetR content differs from the audited engineering checkpoint")
        loop = LoopConfig(**{key: value for key, value in cfg["loop"].items() if key != "notes"})
        if loop.candidate_limit != 20 or loop.max_turns != 4 or cfg["retrieval"]["top_k"] != 20:
            raise ValueError("Candidate/turn budget differs from the agreed smoke scope")
        index_path = path_below(cfg["index_output"], ROOT / "artifacts/indexes")
        reuse_index = cfg.get("reuse_index", False)
        if type(reuse_index) is not bool:
            raise ValueError("Explicit boolean reuse_index required")
        if index_path.exists() and not reuse_index:
            raise FileExistsError("Do not overwrite or silently reuse a different smoke index")
        if reuse_index and not index_path.is_dir():
            raise FileNotFoundError("Requested frozen real index is missing")
        gen = cfg["generation"]
        reasoner_prompt = answer_system_prompt(gen.get("document_order_mode", "none"))
        configs = {role: GenerationConfig(gen["input_limit"], gen["context_limit"], gen[role + "_max_new_tokens"])
                   for role in ("setr", "extractor", "judge", "reasoner")}
        code_paths = [*sorted((ROOT / "src/medical_conflict_rag").glob("*.py")), Path(__file__).resolve(),
                      cfg_path, ROOT / "configs/pipeline.toml", ROOT / "configs/assets.toml", ROOT / "configs/data.toml"]
        manifest = {"mode": "real_model_engineering_smoke", "config": cfg,
            "question_ids": [row.question_id for row in questions], "selection_uses_gold": False,
            "data_manifest_sha256": fingerprint(version / "manifest.json")["sha256"],
            "qwen_identity_certificate": assets["qwen3_4b_instruct_2507"]["identity_certificate"],
            "qwen_distribution_metadata_differences": qwen_certificate["distribution_metadata_differences"],
            "setr_asset": "setr_round3_epoch1", "setr_files": selector_files,
            "models": {key: local["models"][key] for key in ("bge_m3", "setr_round3_epoch1", "qwen3_4b_instruct_2507")},
            "s2g_reference_commit": S2G_COMMIT, "official_finetuned_s2g_judge": False,
            "prompts": {"extractor": EXTRACTOR_SYSTEM_PROMPT, "judge": SUFF_SYSTEM_PROMPT, "reasoner": reasoner_prompt},
            "source_sha256": {str(path.relative_to(ROOT)): fingerprint(path)["sha256"] for path in code_paths},
            "initial_gpu_probe": gpu_probe, "training": False, "automatic_retry": False}
        write_json(run / "manifest.json", manifest)
        for path in code_paths:
            archived = run / "source_snapshot" / path.relative_to(ROOT)
            archived.parent.mkdir(parents=True, exist_ok=True)
            archived.write_bytes(path.read_bytes())
        write_json(run / "config.json", cfg)
        with (run / "questions.jsonl").open("x") as stream:
            for question in questions:
                stream.write(json.dumps(asdict(question)) + "\n")
        stage("bge_load_and_index")
        status["gpu_execution_attempted"] = True
        encoder = BgeM3Encoder.from_local(model_path(local, "bge_m3"), expected_revision=assets["bge_m3"]["revision"],
                    device=cfg["device"], compute_dtype=cfg["compute_dtype"], batch_size=cfg["retrieval"]["batch_size"],
                    max_length=cfg["retrieval"]["max_length"])
        status["gpu_used"] = True
        if reuse_index:
            stage("bge_verify_and_reuse_index")
            index = DenseIndex.load(index_path, tuple(corpus.values()), encoder.spec)
        else:
            stage("bge_document_encoding")
            index = DenseIndex.build(tuple(corpus.values()), encoder)
            index.save(index_path)
        retriever = DenseRetriever(index, encoder, top_k=20)
        with (run / "model_calls.jsonl").open("x") as calls, (run / "traces.jsonl").open("x") as traces, \
             (run / "predictions.jsonl").open("x") as predictions, (run / "review.jsonl").open("x") as review:
            current = {"question_id": None}
            def call_sink(row):
                call_counts[row["role"]] += 1
                role_seconds[row["role"]] += row["elapsed_seconds"]
                row["question_id"] = current["question_id"]
                calls.write(json.dumps(row, ensure_ascii=False) + "\n");calls.flush()
            def trace_sink(row):
                traces.write(json.dumps(row, ensure_ascii=False) + "\n");traces.flush()
            stage("setr_load")
            setr_backend = TransformersChatBackend.from_local(selector_path, asset_id="setr_round3_epoch1",
                model_type="llama", device=cfg["device"], compute_dtype=cfg["compute_dtype"], call_sink=call_sink)
            selector = SetRSelector(setr_backend, configs["setr"])
            stage("qwen_load")
            qwen_backend = TransformersChatBackend.from_local(qwen_path, asset_id="qwen3_4b_instruct_2507",
                model_type="qwen3", device=cfg["device"], compute_dtype=cfg["compute_dtype"], call_sink=call_sink)
            roles = QwenRoles(qwen_backend, {key: configs[key] for key in ("extractor", "judge", "reasoner")},
                              citation_id_mode=gen.get("citation_id_mode", "stable"),
                              document_order_mode=gen.get("document_order_mode", "none"))
            ports = ModelPorts(retriever, selector, roles)
            import torch
            import transformers
            write_json(run / "environment.json", {"python": sys.version, "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda,
                "device": cfg["device"], "device_name": torch.cuda.get_device_name(cfg["device"]),
                "bge_encoding": asdict(encoder.spec), "model_weights_loaded": True})
            for number, question in enumerate(questions, 1):
                current["question_id"] = question.question_id
                stage("pilot_question" if number == 1 else "remaining_questions")
                print(f"[question] {number}/{count} {question.question_id}", flush=True)
                case_started = time.monotonic()
                state = run_pipeline(question.question_id, question.question, loop, ports, trace_sink=trace_sink)
                write_json(run / (question.question_id.replace(":", "_") + "_state.json"), state.snapshot())
                row = {"question_id": question.question_id, "question": question.question,
                       "stop_reason": state.stop_reason, "turns": len(state.traces),
                       "answer": state.final_answer, "history_count": len(state.history.ids),
                       "final_working_set": list(state.working.candidate_ids),
                       "final_evidence": [asdict(e) for e in state.memory.view()],
                       "elapsed_seconds": time.monotonic() - case_started, "gpu_used": True,
                       "mode": "real_model_engineering_smoke"}
                reasons = []
                if state.stop_reason not in {"sufficient", "max_turns"}:
                    reasons.append(state.stop_reason)
                if state.final_answer and state.memory.view() and not state.final_answer["citation_ids"]:
                    reasons.append("answer_has_visible_evidence_but_no_citations")
                if state.stop_reason == "max_turns":
                    reasons.append("evidence_still_insufficient_at_turn_budget")
                row["needs_review"] = reasons
                predictions.write(json.dumps(row, ensure_ascii=False) + "\n");predictions.flush()
                if reasons:
                    review.write(json.dumps({"question_id": question.question_id, "reasons": reasons}) + "\n");review.flush()
                results.append(row)
                status["questions_completed"] = len(results)
                status["updated_at"] = datetime.now(timezone.utc).isoformat()
                if number == 1:
                    write_json(run / "pilot_result.json", row)
                print(f"[done] {question.question_id} stop={state.stop_reason} turns={len(state.traces)} review={reasons}", flush=True)
                write_json(run / "status.json", status)
        for name, expected in manifest["source_sha256"].items():
            if fingerprint(ROOT / name)["sha256"] != expected:
                raise IdentityError("Source/config changed during the running job")
        result = {"status": "completed_needs_review" if any(row["needs_review"] for row in results) else "passed_engineering_smoke",
                  "questions": len(results), "valid_answer_records": sum(row["answer"] is not None for row in results),
                  "stop_reasons": dict(Counter(row["stop_reason"] for row in results)),
                  "questions_with_multiple_turns": sum(row["turns"] > 1 for row in results),
                  "questions_needing_review": sum(bool(row["needs_review"]) for row in results),
                  "model_calls_by_role": dict(call_counts), "model_seconds_by_role": dict(role_seconds),
                  "real_corpus_embeddings": len(corpus), "index": cfg["index_output"],
                  "index_reused": reuse_index, "corpus_embeddings_computed_this_run": 0 if reuse_index else len(corpus),
                  "gpu_used": True, "training": False, "qa_quality_evaluated": False,
                  "research_superiority_evaluated": False, "elapsed_seconds": time.monotonic() - started}
        write_json(run / "result.json", result)
        write_json(run / "metrics.json", result)
        status.update(state="completed", stage="finished", result_status=result["status"])
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        status.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        print(f"[STOP] {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        status["finished_at"] = datetime.now(timezone.utc).isoformat()
        status["elapsed_seconds"] = time.monotonic() - started
        write_json(run / "status.json", status)
        lock.close()


if __name__ == "__main__":main()
