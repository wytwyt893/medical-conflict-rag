#!/usr/bin/env python3
"""CPU-only scaffolding and local model metadata check; no third-party dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    raise SystemExit("Python >= 3.11 is required; existing environments are not modified.")

import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.data import fingerprint, verify_prepared
LOCAL_DIRS = (
    "artifacts/data/raw", "artifacts/data/prepared", "artifacts/models",
    "artifacts/indexes", "artifacts/runs", "artifacts/cache", "artifacts/envs",
    "third_party", "tests", "experiments/01_baseline", "experiments/02_research", "experiments/03_benchmark",
)


def inside_project(value: str) -> Path:
    path = (ROOT / value).resolve()
    if path == ROOT or not path.is_relative_to(ROOT):
        raise ValueError(f"Internal workspace path must be below project root: {value}")
    return path


def read_toml(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def inspect_model(path: Path) -> dict:
    config = path / "config.json"
    tokenizer_ok = (path / "tokenizer_config.json").is_file() and any(
        (path / name).is_file() for name in ("tokenizer.json", "tokenizer.model")
    )
    config_data = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    index = next(
        (path / name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
         if (path / name).is_file()),
        None,
    )
    weights = []
    missing_shards = []
    if index:
        mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        for name in sorted(set(mapping.values())):
            target = (path / name).resolve()
            if not target.is_relative_to(path.resolve()):
                raise ValueError(f"Weight index escapes model directory: {name}")
            if target.is_file() and target.stat().st_size > 0:
                weights.append(target)
            else:
                missing_shards.append(name)
    else:
        for name in ("model.safetensors", "pytorch_model.bin"):
            target = path / name
            if target.is_file() and target.stat().st_size > 0:
                weights.append(target)
    ok = path.is_dir() and config.is_file() and tokenizer_ok and bool(weights) and not missing_shards
    return {
        "ok": ok, "path": str(path), "model_type": config_data.get("model_type"),
        "config_present": config.is_file(), "tokenizer_present": tokenizer_ok,
        "weight_files": len(weights), "missing_shards": missing_shards,
        "weight_bytes": sum(p.stat().st_size for p in weights),
        "inspection_scope": "metadata_and_file_presence_only_no_weight_loading_or_full_hash",
    }


def inspect_runtime_evidence(value):
    """Read saved evidence only. This command never performs GPU validation."""
    if not value:
        return {"available": False, "reason": "No engineering validation run registered"}
    run = inside_project(value)
    files = {name: run / name for name in ("status.json", "manifest.json", "result.json", "integrity_audit.json")}
    if not all(path.is_file() for path in files.values()):
        return {"available": False, "run": value, "reason": "Completed result/integrity audit missing"}
    saved = {name: json.loads(path.read_text()) for name, path in files.items()}
    manifest, result = saved["manifest.json"], saved["result.json"]
    if saved["status.json"]["state"] != "completed" or result.get("gpu_used") is not True:
        return {"available": False, "run": value, "reason": "Saved real-model run did not complete"}
    index = inside_project(result["index"])
    metadata = json.loads((index / "manifest.json").read_text())
    index_ok = (metadata["mode"] == "model_embeddings" and metadata["encoding"]["simulation"] is False
                and fingerprint(index / "vectors.npy") == metadata["vector_file"])
    source_ok = all(fingerprint(ROOT / rel)["sha256"] == sha for rel, sha in manifest["source_sha256"].items()
                    if rel.startswith("src/medical_conflict_rag/"))
    integrity_ok = saved["integrity_audit.json"]["status"] == "passed_label_free_integrity_checks"
    return {"available": index_ok and source_ok and integrity_ok, "run": value,
        "saved_result_status": result["status"], "questions": result["questions"],
        "valid_answer_records": result["valid_answer_records"], "stop_reasons": result["stop_reasons"],
        "questions_needing_review": result["questions_needing_review"],
        "real_index_checksum_ok": index_ok, "shared_source_matches_saved_run": source_ok,
        "label_free_integrity_audit_passed": integrity_ok,
        "validation_scope": "saved_engineering_evidence_not_fresh_model_loading_or_medical_correctness"}


def check(init_dirs: bool, runtime_run=None) -> tuple[dict, bool]:
    if init_dirs:
        for name in LOCAL_DIRS:
            inside_project(name).mkdir(parents=True, exist_ok=True)
    parsed = {}
    for name in ("pyproject.toml", "configs/assets.toml", "configs/upstreams.toml",
                 "configs/pipeline.toml", "configs/local.example.toml", "configs/data.toml"):
        parsed[name] = read_toml(ROOT / name)
    local_path = ROOT / "configs/local.toml"
    if not local_path.is_file():
        return {"structure_ok": False, "error": "Copy configs/local.example.toml to configs/local.toml",
                "gpu_used": False, "pipeline_ready": False}, False
    local = read_toml(local_path)
    for name in ("artifacts", "third_party"):
        expected = inside_project(name)
        if inside_project(local["paths"][name]) != expected:
            raise ValueError(f"Scaffold reserves {name} as its internal {name} directory")
    assets = parsed["configs/assets.toml"]["models"]
    pipeline = parsed["configs/pipeline.toml"]
    active_assets = {
        pipeline["retrieval"]["embedding_asset"],
        pipeline["selection"]["model_asset"],
        pipeline["controller"]["base_asset"],
        pipeline["controller"]["adapter_asset"],
        pipeline["generation"]["reasoner_asset"],
    } - {""}
    models, pending, errors = {}, [], []
    for key in sorted(active_assets - assets.keys()):
        errors.append(f"Unknown pipeline model asset: {key}")
    controller = pipeline["controller"]
    adapter = controller["adapter_asset"]
    if controller.get("judge_mode") == "prompt_only" and adapter:
        errors.append("A prompt-only judge must not load a LoRA adapter")
    if controller.get("judge_shares_reasoner") and (
        controller["base_asset"] != pipeline["generation"]["reasoner_asset"]
    ):
        errors.append("A shared judge/reasoner must reference the same model asset")
    if adapter in assets:
        compatible_base = assets[adapter].get("compatible_base_asset")
        if compatible_base and compatible_base != controller["base_asset"]:
            errors.append("The configured adapter is incompatible with the judge base asset")
    loop = pipeline.get("loop", {})
    if loop:
        if set(loop.get("supported_strategies", [])) != {"A", "B"}:
            errors.append("The C.0 design must preserve both loop strategies")
        if loop.get("default_strategy") != "":
            errors.append("No single production loop strategy is selected yet")
        if loop.get("gap_usage") != "retrieval_query_only":
            errors.append("Gap may only control the retrieval query in the initial design")
        if pipeline["selection"].get("forward_policy") != "selected_only":
            errors.append("The extractor must receive the selected Working Set")
    for key, asset in assets.items():
        if asset["status"] != "local":
            if key in active_assets:
                pending.append(key)
            continue
        value = local.get("models", {}).get(key, "")
        if not value:
            errors.append(f"Missing local model path: {key}")
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        result = inspect_model(path.resolve())
        models[key] = result
        if not result["ok"]:
            errors.append(f"Incomplete local asset: {key}")
    missing_dirs = [name for name in LOCAL_DIRS if not inside_project(name).is_dir()]
    if missing_dirs:
        errors.append("Missing directories; run with --init-dirs")
    candidate_limit = pipeline["selection"]["candidate_limit"]
    if pipeline["retrieval"]["top_k"] != candidate_limit or candidate_limit != 20:
        errors.append("The scaffold must keep retrieval and SetR candidate budgets at 20")
    upstreams = parsed["configs/upstreams.toml"]["repositories"]
    active_upstreams = {pipeline["retrieval"]["backend"], pipeline["controller"]["backend"]}
    pending += [f"upstream_revision:{k}" for k, v in upstreams.items()
                if not v["revision"] and k in active_upstreams]
    deferred = [f"upstream_revision:{k}" for k, v in upstreams.items()
                if not v["revision"] and k not in active_upstreams]
    environment = {}
    environment_file = ROOT / "artifacts/envs/inference/environment.json"
    if environment_file.is_file():
        environment = json.loads(environment_file.read_text())
    cpu_environment_ok = environment.get("status") == "cpu_dependency_checks_passed"
    if not cpu_environment_ok:
        pending.append("environment_cpu_checks")
    cpu_interfaces_available = all((ROOT / "src/medical_conflict_rag" / name).is_file()
                                   for name in ("contracts.py", "adapters.py", "pipeline.py", "simulation.py"))
    prepared_data = {}
    for key, entry in parsed["configs/data.toml"].get("prepared", {}).items():
        root = inside_project(entry["root"])
        if not (root / "manifest.json").is_file():
            pending.append("prepared_data:" + key)
            continue
        if hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() != entry["manifest_sha256"]:
            errors.append("Prepared manifest identity changed: " + key)
            continue
        manifest = verify_prepared(root)
        prepared_data[key] = {"status": manifest["status"], "counts": manifest["counts"],
                              "path": entry["root"], "use": manifest["use"]}
    if not prepared_data:
        pending.append("prepared_smoke_dataset")
    live_interfaces_available = all((ROOT / "src/medical_conflict_rag" / name).is_file()
                                    for name in ("generation.py", "model_ports.py", "retrieval.py"))
    evidence = inspect_runtime_evidence(runtime_run or pipeline.get("validation", {}).get("engineering_run"))
    pending += ["formal_conflict_benchmark_and_independent_corpus", "qa_semantic_validation"]
    if not evidence["available"]:
        pending += ["retrieval_index_or_saved_integrity_check", "model_runtime_validation"]
    if not live_interfaces_available:
        pending.append("real_model_adapters" if cpu_interfaces_available else "interfaces")
    runtime = pipeline["runtime"]
    routine_gpu_authorized = (runtime.get("gpu_execution_approved") is True
                              and runtime.get("authorization_scope") == "routine_tests_within_agreed_research_plan")
    if not routine_gpu_authorized:
        pending.append("gpu_approval")
    return {
        "project_root": str(ROOT), "structure_ok": not errors,
        "parsed_toml_files": len(parsed) + 1, "missing_dirs": missing_dirs,
        "local_models": models, "pending": pending, "deferred": deferred, "errors": errors,
        "selector_asset": pipeline["selection"]["model_asset"] or None,
        "judge_asset": controller["base_asset"],
        "judge_mode": controller.get("judge_mode", "lora"),
        "loop_supported_strategies": loop.get("supported_strategies", []),
        "environment_cpu_checks_passed": cpu_environment_ok,
        "cpu_interface_modules_present": cpu_interfaces_available,
        "dense_retrieval_interface_present": (ROOT / "src/medical_conflict_rag/retrieval.py").is_file(),
        "real_model_interface_files_present": live_interfaces_available,
        "routine_gpu_tests_authorized": routine_gpu_authorized,
        "research_design_changes_require_user_review": runtime.get("research_design_changes_require_user_review", True),
        "prepared_engineering_data": prepared_data,
        "saved_engineering_validation": evidence,
        "engineering_pipeline_executable": live_interfaces_available and evidence["available"] and not errors,
        "research_pipeline_ready": False,
        "pipeline_ready_scope": "formal_research_evaluation_not_engineering_executability",
        "pipeline_status": pipeline["status"], "pipeline_ready": False,
        "gpu_used": False, "network_used": False,
    }, not errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-dirs", action="store_true",
                        help="Create missing internal workspace directories, without overwriting files")
    parser.add_argument("--runtime-run", help="Optional completed project run to inspect without loading models")
    args = parser.parse_args()
    try:
        result, ok = check(args.init_dirs, args.runtime_run)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result, ok = {"structure_ok": False, "error": str(exc),
                      "gpu_used": False, "pipeline_ready": False}, False
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
