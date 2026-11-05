#!/usr/bin/env python3
"""One read-only CPU pass over imported data and local model bytes; never load a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_conflict_rag.data import fingerprint, verify_prepared


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Project run directory, with no existing status.json")
    args = parser.parse_args()
    run = (ROOT / args.run_dir).resolve()
    if run == ROOT / "artifacts/runs" or not run.is_relative_to(ROOT / "artifacts/runs"):
        raise ValueError("Audit output must stay below project artifacts/runs")
    run.mkdir(parents=True, exist_ok=True)
    with (run / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "status.json").exists():
            raise FileExistsError("Refusing to repeat a recorded audit")
        status = {"state": "running", "started_at": datetime.now(timezone.utc).isoformat(),
                  "gpu_used": False, "model_weights_loaded": False, "training": False,
                  "network_used": False, "automatic_retry": False}
        write_json(run / "status.json", status)
        completed, total_bytes = [], 0

        def inspect(path, scope, expected=None):
            nonlocal total_bytes
            actual = fingerprint(path)
            if expected and actual != {key: expected[key] for key in ("bytes", "sha256")}:
                raise ValueError("Content checksum mismatch: " + str(path))
            total_bytes += actual["bytes"]
            record = {"path": str(path), "scope": scope, **actual,
                      "identity": "verified_against_manifest" if expected else "local_baseline_recorded"}
            completed.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"[checked] {len(completed)} {scope} {path.name} ({actual['bytes']} bytes)", flush=True)

        try:
            local = tomllib.loads((ROOT / "configs/local.toml").read_text())
            data_config = tomllib.loads((ROOT / "configs/data.toml").read_text())
            downloads = json.loads((ROOT / "experiments/01_baseline/01_assets_and_environment/public_downloads.json").read_text())
            with (run / "checksums.jsonl").open("x") as stream:
                imported_path = ROOT / data_config["import"]["manifest"]
                if fingerprint(imported_path)["sha256"] != data_config["import"]["manifest_sha256"]:
                    raise ValueError("Imported data manifest identity changed")
                imported = json.loads(imported_path.read_text())
                for entry in imported["files"]:
                    path = (ROOT / "data" / entry["path"]).resolve()
                    if not path.is_relative_to(ROOT / "data"):
                        raise ValueError("Data manifest path escapes input root")
                    inspect(path, "imported_data", entry)
                # Download receipts identify the staged Qwen distribution, not equivalence to HF.
                for asset in downloads["assets"]:
                    if asset["asset_id"] not in {"bge_m3", "qwen3_4b_instruct_2507"}:
                        continue
                    directory = (ROOT / asset["directory"]).resolve()
                    if not directory.is_relative_to(ROOT / "artifacts/models"):
                        raise ValueError("Downloaded model path escapes asset directory")
                    receipt = json.loads((directory / "DOWNLOAD.json").read_text())
                    if receipt["asset_id"] != asset["asset_id"]:
                        raise ValueError("Download receipt asset identity differs")
                    expected_files = {e["path"]: {k: e[k] for k in ("bytes", "sha256")} for e in asset["files"]}
                    receipt_files = {e["path"]: {k: e[k] for k in ("bytes", "sha256")} for e in receipt["files"]}
                    if receipt_files != expected_files:
                        raise ValueError("Download receipt differs from pinned download inventory")
                    for entry in asset["files"]:
                        path = (directory / entry["path"]).resolve()
                        if not path.is_relative_to(directory):
                            raise ValueError("Model file path escapes receipt directory")
                        inspect(path, asset["asset_id"], entry)
                selector = Path(local["models"]["setr_round3_epoch1"])
                if not selector.is_absolute():
                    selector = ROOT / selector
                index = json.loads((selector / "pytorch_model.bin.index.json").read_text())
                names = set(index["weight_map"].values()) | {
                    "pytorch_model.bin.index.json", "config.json", "tokenizer_config.json", "tokenizer.json"}
                for name in sorted(names):
                    path = (selector / name).resolve()
                    if not path.is_relative_to(selector.resolve()):
                        raise ValueError("SetR weight index escapes checkpoint directory")
                    inspect(path, "setr_round3_engineering_baseline")
            prepared = data_config["prepared"]["cpgqa_engineering_v1"]
            version_root = ROOT / prepared["root"]
            if fingerprint(version_root / "manifest.json")["sha256"] != prepared["manifest_sha256"]:
                raise ValueError("Prepared manifest changed")
            verify_prepared(version_root)
            assert "torch" not in sys.modules and "transformers" not in sys.modules
            write_json(run / "result.json", {
                "status": "passed", "files_hashed": len(completed), "bytes_read": total_bytes,
                "imported_data_files": len(imported["files"]),
                "prepared_data_verified": prepared["root"],
                "setr_identity_scope": "new_local_full_content_fingerprint_not_upstream_equivalence",
                "qwen_hf_equivalence": "still_pending_not_proved_by_this_audit",
                "pipeline_ready": False, "gpu_used": False, "model_weights_loaded": False,
                "auditor_sha256": fingerprint(Path(__file__))["sha256"],
                "input_config_sha256": {name: fingerprint(ROOT / name)["sha256"] for name in (
                    "configs/data.toml", "experiments/01_baseline/01_assets_and_environment/public_downloads.json", "configs/local.toml")},
                "fingerprint_implementation_sha256": fingerprint(ROOT / "src/medical_conflict_rag/data.py")["sha256"]})
            status["state"] = "completed"
        except Exception as exc:
            status.update(state="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            status.update(finished_at=datetime.now(timezone.utc).isoformat(), files_hashed=len(completed),
                          bytes_read=total_bytes)
            write_json(run / "status.json", status)


if __name__ == "__main__":
    main()
