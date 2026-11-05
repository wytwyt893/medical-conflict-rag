#!/usr/bin/env python3
"""Compare the local official distribution with a saved public HF revision inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from medical_conflict_rag.data import fingerprint


def verify(metadata_path: Path, output: Path) -> dict:
    asset = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]["qwen3_4b_instruct_2507"]
    distribution = next(a for a in json.loads((ROOT / "experiments/01_baseline/01_assets_and_environment/public_downloads.json").read_text())["assets"]
                        if a["asset_id"] == "qwen3_4b_instruct_2507")
    directory = ROOT / distribution["directory"]
    metadata = json.loads(metadata_path.read_text())
    if metadata["sha"] != asset["revision"] or metadata["gated"] is not False:
        raise ValueError("HF inventory is not the pinned public revision")
    files = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    runtime = {"config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer.json",
               "tokenizer_config.json", "model.safetensors.index.json"}
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    runtime.update(index["weight_map"].values())
    checks = []
    for entry in distribution["files"]:
        name = entry["path"]
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("Distribution path escapes asset directory")
        actual = fingerprint(path)
        if actual != {key: entry[key] for key in ("bytes", "sha256")}:
            raise ValueError("Local official distribution content changed: " + name)
        hf = files.get(name)
        row = {"path": name, **actual, "required_for_inference": name in runtime, "in_hf_revision": bool(hf)}
        if hf:
            if hf.get("lfs"):
                row.update(hf_method="sha256", hf_identity=hf["lfs"]["sha256"], matches=actual["sha256"] == hf["lfs"]["sha256"])
            else:
                blob = hashlib.sha1(b"blob " + str(path.stat().st_size).encode() + b"\0" + path.read_bytes()).hexdigest()
                row.update(hf_method="git_blob_sha1", hf_identity=hf["blobId"], matches=blob == hf["blobId"])
        checks.append(row)
    runtime_rows = [row for row in checks if row["required_for_inference"]]
    if {row["path"] for row in runtime_rows} != runtime or not all(row.get("matches") for row in runtime_rows):
        raise ValueError("Required runtime files differ from or are absent in the pinned HF version")
    result = {"status": "hf_runtime_identity_verified", "asset_id": "qwen3_4b_instruct_2507",
              "revision": asset["revision"], "source": asset["source"], "directory": distribution["directory"],
              "required_runtime_files": sorted(runtime), "checks": checks,
              "distribution_metadata_differences": [row["path"] for row in checks if not row.get("matches")],
              "all_distribution_files_identical_to_hf": all(row.get("matches") for row in checks),
              "metadata_source_url": "https://huggingface.co/api/models/" + asset["source"] + "/revision/" + asset["revision"] + "?blobs=true",
              "hf_metadata_sha256": fingerprint(metadata_path)["sha256"],
              "gpu_used": False, "model_weights_loaded": False}
    if output.exists():
        raise FileExistsError("Do not overwrite an identity certificate")
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "artifacts"):
        raise ValueError("Certificate must stay in project artifacts")
    result = verify((ROOT / args.metadata).resolve(), output)
    print(json.dumps({key: result[key] for key in ("status", "required_runtime_files", "distribution_metadata_differences",
                                                  "all_distribution_files_identical_to_hf")}, indent=2))
