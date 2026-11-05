#!/usr/bin/env python3
"""Download public, pinned assets without authentication or model imports."""

import argparse
import fcntl
import hashlib
import json
import pathlib
import re
import sys
import time
import tomllib
import urllib.parse
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWED = {"bge_m3", "qwen3_4b_instruct_2507", "s2g_judge_adapter"}


def relative_path(value):
    path = pathlib.PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(x in {"..", "."} for x in path.parts):
        raise ValueError("Unsafe relative path")
    return path


def identity(path, expected):
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            sha256.update(chunk)
            blob.update(chunk)
    result = {"bytes": size, "sha256": sha256.hexdigest(), "git_blob_sha1": blob.hexdigest()}
    for key in ("bytes", "sha256", "git_blob_sha1"):
        if expected.get(key) is not None and result[key] != expected[key]:
            raise ValueError("File identity mismatch: " + key)
    canonical = expected.get("canonical_lfs_sha256")
    if canonical is not None and result["sha256"] != canonical:
        raise ValueError("Canonical HF LFS identity mismatch")
    return result


def file_url(asset, entry):
    if asset["distribution"] == "modelscope":
        revision = entry["distribution_revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Unpinned distribution revision")
        repo = asset["distribution_source"]
        if repo != asset["canonical_source"] or repo not in {
            "BAAI/bge-m3", "Qwen/Qwen3-4B-Instruct-2507"
        }:
            raise ValueError("Unexpected public repository")
        return "https://modelscope.cn/api/v1/models/" + repo + "/repo?" + urllib.parse.urlencode(
            {"Revision": revision, "FilePath": entry["path"]}
        )
    if asset["distribution"] == "github_raw" and asset["asset_id"] == "s2g_judge_adapter":
        revision = asset["canonical_revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Unpinned GitHub revision")
        upstream = relative_path(entry["upstream_path"])
        return f"https://raw.githubusercontent.com/nianaaa/S2G-RAG/{revision}/{upstream}"
    raise ValueError("Unsupported public distribution")


def prepare_asset(asset, download):
    if asset["asset_id"] not in ALLOWED:
        raise ValueError("Asset not allowed; Llama authentication/download is on hold")
    target = ROOT / relative_path(asset["directory"])
    models_root = (ROOT / "artifacts/models").resolve()
    if not target.resolve().is_relative_to(models_root):
        raise ValueError("Model directory outside project artifacts")
    if download:
        target.mkdir(parents=True, exist_ok=True)
    verified = []
    for entry in asset["files"]:
        local = target / relative_path(entry["path"])
        if not local.resolve().is_relative_to(target.resolve()):
            raise ValueError("Model file outside asset directory")
        url = file_url(asset, entry)
        if not (entry.get("sha256") or entry.get("git_blob_sha1")):
            raise ValueError("Expected content hash missing")
        if not download:
            continue
        print(f'{asset["asset_id"]}: {entry["path"]}', flush=True)
        if local.exists():
            checked = identity(local, entry)
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
            partial = local.with_name(local.name + ".partial")
            # Preserve an interrupted transfer for inspection; never silently overwrite it.
            with partial.open("xb") as output:
                request = urllib.request.Request(url, headers={"User-Agent": "medical-conflict-rag/1.0"})
                received = 0
                reported_at = time.monotonic()
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 200:
                        raise ValueError("Unexpected HTTP status")
                    while chunk := response.read(4 * 1024 * 1024):
                        received += len(chunk)
                        if entry.get("bytes") is not None and received > entry["bytes"]:
                            raise ValueError("Download exceeds expected size")
                        output.write(chunk)
                        if time.monotonic() - reported_at >= 30:
                            print(f'  downloaded {received} bytes', flush=True)
                            reported_at = time.monotonic()
            checked = identity(partial, entry)
            partial.replace(local)
        verified.append({"path": entry["path"], **checked})
        print(f'  verified {checked["bytes"]} bytes', flush=True)
    if download:
        result = {
            "asset_id": asset["asset_id"], "canonical_source": asset["canonical_source"],
            "canonical_revision": asset["canonical_revision"],
            "canonical_identity": asset["canonical_identity"],
            "distribution": asset["distribution"], "files": verified,
            "status": "downloaded_content_verified", "model_loading": False, "gpu_used": False,
            "pipeline_configuration_updated": False,
            "download_manifest_sha256": hashlib.sha256((ROOT / "experiments/01_baseline/01_assets_and_environment/public_downloads.json").read_bytes()).hexdigest(),
        }
        temporary = target / "DOWNLOAD.json.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(target / "DOWNLOAD.json")
    return {"asset_id": asset["asset_id"], "files": len(asset["files"]), "directory": asset["directory"],
            "download_requested": download,
            "content_receipt_present": (target / "DOWNLOAD.json").is_file(),
            "canonical_identity": asset["canonical_identity"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download and verify files; default is offline validation")
    parser.add_argument("--asset", action="append", choices=sorted(ALLOWED))
    args = parser.parse_args()
    manifest = json.loads((ROOT / "experiments/01_baseline/01_assets_and_environment/public_downloads.json").read_text())
    selected = [x for x in manifest["assets"] if not args.asset or x["asset_id"] in args.asset]
    catalog = tomllib.loads((ROOT / "configs/assets.toml").read_text())["models"]
    for asset in selected[:]:
        if catalog[asset["asset_id"]]["status"] in {"deferred", "unavailable"}:
            if args.asset:
                raise ValueError("Asset is deferred by the current plan: " + asset["asset_id"])
            selected.remove(asset)
    if args.download:
        lock_path = ROOT / "artifacts/models/.public_download.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for asset in selected:
                print(json.dumps(prepare_asset(asset, True)), flush=True)
    else:
        for asset in selected:
            print(json.dumps(prepare_asset(asset, False)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not print redirect URLs, authorization headers, or environment credentials.
        reason = ": " + str(exc) if isinstance(exc, ValueError) else ""
        print("Preparation stopped: " + type(exc).__name__ + reason, file=sys.stderr)
        raise SystemExit(1)
