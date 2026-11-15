#!/usr/bin/env python3
"""Fetch pinned PUBLIC audit inputs only; never overwrite a raw input or load models.

The committed sources manifest pins URLs, sizes and hashes; no upstream code is
executed. Downloads stay in ignored paths. --metadata preserves the original
discovery-run recipe; --sources is the self-contained reproduction entry point.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--metadata', type=Path)
    group.add_argument('--sources', type=Path)
    ap.add_argument('--receipt-dir', type=Path)
    args = ap.parse_args()
    metadata = (ROOT / (args.receipt_dir or args.metadata or Path('artifacts/research/benchmark_fetch_manual_01'))).resolve()
    metadata.relative_to(ROOT / 'artifacts')
    metadata.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / args.sources).read_text()) if args.sources else None
    sources = manifest['sources'] if manifest else json.loads((metadata / 'github_data_sources.json').read_text())
    for repo in (() if manifest else ('bethgelab/MedKIT', 'medkit-anon/MedKIT')):
        info = json.loads((metadata / (repo.replace('/', '__') + '_metadata.json')).read_text())
        for item in info['siblings']:
            path = item['rfilename']
            sources.append(dict(
                dataset='medkit' if repo.startswith('bethgelab') else 'medkit_anonymous',
                repository=repo, revision=info['sha'], path=path,
                destination=f"artifacts/data/raw/{'medkit' if repo.startswith('bethgelab') else 'medkit_anonymous'}/{info['sha']}/{path}",
                url=f"https://huggingface.co/datasets/{repo}/resolve/{info['sha']}/{path}",
                bytes=item['size'], sha256=item.get('lfs', {}).get('sha256'),
                git_blob_sha1=None if 'lfs' in item else item['blobId']))
    receipt_path = metadata / 'download_receipt.json'
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    records = []
    for src in sources:
        target = resolve_data_path(src['destination'], ROOT)
        if not (target.is_relative_to(ROOT / 'artifacts/data/raw') or target.is_relative_to(ROOT / 'third_party/benchmark_audit')):
            raise ValueError(f'Unexpected destination: {target}')
        if target.exists():
            data = target.read_bytes()
        else:
            req = urllib.request.Request(urllib.parse.quote(src['url'], safe=':/'), headers={'User-Agent': 'medical-conflict-rag-public-audit/1'})
            data = urllib.request.urlopen(req, timeout=90).read()
        if len(data) != src['bytes']:
            raise ValueError(f"Byte count mismatch: {src['destination']}")
        sha = digest(data)
        blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if src['sha256'] and sha != src['sha256']:
            raise ValueError(f"LFS SHA256 mismatch: {src['destination']}")
        if src['git_blob_sha1'] and blob != src['git_blob_sha1']:
            raise ValueError(f"Git blob mismatch: {src['destination']}")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as out:
                out.write(data)
        os.chmod(target, 0o444)
        record = dict(src, observed_sha256=sha, observed_git_blob_sha1=blob)
        records.append(record)
        print(json.dumps({'file': src['destination'], 'bytes': len(data), 'verified': True}), flush=True)
    for src in (manifest or {}).get('repository_trees', []):
        target = resolve_data_path(src['destination'], ROOT)
        target.relative_to(ROOT / 'third_party/benchmark_audit')
        if not target.exists():
            data = urllib.request.urlopen(src['url'], timeout=30).read()
            assert json.loads(data)['sha'] == src['revision']
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as out:
                out.write(data)
    receipt_path.write_text(json.dumps({'sources': records, 'gpu_used': False, 'models_loaded': False}, indent=2) + '\n')


if __name__ == '__main__':
    main()
