"""Download only the reviewed, pinned Llama3 Transformers files. Never loads a model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
REPO = 'LLM-Research/Meta-Llama-3-8B-Instruct'
REVISION = '8afb486c1db24fe5011ec46dfbe5b5dccdb575c2'
MANIFEST = ROOT / 'artifacts/runs/02_research/19_llama_downstream_ablation/modelscope_preflight_20261123_01/download_candidate_manifest.json'
MANIFEST_SHA256 = '77e1b6ef2939f494293914591cd5cf199f10f499f079b7f1b78ff750662ca507'
TARGET = ROOT / 'artifacts/models/llama3_8b_instruct' / REVISION


def shared_identity():
    spec = importlib.util.spec_from_file_location('mcr_public_assets', ROOT / 'scripts/download_public_models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.identity


def manifest():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError('Reviewed download manifest changed')
    result = json.loads(raw)
    if result['canonical_revision'] != REVISION or result['distribution_repo'] != REPO:
        raise ValueError('Model identity changed')
    if len(result['files']) != 13:
        raise ValueError('Only 13 reviewed Transformers/license files are authorized')
    for row in result['files']:
        if (Path(row['path']).name != row['path'] or not row['sha256'] or
                len(row['distribution_revision']) != 40):
            raise ValueError('Unpinned or unsafe download entry')
    return result


def run(download, run_dir):
    plan = manifest()
    if not download:
        print(json.dumps({'files': len(plan['files']), 'bytes': plan['selected_total_bytes'],
                          'target': str(TARGET), 'execution': False}))
        return
    run_dir.resolve().relative_to((ROOT / 'artifacts/runs/02_research/19_llama_downstream_ablation').resolve())
    run_dir.mkdir(parents=True, exist_ok=False)
    TARGET.mkdir(parents=True, exist_ok=True)
    identity = shared_identity()
    status = {'state': 'running', 'started_unix': time.time(), 'completed': [],
              'manifest_sha256': MANIFEST_SHA256, 'gpu_used': False, 'model_loaded': False}

    def save():
        tmp = run_dir / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        tmp.replace(run_dir / 'status.json')

    save()
    try:
        for row in plan['files']:
            name = row['path']
            target = TARGET / name
            expected = {'bytes': row['bytes'], 'sha256': row['sha256'],
                        'git_blob_sha1': None if row.get('canonical_lfs_sha256') else row['canonical_git_blob_sha1'],
                        'canonical_lfs_sha256': row.get('canonical_lfs_sha256')}
            print(f"FILE {name} expected_bytes={row['bytes']}", flush=True)
            status.update(current_file=name, received_bytes=0)
            save()
            if target.exists():
                checked = identity(target, expected)
            else:
                partial = target.with_name(name + '.partial')
                url = 'https://modelscope.cn/api/v1/models/' + REPO + '/repo?' + urllib.parse.urlencode(
                    {'Revision': row['distribution_revision'], 'FilePath': name})
                received, reported = 0, time.monotonic()
                with partial.open('xb') as dest:
                    request = urllib.request.Request(url, headers={'User-Agent': 'mcr-reviewed-model-download/1.0'})
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if response.status != 200:
                            raise ValueError('Unexpected download HTTP status')
                        while block := response.read(4 * 1024 * 1024):
                            received += len(block)
                            if received > row['bytes']:
                                raise ValueError('Download exceeds reviewed file size')
                            dest.write(block)
                            if time.monotonic() - reported >= 30:
                                status['received_bytes'] = received
                                save()
                                print(f'PROGRESS {name} {received}/{row["bytes"]}', flush=True)
                                reported = time.monotonic()
                checked = identity(partial, expected)
                partial.rename(target)
            status['completed'].append({'path': name, **checked})
            save()
            print(f'VERIFIED {name}', flush=True)
        receipt = {'asset_id': 'llama3_8b_instruct', 'canonical_source': plan['canonical_repo'],
                   'canonical_revision': REVISION, 'distribution': 'modelscope',
                   'distribution_source': REPO, 'manifest_sha256': MANIFEST_SHA256,
                   'files': status['completed'], 'status': 'downloaded_content_verified',
                   'model_loaded': False, 'gpu_used': False, 'pipeline_configuration_updated': False}
        receipt_path = TARGET / 'DOWNLOAD.json'
        with receipt_path.open('x') as dest:
            json.dump(receipt, dest, indent=2)
            dest.write('\n')
        status.update(state='completed', finished_unix=time.time(), directory=str(TARGET))
        save()
        print('COMPLETE: all files hash-verified; no model loading or GPU', flush=True)
    except Exception as exc:
        status.update(state='failed', error_type=type(exc).__name__, finished_unix=time.time())
        save()
        print('STOP: ' + type(exc).__name__ + '; no automatic retry', flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.download and args.run_dir is None:
        parser.error('--download requires a fresh --run-dir')
    run(args.download, args.run_dir)
