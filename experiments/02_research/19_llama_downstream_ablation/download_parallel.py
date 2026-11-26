"""Four bounded public transfers, resuming exact partial files; CPU only, no retries."""
import concurrent.futures
import fcntl
import json
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request

from download_model import MANIFEST_SHA256, REPO, REVISION, ROOT, TARGET, manifest, shared_identity


def transfer(row, status, save, lock, stop):
    target = TARGET / row['path']
    expected = {'bytes': row['bytes'], 'sha256': row['sha256'],
                'git_blob_sha1': None if row.get('canonical_lfs_sha256') else row['canonical_git_blob_sha1'],
                'canonical_lfs_sha256': row.get('canonical_lfs_sha256')}
    identity = shared_identity()
    if not target.exists():
        part = target.with_name(target.name + '.partial')
        offset = part.stat().st_size if part.exists() else 0
        if offset > row['bytes']:
            raise ValueError('Partial file exceeds pinned size')
        while offset < row['bytes']:
            if stop.is_set():
                raise RuntimeError('Another transfer failed; stop without retry')
            # Bounded ranges avoid holding a multi-GB response open for tens of minutes.
            # This is forward progress, not a retry loop: a failed range stops the batch.
            end = min(row['bytes'] - 1, offset + 128 * 1024 * 1024 - 1)
            url = 'https://modelscope.cn/api/v1/models/' + REPO + '/repo?' + urllib.parse.urlencode(
                {'Revision': row['distribution_revision'], 'FilePath': row['path']})
            headers = {'User-Agent': 'mcr-reviewed-model-download/1.0'}
            headers['Range'] = f'bytes={offset}-{end}'
            # Public ModelScope/CDN direct access was verified. This opener affects
            # this transfer only; never change VPN, routes or global proxy variables.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if (response.status != 206 or response.headers.get('Content-Range') !=
                        f'bytes {offset}-{end}/{row["bytes"]}'):
                    raise ValueError('Unexpected status/range; partial file preserved')
                with part.open('ab' if offset else 'xb') as dest:
                    reported = time.monotonic()
                    while block := response.read(4 * 1024 * 1024):
                        if stop.is_set():
                            raise RuntimeError('Another transfer failed; stop without retry')
                        offset += len(block)
                        if offset > end + 1:
                            raise ValueError('Transfer exceeds pinned size')
                        dest.write(block)
                        if time.monotonic() - reported >= 30:
                            with lock:
                                status['progress_bytes'][row['path']] = offset
                                save()
                            print(f'PROGRESS {row["path"]} {offset}/{row["bytes"]}', flush=True)
                            reported = time.monotonic()
                if offset != end + 1:
                    raise ValueError('Incomplete HTTP range; stop without retry')
        checked = identity(part, expected)
        part.rename(target)
    else:
        checked = identity(target, expected)
    with lock:
        status['completed'].append({'path': row['path'], **checked})
        status['progress_bytes'][row['path']] = row['bytes']
        save()
    print('VERIFIED ' + row['path'], flush=True)
    return {'path': row['path'], **checked}


def main(run_dir):
    plan = manifest()
    run_dir.resolve().relative_to((ROOT / 'artifacts/runs/02_research/19_llama_downstream_ablation').resolve())
    run_dir.mkdir(parents=True, exist_ok=False)
    TARGET.mkdir(parents=True, exist_ok=True)
    status = {'state': 'running', 'started_unix': time.time(), 'workers': 4, 'completed': [],
              'progress_bytes': {}, 'manifest_sha256': MANIFEST_SHA256, 'gpu_used': False}

    def save():
        tmp = run_dir / 'status.tmp'
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        tmp.replace(run_dir / 'status.json')

    lock, stop = threading.Lock(), threading.Event()
    with (TARGET / '.download.lock').open('a') as file_lock:
        fcntl.flock(file_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                tasks = [pool.submit(transfer, row, status, save, lock, stop) for row in plan['files']]
                results = []
                for task in concurrent.futures.as_completed(tasks):
                    try:
                        results.append(task.result())
                    except Exception:
                        stop.set()
                        for remaining in tasks:
                            remaining.cancel()
                        raise
            by_name = {x['path']: x for x in results}
            receipt = {'asset_id': 'llama3_8b_instruct', 'canonical_source': plan['canonical_repo'],
                'canonical_revision': REVISION, 'distribution': 'modelscope', 'distribution_source': REPO,
                'manifest_sha256': MANIFEST_SHA256, 'files': [by_name[r['path']] for r in plan['files']],
                'status': 'downloaded_content_verified', 'model_loaded': False, 'gpu_used': False,
                'pipeline_configuration_updated': False}
            with (TARGET / 'DOWNLOAD.json').open('x') as dest:
                json.dump(receipt, dest, indent=2)
                dest.write('\n')
            status.update(state='completed', directory=str(TARGET), finished_unix=time.time())
            save()
            print('COMPLETE: 13 pinned files verified; no GPU/model loading', flush=True)
        except Exception as exc:
            status.update(state='failed', error_type=type(exc).__name__, finished_unix=time.time())
            save()
            print('STOP ' + type(exc).__name__ + '; no automatic retry', flush=True)
            raise SystemExit(1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    main(args.run_dir)
