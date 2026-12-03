#!/usr/bin/env python3
"""Download pinned official models only; never imports torch or reads Gold."""
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path('/data/wyt/medical_conflict_rag')
RUN = ROOT / 'artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01'
MODELS = Path('/data/setr_repro/models')
SPECS = [
    ('qwen8', 'Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    ('qwen_a3b', 'Qwen/Qwen3-30B-A3B-Instruct-2507', '0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe'),
]

def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    from huggingface_hub import snapshot_download, HfApi
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    state = {}
    for key, repo, revision in SPECS:
        dest = MODELS / repo.split('/')[-1]
        receipt = RUN / f'{key}_deployment.json'
        started = time.time()
        try:
            if receipt.exists():
                old = json.loads(receipt.read_text())
                if old.get('status') == 'complete':
                    assert old['repo'] == repo and old['revision'] == revision
                    for name, sha in old['sha256'].items():
                        assert digest(dest / name) == sha, name
                    state[key] = old
                    continue
                raise RuntimeError('Previous deployment failed: explicit review required')
            if dest.exists() and any(dest.iterdir()):
                raise RuntimeError(f'Unowned existing directory, refusing overwrite: {dest}')
            save(RUN/'deployment_status.json', {'stage':'downloading','model':repo,'started':started})
            print(f'DOWNLOAD {repo}@{revision} -> {dest}', flush=True)
            info = HfApi().model_info(repo, revision=revision, files_metadata=True)
            assert info.sha == revision
            snapshot_download(repo_id=repo, revision=revision, local_dir=str(dest),
                              max_workers=4, allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE','README.md'])
            hashes = {}
            for entry in info.siblings:
                p = dest / entry.rfilename
                if not p.is_file():
                    if entry.rfilename == '.gitattributes':
                        continue
                    raise RuntimeError(f'Missing official file: {entry.rfilename}')
                if entry.size is not None:
                    assert p.stat().st_size == entry.size, entry.rfilename
                hashes[entry.rfilename] = digest(p)
                if entry.lfs:
                    assert hashes[entry.rfilename] == entry.lfs.sha256, entry.rfilename
            idx = json.loads((dest/'model.safetensors.index.json').read_text())
            assert all((dest/f).exists() for f in set(idx['weight_map'].values()))
            result = dict(status='complete', repo=repo, revision=revision, path=str(dest),
                          sha256=hashes, official_lfs_verified=True,
                          elapsed_seconds=time.time()-started,
                          weight_bytes=sum(p.stat().st_size for p in dest.glob('*.safetensors')))
            save(receipt, result)
            state[key] = result
            print(f'DEPLOYMENT_COMPLETE {repo}', flush=True)
        except Exception as exc:
            state[key] = dict(status='failed', repo=repo, revision=revision, path=str(dest), error=repr(exc))
            if not receipt.exists():
                save(receipt, state[key])
            print(f'DEPLOYMENT_FAILED {repo}: {exc!r}', flush=True)
    save(RUN/'deployment_status.json', {'stage':'finished','models':state})

if __name__ == '__main__':
    main()
