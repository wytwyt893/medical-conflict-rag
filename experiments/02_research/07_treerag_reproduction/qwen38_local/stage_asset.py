"""Reuse read-only weights; pin and verify only small official metadata files."""
import argparse
import json
from pathlib import Path
import urllib.request
from asset import identity, official_match


def stage(original, metadata, target, receipt, *, resume=False):
    original, target = Path(original).resolve(), Path(target).resolve()
    official = json.loads(Path(metadata).read_text())
    if official['id'] != 'Qwen/Qwen3.8-27B' or len(official['sha']) != 40:
        raise ValueError('Expected pinned official model')
    target.mkdir(parents=True, exist_ok=resume)
    records = []
    for row in official['siblings']:
        name = row['rfilename']
        if Path(name).name != name: raise ValueError('Unexpected nested model file')
        source, dest = original / name, target / name
        if name.endswith('.safetensors'):
            if source.stat().st_size != row['size']: raise ValueError('Original weight size mismatch')
            if dest.exists():
                if not resume or not dest.is_symlink() or dest.resolve() != source:
                    raise ValueError('Existing weight reference has another identity')
            else: dest.symlink_to(source)
            records.append({'file': name, 'action': 'read_only_weight_reference', 'source': str(source)})
            continue
        actual = identity(source) if source.exists() else None
        matches = actual is not None and official_match(actual, row)
        if dest.exists():
            if not resume or not official_match(identity(dest), row):
                raise ValueError('Existing staged metadata differs; never overwrite')
            action = 'verified_existing_staged_file'
        elif matches:
            dest.write_bytes(source.read_bytes())
            action = 'copied_matching_small_file'
        else:
            url = f'https://huggingface.co/Qwen/Qwen3.8-27B/resolve/{official["sha"]}/{name}'
            with urllib.request.urlopen(url, timeout=45) as response: raw = response.read(32 * 1024 * 1024 + 1)
            if len(raw) != row['size']: raise ValueError('Official metadata size mismatch: ' + name)
            dest.write_bytes(raw)
            action = 'downloaded_pinned_small_file'
        checked = identity(dest)
        if not official_match(checked, row):
            raise ValueError('Pinned small file hash mismatch: ' + name)
        records.append({'file': name, 'action': action, 'original_identity': actual, 'identity': checked})
        print(action, name, checked['bytes'], flush=True)
    result = {'repo': official['id'], 'revision': official['sha'], 'source': str(original),
        'target': str(target), 'records': records, 'original_modified': False,
        'weight_download_bytes': 0, 'gpu_used': False, 'model_loaded': False}
    with Path(receipt).open('x') as stream: json.dump(result, stream, indent=2)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--resume-staging', action='store_true')
    a = p.parse_args(); stage(a.source, a.metadata, a.target, a.receipt, resume=a.resume_staging)
