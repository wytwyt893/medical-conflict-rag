"""Read-only official Qwen3.8 asset validation; never loads tensors or touches CUDA."""
from __future__ import annotations
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

REPO = 'Qwen/Qwen3.8-27B'
CRITICAL = {'config.json', 'generation_config.json', 'model.safetensors.index.json',
    'tokenizer_config.json', 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.jinja'}


def identity(path):
    sha, blob = hashlib.sha256(), hashlib.sha1()
    size = path.stat().st_size
    blob.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024): sha.update(block); blob.update(block)
    return {'bytes': size, 'sha256': sha.hexdigest(), 'git_blob_sha1': blob.hexdigest()}


def headers(path):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8: raise ValueError('Incomplete safetensors header')
        length = struct.unpack('<Q', prefix)[0]
        if not 0 < length <= 16 * 1024 * 1024: raise ValueError('Unsafe tensor header size')
        raw = stream.read(length)
        if len(raw) != length: raise ValueError('Truncated tensor header')
    return json.loads(raw), path.stat().st_size - 8 - length


def official_match(actual, row):
    expected = row.get('lfs', {}).get('sha256')
    matches = actual['sha256'] == expected if expected else actual['git_blob_sha1'] == row['blobId']
    return matches and (row.get('size') is None or actual['bytes'] == row['size'])


def validate(source, official_file, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    official = json.loads(Path(official_file).read_text())
    if official.get('id') != REPO or len(official.get('sha', '')) != 40:
        raise ValueError('Pinned official Qwen3.8 metadata required')
    files = {r['rfilename']: r for r in official['siblings']}
    config = json.loads((source / 'config.json').read_text())
    if (config['model_type'] != 'qwen3_5' or config['architectures'] != ['Qwen3_5ForConditionalGeneration']
            or config['text_config']['hidden_size'] != 5120 or config['text_config']['num_hidden_layers'] != 64
            or config['text_config']['dtype'] != 'bfloat16' or config.get('quantization_config')):
        raise ValueError('Expected full BF16 Qwen3.8 architecture, not a quantized substitute')
    index = json.loads((source / 'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    if len(shards) != 18 or any(name not in files for name in CRITICAL | set(shards)):
        raise ValueError('Official inference file set incomplete')
    checked, warnings, tensors, dtypes = {}, [], {}, Counter()
    required = CRITICAL | set(shards)
    for name in sorted(required | {'LICENSE', 'README.md'}):
        path = source / name
        if not path.is_file() or name not in files: raise ValueError('Missing original asset: ' + name)
        row, actual = files[name], identity(path)
        valid = official_match(actual, row)
        checked[name] = {**actual, 'official_match': valid}
        if not valid:
            if name in required or name == 'LICENSE': raise ValueError('Official asset differs: ' + name)
            warnings.append({'file': name, 'reason': 'non-inference model card changed upstream; local bytes preserved'})
        if name in shards:
            header, data_bytes = headers(path)
            for key, tensor in header.items():
                if key == '__metadata__': continue
                if key in tensors or index['weight_map'].get(key) != name:
                    raise ValueError('Tensor identity/index mismatch')
                start, end = tensor['data_offsets']
                if not 0 <= start <= end <= data_bytes: raise ValueError('Tensor offset outside original shard')
                tensors[key] = {'shard': name, 'shape': tensor['shape'], 'dtype': tensor['dtype']}
                dtypes[tensor['dtype']] += 1
            print(f'VERIFIED {name} {actual["bytes"]} bytes', flush=True)
    if set(tensors) != set(index['weight_map']): raise ValueError('Tensor names missing from actual shards')
    result = {'status': 'full_cpu_verified', 'repo': REPO, 'revision': official['sha'],
        'source_directory': str(source), 'files': checked, 'warnings': warnings,
        'tensor_count': len(tensors), 'tensor_dtypes': dict(dtypes), 'shards': len(shards),
        'weight_bytes': sum(checked[name]['bytes'] for name in shards),
        'max_position_embeddings': config['text_config']['max_position_embeddings'],
        'architecture': config['architectures'][0], 'model_type': config['model_type'],
        'metadata': identity(Path(official_file)), 'gpu_used': False, 'model_loaded': False,
        'weights_downloaded': False, 'source_files_modified': False,
        'elapsed_cpu_seconds': time.monotonic() - started}
    with (output / 'asset_identity.json').open('x') as stream: json.dump(result, stream, ensure_ascii=False, indent=2)
    with (output / 'tensor_headers.json').open('x') as stream: json.dump(tensors, stream, indent=2)
    print('COMPLETE: official inference files and tensor headers verified; no GPU/model load', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--official-metadata', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    validate(args.source, args.official_metadata, args.output)
