"""旧数据路径→归类后路径；不改写原始记录，也不创建目录链接。"""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=8)
def _moves(path, mtime_ns, size):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    moves = data['file_moves']
    for old, new in moves.items():
        if any(not value.startswith('artifacts/data/') or '..' in Path(value).parts
               for value in (old, new)):
            raise ValueError('数据迁移表含越界路径')
    return tuple(sorted(moves.items(), key=lambda item: -len(item[0])))


def resolve_data_path(value, root=ROOT):
    root = Path(root).resolve()
    path = Path(os.path.abspath(root / value))
    ledger = root / 'artifacts/data/layout.json'
    if path.is_relative_to(root / 'artifacts/data') and ledger.exists():
        info = ledger.stat()
        relative = str(path.relative_to(root))
        for old, new in _moves(str(ledger), info.st_mtime_ns, info.st_size):
            if relative == old or relative.startswith(old + '/'):
                path = root / (new + relative[len(old):])
                break
    return path.resolve()
