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


def verify_recorded_input(value, expected, root=ROOT):
    """数据指纹必须相同；准备代码/配置只接受迁移表明确登记的路径更新。"""
    from .contracts import IdentityError
    from .data import fingerprint

    root = Path(root).resolve()
    path = resolve_data_path(value, root)
    actual = fingerprint(path)
    if actual == expected:
        return 'unchanged'
    # 历史manifest不回写；此例外绝不适用于正文、标签、索引或模型。
    relative = path.relative_to(root)
    ledger = root / 'artifacts/data/layout.json'
    if (relative.parts[0] in {'src', 'scripts', 'experiments', 'configs'}
            and path.suffix in {'.py', '.toml', '.sh'} and ledger.exists()):
        saved = json.loads(ledger.read_text(encoding='utf-8'))
        changes = [saved.get('path_reader_changes', {}),
                   saved.get('directory_alias_cleanup', {}).get('path_reader_changes', {})]
        edges = [entry[str(relative)] for entry in changes if str(relative) in entry]
        reached = {expected['sha256']}
        for _ in edges:
            reached.update(e['after_sha256'] for e in edges if e['before_sha256'] in reached)
        if actual['sha256'] in reached:
            return 'recorded_path_update'
    raise IdentityError('原始输入或未登记的准备文件改变：' + str(value))
