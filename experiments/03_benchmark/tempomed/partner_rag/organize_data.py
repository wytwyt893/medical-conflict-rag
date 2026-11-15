#!/usr/bin/env python3
"""按数据集归类；只移动文件、保留字节，不改写原数据或实验记录。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LEDGER = 'artifacts/data/layout.json'
REVISION = '74b6f2246dd44df0612e3e1b24d56f6837d6428c'
MOVES = {
    f'raw/tempomed/{REVISION}': f'raw/tempomed/github/{REVISION}',
    'raw/tempomed_guideline_bioc': 'raw/tempomed/guideline_bioc',
    'raw/tempomed_hf': 'raw/tempomed/hf',
    'raw/tempomed_source_probe': 'raw/tempomed/source_probe',
    'raw/tempomed_traj': 'raw/tempomed/traj',
    'raw/medevidence_hf': 'raw/medevidence/hf',
    **{f'raw/{name}': f'raw/暂时不用/{name}' for name in [
        'ascobench', 'conflictmedqa', 'guidelinecoordination', 'medkit',
        'sciconbench', 'triagebench']},
    'raw/ascobench_sources': 'raw/暂时不用/ascobench/sources',
    'raw/medkit_anonymous': 'raw/暂时不用/medkit/anonymous',
    'raw/medkit_sources': 'raw/暂时不用/medkit/sources',
    'raw/guideline_candidates': 'raw/暂时不用/guidelines/candidates',
    **{f'derived/tempomed_{old}': f'derived/tempomed/{new}' for old, new in [
        ('context_candidate_v1', 'context_v1'), ('context_candidate_v2', 'context_v2'),
        ('preparation_candidate_v1', 'preparation_v1'),
        ('preparation_candidate_v2', 'preparation_v2'), ('mcq_v1', 'mcq_v1')]},
    **{f'derived/{dataset}_{old}': f'derived/{dataset}/{new}'
       for dataset in ['medevidence', 'healthcontradict']
       for old, new in [('preparation_candidate_v1', 'preparation_v1'),
                        ('retrieved_v1', 'retrieved_v1')]},
    'derived/conflictmedqa_interface_candidates_v1': 'derived/暂时不用/conflictmedqa/interfaces_v1',
    'derived/hhs_guideline_inventory_v1': 'derived/暂时不用/guidelines/hhs_inventory_v1',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def remove_aliases(root=ROOT, apply=False):
    """仅删迁移表登记的旧目录入口；保留真实目录和共享corpus文件链接。"""
    ledger = root / LEDGER
    original = ledger.read_text(encoding='utf-8')
    saved = json.loads(original)
    aliases = []
    for old, new in saved['file_moves'].items():
        path, target = root / old, root / new
        if not path.is_symlink():
            continue
        if not target.is_dir() or path.resolve() != target.resolve():
            raise ValueError('旧入口指向与迁移表不一致，停止：' + old)
        target.resolve().relative_to((root / 'artifacts/data').resolve())
        aliases.append({'path': old, 'target': str(path.readlink()), 'canonical': new})
    if not apply or not aliases:
        return aliases
    removed = []
    try:
        for item in aliases:
            (root / item['path']).unlink()
            removed.append(item)
        organize(root)  # 原699文件指纹和三份共享corpus链接必须仍然正确。
        saved['removed_directory_aliases'] = [*saved.get('removed_directory_aliases', []), *aliases]
        temporary = ledger.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(ledger)
    except BaseException:
        for item in removed:
            (root / item['path']).symlink_to(item['target'], target_is_directory=True)
        raise
    return aliases


def organize(root=ROOT, apply=False):
    base = root / 'artifacts/data'
    ledger = root / LEDGER
    if ledger.exists():
        saved = json.loads(ledger.read_text(encoding='utf-8'))
        for original, expected in saved['files'].items():
            if digest(root / saved['relocated_files'][original]) != expected:
                raise ValueError('整理后的文件发生变化：' + original)
        for item in saved['link_changes']:
            path = root / item['path']
            if not path.is_file() or str(path.readlink()) != item['after']:
                raise ValueError('整理后的文件链接无效：' + item['path'])
        return saved
    moves = {'artifacts/data/' + a: 'artifacts/data/' + b for a, b in MOVES.items()}
    for old, new in moves.items():
        if not (root / old).is_dir() or (root / old).is_symlink():
            raise ValueError('原目录不存在或已是链接：' + old)
        if (root / new).exists():
            raise FileExistsError(new)
    if not apply:
        return {'file_moves': moves, 'applied': False}
    before, relocated, link_changes, planned_links = {}, {}, [], []
    def translate(value):
        for old, new in sorted(moves.items(), key=lambda item: -len(item[0])):
            if value == old or value.startswith(old + '/'):
                return new + value[len(old):]
        return value
    for old, new in moves.items():
        for file in (root / old).rglob('*'):
            if file.is_symlink():
                if not file.is_file():
                    raise ValueError('不支持目录链接或已损坏链接：' + str(file))
                original = str(file.relative_to(root))
                target = Path(os.path.normpath(file.parent / file.readlink()))
                target = str(target.relative_to(root))
                destination = root / translate(original)
                planned_links.append({'path': str(destination.relative_to(root)),
                    'before': str(file.readlink()),
                    'after': os.path.relpath(root / translate(target), destination.parent),
                    'fingerprint': digest(file)})
            elif file.is_file():
                key = str(file.relative_to(root))
                before[key] = digest(file)
                relocated[key] = new + '/' + str(file.relative_to(root / old))
    completed = []
    try:
        for old, new in moves.items():
            source, target = root / old, root / new
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            completed.append((old, new))
            # 当前三套数据保留直接入口；暂不用的旧路径由迁移表定位。
            if '/暂时不用/' not in new:
                source.symlink_to(os.path.relpath(target, source.parent), target_is_directory=True)
        for item in planned_links:
            link = root / item['path']
            link.unlink()
            link.symlink_to(item['after'])
            link_changes.append(item)
            if digest(link) != item['fingerprint']:
                raise ValueError('链接指向的原文内容不同：' + item['path'])
        for old, expected in before.items():
            if digest(root / relocated[old]) != expected:
                raise ValueError('移动前后内容不同：' + old)
        for old, new in moves.items():
            if '/暂时不用/' not in new and not (root / old).is_dir():
                raise ValueError('旧路径链接无效：' + old)
    except BaseException:
        for item in reversed(link_changes):
            path = root / item['path']
            path.unlink()
            path.symlink_to(item['before'])
        for old, new in reversed(completed):
            if (root / old).is_symlink():
                (root / old).unlink()
            (root / new).rename(root / old)
        raise
    result = {'schema': 'data_layout_v1', 'file_moves': moves, 'run_moves': {},
              'files': before, 'relocated_files': relocated, 'link_changes': link_changes,
              'files_checked': len(before), 'bytes_checked': sum(x['bytes'] for x in before.values()),
              'raw_content_changed': False, 'deleted_files': [], 'applied': True,
              'instruction': '2026-11-08最新要求：不用的数据集中到暂时不用，先保留。'}
    ledger.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='实际移动；不带参数仅显示计划')
    parser.add_argument('--remove-aliases', action='store_true', help='仅清理已经迁移的冗余目录链接')
    args = parser.parse_args()
    if args.remove_aliases:
        aliases = remove_aliases(apply=args.apply)
        for item in aliases: print(item['path'], '→', item['canonical'])
        print('已删除' if args.apply else '待删除', len(aliases), '个旧目录入口；真实文件和共享corpus链接保留。')
    else:
        result = organize(apply=args.apply)
        print('已整理并检查' if result['applied'] else '待整理', len(result['file_moves']), '个目录；未删除数据。')
