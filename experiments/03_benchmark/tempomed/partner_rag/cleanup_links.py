#!/usr/bin/env python3
"""等当前批次完全退出后，只改路径读取并删除四个TempoMed外层软链接。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path

ALIASES = ['tempomed_guideline_bioc', 'tempomed_hf', 'tempomed_source_probe', 'tempomed_traj']
BASE = 'experiments/03_benchmark/'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replacements(root=ROOT):
    edits = {}
    def edit(relative, pairs):
        path = root / relative
        before = path.read_text(encoding='utf-8')
        after = before
        for old, new in pairs:
            if after.count(old) != 1:
                raise ValueError('路径补丁不是唯一匹配：' + relative)
            after = after.replace(old, new, 1)
        compile(after, str(path), 'exec')
        edits[relative] = {'before': before, 'after': after, 'sha256': digest(path)}
    edit(BASE + 'tempomed/benchmark.py', [
        ('from medical_conflict_rag.contracts import', 'from medical_conflict_rag.paths import resolve_data_path\nfrom medical_conflict_rag.contracts import'),
        ('    p = (ROOT / value).resolve()', '    p = resolve_data_path(value, ROOT)')])
    edit(BASE + 'tempomed/source_context.py', [
        ('from medical_conflict_rag.contracts import', 'from medical_conflict_rag.paths import resolve_data_path\nfrom medical_conflict_rag.contracts import'),
        ('    path = (root / value).resolve();', '    path = resolve_data_path(value, root);')])
    edit(BASE + 'tempomed/prepare_tempomed.py', [
        ('from medical_conflict_rag.contracts import', 'from medical_conflict_rag.paths import resolve_data_path\nfrom medical_conflict_rag.contracts import'),
        ("        path = (ROOT / rec['path']).resolve()", "        path = resolve_data_path(rec['path'], ROOT)"),
        ("            pmid, rawpath = rec['pmid'], ROOT / rec['path']", "            pmid, rawpath = rec['pmid'], resolve_data_path(rec['path'], ROOT)")])
    edit(BASE + 'tempomed/fetch_tempomed_documents.py', [
        ('from audit_evidence_benchmarks import ROOT, data, sequence_json',
         "from audit_evidence_benchmarks import ROOT, data, sequence_json\nsys.path.insert(0, str(ROOT / 'src'))\nfrom medical_conflict_rag.paths import resolve_data_path"),
        ("raw.relative_to(ROOT/'artifacts/data/raw/tempomed_guideline_bioc')", "raw.relative_to(ROOT/'artifacts/data/raw/tempomed/guideline_bioc')"),
        ("(ROOT/r['path']).read_bytes()", "resolve_data_path(r['path'], ROOT).read_bytes()"),
        ("probe=ROOT/'artifacts/data/raw/tempomed_source_probe/20261106_01'/f'{pmid}.json'", "probe=ROOT/'artifacts/data/raw/tempomed/source_probe/20261106_01'/f'{pmid}.json'")])
    for name, mapping in [('audit_evidence_benchmarks.py', 'PINS'), ('audit_public_benchmarks.py', 'REVISIONS')]:
        pairs = [
            ("ROOT = Path(__file__).resolve().parents[3]", "ROOT = Path(__file__).resolve().parents[3]\nsys.path.insert(0, str(ROOT / 'src'))\nfrom medical_conflict_rag.paths import resolve_data_path"),
            (f"    return ROOT / 'artifacts/data/raw' / name / {mapping}[name]",
             f"    return resolve_data_path(ROOT / 'artifacts/data/raw' / name / {mapping}[name], ROOT)")]
        if name == 'audit_evidence_benchmarks.py':
            pairs += [("p=ROOT/record['path'];assert", "p=resolve_data_path(record['path'], ROOT);assert")]
        edit(BASE + 'common/' + name, pairs)
    return edits


def run_is_finished(run):
    status = json.loads((run / 'status.json').read_text())
    if status.get('state') not in {'completed', 'failed'}:
        return False
    for pid in [status.get('pid'), *status.get('worker_pids', [])]:
        if pid:
            try:
                os.kill(pid, 0)
                return False
            except ProcessLookupError:
                pass
    return True


def apply(edits, root=ROOT):
    ledger = root / 'artifacts/data/layout.json'
    data = json.loads(ledger.read_text())
    if data.get('removed_tempomed_aliases'):
        raise ValueError('已执行过，不重复清理')
    for relative, item in edits.items():
        if digest(root / relative) != item['sha256']:
            raise ValueError('等待期间代码变化，停止：' + relative)
    aliases = [root / 'artifacts/data/raw' / name for name in ALIASES]
    links = {}
    for path in aliases:
        if not path.is_symlink() or path.resolve() != resolve_data_path(path, root):
            raise ValueError('入口不是预期软链接：' + str(path))
        links[path] = str(path.readlink())
    changed, removed = [], []
    try:
        for relative, item in edits.items():
            (root / relative).write_text(item['after'], encoding='utf-8')
            changed.append(relative)
        for path in aliases:
            path.unlink()
            removed.append(path)
        # 用原记录中的旧路径找回557份正文，保持记录和内容不变。
        catalog = root / 'artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl'
        records = [json.loads(line) for line in catalog.open() if line.strip()]
        for row in records:
            if digest(resolve_data_path(row['source_path'], root)) != row['source_sha256']:
                raise ValueError('正文位置或校验失败')
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-q'], cwd=root)
        if result.returncode:
            raise RuntimeError('CPU检查失败，撤销本次代码/入口变更')
    except BaseException:
        for path in removed:
            path.symlink_to(links[path])
        for relative in changed:
            (root / relative).write_text(edits[relative]['before'], encoding='utf-8')
        raise
    data['removed_tempomed_aliases'] = [str(p.relative_to(root)) for p in removed]
    data['path_reader_changes'] = {k: {'before_sha256': v['sha256'], 'after_sha256': digest(root / k)}
                                   for k, v in edits.items()}
    data['source_documents_checked_after_removal'] = len(records)
    data.pop('pending_alias_cleanup', None)
    ledger.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('完成：四个TempoMed外层旧链接已删；557份正文校验和CPU检查通过。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-run', type=Path)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    edits = replacements()
    if not args.apply:
        print('准备通过：6个文件仅调整路径读取；待删4个软链接，不删真实数据。')
        return
    if args.wait_for_run:
        run = args.wait_for_run.resolve()
        if not run.is_relative_to(ROOT / 'artifacts/runs'):
            raise ValueError('只等待本工程运行')
        print('CPU清理已排队；等待现有批次完全退出，不启动GPU。', flush=True)
        while not run_is_finished(run):
            time.sleep(30)
    apply(edits)


if __name__ == '__main__': main()
