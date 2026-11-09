#!/usr/bin/env python3
"""来源信息固定输入对照：CPU预览；逐批批准后才可重放Qwen，不继续QA循环。"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path
from medical_conflict_rag.contracts import Candidate, IdentityError, OutputFormatError, SourceRef
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.generation import GenerationConfig

SPEC = importlib.util.spec_from_file_location('source_context_shared', Path(__file__).with_name('throughput.py'))
SHARED = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(SHARED)
DEFAULT_CONFIG = 'experiments/03_benchmark/tempomed/source_context.toml'
FIELDS = {'extractor': 'SENTENCES', 'judge': 'CONTEXT', 'reasoner': 'EVIDENCE'}


def local(value, root=ROOT):
    path = resolve_data_path(value, root); path.relative_to(root.resolve())
    return path


class SourceCatalog:
    """只从指纹匹配的BioC原文取标题/年份，不把标题年份猜成指南版本。"""
    def __init__(self, documents, *, root=ROOT, files=None):
        self.root, self.files, self.cache = root, dict(files or {}), {}
        self.documents = {}
        for row in documents:
            key = row['document_id']
            if key in self.documents or not re.fullmatch(r'pubmed:\d+', key):
                raise IdentityError('来源ID重复或不是PMID')
            self.documents[key] = row

    def metadata(self, document_id):
        if document_id not in self.documents: raise IdentityError('缺少原文来源：' + document_id)
        if document_id not in self.cache:
            row = self.documents[document_id]; path = local(row['source_path'], self.root)
            path.relative_to((self.root / 'artifacts/data/raw').resolve())
            identity = fingerprint(path)
            if identity['sha256'] != row['source_sha256']: raise IdentityError('BioC原文指纹变化')
            payload = json.loads(path.read_text())
            if len(payload) != 1 or len(payload[0]['documents']) != 1:
                raise IdentityError('BioC文档身份不唯一')
            passages = payload[0]['documents'][0]['passages']
            pmids = {str(p['infons']['article-id_pmid']) for p in passages if 'article-id_pmid' in p.get('infons', {})}
            if pmids and pmids != {document_id.split(':')[1]}: raise IdentityError('原文PMID不匹配')
            title, year = passages[0]['text'], passages[0].get('infons', {}).get('year')
            years = sorted(set(re.findall(r'\b(?:19|20)\d{2}\b', title)))
            if (title != row['title'] or year != row['publication_year_as_released']
                    or years != row['guideline_year_title_candidates']):
                raise IdentityError('来源表与原文标题/年份不一致')
            self.cache[document_id] = {
                'document_id': document_id, 'title': title, 'publication_year_as_released': year,
                'year_mentions_in_title': years, 'confirmed_guideline_version': None,
                'effective_date': None, 'version_relationship': None}
            self.files[str(path.relative_to(self.root))] = identity
        return copy.deepcopy(self.cache[document_id])

    def verify(self):
        for rel, value in self.files.items():
            if fingerprint(local(rel, self.root)) != value: raise IdentityError('准备期间来源变化：' + rel)


def add_source_context(messages, role, candidates, catalog):
    """仅添加SOURCE_METADATA；原问题、原句、顺序、引用、Gap及system逐字保留。"""
    if role not in FIELDS or [m['role'] for m in messages] != ['system', 'user']:
        raise IdentityError('只接受三种Qwen职责的原始双消息输入')
    result = copy.deepcopy(messages); user = json.loads(result[1]['content'])
    if 'SOURCE_METADATA' in user: raise IdentityError('来源字段不能重复添加')
    documents, sources = {}, {}
    for item in user[FIELDS[role]]:
        key = item['candidate_id']
        if key not in candidates: raise IdentityError('句子/证据没有对应历史候选')
        candidate = candidates[key]
        if item['text'] not in candidate.text: raise IdentityError('句子/证据不是对应候选原文')
        if item.get('document_id', candidate.source.document_id) != candidate.source.document_id:
            raise IdentityError('输入证据的来源身份不一致')
        doc_id = candidate.source.document_id
        documents.setdefault(doc_id, catalog.metadata(doc_id))
        sources.setdefault(key, {'candidate_id': key, 'document_id': doc_id,
                                 'section_path': list(candidate.source.section_path)})
    user['SOURCE_METADATA'] = {'documents': list(documents.values()), 'candidate_sources': list(sources.values())}
    result[1]['content'] = json.dumps(user, ensure_ascii=False)
    return result


class SourceContextBackend:
    """冻结版复用同一来源格式；真实后端保存增加字段后的完整消息。"""
    def __init__(self, backend, candidates, catalog):
        self.backend, self.candidates, self.catalog = backend, candidates, catalog
        self.last_messages = {}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def generate(self, messages, *, role, config):
        if role not in FIELDS:
            raise IdentityError('来源包装器只用于Qwen的提取、判断和回答')
        actual = add_source_context(messages, role, self.candidates, self.catalog)
        self.last_messages[role] = copy.deepcopy(actual)
        return self.backend.generate(actual, role=role, config=config)


def prepare(cfg):
    """3题×3职责×原输入/加来源=18调用；只看固定轮次，不读标签或配对PMID。"""
    if (cfg['purpose'] != 'fixed_source_context' or cfg['question_indices'] != [5, 6, 7]
            or cfg['physical_gpu'] != 0 or cfg['generation_batch_size'] != 1
            or cfg['compute_dtype'] != 'bfloat16' or cfg['extractor_turn'] != 2
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('本对照固定3题、第二轮提取/末轮判断/最终回答、GPU0/BF16/batch1；不训练或重试')
    source = local(cfg['source_run']); source.relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed')
    manifest = json.loads((source / 'manifest.json').read_text())
    worker = source / 'full_gap_v1'
    if (json.loads((source / 'status.json').read_text())['state'] != 'completed'
            or json.loads((worker / 'status.json').read_text())['questions_completed'] != 10
            or manifest['config'].get('extractor_gap_mode') != 'full_gap_v1'):
        raise IdentityError('参考必须是已完成的提取器完整Gap第四组')
    files = {str(p.relative_to(ROOT)): fingerprint(p) for p in
             (source / 'manifest.json', source / 'status.json', worker / 'manifest.json',
              worker / 'status.json', worker / 'model_calls.jsonl', worker / 'traces.jsonl')}
    base = local(cfg['source_catalog']); docfile = base / 'sources/documents.jsonl'
    source_manifest = base / 'manifest.json'; old = json.loads(source_manifest.read_text())
    if fingerprint(docfile) != old['outputs']['sources/documents.jsonl']:
        raise IdentityError('原始来源表变化')
    files.update({str(p.relative_to(ROOT)): fingerprint(p) for p in (docfile, source_manifest)})
    catalog = SourceCatalog(read_rows(docfile), files=files)
    traces, calls = read_rows(worker / 'traces.jsonl'), read_rows(worker / 'model_calls.jsonl')
    requests, budgets = [], {}
    for idx in cfg['question_indices']:
        ids = [qid for qid in manifest['question_ids'] if f':idx:{idx}:view:original' in qid]
        if len(ids) != 1: raise IdentityError('问题ID不唯一')
        qid = ids[0]; history = {}; turns = [t for t in traces if t['question_id'] == qid]
        if [t['turn'] for t in turns] != list(range(1, len(turns) + 1)):
            raise IdentityError('历史轮次不连续')
        for role in FIELDS:
            target = cfg['extractor_turn'] if role == 'extractor' else turns[-1]['turn']
            available = [t for t in turns if t['turn'] <= target]
            history.clear()
            for trace in available:
                for hit in trace['retrieval_hits']:
                    data = copy.deepcopy(hit['candidate']); data['source']['section_path'] = tuple(data['source']['section_path'])
                    data['source'] = SourceRef(**data['source']); candidate = Candidate(**data)
                    if candidate.candidate_id in history and history[candidate.candidate_id] != candidate:
                        raise IdentityError('历史候选身份变化')
                    history[candidate.candidate_id] = candidate
            matched = [c for c in calls if c['question_id'] == qid and c['role'] == role]
            position = target - 1 if role != 'reasoner' else 0
            if len(matched) != (len(turns) if role != 'reasoner' else 1):
                raise IdentityError('真实调用与记录轮次不对应')
            original = matched[position]
            if (original['raw'] is None or original['raw']['finish_reason'] != 'stop'
                    or original['do_sample'] is not False or original['asset_id'] != 'qwen3_4b_instruct_2507'
                    or original['raw'] != available[-1][role + '_raw']):
                raise IdentityError('参考不是同一轮已完成的Qwen调用')
            if role == 'extractor' and original['messages'] != available[-1]['extractor_messages']:
                raise IdentityError('提取器实际消息与Trace不一致')
            budget = GenerationConfig(**original['config'])
            expected = GenerationConfig(16384, 20480, 1024) if role == 'reasoner' else GenerationConfig(32768, 36864, 1024)
            if budget != expected: raise IdentityError('不能改变原角色输入/输出预算')
            budgets[role] = budget
            control = copy.deepcopy(original)
            control.update(source_log=str((worker / 'model_calls.jsonl').relative_to(ROOT)),
                           source_turn=target, arm='original')
            changed = copy.deepcopy(control)
            changed.update(messages=add_source_context(control['messages'], role, history, catalog),
                           arm='source_context', prompt_sha256=None, input_tokens=None)
            requests.extend([control, changed])
    catalog.verify()
    digest = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if cfg.get('requests_sha256') and cfg['requests_sha256'] != digest:
        raise IdentityError('固定消息变化，需要重新检查')
    return requests, catalog.files, json.loads((worker / 'manifest.json').read_text()), budgets, digest


def preview(cfg, measure_tokens=False):
    requests, files, _, budgets, digest = prepare(cfg)
    tokenizer = None
    if measure_tokens:
        from transformers import AutoTokenizer
        paths = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        tokenizer = AutoTokenizer.from_pretrained(str(local(paths['models']['qwen3_4b_instruct_2507'])),
            local_files_only=True, trust_remote_code=False)
    print('idx | role | turn | documents | input tokens original -> source')
    for control, changed in zip(requests[::2], requests[1::2]):
        user = json.loads(changed['messages'][1]['content'])
        counts = [r['input_tokens'] for r in (control, changed)]
        if tokenizer is not None:
            for i, request in enumerate((control, changed)):
                prompt = tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True)
                count = len(tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids'])
                if i == 0 and (count != request['input_tokens'] or hashlib.sha256(prompt.encode()).hexdigest() != request['prompt_sha256']):
                    raise IdentityError('历史分词/模板身份不一致')
                if count > budgets[request['role']].input_limit: raise OutputFormatError('加来源后超长，暂不运行')
                counts[i] = count
        idx = control['question_id'].split(':idx:')[1].split(':')[0]
        print(f"{idx} | {control['role']} | {control['source_turn']} | {len(user['SOURCE_METADATA']['documents'])} | {counts[0]} -> {counts[1]}")
    for rel, identity in files.items():
        if fingerprint(local(rel)) != identity: raise IdentityError('预览期间原始文件变化')
    print('requests_sha256=' + digest)
    print('18次固定调用已准备；未读标准答案/评测配对、加载模型权重或访问GPU；未创建结果文件。')
    return digest


def replay_requests(requests, model, budgets, stream, cuda, progress):
    """复用原生成器；普通格式问题继续，设备/身份/写盘错误直接向上停止。"""
    reviews = 0
    for number, request in enumerate(requests, 1):
        if request['arm'] == 'original':
            prompt = model.tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True)
            count = len(model.tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids'])
            if (count != request['input_tokens'] or hashlib.sha256(prompt.encode()).hexdigest() != request['prompt_sha256']):
                raise IdentityError('原样对照的模板或分词身份变化')
        def sink(row):
            nonlocal reviews
            view = SHARED.output_view(request['role'], SHARED.RawOutput(**row['raw']), request['messages']) if row['raw'] else {'valid': False}
            drift = request['arm'] == 'original' and row.get('output_token_ids') != request['output_token_ids']
            reviews += not view['valid'] or drift
            row.update(question_id=request['question_id'], arm=request['arm'],
                source_log=request['source_log'], source_call=request['call'], source_turn=request['source_turn'],
                view=view, historical_control_drift=drift, peak_reserved_bytes=cuda.max_memory_reserved(0))
            SHARED.append(stream, row)
        model.call_sink = sink
        cuda.reset_peak_memory_stats()
        try: model.generate(request['messages'], role=request['role'], config=budgets[request['role']])
        except OutputFormatError: pass
        progress(number, reviews)
    return reviews


def run(config, run_dir):
    """只重放18次固定Qwen输入；原样对照不一致时标记，不继续整题或自动重试。"""
    cfg_path = local(config); cfg = tomllib.loads(cfg_path.read_text())
    SHARED.smoke.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if not cfg.get('requests_sha256'): raise ValueError('先完成CPU输入检查并固定消息指纹')
    requests, files, reference, budgets, digest = prepare(cfg)
    folder = local(run_dir); folder.relative_to(ROOT / 'artifacts/runs/03_benchmark/tempomed')
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (folder / 'status.json').exists(): raise FileExistsError('已有记录，不自动重启')
    import os
    state = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(),
             'started_at': datetime.now(timezone.utc).isoformat(), 'calls_completed': 0,
             'calls_total': len(requests), 'training': False, 'automatic_retry': False}
    write = lambda: SHARED.write_json(folder / 'status.json', state)
    write()
    try:
        paths = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        key = 'qwen3_4b_instruct_2507'
        if paths['models'][key] != reference['models'][key]: raise IdentityError('Qwen路径变化')
        qwen_path, _, _, _ = SHARED.smoke.verify_assets(paths, assets)
        probe = SHARED.smoke.probe_gpu(cfg['physical_gpu'])
        code = list(dict.fromkeys([Path(__file__).resolve(), Path(SHARED.__file__),
            Path(SHARED.smoke.__file__), SHARED.smoke.SHARED_PATH, cfg_path,
            ROOT / 'configs/assets.toml', *sorted((ROOT / 'src/medical_conflict_rag').glob('*.py'))]))
        hashes = {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code}
        SHARED.write_json(folder / 'manifest.json', {'mode': 'fixed_source_context', 'config': cfg,
            'requests_sha256': digest, 'source_files': files, 'source_sha256': hashes,
            'initial_gpu_probe': probe, 'models': {key: reference['models'][key]},
            'selection': 'idx5/6/7 are inspected diagnostic cases, not a representative test split',
            'end_to_end_qa': False, 'raw_labels_visible_to_models': False, 'new_accuracy': None})
        with tarfile.open(folder / 'source_snapshot.tar.gz', 'x:gz') as archive:
            for p in code: archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        state['stage'] = 'load_qwen'; write()
        from medical_conflict_rag.generation import TransformersChatBackend
        import torch
        torch.set_num_threads(4)
        model = TransformersChatBackend.from_local(qwen_path, asset_id=key, model_type='qwen3',
            device='cuda:0', compute_dtype=cfg['compute_dtype'], call_sink=lambda _: None)
        with (folder / 'model_calls.jsonl').open('x') as stream:
            def progress(number, reviews):
                state.update(stage='fixed_call_replay', calls_completed=number, needs_review=reviews); write()
                print(f"[source-context] {number}/18 {requests[number-1]['role']} {requests[number-1]['arm']}", flush=True)
            reviews = replay_requests(requests, model, budgets, stream, torch.cuda, progress)
        for rel, value in files.items():
            if fingerprint(local(rel)) != value: raise IdentityError('原始输入在运行期间变化')
        for rel, value in hashes.items():
            if fingerprint(local(rel))['sha256'] != value: raise IdentityError('脚本/配置在运行期间变化')
        state.update(state='completed_needs_review' if reviews else 'completed', stage='finished')
        print(f'18次固定调用结束，待检查项={reviews}；不生成新QA准确率。', flush=True)
    except BaseException as exc:
        (folder / 'STOP').touch()
        state.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        state['finished_at'] = datetime.now(timezone.utc).isoformat(); write(); lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--measure-tokens', action='store_true', help='仅加载本地分词器，不加载权重')
    parser.add_argument('--run-dir', help='固定调用重放；运行前检查本批GPU批准')
    args = parser.parse_args()
    if args.run_dir: run(args.config, args.run_dir)
    else: preview(tomllib.loads(local(args.config).read_text()), args.measure_tokens)
