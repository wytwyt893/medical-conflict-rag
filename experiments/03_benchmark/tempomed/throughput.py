#!/usr/bin/env python3
"""固定输入检查：吞吐、32K长度，或同题两组证据对照。

重用已保存的真实消息，三模型驻留；不重跑QA循环、不读标签。
保留原始输出和显存/耗时；普通格式问题在压力模式中留存后继续，关键错误停止。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_smoke as smoke
from medical_conflict_rag.adapters import parse_response, parse_verdict
from medical_conflict_rag.contracts import IdentityError, OutputFormatError, RawOutput
from medical_conflict_rag.data import fingerprint, read_rows
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend, generation_configs
from medical_conflict_rag.retrieval import BgeM3Encoder

ROLES = ('setr', 'extractor', 'judge', 'reasoner')
write_json = smoke.write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    stream.flush()  # I/O错误直接传播。


def select_requests(rows, count=8):
    """每角色按原记录顺序取不同问题的首次调用；完全不看答案标签。"""
    selected = {}
    for role in ROLES:
        unique = {}
        for row in rows:
            if row['role'] == role:
                unique.setdefault(row['question_id'], row)
        values = list(unique.values())[:count]
        if len(values) != count:
            raise IdentityError('固定输入不足，不能重复凑数')
        for row in values:
            if ([m['role'] for m in row['messages']] != ['system', 'user']
                    or row['do_sample'] is not False or row['raw'] is None):
                raise IdentityError('源调用不是已完成的greedy双消息输入')
        selected[role] = values
    if len({tuple(r['question_id'] for r in selected[role]) for role in ROLES}) != 1:
        raise IdentityError('各角色的固定问题名单不一致')
    return selected


def select_stress_requests(rows, controls_per_role=2):
    """所有提取器/Judge输入超长调用＋各角色最长正常调用；不按答案正确与否选题。"""
    if type(controls_per_role) is not int or controls_per_role < 1:
        raise ValueError('每角色至少保留一个正常对照')
    keys = [(r['source_log'], r['asset_id'], r['call']) for r in rows]
    if len(keys) != len(set(keys)):
        raise IdentityError('源调用重复')
    overflow, controls = [], []
    order = lambda r: (-r['input_tokens'], r['source_log'], r['asset_id'], r['call'])
    for row in rows:
        if row['role'] in ('extractor', 'judge') and row['input_tokens'] > row['config']['input_limit']:
            if row['raw'] is not None or row.get('error_type') != 'OutputFormatError':
                raise IdentityError('输入超长调用的原始状态不一致')
            overflow.append(dict(row, stress_group='historical_input_overflow'))
    for role in ROLES:
        normal = sorted((r for r in rows if r['role'] == role and r['raw'] is not None
            and r['raw']['finish_reason'] == 'stop' and r['input_tokens'] <= r['config']['input_limit']), key=order)
        if len(normal) < controls_per_role:
            raise IdentityError('正常对照调用不足，不能重复凑数')
        controls.extend(dict(r, stress_group='longest_completed_control') for r in normal[:controls_per_role])
    return sorted(overflow, key=order) + controls


def stress_sources(source_run):
    """只读最终721题所采用的调用；旧批次只取明确复用的题，排除未完成的旧轮次。"""
    source = smoke.task.local(source_run, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    manifest = json.loads((source / 'manifest.json').read_text())
    status = json.loads((source / 'status.json').read_text())
    predictions = read_rows(source / 'predictions.jsonl')
    ids = {r['question_id'] for r in predictions}
    if (status['state'] != 'completed' or len(predictions) != 721 or len(ids) != 721
            or [r['question_id'] for r in predictions] != manifest['question_ids']):
        raise IdentityError('必须使用完整、无重复且顺序一致的721题结果')
    reused = set(manifest['reused_question_ids'])
    if not reused <= ids:
        raise IdentityError('旧批次复用题号不属于最终题单')
    old = smoke.task.local(manifest['resume']['source_run'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
    files = {str((source / n).relative_to(ROOT)): fingerprint(source / n)
             for n in ('manifest.json', 'status.json', 'predictions.jsonl')}
    rows = []
    for path, allowed in ((old, reused), (source, ids - reused)):
        for gpu in manifest['config']['physical_gpus']:
            log = path / f'gpu{gpu}/model_calls.jsonl'
            rel = str(log.relative_to(ROOT))
            files[rel] = fingerprint(log)
            if path == old and files[rel] != manifest['resume']['files'][rel]:
                raise IdentityError('复用的原始调用记录已经变化')
            rows.extend(dict(r, source_log=rel) for r in read_rows(log) if r['question_id'] in allowed)
    return rows, files, manifest


def check_stress_config(cfg):
    if (cfg['purpose'] != 'fixed_request_input_budget_stress' or cfg['physical_gpu'] != 0
            or cfg['generation_batch_size'] != 1 or cfg['controls_per_role'] != 2
            or cfg['compute_dtype'] != 'bfloat16' or cfg['runtime']['training']
            or cfg['runtime']['automatic_retry'] or cfg['resident_models'] !=
            ['bge_m3', 'setr_round3_epoch1', 'qwen3_4b_instruct_2507']):
        raise ValueError('压力测试固定单卡/batch1/BF16/三模型驻留/每角色两个对照，不训练或重试')
    budgets = generation_configs(cfg['generation'])
    expected = {role: GenerationConfig(32768, 36864, 1024) if role in ('extractor', 'judge')
                else GenerationConfig(16384, 20480, 4096 if role == 'setr' else 1024) for role in ROLES}
    if budgets != expected:
        raise ValueError('本批只放宽Extractor/Judge输入至32K，总上下文36K，其他预算不变')
    return budgets


def prepare_stress(cfg):
    budgets = check_stress_config(cfg)
    rows, files, manifest = stress_sources(cfg['source_run'])
    requests = select_stress_requests(rows, cfg['controls_per_role'])
    digest = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if digest != cfg['requests_sha256'] or len(requests) != cfg['request_count']:
        raise IdentityError('压力测试名单或原始输入变化，需要重新检查并申请')
    if any(r['input_tokens'] > budgets[r['role']].input_limit for r in requests):
        raise ValueError('32K仍容纳不了所选输入，不截断或换题')
    for row in requests:
        old = manifest['config']['generation']
        expected = {'input_limit': old['input_limit'], 'context_limit': old['context_limit'],
                    'max_new_tokens': old[row['role'] + '_max_new_tokens']}
        if (row['config'] != expected or row['do_sample'] is not False
                or [m['role'] for m in row['messages']] != ['system', 'user']):
            raise IdentityError('源调用不是原Baseline配置')
    return requests, files, manifest, budgets


def select_contrast_requests(rows, question_id):
    """只删E3；原问题、E1/E2、提示词、文档顺序记录均保持原样。不读取标签。"""
    matches = [r for r in rows if r['question_id'] == question_id and r['role'] == 'reasoner']
    if len(matches) != 1:
        raise IdentityError('该题必须恰好有一次最终回答调用')
    original = matches[0]
    if (original['asset_id'] != 'qwen3_4b_instruct_2507' or original['do_sample'] is not False
            or original['raw'] is None or original['raw']['finish_reason'] != 'stop'
            or [m['role'] for m in original['messages']] != ['system', 'user']):
        raise IdentityError('证据对照必须来自既定Qwen的完整greedy调用')
    payload = json.loads(original['messages'][1]['content'])
    evidence = payload['EVIDENCE']
    if ([e['evidence_id'] for e in evidence] != ['E1', 'E2', 'E3']
            or [e['document_id'] for e in evidence] !=
            ['pubmed:36920680', 'pubmed:36920680', 'pubmed:32132516']
            or evidence[0]['candidate_id'] != evidence[1]['candidate_id']):
        raise IdentityError('该对照仅适用于已检查的idx5三句原证据')
    control = json.loads(json.dumps(original, ensure_ascii=False))
    control['stress_group'] = 'original_three_sentences'
    reduced = json.loads(json.dumps(original, ensure_ascii=False))
    # 保留历史记录中的文档ID顺序；它们没有原文内容，不能因删证据再额外改另一处输入。
    payload['EVIDENCE'] = evidence[:2]
    reduced['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False)
    reduced.update(stress_group='current_two_sentences', input_tokens=None, prompt_sha256=None)
    return [control, reduced]


def prepare_contrast(cfg):
    if (cfg['purpose'] != 'fixed_evidence_contrast' or cfg['physical_gpu'] != 0
            or cfg['generation_batch_size'] != 1 or cfg['compute_dtype'] != 'bfloat16'
            or cfg['resident_models'] != ['qwen3_4b_instruct_2507']
            or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('证据对照固定单卡/batch1/BF16/Qwen，不训练或重试')
    budget = GenerationConfig(**cfg['generation'])
    if budget != GenerationConfig(16384, 20480, 1024):
        raise ValueError('证据对照不改变原Reasoner预算')
    rows, files, manifest = stress_sources(cfg['source_run'])
    requests = select_contrast_requests(rows, cfg['question_id'])
    if any(r['config'] != asdict(budget) for r in requests):
        raise IdentityError('源Reasoner预算与对照配置不一致')
    digest = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if digest != cfg['requests_sha256'] or len(requests) != cfg['request_count']:
        raise IdentityError('证据对照的真实输入已变化，需要重新检查')
    return requests, files, manifest, {'reasoner': budget}


def run_stress(config, run_dir):
    """固定消息重放：长度或证据对照，不继续QA循环、不读标签、不生成新ACC。"""
    cfg_path = smoke.task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    smoke.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    contrast = cfg['purpose'] == 'fixed_evidence_contrast'
    requests, files, old, budgets = (prepare_contrast if contrast else prepare_stress)(cfg)
    run_path = smoke.task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    run_path.mkdir(parents=True, exist_ok=True)
    lock = (run_path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_path / 'status.json').exists():
        raise FileExistsError('已有固定调用记录，不自动重启')
    state = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(), 'started_at': now(),
             'calls_completed': 0, 'calls_total': len(requests), 'training': False, 'automatic_retry': False}
    write_json(run_path / 'status.json', state)
    try:
        probe = smoke.probe_gpu(cfg['physical_gpu'])
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        if any(local['models'][key] != old['models'][key] for key in cfg['resident_models']):
            raise IdentityError('模型路径与原Baseline不一致')
        qwen_path, setr_path, _, setr_files = smoke.verify_assets(local, assets)
        paths = list(dict.fromkeys([Path(__file__).resolve(), cfg_path, Path(smoke.__file__), smoke.SHARED_PATH,
            *sorted((ROOT / 'src/medical_conflict_rag').glob('*.py')), ROOT / 'configs/assets.toml']))
        source_hashes = {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in paths}
        write_json(run_path / 'manifest.json', {'config': cfg, 'source_files': files,
            'source_sha256': source_hashes,
            'models': old['models'], 'setr_files': setr_files, 'initial_gpu_probe': probe,
            'requests': [{k: r[k] for k in ('question_id', 'role', 'asset_id', 'call', 'source_log', 'input_tokens',
                                          'prompt_sha256', 'stress_group')} for r in requests],
            'end_to_end_qa': False, 'raw_labels_visible_to_models': False, 'new_accuracy': None})
        with tarfile.open(run_path / 'source_snapshot.tar.gz', 'x:gz') as snapshot:
            for path in paths: snapshot.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        import torch
        torch.set_num_threads(4)
        state['stage'] = 'load_resident_models'; write_json(run_path / 'status.json', state)
        # 压力模式保留三模型显存；证据对照只加载实际调用的Qwen。
        encoder = None
        if not contrast:
            encoder = BgeM3Encoder.from_local(smoke.shared.model_path(local, 'bge_m3'),
                expected_revision=assets['bge_m3']['revision'], device='cuda:0',
                compute_dtype=cfg['compute_dtype'], batch_size=1, max_length=8192)
        backends = {key: TransformersChatBackend.from_local(path, asset_id=key, model_type=model_type,
            device='cuda:0', compute_dtype=cfg['compute_dtype'], call_sink=lambda _: None)
            for key, path, model_type in [('setr_round3_epoch1', setr_path, 'llama'),
                                         ('qwen3_4b_instruct_2507', qwen_path, 'qwen3')]
                    if key in cfg['resident_models']}
        reviews = 0
        with (run_path / 'model_calls.jsonl').open('x') as stream:
            for number, request in enumerate(requests, 1):
                model = backends[request['asset_id']]
                prompt = model.tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True)
                tokens = model.tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids']
                if (request['prompt_sha256'] is not None
                        and (hashlib.sha256(prompt.encode()).hexdigest() != request['prompt_sha256']
                             or len(tokens) != request['input_tokens'])):
                    raise IdentityError('模板或token计数与历史调用不一致')
                def sink(row):
                    row.update(source_log=request['source_log'], source_call=request['call'],
                        question_id=request['question_id'], stress_group=request['stress_group'],
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
                    row['view'] = output_view(request['role'], RawOutput(**row['raw']), request['messages']) if row['raw'] else {'valid': False}
                    row['matches_historical_tokens'] = (row.get('output_token_ids') == request.get('output_token_ids')) if request['raw'] and request['prompt_sha256'] is not None else None
                    append(stream, row)
                model.call_sink = sink
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                try:
                    raw = model.generate(request['messages'], role=request['role'], config=budgets[request['role']])
                    valid = output_view(request['role'], raw, request['messages'])['valid']
                except OutputFormatError:
                    valid = False  # 单条格式/长度问题保留原记录后继续；其他错误仍停止。
                control_drift = (contrast and request['stress_group'] == 'original_three_sentences'
                    and (raw is None or raw != RawOutput(**request['raw']))) if valid else False
                reviews += not valid or control_drift
                state.update(stage='saved_request_replay', calls_completed=number, needs_review=reviews)
                write_json(run_path / 'status.json', state)
                print(f"[replay] {number}/{len(requests)} {request['stress_group']} input={len(tokens)} valid={valid}", flush=True)
                if contrast and valid:
                    print(f"  output={raw.text}; historical_control_drift={control_drift}", flush=True)
        for rel, expected in files.items():
            if fingerprint(ROOT / rel) != expected: raise IdentityError('运行期间原始记录发生变化')
        for rel, expected in source_hashes.items():
            if fingerprint(ROOT / rel)['sha256'] != expected: raise IdentityError('运行期间源码或配置变化')
        state.update(state='completed_needs_review' if reviews else 'completed', stage='finished', finished_at=now())
        write_json(run_path / 'status.json', state)
        print(f'[replay] completed {len(requests)} calls; needs_review={reviews}; not a new QA accuracy', flush=True)
    except BaseException as exc:
        state.update(state='failed', error_type=type(exc).__name__, error=str(exc), finished_at=now())
        write_json(run_path / 'status.json', state)
        raise


def trim_generated(ids, stop_ids):
    # 同批短输出结束后，generate仍会补pad；只留本条到首次EOS的真实输出。
    for i, token in enumerate(ids):
        if token in stop_ids:
            return ids[:i + 1], 'stop'
    return ids, 'length'


def output_view(role, raw, messages):
    """只检查结构/ID，不判医学正确性；保留异常，不能修复输出。"""
    if role == 'setr':
        audit = parse_response(raw.text, 20, raw.finish_reason)
        return {'valid': audit['strict_usable'], 'value': audit['selected_ids'], 'audit': audit}
    try:
        if raw.finish_reason != 'stop':
            raise OutputFormatError('输出未自然结束')
        if role == 'judge':
            return {'valid': True, 'value': asdict(parse_verdict(raw))}
        def unique_object(pairs):
            if len({key for key, _ in pairs}) != len(pairs):
                raise OutputFormatError('重复JSON字段')
            return dict(pairs)
        value = json.loads(raw.text, object_pairs_hook=unique_object)
        payload = json.loads(messages[1]['content'])
        if role == 'extractor':
            ids = value['evidence_global_ids']
            allowed = {s['id'] for s in payload['SENTENCES']}
            valid = (isinstance(ids, list) and all(type(i) is int for i in ids)
                     and len(ids) == len(set(ids)) and set(ids) <= allowed)
        else:
            ids = value['citation_ids']
            allowed = {e['evidence_id'] for e in payload['EVIDENCE']}
            valid = (value['answer'] in list('ABCDE') and isinstance(ids, list)
                     and all(type(i) is str for i in ids)
                     and len(ids) == len(set(ids)) and set(ids) <= allowed)
        return {'valid': bool(valid), 'value': value}
    except (ValueError, KeyError, TypeError, OutputFormatError) as exc:
        return {'valid': False, 'error': str(exc), 'value': None}


def generate_batch(backend, requests, config, sink, *, output_validator=output_view):
    """实验用批生成；不替换Baseline单条generate，CPU测试可注入假后端。"""
    if not requests or len({r['role'] for r in requests}) != 1:
        raise IdentityError('同批只能包含同一角色')
    tokenizer, torch = backend.tokenizer, backend.torch
    tokenizer.padding_side = 'left'  # decoder-only生成必须左侧补齐。
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise IdentityError('无法确定padding token')
        tokenizer.pad_token = tokenizer.eos_token
    stop_ids = set()
    for eos in (backend.model.generation_config.eos_token_id,
                backend.model.config.eos_token_id, tokenizer.eos_token_id):
        stop_ids.update(eos if isinstance(eos, list) else [eos])
    stop_ids.discard(None)
    if '<|eot_id|>' in tokenizer.get_vocab():
        stop_ids.add(tokenizer.convert_tokens_to_ids('<|eot_id|>'))
    if not stop_ids:
        raise IdentityError('EOS身份缺失')
    record = {'role': requests[0]['role'], 'asset_id': backend.asset_id,
        'request_ids': [f"{r['question_id']}:call:{r['call']}" for r in requests],
        'batch_size': len(requests), 'config': asdict(config), 'padding_side': 'left',
        'device': backend.device, 'do_sample': False, 'eos_token_ids': sorted(stop_ids)}
    started = time.perf_counter()
    try:
        prompts = [tokenizer.apply_chat_template(r['messages'], tokenize=False,
                   add_generation_prompt=True) for r in requests]
        digests = [hashlib.sha256(p.encode()).hexdigest() for p in prompts]
        if digests != [r['prompt_sha256'] for r in requests]:
            raise IdentityError('消息模板与历史输入不一致')
        inputs = tokenizer(prompts, add_special_tokens=False, padding=True,
                           return_tensors='pt', truncation=False)
        counts = inputs['attention_mask'].sum(dim=1).tolist()
        width = int(inputs['input_ids'].shape[1])
        record.update(input_tokens=counts, padded_input_width=width,
            padding_tokens=width * len(counts) - sum(counts))
        if counts != [r['input_tokens'] for r in requests]:
            raise IdentityError('输入token身份与历史记录不一致')
        if (max(counts) > config.input_limit or width + config.max_new_tokens > config.context_limit):
            raise OutputFormatError('超出长度预算，不截断')
        inputs = {key: value.to(backend.device) for key, value in inputs.items()}
        torch.cuda.synchronize(backend.device)
        torch.cuda.reset_peak_memory_stats(backend.device)
        gpu_started = time.perf_counter()
        with torch.inference_mode():
            generated = backend.model.generate(**inputs, do_sample=False,
                max_new_tokens=config.max_new_tokens, eos_token_id=sorted(stop_ids),
                pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None,
                top_k=None, use_cache=True)
        torch.cuda.synchronize(backend.device)
        record.update(generation_seconds=time.perf_counter() - gpu_started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(backend.device))
        outputs = []
        for i, request in enumerate(requests):
            ids, finish = trim_generated(generated[i, width:].tolist(), stop_ids)
            raw = RawOutput(tokenizer.decode(ids, skip_special_tokens=True), finish)
            outputs.append({'request_id': record['request_ids'][i], 'question_id': request['question_id'],
                'source_call': request['call'], 'raw': asdict(raw), 'output_token_ids': ids,
                'output_tokens': len(ids), 'view': output_validator(request['role'], raw, request['messages']),
                'matches_historical_tokens': ids == request['output_token_ids'],
                'matches_historical_view': output_validator(request['role'], raw, request['messages']) ==
                    output_validator(request['role'], RawOutput(**request['raw']), request['messages'])})
        record['outputs'] = outputs
        return record
    except Exception as exc:
        record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise  # 包括OOM；不减batch、不重试、不继续下一档。
    finally:
        record['elapsed_seconds'] = time.perf_counter() - started
        sink(record)


def barrier(run, gpu, name):
    (run / f'gpu{gpu}' / (name + '.ready')).touch(exist_ok=False)
    deadline = time.monotonic() + 900
    while not all((run / f'gpu{i}' / (name + '.ready')).exists() for i in (0, 1)):
        if (run / 'STOP').exists() or time.monotonic() > deadline:
            raise RuntimeError('双卡同步失败，停止不重试')
        time.sleep(0.25)


def worker(cfg, run, gpu):
    out = run / f'gpu{gpu}'
    out.mkdir(exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / 'status.json').exists():
        raise FileExistsError('已有GPU子任务，不能重启')
    state = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(), 'gpu': gpu,
             'started_at': now(), 'training': False, 'automatic_retry': False}
    def stage(name):
        state.update(stage=name, updated_at=now())
        write_json(out / 'status.json', state)
        print(f'[gpu{gpu}] {name}', flush=True)
    try:
        stage('preflight')
        manifest = json.loads((run / 'manifest.json').read_text())
        for path, digest in manifest['source_sha256'].items():
            if fingerprint(ROOT / path)['sha256'] != digest:
                raise IdentityError('启动后源码发生变化')
        smoke.probe_gpu(gpu)
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        requests = json.loads((run / 'requests.json').read_text())
        if fingerprint(run / 'requests.json') != manifest['requests_file']:
            raise IdentityError('固定请求文件发生变化')
        import torch
        import numpy as np
        import transformers
        torch.set_num_threads(4)
        stage('load_bge')
        encoder = BgeM3Encoder.from_local(smoke.shared.model_path(local, 'bge_m3'),
            expected_revision=assets['bge_m3']['revision'], device='cuda:0',
            compute_dtype=cfg['compute_dtype'], batch_size=1, max_length=cfg['retrieval']['max_length'])
        backends = {}
        for key, model_type in [('setr_round3_epoch1', 'llama'), ('qwen3_4b_instruct_2507', 'qwen3')]:
            stage('load_' + key)
            backends[key] = TransformersChatBackend.from_local(smoke.shared.model_path(local, key),
                asset_id=key, model_type=model_type, device='cuda:0',
                compute_dtype=cfg['compute_dtype'], call_sink=lambda _: None)
        write_json(out / 'environment.json', {'python': sys.version, 'torch': torch.__version__,
            'transformers': transformers.__version__, 'cuda': torch.version.cuda,
            'physical_gpu': gpu, 'device_name': torch.cuda.get_device_name(0),
            'memory_total_bytes': torch.cuda.get_device_properties(0).total_memory,
            'resident_allocated_bytes': torch.cuda.memory_allocated(0), 'models': cfg['resident_models']})
        gen = cfg['generation']
        budgets = {role: GenerationConfig(gen['input_limit'], gen['context_limit'],
                                         gen[role + '_max_new_tokens']) for role in ROLES}
        baseline_outputs, baseline_vectors, summaries = {}, None, []
        with (out / 'batches.jsonl').open('x') as stream:
            stage('warmup_excluded_from_measurement')
            encoder.encode([requests['queries'][0]['query']])
            for role in ROLES:
                model = backends[requests['roles'][role][0]['asset_id']]
                generate_batch(model, requests['roles'][role][:1], budgets[role],
                               lambda row: append(stream, dict(row, phase='warmup')))
            for size in cfg['batch_sizes']:
                stage(f'batch_{size}_ready')
                torch.cuda.empty_cache()
                barrier(run, gpu, f'batch_{size}')
                phase_start = time.time()
                phase_mono = time.perf_counter()
                groups = {}
                encoder.batch_size = size
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                vectors = encoder.encode([r['query'] for r in requests['queries']])
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if baseline_vectors is None:
                    baseline_vectors = vectors.copy()
                np.save(out / f'bge_batch_{size}.npy', vectors, allow_pickle=False)
                groups['bge'] = {'requests': len(vectors), 'elapsed_seconds': elapsed,
                    'requests_per_second': len(vectors) / elapsed,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                    'max_abs_delta_vs_batch1': float(np.max(np.abs(vectors - baseline_vectors))),
                    'min_cosine_vs_batch1': float(np.min(np.sum(vectors * baseline_vectors, axis=1)))}
                for role in ROLES:
                    if (run / 'STOP').exists():
                        raise RuntimeError('其他子任务失败，停止本批')
                    stage(f'batch_{size}_{role}')
                    rows, outputs = [], []
                    source = requests['roles'][role]
                    model = backends[source[0]['asset_id']]
                    role_start = time.perf_counter()
                    for offset in range(0, len(source), size):
                        row = generate_batch(model, source[offset:offset + size], budgets[role],
                            lambda row: append(stream, dict(row, phase='measured', batch_target=size)))
                        rows.append(row); outputs.extend(row['outputs'])
                    seconds = time.perf_counter() - role_start
                    if size == 1:
                        baseline_outputs[role] = outputs
                    append(stream, {'phase': 'comparison', 'role': role, 'batch_target': size,
                        'comparisons': [{'request_id': a['request_id'],
                            'token_match_vs_batch1': a['output_token_ids'] == b['output_token_ids'],
                            'view_match_vs_batch1': a['view'] == b['view']}
                            for a, b in zip(outputs, baseline_outputs[role], strict=True)]})
                    tokens = sum(o['output_tokens'] for o in outputs)
                    groups[role] = {'requests': len(outputs), 'elapsed_seconds': seconds,
                        'requests_per_second': len(outputs) / seconds, 'output_tokens': tokens,
                        'output_tokens_per_second': tokens / seconds,
                        'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in rows),
                        'peak_reserved_bytes': max(r['peak_reserved_bytes'] for r in rows),
                        'invalid_outputs': sum(not o['view']['valid'] for o in outputs),
                        'length_outputs': sum(o['raw']['finish_reason'] != 'stop' for o in outputs),
                        'tokens_match_batch1': sum(a['output_token_ids'] == b['output_token_ids']
                            for a, b in zip(outputs, baseline_outputs[role], strict=True)),
                        'views_match_batch1': sum(a['view'] == b['view']
                            for a, b in zip(outputs, baseline_outputs[role], strict=True)),
                        'tokens_match_historical': sum(o['matches_historical_tokens'] for o in outputs)}
                summary = {'batch_size': size, 'started_unix': phase_start,
                    'finished_unix': time.time(), 'elapsed_seconds': time.perf_counter() - phase_mono,
                    'groups': groups}
                summaries.append(summary)
                write_json(out / f'batch_{size}.json', summary)
                print(json.dumps({'gpu': gpu, **summary}, ensure_ascii=False), flush=True)
        state.update(state='completed', stage='completed', finished_at=now())
        write_json(out / 'result.json', {'summaries': summaries, 'end_to_end_qa': False,
            'independent_questions': 8, 'new_accuracy': None, 'training': False})
        write_json(out / 'status.json', state)
    except BaseException as exc:
        (run / 'STOP').touch()
        state.update(state='failed', error_type=type(exc).__name__, error=str(exc), finished_at=now())
        write_json(out / 'status.json', state)
        raise


def summarize(run, sizes):
    results = {gpu: json.loads((run / f'gpu{gpu}/result.json').read_text())['summaries'] for gpu in (0, 1)}
    rows = []
    for i, size in enumerate(sizes):
        phases = [results[g][i] for g in (0, 1)]
        if any(p['batch_size'] != size for p in phases):
            raise IdentityError('双卡档位不一致')
        seconds = max(p['finished_unix'] for p in phases) - min(p['started_unix'] for p in phases)
        groups = [v for p in phases for k, v in p['groups'].items() if k != 'bge']
        rows.append({'batch_size_per_gpu': size, 'two_gpu_elapsed_seconds': seconds,
            'generation_requests': sum(v['requests'] for v in groups),
            'generation_requests_per_second': sum(v['requests'] for v in groups) / seconds,
            'peak_allocated_bytes': max(v['peak_allocated_bytes'] for v in groups),
            'peak_reserved_bytes': max(v['peak_reserved_bytes'] for v in groups),
            'invalid_outputs': sum(v['invalid_outputs'] for v in groups),
            'tokens_different_vs_batch1': sum(v['requests'] - v['tokens_match_batch1'] for v in groups),
            'views_different_vs_batch1': sum(v['requests'] - v['views_match_batch1'] for v in groups),
            'length_outputs': sum(v['length_outputs'] for v in groups)})
    return {'status': 'completed', 'measurements': rows, 'end_to_end_qa': False,
        'scope': 'fixed_saved_requests_two_independent_gpu_replicas',
        'caveat': '不是全链路动态批处理或正式ACC；数字差异可能影响后续循环，不能直接推算全量加速。',
        'training': False, 'automatic_retry': False}


def run(config, run_dir, gpu=None):
    cfg_path = smoke.task.local(config)
    cfg = tomllib.loads(cfg_path.read_text())
    smoke.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if (cfg['purpose'] != 'fixed_request_inference_throughput' or cfg['physical_gpus'] != [0, 1]
            or cfg['batch_sizes'] != [1, 2, 4, 8] or cfg['requests_per_role'] != 8
            or cfg['compute_dtype'] != 'bfloat16' or cfg['runtime']['training']
            or cfg['runtime']['automatic_retry']):
        raise ValueError('本批仅允许既定双卡、8条固定输入、1/2/4/8推理测速')
    run_path = smoke.task.local(run_dir, ROOT / 'artifacts/runs/03_benchmark/tempomed')
    if gpu is not None:
        if gpu not in cfg['physical_gpus'] or not (run_path / 'manifest.json').exists():
            raise IdentityError('子进程缺少已准备的父任务')
        return worker(cfg, run_path, gpu)
    run_path.mkdir(parents=True, exist_ok=True)
    lock = (run_path / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_path / 'status.json').exists():
        raise FileExistsError('已有本批状态，不自动重启')
    status = {'state': 'running', 'stage': 'prepare_fixed_requests', 'started_at': now(),
              'pid': os.getpid(), 'training': False, 'automatic_retry': False}
    children, handles = [], []
    write_json(run_path / 'status.json', status)
    (run_path / 'pid').write_text(str(os.getpid()) + '\n')
    try:
        source = smoke.task.local(cfg['source_run'], ROOT / 'artifacts/runs/03_benchmark/tempomed')
        old_manifest = json.loads((source / 'manifest.json').read_text())
        old_status = json.loads((source / 'status.json').read_text())
        if not old_status['state'].startswith('completed'):
            raise IdentityError('源Smoke未完成')
        selected = select_requests(read_rows(source / 'model_calls.jsonl'), cfg['requests_per_role'])
        for role in ROLES:
            expected = {k: cfg['generation'][k] for k in ('input_limit', 'context_limit')}
            expected['max_new_tokens'] = cfg['generation'][role + '_max_new_tokens']
            if any(r['config'] != expected for r in selected[role]):
                raise IdentityError('生成预算与原Smoke不一致')
        queries = {}
        for row in read_rows(source / 'traces.jsonl'):
            queries.setdefault(row['question_id'], row['retrieval_query'])
        requests = {'roles': selected, 'queries': [{'question_id': r['question_id'],
            'query': queries[r['question_id']]} for r in selected['setr']]}
        write_json(run_path / 'requests.json', requests)
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        status['stage'] = 'verify_model_files'; write_json(run_path / 'status.json', status)
        smoke.verify_assets(local, assets)  # CPU只校验文件，不加载模型。
        # 核对即将显式读取的权重身份仍与源Smoke一致。
        if any(local['models'][k] != old_manifest['models'][k] for k in cfg['resident_models']):
            raise IdentityError('模型路径与源Smoke不一致')
        code = [Path(__file__).resolve(), cfg_path, smoke.SHARED_PATH, Path(smoke.__file__),
                *sorted((ROOT / 'src/medical_conflict_rag').glob('*.py')), ROOT / 'configs/assets.toml']
        write_json(run_path / 'manifest.json', {'config': cfg, 'requests_file': fingerprint(run_path / 'requests.json'),
            'source_run_files': {name: fingerprint(source / name) for name in ('model_calls.jsonl', 'traces.jsonl', 'manifest.json')},
            'source_sha256': {str(p.relative_to(ROOT)): fingerprint(p)['sha256'] for p in code},
            'raw_labels_visible_to_models': False, 'end_to_end_qa': False, 'independent_questions': 8,
            'measured_generation_requests_per_gpu_per_size': 32, 'warmup_calls_per_gpu': 4,
            'models': old_manifest['models'], 'training': False})
        for p in code:
            dest = run_path / 'source_snapshot' / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(p.read_bytes())
        # 两卡同时确认空闲，再启动各自完整模型副本；不是模型张量并行。
        initial = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,utilization.gpu',
            '--format=csv,noheader'], check=True, text=True, capture_output=True).stdout
        write_json(run_path / 'initial_gpu.json', {'probe': initial})
        for gpu_index in cfg['physical_gpus']:
            fields = next(line.split(',') for line in initial.splitlines() if int(line.split(',')[0]) == gpu_index)
            if int(fields[3].split()[0]) != 0 or int(fields[4].split()[0]) != 0:
                raise RuntimeError('指定GPU已有占用，停止且不操作其他进程')
        for gpu_index in cfg['physical_gpus']:
            out = run_path / f'gpu{gpu_index}'; out.mkdir()
            log = (out / 'run.log').open('x'); handles.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_index), HF_HUB_OFFLINE='1',
                TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                HF_HOME=str(ROOT / 'artifacts/cache/huggingface'))
            child = subprocess.Popen([sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()),
                '--config', config, '--run-dir', run_dir, '--gpu', str(gpu_index)], cwd=ROOT,
                env=env, stdout=log, stderr=subprocess.STDOUT)
            children.append(child)
        status.update(stage='workers_running', worker_pids=[p.pid for p in children])
        write_json(run_path / 'status.json', status)
        print(json.dumps(status), flush=True)
        while any(p.poll() is None for p in children):
            if (run_path / 'STOP').exists() or any(p.poll() not in (None, 0) for p in children):
                raise RuntimeError('GPU子任务失败，全批停止；请检查各卡run.log')
            time.sleep(1)
        if any(p.returncode != 0 for p in children):
            raise RuntimeError('GPU子任务失败，不重试')
        result = summarize(run_path, cfg['batch_sizes'])
        write_json(run_path / 'result.json', result)
        status.update(state='completed', stage='completed', finished_at=now())
        write_json(run_path / 'status.json', status)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except BaseException as exc:
        (run_path / 'STOP').touch()
        for p in children:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)  # 只停止本次父进程创建的子任务。
        for p in children:
            p.wait()
        for gpu_index in cfg['physical_gpus']:
            path = run_path / f'gpu{gpu_index}/status.json'
            if path.exists():
                child_state = json.loads(path.read_text())
                if child_state['state'] == 'running':
                    child_state.update(state='stopped_by_parent', finished_at=now(),
                                       reason='本批关键错误，父进程停止其余自有子任务')
                    write_json(path, child_state)
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc), finished_at=now())
        write_json(run_path / 'status.json', status)
        raise
    finally:
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='experiments/03_benchmark/tempomed/throughput.toml')
    parser.add_argument('--run-dir', help='GPU运行必需；--check时不需要')
    parser.add_argument('--check', action='store_true', help='仅检查固定调用，不加载模型或写结果')
    parser.add_argument('--gpu', type=int, choices=[0, 1], help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = tomllib.loads(smoke.task.local(args.config).read_text())
    if args.check:
        requests, _, _, _ = (prepare_contrast if cfg['purpose'] == 'fixed_evidence_contrast' else prepare_stress)(cfg)
        for r in requests:
            idx = r['question_id'].split(':idx:')[-1].split(':')[0]
            print(f"{r['stress_group']} {r['role']} idx={idx} input={r['input_tokens']}")
        print(f'CPU检查通过：{len(requests)}次固定调用，未加载模型、未用GPU、未写运行结果。')
    elif not args.run_dir:
        parser.error('GPU运行需要--run-dir')
    elif cfg['purpose'] in ('fixed_request_input_budget_stress', 'fixed_evidence_contrast'):
        if args.gpu is not None: parser.error('压力测试不使用吞吐子进程参数')
        run_stress(args.config, args.run_dir)
    else:
        run(args.config, args.run_dir, args.gpu)
