#!/usr/bin/env python3
"""独立LoRA Judge工程补跑；复用旧修复提示、原循环、模型加载及评分实现。

CPU准备不联网或加载权重，原32道无效题全部从第一轮完整问答；
失败调用只在CPU用于定位与测长，不单独GPU重放。旧全量保持不变。
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('s2g_repair_workflow', HERE / 'workflow.py')
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
M = W.M
R = M.shared.repair
DEFAULT = HERE / 'repair.toml'


def config(path):
    cfg = tomllib.loads(Path(path).read_text())
    expected = {'purpose': 'partner_lora_failed_questions_qa_repair', 'failed_call_count': 32,
        'qa_question_count': 32, 'max_retrieve_requests': 128, 'max_generation_calls': 416,
        'physical_gpus': [0, 1], 'generation_batch_size': 1, 'compute_dtype': 'bfloat16',
        'judge_input_profile': 'official_text_sources_v1',
        'base_url_env': 'PARTNER_RAG_BASE_URL', 'expected_base_url': 'http://127.0.0.1:18191',
        'expected_invalid': {'tempomed': 13, 'healthcontradict': 14, 'medevidence': 5},
        'expected_qa': {'tempomed': 13, 'healthcontradict': 14, 'medevidence': 5}}
    if any(cfg.get(k) != v for k, v in expected.items()) or any(
            cfg['runtime'].get(k) is not False for k in ('training', 'automatic_retry')):
        raise ValueError('仅32道原无效题完整QA，单卡QA1、4轮Top20，不训练或重试')
    if cfg['judge_budget'] != {'input_limit': 73728, 'context_limit': 77824, 'max_new_tokens': 2048}:
        raise ValueError('本批Judge输入/上下文/输出必须显式为72K/76K/2K')
    profile = R.load_config(R.local(cfg['repair_profile']))
    M.GenerationConfig(**cfg['judge_budget'])
    return cfg, profile


def budget(cfg, profile, dataset, role):
    return (M.GenerationConfig(**cfg['judge_budget']) if role == 'judge'
            else R.budget_for(profile, dataset, role))


def guarded_judge_messages(messages):
    """只追加格式要求；保留已适配的QUESTION、证据顺序、原句及来源全部字节。"""
    if ([m.get('role') for m in messages] != ['system', 'user'] or
            any(type(m.get('content')) is not str for m in messages) or
            not messages[1]['content'].startswith('QUESTION:\n') or
            '\n\nCONTEXT:\n' not in messages[1]['content']):
        raise M.IdentityError('只能处理已经保存/适配的official_text Judge输入，不二次适配')
    # 复用上一轮同一套schema说明，不把official_text误当作证据JSON解析。
    dummy = [{'role': 'system', 'content': ''},
             {'role': 'user', 'content': '{"CONTEXT":[]}'}]
    note = R.guarded_messages(dummy, 'judge')[0]['content']
    result = deepcopy(messages)
    result[0]['content'] += note
    return result


class RepairJudgeBackend(M.QwenJudgeBackend):
    def generate(self, messages, *, role, config):
        if role != 'judge':
            raise M.IdentityError('LoRA只能处理Judge，不能处理提取或回答')
        self.before_generate()
        return super().generate(guarded_judge_messages(messages), role=role, config=config)


def stream_rows(path, partials):
    """旧中断文件可能有未写完的末行；仅登记该末行，原文件不修复/删除。"""
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n') and not stream.read(1):
                    partials.append({'path': W.relative(Path(path)), 'line': line_number,
                                     'sha256': hashlib.sha256(line.encode()).hexdigest()})
                    break
                raise M.IdentityError('历史记录在非末行损坏：' + str(path))
            yield line_number, row


def merged_predictions(manifest, root, dataset):
    key = f'{dataset}:partner:lora:full'
    parts = [M.previous_predictions(manifest, key, slot) +
             M.rows(root / key.replace(':', '/') / f'gpu{slot}/predictions.jsonl') for slot in (0, 1)]
    return M.shared.shared.shared.merge_predictions(manifest['datasets'][dataset]['question_ids'], parts)


def selected_sources(cfg, full):
    """仅凭无效停止状态选题，不读取正确答案，定位真正产生该预测的原始调用。"""
    root = R.local(full['planned_run'])
    manifest = M.read(root / 'manifest.json')
    if M.read(root / 'status.json')['state'] != 'completed':
        raise M.IdentityError('必须先完成原三套全量')
    requests, files, partials = [], {}, []
    for dataset in M.DATASETS:
        key = f'{dataset}:partner:lora:full'
        final = merged_predictions(manifest, root, dataset)
        invalid = {r['question_id']: r for r in final if r['stop_reason'].startswith('invalid_')}
        if len(invalid) != cfg['expected_invalid'][dataset]:
            raise M.IdentityError('最终无效题数量变化')
        locations = {}
        for attempt in cfg['source_attempts']:
            for slot in (0, 1):
                folder = R.local(attempt) / key.replace(':', '/') / f'gpu{slot}'
                path = folder / 'predictions.jsonl'
                if not path.exists():
                    continue
                files[W.relative(path)] = M.fingerprint(path)
                for row in M.rows(path):
                    qid = row['question_id']
                    if qid in invalid and row == invalid[qid]:
                        if qid in locations:
                            raise M.IdentityError('最终采用的原预测来源不唯一')
                        locations[qid] = folder
        if set(locations) != set(invalid):
            raise M.IdentityError('没有找到全部最终无效题的原始预测')
        calls, traces = {}, {}
        for folder in sorted(set(locations.values())):
            for filename, target in [('model_calls.jsonl', calls), ('traces.jsonl', traces)]:
                path = folder / filename
                files[W.relative(path)] = M.fingerprint(path)
                for line_number, row in stream_rows(path, partials):
                    if locations.get(row.get('question_id')) == folder:
                        target[row['question_id']] = (row, W.relative(path), line_number)
        for qid in manifest['datasets'][dataset]['question_ids']:
            if qid not in invalid:
                continue
            call, source_log, line = calls[qid]
            trace, source_trace, trace_line = traces[qid]
            role = call['role']
            asset = ('setr_round3_epoch1' if role == 'setr' else
                     'qwen3_4b_s2g_judge_lora' if role == 'judge' else 'qwen3_4b_instruct_2507')
            if (invalid[qid]['stop_reason'] != f'invalid_{role}_output' or
                    trace['stop_reason'] != invalid[qid]['stop_reason'] or
                    trace.get(role + '_raw') != call.get('raw') or
                    call['asset_id'] != asset or call['do_sample'] is not False):
                raise M.IdentityError('预测/失败调用/Trace或模型身份不一致')
            original = call['messages']
            guarded = guarded_judge_messages(original) if role == 'judge' else R.guarded_messages(original, role)
            error = trace.get('format_error', '')
            category = ('input_limit' if call.get('error_type') == 'OutputFormatError' and 'Input exceeds' in error
                        else 'output_limit' if (call.get('raw') or {}).get('finish_reason') == 'length'
                        else 'format_or_identifier')
            requests.append({'dataset': dataset, 'question_id': qid, 'role': role, 'asset_id': asset,
                'source_log': source_log, 'source_line': line, 'source_trace': source_trace,
                'source_trace_line': trace_line, 'original_error': error, 'error_category': category,
                'original_messages': original, 'guarded_messages': guarded,
                'original_input_tokens': call['input_tokens'], 'original_config': call['config'],
                'config': asdict(budget(cfg, R.load_config(R.local(cfg['repair_profile'])), dataset, role))})
    if (len(requests) != cfg['failed_call_count'] or
            dict(Counter(r['dataset'] for r in requests)) != cfg['expected_qa']):
        raise M.IdentityError('原32道无效题完整QA范围变化')
    return requests, files, partials


def prepare(path, write=False):
    cfg, profile = config(path)
    full = M.load_config(R.local(cfg['source_config']))
    source = R.local(full['planned_run'])
    manifest = M.read(source / 'manifest.json')
    M.check_files(manifest['files'])
    requests, files, partials = selected_sources(cfg, full)
    files = {**manifest['files'], **files}
    from transformers import AutoTokenizer
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    tokenizers = {}
    for request in requests:
        model_key = 'setr_round3_epoch1' if request['role'] == 'setr' else 'qwen3_4b_instruct_2507'
        model_path = (ROOT / local['models'][model_key]).resolve()
        if model_key not in tokenizers:
            tokenizers[model_key] = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True,
                                                                               trust_remote_code=False)
        tokenizer = tokenizers[model_key]
        def count(messages):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return len(tokenizer(text, add_special_tokens=False)['input_ids'])
        if count(request['original_messages']) != request['original_input_tokens']:
            raise M.IdentityError('原始消息与tokenizer输入长度不一致')
        n = count(request['guarded_messages'])
        b = M.GenerationConfig(**request['config'])
        maximum = M.read(model_path / 'config.json')['max_position_embeddings']
        if n > b.input_limit or n + b.max_new_tokens > b.context_limit or b.context_limit > maximum:
            raise M.IdentityError('新预算仍装不下原始完整请求，不截断或自动提上限')
        request['guarded_input_tokens'] = n
    parts = {}
    for dataset in M.DATASETS:
        corpus, questions, catalog, frozen, old_budgets, index, settings, package = M.inputs(dataset, full)
        ids = [r['question_id'] for r in requests if r['dataset'] == dataset]
        M.api_approval(full, manifest['datasets'][dataset], package, ids, approved=False)
        parts[dataset] = {'question_ids': ids, 'budgets': {r: asdict(budget(cfg, profile, dataset, r)) for r in M.ROLES}}
        print('[CPU]', dataset, 'invalid', cfg['expected_invalid'][dataset], 'complete QA', len(ids), flush=True)
    for role in M.ROLES:
        group = [r for r in requests if r['role'] == role]
        print('[CPU]', role, 'calls', len(group), 'guarded max input', max(r['guarded_input_tokens'] for r in group), flush=True)
    print('[CPU] reasons', dict(Counter(r['error_category'] for r in requests)), 'partial old tails', len(partials), flush=True)
    # runtime批准字段后续单独登记；科学参数由manifest逐项固定，不能因确认用卡改变。
    for item in (source / 'manifest.json', source / 'status.json', HERE / 'repair.py'):
        files[W.relative(item)] = M.fingerprint(item)
    if not write:
        return requests
    root = R.local(cfg['planned_run'])
    if root.exists():
        raise FileExistsError('已有修复目录，不覆盖或自动重试')
    root.mkdir(parents=True)
    with (root / 'requests.jsonl').open('x') as stream:
        for request in requests:
            stream.write(json.dumps(request, ensure_ascii=False) + '\n')
    files[W.relative(root / 'requests.jsonl')] = M.fingerprint(root / 'requests.jsonl')
    saved = {'config': R.scientific_config(cfg), 'datasets': parts, 'files': files,
        'source_manifest': W.relative(source / 'manifest.json'), 'identity': manifest['identity'],
        'failed_call_count': 32, 'qa_question_count': 32, 'restart_from_turn': 1,
        'max_retrieve_requests': 128, 'max_generation_calls': 416,
        'configuration_path': W.relative(path),
        'original_partials_preserved': partials, 'labels_parsed_during_preparation': False,
        'gpu_used': False, 'model_weights_loaded': False}
    W.snapshot(root, files, path)
    M.write(root / 'manifest.json', saved)
    print('[prepared]', W.relative(root), 'GPU/API not started; 32 complete questions, no fixed GPU replays.', flush=True)
    return requests


def require_approval(cfg, path):
    rt = cfg['runtime']
    M.qa.baseline.shared.require_gpu_approval(rt, cfg['planned_run'], W.relative(path))
    if rt.get('api_execution_approved') is not True or not rt.get('user_instruction'):
        raise ValueError('32题真实检索需要本批明确批准')
    if os.environ.get(cfg['base_url_env'], '').rstrip('/') != cfg['expected_base_url']:
        raise M.IdentityError('只允许本批明确的本机SSH转发，不回退到内网直连')


def reserve_generation(status, cfg, root):
    if (root / 'STOP').exists():
        raise RuntimeError('本批STOP')
    if status['generation_calls'] >= cfg['max_generation_calls']:
        raise M.IdentityError('达到416次生成尝试上限，不新增调用')
    status['generation_calls'] += 1


def run_questions(dataset, cfg, profile, manifest, full, root, backends, status, before_generate):
    corpus, all_questions, catalog, frozen, old_budgets, index, setting, package = M.inputs(dataset, full)
    ids = manifest['datasets'][dataset]['question_ids']
    known = {q.question_id: q for q in all_questions}
    questions = [known[qid] for qid in ids]
    source_manifest = M.read(R.local(full['planned_run']) / 'manifest.json')
    grant = M.api_approval(full, source_manifest['datasets'][dataset], package, ids, approved=True)
    grant.update(planned_run=cfg['planned_run'], decision_reference=cfg['runtime']['user_instruction'])
    approval_file = root / 'qa' / (dataset + '_api_approval.json')
    M.write(approval_file, grant)
    out = root / 'qa' / dataset
    out.mkdir()
    retriever = M.online.PartnerRetriever(R.local(setting['bundle']), setting['collection'], out / 'retrieval',
        base_url_env=cfg['base_url_env'], scope='full', topk=20, timeout_seconds=120,
        max_requests=len(ids)*4, approval_file=approval_file, import_log=R.local(setting['import_log']),
        embedding_model='qwen3-embedding-0.6B')
    current, adapted, cache = {}, {}, {}
    with ExitStack() as stack:
        streams = {n: stack.enter_context((out / (n + '.jsonl')).open('x'))
                   for n in ('model_calls', 'traces', 'predictions', 'judge_adapter')}
        def adapter_sink(row):
            adapted.clear(); adapted.update(deepcopy(row))
            M.append(streams['judge_adapter'], dict(row, question_id=current['qid'], turn=ports.turn))
        ports, pipeline = M.assemble(dataset, frozen, retriever, backends['setr'], backends['qwen'],
            backends['judge'], {r: budget(cfg, profile, dataset, r) for r in M.ROLES}, corpus, catalog,
            sink=adapter_sink, system=manifest['identity']['system'], backend='partner')
        def call_sink(row):
            item = dict(row, question_id=current['qid'], pipeline_turn=ports.turn)
            current['latest'][row['role']] = item
            M.append(streams['model_calls'], item)
        for backend in backends.values():
            backend.call_sink = call_sink
            backend.before_generate = before_generate
        def trace_sink(trace):
            for role, call in current['latest'].items():
                if call['pipeline_turn'] == trace['turn'] and call.get('raw') == trace.get(role + '_raw'):
                    trace[role + '_messages'] = deepcopy(call['messages'])
            if adapted and current['latest'].get('judge', {}).get('pipeline_turn') == trace['turn']:
                trace['judge_original_messages'] = adapted['original_messages']
                trace['judge_input_profile'] = adapted['profile']
            if dataset == 'tempomed': M.qa.baseline.save_trace(trace, corpus, cache, streams['traces'])
            else: M.qa.save_trace(trace, corpus, streams['traces'])
        for q in questions:
            if (root / 'STOP').exists():
                raise RuntimeError('本批STOP，不自动重试')
            current.update(qid=q.question_id, latest={}); adapted.clear()
            retriever.begin_question(q.question_id, q.question)
            started = time.monotonic(); sample_error = None
            try:
                state = pipeline(q.question_id, q.question, M.qa.LoopConfig(**frozen['loop']), ports, trace_sink=trace_sink)
            except M.shared.shared.shared.pipeline.ORDINARY_ERRORS as error:
                state = None; sample_error = {'type': type(error).__name__, 'message': str(error)}
            answer = state.final_answer if state else None
            raw = next((t['reasoner_raw']['text'] for t in reversed(state.traces) if t.get('reasoner_raw')), None) if state else None
            row = {'question_id': q.question_id, 'answer': answer, 'raw_output': raw if answer else None,
                'stop_reason': state.stop_reason if state else 'sample_processing_error', 'sample_error': sample_error,
                'turns': len(state.traces) if state else None, 'elapsed_seconds': time.monotonic()-started,
                'final_evidence': [asdict(e) for e in state.memory.view()] if state else [],
                'document_selection_history': state.document_selection_history if state else [],
                'judge_variant': 'lora', 'mode': 'complete_question_engineering_repair', 'restart_from_turn': 1}
            M.append(streams['predictions'], row)
            status['questions_completed'] += 1
            status['retrieve_requests'] = sum(status['completed_api_counts'].values()) + retriever.calls
            M.write(root / 'status.json', status)
            print('[QA]', status['questions_completed'], '/32', dataset, q.question_id, row['stop_reason'], flush=True)
    status['completed_api_counts'][dataset] = retriever.calls


def execute(path):
    cfg, profile = config(path)
    require_approval(cfg, path)  # 必须先于文件、API、等卡及权重加载。
    root = R.local(cfg['planned_run']); manifest = M.read(root / 'manifest.json')
    if manifest['config'] != R.scientific_config(cfg):
        raise M.IdentityError('CPU准备后科学配置变化')
    M.check_files(manifest['files'])
    lock = (root / 'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / 'status.json').exists():
        raise FileExistsError('已有修复状态，不自动重启')
    state = {'state': 'running', 'stage': 'preflight', 'pid': os.getpid(), 'started_at': M.now(),
        'generation_calls': 0, 'questions_completed': 0, 'questions_total': 32,
        'retrieve_requests': 0, 'completed_api_counts': {}}
    M.write(root / 'status.json', state)
    manifest['execution'] = {'config': deepcopy(cfg), 'authorized_at': M.now(), 'adapter_merged': False}
    M.write(root / 'manifest.json', manifest)
    backends = {}
    try:
        transport = M.online.client.Transport(cfg['expected_base_url'], root / 'service_checks.jsonl', 15)
        if transport.request('GET', '/healthz').get('ready') is not True:
            raise RuntimeError('合作方未ready，停止、不重试')
        gpu = M.shared.choose_gpu(cfg, root)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        state.update(physical_gpu=gpu, stage='load_models'); M.write(root / 'status.json', state)
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        qwen, setr, certificate, setr_files = M.qa.baseline.verify_assets(local,
            tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models'])
        R.wait_empty(M.shared.shared.shared.watch_gpu, gpu, root)
        M.check_files(manifest['files'])
        def before_generate():
            reserve_generation(state, cfg, root)
        for name, model, asset, kind in [('setr', setr, 'setr_round3_epoch1', 'llama'),
                                          ('qwen', qwen, 'qwen3_4b_instruct_2507', 'qwen3')]:
            backends[name] = M.shared.BoundedRepairBackend.from_local(model, asset_id=asset, model_type=kind,
                device='cuda:0', compute_dtype='bfloat16', call_sink=lambda _: None)
        backends['setr'].setr_repetition_penalty = profile['setr_repetition_penalty']
        identity = manifest['identity']
        backends['judge'] = RepairJudgeBackend.load_variant(base=identity['base'], adapter=identity['adapter'],
            variant='lora', files=identity['files'], runtime=cfg['runtime'], planned_run=cfg['planned_run'],
            config_path=W.relative(path), device='cuda:0', call_sink=lambda _: None)
        (root / 'qa').mkdir()
        full = M.load_config(R.local(cfg['source_config']))
        state['stage'] = 'complete_qa'
        for ds in M.DATASETS:
            run_questions(ds, cfg, profile, manifest, full, root, backends, state, before_generate)
        if state['questions_completed'] != 32 or state['retrieve_requests'] > 128:
            raise M.IdentityError('补跑题数或API次数偏离批准范围')
        M.check_files(manifest['files'])
        state.update(state='completed', stage='finished')
    except BaseException as error:
        state.update(state='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if backends:
            cuda = next(iter(backends.values())).torch.cuda
            state.update(peak_allocated_bytes=cuda.max_memory_allocated(), peak_reserved_bytes=cuda.max_memory_reserved())
        state['finished_at'] = M.now(); M.write(root / 'status.json', state); lock.close()
    report(path)


def report(path):
    cfg, _ = config(path); root = R.local(cfg['planned_run'])
    if M.read(root / 'status.json')['state'] != 'completed':
        raise M.IdentityError('修复批次尚未完成，不能生成完整合并成绩')
    full = M.load_config(R.local(cfg['source_config'])); source = R.local(full['planned_run'])
    original_manifest = M.read(source / 'manifest.json')
    print('| Benchmark | 原正确/无效 | 补跑正确/错误/无效 | 合并正确/无效 | 合并ACC | 较原全量百分点 |')
    print('|---|---:|---:|---:|---:|---:|')
    for ds in M.DATASETS:
        original = merged_predictions(original_manifest, source, ds)
        repaired = M.rows(root / 'qa' / ds / 'predictions.jsonl')
        targets = {r['question_id'] for r in original if r['stop_reason'].startswith('invalid_')}
        if len(repaired) != len(targets) or {r['question_id'] for r in repaired} != targets:
            raise M.IdentityError('合并仅允许原32道无效题，不重复或覆盖有效题')
        replacements = {r['question_id']: r for r in repaired}
        merged = [replacements.get(row['question_id'], row) for row in original]
        labelpath = R.local(M.shared.DATA[ds]) / 'evaluation/labels.jsonl'
        label_manifest = M.read(labelpath.parent.parent / 'manifest.json')
        if M.fingerprint(labelpath) != label_manifest['outputs']['evaluation/labels.jsonl']:
            raise M.IdentityError('评分标签身份变化')
        labels = M.rows(labelpath)
        scorer = M.qa.baseline.task.score_rows if ds == 'tempomed' else lambda a, b: M.qa.task.score_answers(ds, a, b)
        def counts(rows):
            relevant = {row['question_id'] for row in rows}
            score = scorer([row for row in labels if row['question_id'] in relevant], rows)
            correct = score['counts']['correct'] if ds == 'tempomed' else score['correct']
            invalid = score['counts'].get('invalid', 0) if ds == 'tempomed' else score['invalid_or_missing']
            return correct, invalid
        oc, oi = counts(original); rc, ri = counts(repaired); mc, mi = counts(merged)
        print(f'| {ds} | {oc}/{oi} | {rc}/{len(repaired)-rc-ri}/{ri} | {mc}/{mi} | {mc/len(merged)*100:.2f}% | {(mc-oc)/len(merged)*100:+.2f} |')
    print('混合工程修复统计：32道原无效题全部从头QA，其他题用原输出；不是统一新配置全量，也不能单独归因于LoRA。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('check', 'prepare', 'execute', 'report'):
        mode.add_argument('--' + name, action='store_true')
    args = parser.parse_args(); path = R.local(args.config)
    if args.execute: execute(path)
    elif args.report: report(path)
    else: prepare(path, args.prepare)
