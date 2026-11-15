#!/usr/bin/env python3
"""四轮全量/测速排队入口。默认CPU；复用原Pipeline与固定输入batch生成器。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import tomllib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_online_pipeline as pipeline
ROOT = pipeline.ROOT
sys.path.insert(0, str(ROOT / 'scripts'))
import watch_gpu
import throughput as replay

DEFAULT = 'experiments/03_benchmark/tempomed/partner_rag/multiturn_smoke.toml'
MODES = ('single', 'dual', 'long', 'batch_single', 'batch_dual', 'full', 'suite')
SUITE = ('single', 'dual', 'long', 'batch_single')
ROLES = ('setr', 'extractor', 'judge', 'reasoner')
read_rows = pipeline.read_rows
fingerprint = pipeline.fingerprint


def now():
    return datetime.now(timezone.utc).isoformat()


def write_toml(path, value):
    """写运行必需的子任务配置；不复制新的模型/数据/Prompt。"""
    def scalar(v):
        if isinstance(v, bool): return str(v).lower()
        if isinstance(v, str): return json.dumps(v, ensure_ascii=False)
        if isinstance(v, (int, float)): return repr(v)
        if isinstance(v, list): return '[' + ', '.join(scalar(x) for x in v) + ']'
        if isinstance(v, dict):
            return '{' + ', '.join(json.dumps(k) + ' = ' + scalar(x) for k, x in v.items()) + '}'
        raise TypeError('配置不支持此类型')
    lines = []
    def table(d, prefix=''):
        if prefix: lines.append('[' + prefix + ']')
        for k, v in d.items():
            if not isinstance(v, dict): lines.append(k + ' = ' + scalar(v))
        for k, v in d.items():
            if isinstance(v, dict):
                lines.append(''); table(v, (prefix + '.' if prefix else '') + k)
    table(value)
    text = '\n'.join(lines) + '\n'
    if tomllib.loads(text) != value: raise pipeline.IdentityError('配置写出后不一致')
    with path.open('x') as f: f.write(text)


def timing_ids(questions, count=8):
    if type(count) is not int or not 2 <= count <= len(questions): raise ValueError('测速题数不合法')
    return [questions[i * (len(questions) - 1) // (count - 1)].question_id for i in range(count)]


def split_ids(ids, count):
    if count not in (1, 2) or len(ids) != len(set(ids)) or len(ids) < count:
        raise pipeline.IdentityError('分卡题号重复或数量不合法')
    return [ids[i::count] for i in range(count)]


def merge_predictions(ids, parts):
    found = {}
    for rows in parts:
        for row in rows:
            qid = row['question_id']
            if qid not in ids or qid in found: raise pipeline.IdentityError('预测含重复或额外题号')
            found[qid] = row
    if set(found) != set(ids): raise pipeline.IdentityError('预测漏题，不丢弃异常样本')
    return [found[qid] for qid in ids]


def resume_records(cfg, pcfg, questions, files):
    """只复用已落盘的完整题目记录；格式异常同样保留，不按答案挑选。"""
    runs = cfg.get('resume_runs', [])
    if not runs:
        return [], {}
    if not isinstance(runs, list) or len(runs) != len(set(runs)):
        raise ValueError('续跑来源须为不重复的运行目录列表')
    ids = [q.question_id for q in questions]
    texts = {q.question_id: q.question for q in questions}
    found, origins = {}, {}
    def identity(config):
        result = deepcopy(config)
        result.pop('runtime', None)
        result['retriever'].pop('approval_file', None)
        return result
    for rel in runs:
        source = pipeline.BASE.task.local(rel, ROOT/'artifacts/runs/03_benchmark/tempomed')
        manifest = json.loads((source/'manifest.json').read_text())
        status = json.loads((source/'status.json').read_text())
        if (status.get('state') not in ('failed', 'completed', 'completed_needs_review')
                or manifest['question_ids'] != ids or identity(manifest['pipeline_config']) != identity(pcfg)
                or manifest.get('execution_groups') != ['full']):
            raise pipeline.IdentityError('续跑来源尚在运行，或题目/检索/下游配置不同')
        # 仅允许本文件新增续跑调度；模型调用、Prompt、数据和索引不得改变。
        runner = str(Path(__file__).resolve().relative_to(ROOT))
        for path, expected in manifest['files'].items():
            if path in files and path != runner and files[path] != expected:
                raise pipeline.IdentityError('续跑前原输入或模型调用代码改变：' + path)
        paths = [source/'manifest.json', source/'status.json']
        for gpu in (0, 1):
            directory = source/'full'/f'gpu{gpu}'
            config = directory/'config.toml'
            config_rel = str(config.relative_to(ROOT))
            if manifest['worker_configs'].get(config_rel) != fingerprint(config):
                raise pipeline.IdentityError('原分卡配置身份变化')
            planned = tomllib.loads(config.read_text())['execution_question_ids']
            paths.append(config)
            prediction = directory/'predictions.jsonl'
            rows = read_rows(prediction) if prediction.exists() else []
            if [r['question_id'] for r in rows] != planned[:len(rows)]:
                raise pipeline.IdentityError('原预测不是已执行题目的完整前缀')
            for row in rows:
                qid = row['question_id']
                if qid not in texts or qid in found or row.get('question') != texts[qid]:
                    raise pipeline.IdentityError('原预测题目重复、未知或题面不同')
                found[qid] = row
                origins[qid] = str(prediction.relative_to(ROOT))
            paths.extend(p for p in (prediction, directory/'traces.jsonl', directory/'model_calls.jsonl') if p.exists())
        files.update({str(p.relative_to(ROOT)): fingerprint(p) for p in paths})
    return [found[qid] for qid in ids if qid in found], origins


def saved_requests(source, questions, budgets, count=8, longest=2):
    """只按题号/角色/输入长度选取r2真实调用；不读标签或筛选答对题。"""
    status = json.loads((source / 'status.json').read_text())
    manifest = json.loads((source / 'manifest.json').read_text())
    ids = [q.question_id for q in questions]
    if (not status['state'].startswith('completed') or manifest['question_ids'] != ids):
        raise pipeline.IdentityError('压力样本须来自同721题shuffle_1冻结r2')
    logs = [source / f'gpu{gpu}/model_calls.jsonl' for gpu in (0, 1)]
    first, long = {}, {role: [] for role in ROLES}
    def key(r): return (r['source_log'], r['asset_id'], r['call'])
    for path in logs:
        with path.open() as f:
            for line in f:
                row = json.loads(line); role = row['role']
                if row['question_id'] not in ids or role not in ROLES: raise pipeline.IdentityError('调用题号/角色未知')
                budget = budgets[role]
                # 同一预算内最长真实正常输入；超限记录仍在原r2，不伪造/截断成压力样本。
                if (row['raw'] is None or row['raw']['finish_reason'] != 'stop'
                        or row['input_tokens'] > budget.input_limit): continue
                expected = {'input_limit': budget.input_limit, 'context_limit': budget.context_limit,
                            'max_new_tokens': budget.max_new_tokens}
                if row['config'] != expected: raise pipeline.IdentityError('固定调用预算不是冻结r2')
                row = dict(row, source_log=str(path.relative_to(ROOT)))
                pair = (row['question_id'], role)
                # 仅保留足够的候选，不把整份大型model_calls读入内存。
                first.setdefault(pair, {'source_log': row['source_log'], 'asset_id': row['asset_id'],
                                        'call': row['call'], 'input_tokens': row['input_tokens']})
                long[role].append(row)
                long[role] = sorted(long[role], key=lambda x: (-x['input_tokens'], key(x)))[:longest]
    common = [qid for qid in ids if all((qid, role) in first for role in ROLES)][:count]
    if len(common) != count: raise pipeline.IdentityError('四角色共同固定输入不足，不能重复凑数')
    refs = [first[qid, role] for role in ROLES for qid in common]
    long_refs = [dict(source_log=r['source_log'], asset_id=r['asset_id'], call=r['call'],
                      input_tokens=r['input_tokens']) for role in ROLES for r in long[role]]
    if any(len(long[role]) != longest for role in ROLES): raise pipeline.IdentityError('最长样本不足')
    files = {str(p.relative_to(ROOT)): fingerprint(p) for p in [source/'manifest.json', source/'status.json', *logs]}
    return refs, long_refs, files


def prepare(config=DEFAULT):
    cfg = tomllib.loads(pipeline.BASE.task.local(config).read_text())
    if (cfg['timing_questions'] != 8 or cfg['replay_questions'] != 8 or cfg['longest_per_role'] != 2
            or cfg['batch_sizes'] != [1, 2, 4, 8] or cfg['runtime']['training'] or cfg['runtime']['automatic_retry']):
        raise ValueError('固定8题单/双卡、每角色2个长输入、batch1/2/4/8；不训练或重试')
    pcfg, questions, _, _, files = pipeline.prepare(cfg['pipeline_config'])
    if pcfg.get('evaluation_protocol') != pipeline.MULTITURN_PROTOCOL:
        raise ValueError('须使用冻结r2四轮协议')
    old = json.loads((pipeline.BASE.task.local(cfg['source_run'])/'manifest.json').read_text())
    local = tomllib.loads((ROOT/'configs/local.toml').read_text())
    for key in ('setr_round3_epoch1', 'qwen3_4b_instruct_2507'):
        previous = Path(old['models'][key])
        if not previous.is_absolute(): previous = ROOT/previous
        if pipeline.BASE.shared.model_path(local, key).resolve() != previous.resolve():
            raise pipeline.IdentityError('当前下游模型路径与冻结r2不同：' + key)
    budgets = pipeline.generation_configs(pcfg['generation'])
    refs, longest, source_files = saved_requests(pipeline.BASE.task.local(cfg['source_run']), questions, budgets)
    files.update(source_files)
    files[str(pipeline.BASE.task.local(config).relative_to(ROOT))] = fingerprint(pipeline.BASE.task.local(config))
    for path in [Path(__file__), Path(pipeline.__file__), Path(replay.__file__), Path(watch_gpu.__file__),
                 *pipeline.BASE.source_paths(pipeline.BASE.task.local(cfg['pipeline_config'])),
                 HERE/'online_retriever.py', HERE/'windows_client.py', HERE/'export.py',
                 HERE.parent/'source_context.py', HERE.parent/'run_gap_selection.py', pipeline.gap.ADAPTER_PATH,
                 ROOT/'configs/local.toml']:
        files[str(path.relative_to(ROOT))] = fingerprint(path)
    return cfg, pcfg, questions, refs, longest, files


def check_files(files):
    for rel, value in files.items():
        if fingerprint(ROOT / rel) != value: raise pipeline.IdentityError('输入或代码改变：' + rel)


def execution_groups(mode, runtime):
    """续排只允许suite已批准组的有序子集，不重复已完成组。"""
    suffix = runtime.get('execution_groups')
    if suffix is None:
        return SUITE if mode == 'suite' else (mode,)
    groups = tuple(suffix) if isinstance(suffix, list) else ()
    if (mode != 'suite' or not groups or len(set(groups)) != len(groups)
            or groups != tuple(g for g in SUITE if g in groups)):
        raise ValueError('续排仅支持suite原顺序的非空子集')
    return groups


def idle_wait_timeout(runtime):
    """配置0表示一直等空卡；其他运行仍保留原12小时默认值。"""
    hours = runtime.get('idle_wait_hours', 12)
    if type(hours) not in (int, float) or not math.isfinite(hours) or hours < 0:
        raise ValueError('idle_wait_hours须为非负有限数字，0表示不超时')
    return None if hours == 0 else hours


def idle_memory_limit(runtime):
    limit = runtime.get('max_idle_memory_mib', 0)
    if type(limit) is not int or not 0 <= limit <= 16:
        raise ValueError('max_idle_memory_mib须为0—16的整数')
    return limit


def choose_ready_group(pending, ready, allowed):
    """只挑已经批准且卡数匹配的组；双卡没空时跳过它做单卡组。"""
    if not ready: return None
    if len(set(ready)) != len(ready) or not set(ready) <= set(allowed):
        raise pipeline.IdentityError('就绪卡超出批准范围或重复')
    for group in pending:
        if group in ('dual', 'batch_dual', 'full'):
            if set(allowed) <= set(ready): return group, list(allowed)
        else:
            return group, [next(gpu for gpu in allowed if gpu in ready)]
    return None


def wait_before_models(physical_gpu, *, stop_paths=(), max_idle_memory_mib=0):
    """只在尚未加载模型时等资源；不重试模型、网络或任何关键错误。"""
    while True:
        if any(path.exists() for path in stop_paths):
            raise RuntimeError('本批STOP，停止等卡')
        try:
            if max_idle_memory_mib:
                idle_memory_limit({'max_idle_memory_mib':max_idle_memory_mib})
                if os.environ.get('CUDA_VISIBLE_DEVICES') != str(physical_gpu):
                    raise pipeline.IdentityError('用卡前必须绑定指定物理卡')
                snapshot = watch_gpu.read_snapshot((physical_gpu,))[physical_gpu]
                if not watch_gpu.is_idle(snapshot, max_memory_mib=max_idle_memory_mib):
                    raise pipeline.BASE.GpuBusyError('指定GPU仍有计算进程/利用率/显存占用')
                return snapshot
            return pipeline.BASE.probe_gpu(physical_gpu)
        except pipeline.BASE.GpuBusyError:
            print(f'[wait_before_models] GPU{physical_gpu}被占用，30秒后再查；未加载模型、不重试推理', flush=True)
            time.sleep(30)


def check_api_scope(pcfg, questions, mode, *, groups=None, execution_ids=None):
    groups = (SUITE if mode == 'suite' else (mode,)) if groups is None else groups
    qa_groups = [g for g in groups if g in ('single', 'dual', 'full')]
    if pcfg['backend'] != 'partner' or not qa_groups: return
    approval = json.loads(pipeline.BASE.task.local(pcfg['retriever']['approval_file']).read_text())
    bundle = pipeline.BASE.task.local(pcfg['bundle'])
    package = json.loads((bundle/'windows/full/manifest.json').read_text())
    r = pcfg['retriever']
    pipeline.online.client.require_operation(package, r['expected_collection'], r['expected_base_url'],
                                             r['embedding_model'], 'retrieve', approval)
    ids = [q.question_id for q in questions] if 'full' in qa_groups else timing_ids(questions)
    maximum = sum((len(questions) if g == 'full' else 8)*4 for g in qa_groups)
    if execution_ids is not None:
        if (mode != 'full' or groups != ('full',) or not execution_ids
                or len(execution_ids) != len(set(execution_ids)) or not set(execution_ids) <= set(ids)):
            raise ValueError('续跑API范围只能是本批全量中尚未完成的无重复题号')
        ids, maximum = execution_ids, len(execution_ids)*4
    if set(approval.get('approved_query_ids', [])) != set(ids) or approval.get('max_retrieve_requests') != maximum:
        raise ValueError('API批准题号/全批请求上限与本次模式不一致')


def load_requests(refs):
    requested = {(r['source_log'], r['asset_id'], r['call']) for r in refs}
    if len(requested) != len(refs): raise pipeline.IdentityError('固定调用重复')
    found = {}
    for rel in dict.fromkeys(r['source_log'] for r in refs):
        with pipeline.BASE.task.local(rel).open() as f:
            for line in f:
                row = json.loads(line); key = (rel, row['asset_id'], row['call'])
                if key in requested: found[key] = row
    if set(found) != requested: raise pipeline.IdentityError('固定调用缺失')
    return [found[(r['source_log'], r['asset_id'], r['call'])] for r in refs]


def batch_summary(path):
    measured = [r for r in read_rows(path) if r.get('phase') == 'measured']
    baseline = {(r['role'], o['request_id']): o['output_token_ids'] for r in measured
                if r['batch_target'] == 1 for o in r.get('outputs', [])}
    summaries = []
    for size in dict.fromkeys(r['batch_target'] for r in measured):
        rows = [r for r in measured if r['batch_target'] == size]
        outputs = [(r['role'], o) for r in rows for o in r.get('outputs', [])]
        summaries.append({'batch_size': size, 'seconds': sum(r['elapsed_seconds'] for r in rows),
            'sequences': sum(len(r['request_ids']) for r in rows),
            'invalid': sum(not o['view']['valid'] for _, o in outputs) +
                       sum(len(r['request_ids']) for r in rows if r.get('error')),
            'length_outputs': sum(o['raw']['finish_reason'] == 'length' for _, o in outputs),
            'changed_vs_batch1': sum(baseline.get((role, o['request_id'])) != o['output_token_ids'] for role,o in outputs),
            'peak_allocated_gib': max((r.get('peak_allocated_bytes', 0) for r in rows), default=0)/2**30})
    return summaries


def replay_worker(cfg, out):
    """仅重放真实已保存消息；不请求API，不运行检索，不计算新QA成绩。"""
    stop_paths = (ROOT/cfg['parent_run']/'STOP',)
    memory_limit = idle_memory_limit(cfg['runtime'])
    wait_before_models(cfg['physical_gpu'], stop_paths=stop_paths, max_idle_memory_mib=memory_limit)
    requests = load_requests(cfg['replay_requests'])
    budgets = pipeline.generation_configs(cfg['generation'])
    local = tomllib.loads((ROOT/'configs/local.toml').read_text())
    assets = tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    qwen, setr, _, _ = pipeline.BASE.verify_assets(local, assets)
    wait_before_models(cfg['physical_gpu'], stop_paths=stop_paths, max_idle_memory_mib=memory_limit)
    state = {'state': 'running', 'stage': 'load_models', 'started_at': now(), 'gpu_used': True,
             'fixed_input_replay': True, 'qa_accuracy': None, 'batches_completed': 0}
    pipeline.BASE.write_json(out/'status.json', state)
    try:
        backends = {asset: pipeline.TransformersChatBackend.from_local(path, asset_id=asset,
            model_type=kind, device='cuda:0', compute_dtype='bfloat16', call_sink=lambda _: None)
            for asset, path, kind in [('setr_round3_epoch1', setr, 'llama'),
                                     ('qwen3_4b_instruct_2507', qwen, 'qwen3')]}
        with (out/'batches.jsonl').open('x') as stream:
            if cfg.get('replay_warmup', False):
                for role in ROLES:
                    request = next(r for r in requests if r['role'] == role)
                    replay.generate_batch(backends[request['asset_id']], [request], budgets[role],
                        lambda row: replay.append(stream, dict(row, phase='warmup', physical_gpu=cfg['physical_gpu'])))
            all_invalid = 0
            for size in cfg['replay_batch_sizes']:
                started = time.monotonic(); invalid = 0; peak = 0
                for role in ROLES:
                    group = [r for r in requests if r['role'] == role]
                    for offset in range(0, len(group), size):
                        if (ROOT/cfg['parent_run']/'STOP').exists(): raise RuntimeError('本批STOP')
                        def sink(row):
                            row.update(batch_target=size, physical_gpu=cfg['physical_gpu'], phase='measured')
                            replay.append(stream, row)
                        try:
                            row = replay.generate_batch(backends[group[offset]['asset_id']], group[offset:offset+size],
                                                        budgets[role], sink)
                            invalid += sum(not r['view']['valid'] for r in row['outputs'])
                            peak = max(peak, row['peak_allocated_bytes'])
                        except pipeline.ORDINARY_ERRORS:
                            invalid += min(size, len(group)-offset)  # 原错误已由sink保存；不重试。
                        state['batches_completed'] += 1
                        state['stage'] = f'batch_{size}_{role}'
                        pipeline.BASE.write_json(out/'status.json', state)
                print(f'[batch] size={size} wall={time.monotonic()-started:.1f}s invalid={invalid} '
                      f'peak_allocated={peak/2**30:.2f}GiB; 固定输入，不是完整QA吞吐', flush=True)
                all_invalid += invalid
        state.update(state='completed_needs_review' if all_invalid else 'completed', stage='finished',
                     invalid_sequences=all_invalid)
    except BaseException as exc:
        state.update(state='failed', error_type=type(exc).__name__, error=str(exc)); raise
    finally:
        state['finished_at'] = now(); pipeline.BASE.write_json(out/'status.json', state)


def worker(config, run_dir):
    cfg_path = pipeline.BASE.task.local(config); cfg = tomllib.loads(cfg_path.read_text())
    pipeline.BASE.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    parent = pipeline.BASE.task.local(cfg['parent_run'])
    manifest = json.loads((parent/'manifest.json').read_text())
    rel = str(cfg_path.relative_to(ROOT))
    if (manifest['worker_configs'].get(rel) != fingerprint(cfg_path) or (parent/'STOP').exists()
            or cfg['runtime']['planned_run'] != run_dir): raise pipeline.IdentityError('子任务身份不符')
    check_files(manifest['files'])
    out = pipeline.BASE.task.local(run_dir)
    if (out/'status.json').exists(): raise FileExistsError('已有执行记录，不自动重启')
    if cfg.get('replay_requests'):
        replay_worker(cfg, out)
    else:
        pipeline.run(config, run_dir, pre_model_gpu_check=lambda gpu:
            wait_before_models(gpu, stop_paths=(parent/'STOP',),
                               max_idle_memory_mib=idle_memory_limit(cfg['runtime'])))
    check_files(manifest['files'])


def run(config, run_dir, mode, wait=False):
    cfg_path = pipeline.BASE.task.local(config); cfg = tomllib.loads(cfg_path.read_text())
    pipeline.BASE.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if (cfg['runtime']['planned_run'] != run_dir or cfg['runtime'].get('approved_mode') != mode
            or cfg['runtime'].get('approved_physical_gpus') not in ([0], [1], [0, 1])):
        raise ValueError('本批模式、卡号、目录必须明确批准')
    groups = execution_groups(mode, cfg['runtime'])
    if cfg.get('resume_runs') and mode != 'full':
        raise ValueError('仅支持已批准全量批次的独立续跑，不混入Smoke')
    wait_hours = idle_wait_timeout(cfg['runtime'])
    memory_limit = idle_memory_limit(cfg['runtime'])
    policy = cfg['runtime'].get('queue_policy', 'ordered')
    if policy not in ('ordered', 'available_cards_first'):
        raise ValueError('未知排队方式')
    cfg, pcfg, questions, refs, longest, files = prepare(config)
    reused, origins = resume_records(cfg, pcfg, questions, files)
    all_ids = [q.question_id for q in questions]
    pending_ids = [qid for qid in all_ids if qid not in origins]
    if not pending_ids:
        raise ValueError('所有题目已有完整记录，无需新增GPU运行')
    check_api_scope(pcfg, questions, mode, groups=groups,
                    execution_ids=pending_ids if cfg.get('resume_runs') else None)
    path = pipeline.BASE.task.local(run_dir, ROOT/'artifacts/runs/03_benchmark/tempomed')
    path.mkdir(parents=True, exist_ok=True)
    lock = (path/'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (path/'status.json').exists(): raise FileExistsError('已有运行状态，不重启')
    (path/'pid').write_text(str(os.getpid())+'\n')
    state = {'state': 'running', 'stage': 'preflight', 'started_at': now(), 'pid': os.getpid(),
             'mode': mode, 'training': False, 'automatic_retry': False,
             'questions_reused': len(reused), 'new_questions_total': len(pending_ids),
             'pending_groups':list(groups), 'completed_groups':[]}
    manifest = {'config': cfg, 'pipeline_config': pcfg, 'files': files, 'worker_configs': {},
                'execution_groups': list(groups),
                'question_ids': all_ids, 'groups': {}, 'training': False,
                'resume_runs': cfg.get('resume_runs', []),
                'reused_question_ids': [row['question_id'] for row in reused], 'prediction_sources': origins}
    write = lambda: pipeline.BASE.write_json(path/'status.json', state)
    write(); children = []
    try:
        with tarfile.open(path/'source_snapshot.tar.gz', 'x:gz') as archive:
            for rel in files:
                if rel.endswith(('.py', '.toml')) and not rel.startswith('artifacts/'):
                    archive.add(ROOT/rel, arcname=rel, recursive=False)
        pipeline.BASE.write_json(path/'manifest.json', manifest)
        pending = list(groups)
        while pending:
            children = []
            allowed = cfg['runtime']['approved_physical_gpus']
            dual_groups = ('dual', 'batch_dual', 'full')
            if any(g in dual_groups for g in pending) and allowed != [0,1]:
                raise ValueError('双卡组需要明确允许GPU0/1')
            require_all = all(g in dual_groups for g in pending) if policy == 'available_cards_first' else pending[0] in dual_groups
            state.update(stage='waiting_available' if policy == 'available_cards_first' else 'waiting_'+pending[0],
                         pending_groups=list(pending)); write(); check_files(files)
            if policy == 'available_cards_first':
                ready = watch_gpu.wait_for_idle(tuple(allowed), interval=30, confirmations=2,
                    require_all=require_all, max_wait_hours=wait_hours, once=not wait,
                    max_idle_memory_mib=memory_limit, return_ready=True)
                chosen = choose_ready_group(pending, ready, allowed)
                if chosen is None: raise RuntimeError('没有满足资源条件的任务，不抢占')
                group, gpus = chosen
            else:
                group = pending[0]
                selected = watch_gpu.wait_for_idle(tuple(allowed), interval=30, confirmations=2,
                    require_all=require_all, max_wait_hours=wait_hours, once=not wait,
                    max_idle_memory_mib=memory_limit)
                if selected is None: raise RuntimeError('显卡仍被占用；不自动抢占或重试')
                gpus = allowed if group in dual_groups else [selected]
            ids = pending_ids if group == 'full' else timing_ids(questions)
            partitions = split_ids(ids, len(gpus))
            is_replay = group in ('long', 'batch_single', 'batch_dual')
            selected_refs = longest if group == 'long' else refs
            sizes = [1] if group == 'long' else cfg['batch_sizes']
            check_files(files); group_path = path/group; group_path.mkdir()
            manifest['groups'][group] = {'gpus': gpus, 'question_ids': [] if is_replay else ids,
                'fixed_request_refs': selected_refs if is_replay else [], 'batch_sizes': sizes if is_replay else [1]}
            with ExitStack() as stack:
                for slot, gpu in enumerate(gpus):
                    out = group_path/f'gpu{gpu}'; out.mkdir(); child_cfg = deepcopy(pcfg)
                    child_cfg.update(physical_gpu=gpu, parent_run=run_dir, defer_scoring_to_parent=True,
                                     execution_question_ids=partitions[slot])
                    if child_cfg['backend'] == 'partner': child_cfg['retriever']['max_requests'] = len(partitions[slot])*4
                    if is_replay:
                        child_cfg.update(replay_requests=selected_refs, replay_batch_sizes=sizes,
                                         replay_warmup=group != 'long')
                    config_out = out/'config.toml'; child_run = str(out.relative_to(ROOT)); child_rel = str(config_out.relative_to(ROOT))
                    child_cfg['runtime'].update(gpu_execution_approved=True, approved_run=child_run,
                        approved_config=child_rel, planned_run=child_run, max_idle_memory_mib=memory_limit)
                    write_toml(config_out, child_cfg)
                    manifest['worker_configs'][child_rel] = fingerprint(config_out)
                pipeline.BASE.write_json(path/'manifest.json', manifest)
                group_started = time.monotonic()
                for gpu in gpus:
                    out = group_path/f'gpu{gpu}'; log = stack.enter_context((out/'run.log').open('x'))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                        PARTNER_RAG_BASE_URL=pcfg['retriever'].get('expected_base_url', ''),
                        PARTNER_RAG_COLLECTION=pcfg['retriever'].get('expected_collection', ''),
                        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
                    children.append(subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                        '--worker', '--config', str((out/'config.toml').relative_to(ROOT)), '--run-dir',
                        str(out.relative_to(ROOT))], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
                state.update(stage=group, worker_pids=[c.pid for c in children]); write()
                while any(c.poll() is None for c in children):
                    if (path/'STOP').exists() or any(c.poll() not in (None, 0) for c in children):
                        raise RuntimeError('本批子任务关键错误/STOP，停止后续组，不重试')
                    time.sleep(1)
                if any(c.returncode != 0 for c in children): raise RuntimeError('子任务失败，不运行后一组')
                for gpu in gpus:
                    child_status = json.loads((group_path/f'gpu{gpu}'/'status.json').read_text())
                    if not child_status['state'].startswith('completed'):
                        raise pipeline.IdentityError('子任务缺少完成状态，不运行后一组')
            check_files(files)
            wall = time.monotonic()-group_started
            if not is_replay:
                parts = [read_rows(group_path/f'gpu{g}/predictions.jsonl') for g in gpus]
                new_results = merge_predictions(ids, parts)
                results = merge_predictions(all_ids, [reused, new_results]) if reused else new_results
                score_ids = all_ids if reused else ids
                with (group_path/'predictions.jsonl').open('x') as stream:
                    for row in results: replay.append(stream, row)
                labels = [r for r in read_rows(ROOT/pcfg['evaluation_labels']) if r['question_id'] in score_ids]
                score = pipeline.BASE.task.score_rows(labels, results)
                qa = sum(r['elapsed_seconds'] for r in new_results)
                parallel_qa = max(sum(r['elapsed_seconds'] for r in part) for part in parts)
                # 将检查/加载作为固定开销，不把每8题都重新加载的开销放大到721题。
                estimate = max(0, wall-parallel_qa) + parallel_qa*721/len(ids)
                print(f'[score] {group} {score["counts"]} ACC={score["accuracy"]:.2%}; '
                      f'wall={wall:.1f}s sum_question={qa:.1f}s; full721_estimate={estimate:.0f}s '
                      '(小样本估计，另看轮数/输出分布)', flush=True)
                manifest['groups'][group].update(wall_seconds=wall, question_seconds=qa,
                    reused_predictions=len(reused), new_predictions=len(new_results),
                    full721_estimate_seconds=estimate,
                    score={k: v for k,v in score.items() if k != 'details'})
            else:
                print(f'[replay] {group} wall={wall:.1f}s; 不计为QA成绩，不据此直接估全量加速', flush=True)
                manifest['groups'][group]['wall_seconds'] = wall
                for gpu in gpus:
                    summary = batch_summary(group_path/f'gpu{gpu}'/'batches.jsonl')
                    for row in summary:
                        print(f'[GPU{gpu}] batch={row["batch_size"]} sequences={row["sequences"]} '
                              f'seconds={row["seconds"]:.1f} invalid={row["invalid"]} '
                              f'length={row["length_outputs"]} changed_vs_batch1={row["changed_vs_batch1"]} '
                              f'peak={row["peak_allocated_gib"]:.2f}GiB', flush=True)
            pipeline.BASE.write_json(path/'manifest.json', manifest)
            pending.remove(group)
            state['completed_groups'].append(group)
            state['pending_groups'] = list(pending)
            write()
        state.update(state='completed', stage='finished')
    except BaseException as exc:
        (path/'STOP').touch()
        for child in children:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
        state.update(state='failed', error_type=type(exc).__name__, error=str(exc)); raise
    finally:
        state['finished_at'] = now(); write(); lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT); parser.add_argument('--run-dir')
    parser.add_argument('--mode', choices=MODES, default='suite')
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--worker', action='store_true')
    parser.add_argument('--wait-for-idle', action='store_true')
    args = parser.parse_args()
    if args.worker:
        if not args.run_dir: parser.error('子任务缺少run-dir')
        return worker(args.config, args.run_dir)
    if args.execute:
        if not args.run_dir: parser.error('执行需指定本批run-dir')
        return run(args.config, args.run_dir, args.mode, args.wait_for_idle)
    cfg, pcfg, questions, refs, longest, _ = prepare(args.config)
    ids = timing_ids(questions)
    print('[CPU] 721题/35906块；4轮/Top20；原SetR提示/严格解析；无联网、权重加载或GPU')
    print('单卡8题；双卡同8题4+4；全量双卡361+360；每卡问答batch=1')
    print('固定输入batch1/2/4/8：每角色8条，共32条；长输入每角色2条，共8条')
    print('测速idx：', [x.split(':idx:')[1].split(':')[0] for x in ids])
    print('最长输入token：', [r['input_tokens'] for r in longest])
    print('所有批次批准保持关闭；--wait-for-idle仅在本批明确获批后使用。')


if __name__ == '__main__':
    main()
