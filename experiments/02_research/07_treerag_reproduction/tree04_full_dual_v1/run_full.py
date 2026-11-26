"""CPU preparation by default. A separately approved dual-GPU Tree A full run.

The accepted single-GPU entry and its frozen history are never modified. Workers
reuse its exact Retriever, loop, roles, prompts, source wrapper and scorer.
"""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from importlib import import_module
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
BASE = 'experiments.02_research.07_treerag_reproduction.'
M = import_module(BASE + 'tree04_full_v1.pipeline')
HERE = Path(__file__).parent
CONFIG = HERE / 'full.toml'
ROLE_KEYS = ('setr', 'extractor', 'judge', 'reasoner')


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write_status(path, row):
    row['updated_at'] = stamp()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def shards(ids):
    if len(ids) != 721 or len(set(ids)) != 721:
        raise ValueError('Exactly 721 unique frozen questions are required')
    return {str(gpu): ids[gpu::2] for gpu in (0, 1)}


def merge_rows(ids, parts):
    if len(ids) != len(set(ids)):
        raise ValueError('Expected questions are duplicated')
    allowed = set(ids); found = {}
    for rows in parts:
        for row in rows:
            qid = row['question_id']
            if qid not in allowed or qid in found:
                raise ValueError('Duplicate or foreign question in worker predictions')
            found[qid] = row
    if set(found) != allowed:
        raise ValueError('Worker predictions are incomplete; do not score missing rows')
    return [found[qid] for qid in ids]


def budget(n):
    return dict(maximum_retrieval_calls=n * 4, maximum_generation_calls=n * 13,
                maximum_rerank_pairs=n * 4 * 128)


class CallBudget:
    """Check before invoking any real backend, including unsuccessful attempts."""
    def __init__(self, limits):
        self.limits = limits
        self.used = Counter()

    def take(self, kind, n=1):
        if type(n) is not int or n < 1 or kind not in self.limits:
            raise RuntimeError('Unknown or invalid resource counter')
        if self.used[kind] + n > self.limits[kind]:
            raise RuntimeError('Approved resource budget exceeded: ' + kind)
        self.used[kind] += n


def prepare(run):
    cfg = tomllib.loads(CONFIG.read_text())
    if (cfg['physical_gpus'] != [0, 1] or cfg['question_count'] != 721
            or cfg['qa_batch_size'] != 1 or cfg['automatic_retry']
            or cfg['automatic_next_stage'] or cfg['reuse_smoke_predictions']):
        raise ValueError('Only the explicit dual-GPU frozen full plan is supported')
    reference = ROOT / cfg['reference_smoke']
    template = ROOT / cfg['full_template']
    smoke, _ = M.validate(reference)
    full, _ = M.validate(template)
    status = json.loads((reference / 'gpu_run_01/status.json').read_text())
    receipt = json.loads((reference / 'cpu_acceptance_01/receipt.json').read_text())
    if status['state'] != 'completed' or status['completed'] != 5 or receipt['status'] != 'cpu_acceptance_passed':
        raise ValueError('The real five-question Smoke must have completed CPU acceptance')
    # Readiness is not checkpoint selection: no requirement on Smoke QA accuracy.
    for key in ('models', 'model_revisions', 'qwen_revision', 'setr_checkpoint',
                'reranker_revision', 'generation', 'loop', 'downstream_configuration',
                'seed_top_k', 'max_pool', 'final_top_k', 'max_turns', 'judge_lora'):
        if smoke[key] != full[key]:
            raise ValueError('Full changes a Smoke component: ' + key)
    plan = deepcopy(full)
    plan.update(schema=cfg['schema'], gpu_count=2, physical_gpus=[0, 1],
                shards=shards(full['question_ids']), qa_batch_size=1,
                hard_limit_seconds=cfg['hard_limit_seconds'],
                per_operation_seconds=cfg['per_operation_seconds'],
                wait_hours=cfg['wait_hours'], estimated_hours=cfg['estimated_hours'],
                device_policy='Both A10080GB strictly idle, twice 30s; parent locks both; worker preload rechecks UUID and idle',
                smoke_predictions_reused=False, automatic_retry=False, automatic_next_stage=False,
                reference_smoke=str(reference), full_template=str(template),
                expected_peak_allocated_gib_smoke_only=receipt['peak_allocated_bytes'] / 2**30,
                estimate_caveat='5-question mean 1.6 turns: linear dual extrapolation about 6h, not a full-data prediction; plan 8-16h with a 36h hard limit.')
    plan['worker_budgets'] = {g: budget(len(ids)) for g, ids in plan['shards'].items()}
    plan['git_head'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout.strip()
    plan['code_identity_policy'] = 'Git HEAD plus hashes and snapshot of actual working-tree source files'
    plan['files'][str(CONFIG)] = M.S.identity(CONFIG)
    protected = [reference / name for name in ('manifest.json', 'gpu_approval.json', 'source_snapshot.tar.gz', 'cpu_acceptance_01/receipt.json')]
    protected += list((reference / 'gpu_run_01').glob('*'))
    protected += [template / 'manifest.json', template / 'gpu_approval.json']
    plan['protected_history'] = {str(p): M.S.identity(p) for p in protected if p.is_file()}
    plan['code'][str(Path(__file__).resolve())] = M.S.identity(Path(__file__).resolve())
    plan['code'][str(ROOT / 'scripts/watch_gpu.py')] = M.S.identity(ROOT / 'scripts/watch_gpu.py')
    run.mkdir(parents=True, exist_ok=False)
    M.S.write(run / 'manifest.json', plan)
    M.S.write(run / 'gpu_approval.json', dict(approved=False, closed=False, scope='full',
        manifest=M.S.identity(run / 'manifest.json'), question_ids=plan['question_ids'],
        shards=plan['shards'], physical_gpus=[0, 1], hard_limit_seconds=plan['hard_limit_seconds'],
        **budget(721)))
    with tarfile.open(run / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in plan['code']:
            archive.add(name, arcname=str(Path(name).relative_to(ROOT)), recursive=False)
    print('CPU full plan prepared: 721 new QA, GPU0=361, GPU1=360; GPU not approved', flush=True)


def validate(run, *, approved=False):
    plan = json.loads((run / 'manifest.json').read_text())
    approval = json.loads((run / 'gpu_approval.json').read_text())
    if (plan['schema'] != 'tree_route_a_dual_full_v1' or plan['scope'] != 'full'
            or plan['question_count'] != 721 or plan['shards'] != shards(plan['question_ids'])
            or plan['physical_gpus'] != [0, 1] or plan['gpu_count'] != 2
            or plan['qa_batch_size'] != 1 or plan['seed_top_k'] != 20
            or plan['max_pool'] != 128 or plan['final_top_k'] != 20 or plan['max_turns'] != 4
            or plan['judge_lora'] is not None or plan['label_hard_filter']
            or plan['smoke_predictions_reused'] or plan['new_corpus_embeddings'] != 0
            or plan['api_calls'] != 0 or plan['training']
            or plan['automatic_retry'] or plan['automatic_next_stage']
            or plan['hard_limit_seconds'] != 129600 or plan['per_operation_seconds'] != 300
            or plan['worker_budgets'] != {g: budget(len(ids)) for g, ids in plan['shards'].items()}
            or any(plan[k] != v for k, v in budget(721).items())):
        raise ValueError('Full-data identity, method, shard or resource budget changed')
    if approved and (approval.get('approved') is not True or approval.get('closed') is not False
            or approval.get('scope') != 'full' or approval.get('manifest') != M.S.identity(run / 'manifest.json')
            or approval.get('question_ids') != plan['question_ids'] or approval.get('shards') != plan['shards']
            or approval.get('physical_gpus') != [0, 1]
            or approval.get('hard_limit_seconds') != plan['hard_limit_seconds']
            or any(approval.get(k) != v for k, v in budget(721).items())):
        raise PermissionError('This exact dual-GPU 721-question full batch is not approved')
    for name, expected in {**plan['files'], **plan['code'], **plan['protected_history']}.items():
        if M.S.identity(Path(name)) != expected:
            raise ValueError('Frozen code/data/history changed: ' + name)
    for name, expected in plan['inputs'].items():
        if M.P.C.P.fingerprint(ROOT / name) != expected:
            raise ValueError('Baseline data changed: ' + name)
    smoke = json.loads((Path(plan['reference_smoke']) / 'manifest.json').read_text())
    for key in ('models', 'model_revisions', 'qwen_revision', 'setr_checkpoint', 'reranker_revision',
                'generation', 'loop', 'downstream_configuration'):
        if plan[key] != smoke[key]:
            raise ValueError('Full cannot silently change a Smoke component: ' + key)
    template = json.loads((Path(plan['full_template']) / 'manifest.json').read_text())
    for key in ('question_ids', 'corpus_chunks', 'documents', 'bounding_policy', 'qwen_live_tree_calls'):
        if plan[key] != template[key]:
            raise ValueError('Full cannot change the canonical dataset/method: ' + key)
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())['models']
    for alias, key in [('setr', 'setr_round3_epoch1'), ('qwen', 'qwen3_4b_instruct_2507'), ('bge', 'bge_m3')]:
        if str(local[key]) != plan['models'][alias]:
            raise ValueError('Actual model path differs from frozen Smoke: ' + alias)
    return plan, approval


def stop_children(children):
    """Only Popen handles created by this parent; never scan/kill other GPU PIDs."""
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        if child.poll() is None:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=10)


def wait_children(children, *, deadline, progress, sleeper=time.sleep, clock=time.monotonic):
    while True:
        codes = [child.poll() for child in children]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError('Worker critical error; stop this batch without retry')
        progress()
        if all(code == 0 for code in codes):
            return
        if clock() >= deadline:
            raise TimeoutError('Full batch hard time limit exceeded')
        sleeper(1)


def execute(run):
    plan, approval = validate(run, approved=True)  # No CUDA/probe/output before approval.
    output = run / 'gpu_run_01'
    output.mkdir(exist_ok=False)
    status = dict(state='running', stage='waiting_for_both_gpus', completed=0, total=721,
                  started_at=stamp(), pid=os.getpid(), automatic_retry=False)
    start = time.monotonic(); children = []; locks = []
    def update():
        status['workers'] = {}
        for gpu in (0, 1):
            file = output / f'gpu{gpu}/status.json'
            if file.exists():
                status['workers'][str(gpu)] = json.loads(file.read_text())
        status['completed'] = sum(x.get('completed', 0) for x in status['workers'].values())
        write_status(output / 'status.json', status)
    def interrupted(*_):
        raise InterruptedError('Full batch interrupted; do not restart automatically')
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        lock = (run / 'run.lock').open('a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(lock)
        update()
        from scripts.watch_gpu import wait_for_idle, read_snapshot, is_idle
        wait_for_idle((0, 1), interval=30, confirmations=2, require_all=True,
                      max_wait_hours=plan['wait_hours'], max_idle_memory_mib=0)
        lock_dir = ROOT / 'artifacts/tmux/tree04_parallel_gpu_locks'
        lock_dir.mkdir(parents=True, exist_ok=True)
        for gpu in (0, 1):
            lock = (lock_dir / f'gpu{gpu}.lock').open('a+')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                lock.close(); raise
            locks.append(lock)
        snapshot = read_snapshot((0, 1))
        if any(not is_idle(x, max_memory_mib=0) for x in snapshot.values()):
            raise RuntimeError('A GPU became occupied before worker launch')
        deadline = time.monotonic() + plan['hard_limit_seconds']
        M.S.write(output / 'launch.json', dict(parent_pid=os.getpid(), manifest=M.S.identity(run / 'manifest.json'),
            snapshot=snapshot, deadline_monotonic=deadline, started_at=stamp()))
        with ExitStack() as stack:
            for gpu in (0, 1):
                folder = output / f'gpu{gpu}'; folder.mkdir(exist_ok=False)
                log = stack.enter_context((folder / 'run.log').open('x'))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1',
                    TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                    OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
                children.append(subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                    '--run', str(run), '--worker', str(gpu)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
            status.update(stage='workers', worker_pids=[x.pid for x in children]); update()
            print('[start] new QA=721; GPU0=361 GPU1=360; no Smoke predictions reused', flush=True)
            wait_children(children, deadline=deadline, progress=update)
        validate(run, approved=True)
        parts = []
        costs = {}
        for gpu in (0, 1):
            folder = output / f'gpu{gpu}'
            final = json.loads((folder / 'status.json').read_text())
            if final['state'] != 'completed' or final['completed'] != len(plan['shards'][str(gpu)]):
                raise ValueError('Worker did not finish its exact shard')
            rows = M.R.read_rows(folder / 'predictions.jsonl')
            if [x['question_id'] for x in rows] != plan['shards'][str(gpu)]:
                raise ValueError('Worker output order or identity changed')
            parts.append(rows); costs[str(gpu)] = final
        merged = merge_rows(plan['question_ids'], parts)
        M.write_rows(output / 'predictions.jsonl', merged)
        # Only after both inference files are closed and all 721 rows are verified.
        labels = [x for x in M.R.read_rows(M.R.BASE.task.local(plan['downstream_configuration']['evaluation_labels']))
                  if x['question_id'] in set(plan['question_ids'])]
        evaluation = M.R.BASE.task.score_rows(labels, merged)
        M.S.write(output / 'evaluation.json', evaluation)
        M.S.write(output / 'cost.json', dict(workers=costs, active_elapsed_seconds=plan['hard_limit_seconds'] - (deadline-time.monotonic()),
            wall_elapsed_seconds=time.monotonic()-start, new_corpus_embeddings=0, api_calls=0, training=False))
        status.update(state='completed', stage='finished', completed=721, accuracy=evaluation['accuracy'],
                      counts=evaluation['counts'], elapsed_seconds=time.monotonic()-start)
        update()
        print('[completed]', json.dumps(dict(counts=evaluation['counts'], accuracy=evaluation['accuracy']), ensure_ascii=False), flush=True)
    except BaseException as error:
        stop_children(children)
        status.update(state='failed', stage='stopped_no_retry', error_type=type(error).__name__, error=str(error))
        update()
        raise
    finally:
        for lock in reversed(locks):
            lock.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        approval.update(approved=False, closed=True, closed_at=stamp())
        (run / 'gpu_approval.json').write_text(json.dumps(approval, ensure_ascii=False, indent=2)+'\n')


def worker_context(run, plan, gpu):
    if gpu not in (0, 1) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise PermissionError('Worker must use its explicit physical GPU')
    launch = json.loads((run / 'gpu_run_01/launch.json').read_text())
    if (launch['parent_pid'] != os.getppid()
            or launch['manifest'] != M.S.identity(run / 'manifest.json')):
        raise PermissionError('Worker may only be started by its approved live parent')
    return launch


def question_row(question, cfg, ports, trace_sink):
    """Preserve ordinary invalid results; let critical errors stop the worker."""
    from medical_conflict_rag.contracts import LoopConfig
    try:
        result = M.R.gap.ADAPTER.run_gap_pipeline(question.question_id, question.question,
            LoopConfig(**cfg['loop']), ports, trace_sink=trace_sink)
        return dict(question_id=question.question_id, question=question.question, answer=result.final_answer,
            stop_reason=result.stop_reason, turns=len(result.traces),
            final_evidence=[asdict(e) for e in result.memory.view()])
    except M.R.ORDINARY_ERRORS as error:
        return dict(question_id=question.question_id, answer=None, stop_reason='sample_processing_error',
                    error=dict(type=type(error).__name__, message=str(error)))


def worker(run, gpu):
    plan, _ = validate(run, approved=True)
    launch = worker_context(run, plan, gpu)  # Before device probe or weights.
    folder = run / f'gpu_run_01/gpu{gpu}'
    if (folder / 'status.json').exists():
        raise FileExistsError('Worker has already started; no automatic restart')
    ids = plan['shards'][str(gpu)]
    status = dict(state='running', stage='prepare_inputs', completed=0, total=len(ids),
                  physical_gpu=gpu, started_at=stamp(), pid=os.getpid())
    counts = CallBudget(plan['worker_budgets'][str(gpu)])
    roles_used = Counter(); tokens = Counter(); current = {'question_id': None}
    start = time.monotonic(); deadline = launch['deadline_monotonic']
    def state(stage):
        status.update(stage=stage, active_question=current['question_id'], model_calls=dict(roles_used),
                      input_tokens=tokens['input'], output_tokens=tokens['output'],
                      resource_attempts=dict(counts.used), elapsed_seconds=time.monotonic()-start)
        write_status(folder / 'status.json', status)
        print('[stage]', stamp(), stage, status['completed'], '/', status['total'], flush=True)
    def timeout(*_):
        raise TimeoutError('Approved worker operation or batch time budget exhausted')
    def interrupted(*_):
        raise InterruptedError('Parent stopped this worker; partial traces retained')
    previous = {sig: signal.signal(sig, handler) for sig, handler in
                [(signal.SIGALRM, timeout), (signal.SIGTERM, interrupted), (signal.SIGINT, interrupted)]}
    def arm(per_operation=False):
        remaining = M.remaining_seconds(deadline)
        signal.alarm(min(remaining, plan['per_operation_seconds']) if per_operation else remaining)
    try:
        arm(); state('prepare_inputs')
        cfg, all_questions, corpus, catalog, _ = M.R.prepare(M.REFERENCE)
        selected = [q for q in all_questions if q.question_id in set(ids)]
        if [q.question_id for q in selected] != ids:
            raise ValueError('Shard questions differ from the full frozen inputs')
        local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
        assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
        state('verify_existing_models')
        qwen_path, setr_path, _, _ = M.R.BASE.verify_assets(local, assets)
        pilot = import_module(BASE + 'pilot')
        checker = import_module('scripts.download_public_models').identity
        reranker_asset = json.loads((M.HERE.parent / 'reranker_asset.json').read_text())
        reranker_path = Path(plan['models']['reranker'])
        for entry in reranker_asset['files']:
            checker(reranker_path / entry['path'], entry)
        from scripts.watch_gpu import read_snapshot, is_idle
        device = read_snapshot((gpu,))[gpu]
        if device['uuid'] != launch['snapshot'][str(gpu)]['uuid'] or not is_idle(device, max_memory_mib=0):
            raise RuntimeError('Assigned GPU became occupied; stop before loading')
        M.S.write(folder / 'preload_gpu_check.json', device)
        from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex
        from medical_conflict_rag.generation import TransformersChatBackend, generation_configs
        from medical_conflict_rag.model_ports import ModelPorts, SetRSelector
        class CountedBackend(TransformersChatBackend):
            def generate(self, messages, *, role, config):
                counts.take('maximum_generation_calls'); arm(per_operation=True)
                try:
                    return super().generate(messages, role=role, config=config)
                finally:
                    arm()
        class CountedReranker(pilot.LocalReranker):
            def __call__(self, query, candidates):
                counts.take('maximum_rerank_pairs', len(candidates))
                return super().__call__(query, candidates)
        state('load_models')
        encoder = BgeM3Encoder.from_local(Path(plan['models']['bge']), expected_revision=assets['bge_m3']['revision'],
            device='cuda:0', compute_dtype='bfloat16', batch_size=8, max_length=8192)
        index = DenseIndex.load(M.P.INDEX, tuple(corpus.values()), encoder.spec)
        tree = M.P.T.TreeIndex.load(M.P.NATIVE)
        reranker = CountedReranker.from_local(reranker_path, device='cuda:0', max_length=8192, batch_size=1)
        with ExitStack() as stack:
            streams = {name: stack.enter_context((folder / (name+'.jsonl')).open('x')) for name in
                       ('model_calls', 'traces', 'retrieval_calls', 'predictions')}
            def append(name, row):
                streams[name].write(json.dumps(row, ensure_ascii=False)+'\n'); streams[name].flush()
            def call_sink(row):
                roles_used[row['role']] += 1
                tokens.update(input=row.get('input_tokens', 0), output=row.get('output_tokens', 0))
                row = dict(question_id=current['question_id'], physical_gpu=gpu, **row,
                           peak_reserved_bytes=reranker.torch.cuda.max_memory_reserved('cuda:0'))
                status['peak_allocated_bytes'] = max(status.get('peak_allocated_bytes', 0), row.get('peak_allocated_bytes', 0))
                status['peak_reserved_bytes'] = row['peak_reserved_bytes']
                append('model_calls', row)
            class LoggedRetriever(M.Retriever):
                def retrieve(self, query, turn):
                    counts.take('maximum_retrieval_calls'); arm(per_operation=True)
                    append('retrieval_calls', dict(question_id=current['question_id'], event='attempt', query=query,
                                                  turn=turn, call=counts.used['maximum_retrieval_calls']))
                    tick = time.monotonic()
                    hits = super().retrieve(query, turn)
                    append('retrieval_calls', dict(question_id=current['question_id'], **self.last_trace,
                        retrieval_seconds=time.monotonic()-tick, reranker_cost=reranker.records[-1]))
                    arm(); return hits
            retriever = LoggedRetriever(tree, index, encoder, reranker, rows=M.S.rows(M.DATA/'row_units.jsonl'),
                labels=M.S.rows(M.LABELS/'navigation_labels.jsonl'), max_pool=128)
            setr = CountedBackend.from_local(setr_path, asset_id='setr_round3_epoch1', model_type='llama',
                device='cuda:0', compute_dtype='bfloat16', call_sink=call_sink)
            qwen = CountedBackend.from_local(qwen_path, asset_id='qwen3_4b_instruct_2507', model_type='qwen3',
                device='cuda:0', compute_dtype='bfloat16', call_sink=call_sink)
            budgets = generation_configs(cfg['generation'])
            roles = M.R.BASE.task.McqRoles(qwen, {k: budgets[k] for k in ('extractor', 'judge', 'reasoner')},
                citation_id_mode=cfg['generation']['citation_id_mode'], document_order_mode=cfg['generation']['document_order_mode'])
            ports = M.R.wrap_ports(ModelPorts(retriever, SetRSelector(setr, budgets['setr']), roles), corpus, catalog,
                setr_output_mode='original', empty_policy='strict')
            state('models_ready'); cache = {}
            def trace_sink(row):
                M.R.BASE.save_trace(row, corpus, cache, streams['traces'])
            for q in selected:
                current['question_id'] = q.question_id; state('question_begin'); tick = time.monotonic(); arm()
                if os.getppid() != launch['parent_pid']:
                    raise RuntimeError('Approved parent exited; stop this worker')
                row = question_row(q, cfg, ports, trace_sink)
                row.update(elapsed_seconds=time.monotonic()-tick, clinical_support_verified=False)
                append('predictions', row); status['completed'] += 1; state('question_done')
            validate(run, approved=True)
        status.update(state='completed'); state('finished')
    except BaseException as error:
        status.update(state='failed', error_type=type(error).__name__, error=str(error)); state('stopped_no_retry')
        raise
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--worker', type=int, choices=[0, 1], help=argparse.SUPPRESS)
    args = parser.parse_args(); run = args.run.resolve()
    if not run.is_relative_to(ROOT/'artifacts/runs/02_research/07_treerag_reproduction'):
        parser.error('Use a new independent Tree run directory')
    if args.check:
        validate(run); print('CPU full identity checks passed; no GPU/model/API calls')
    elif args.execute:
        execute(run)
    elif args.worker is not None:
        worker(run, args.worker)
    else:
        prepare(run)


if __name__ == '__main__':
    main()
