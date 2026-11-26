"""Public free-text QA preparation; real model/API execution is separately gated.

Controlled extension, NOT official S2G reproduction. No labels are read here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/03_benchmark/common')]
from s2g_partner_service import (Session, S2gRetriever, collection_lock, append,
    binding, check_bundle, fingerprint, read_jsonl, write_json, online_module)
from medical_conflict_rag.contracts import IdentityError, LoopConfig, RawOutput
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend
from medical_conflict_rag.model_ports import ModelPorts, QwenRoles, SetRSelector
from medical_conflict_rag.pipeline import run_pipeline, run_simulation


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


DOWNSTREAM = module('public_llama_downstream', Path(__file__).with_name('ports.py'))
GAP = module('public_full_gap', ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py')
SOURCE = module('public_source_context', ROOT / 'experiments/03_benchmark/tempomed/source_context.py')
BUDGETS = {'setr': GenerationConfig(16384, 20480, 4096),
    'extractor': GenerationConfig(7168, 8192, 1024),
    'judge': GenerationConfig(32768, 36864, 1024),
    'reasoner': GenerationConfig(7168, 8192, 1024)}
LOOP = LoopConfig(strategy='A', candidate_limit=20, old_max=0, new_min=4,
    pool_order='old_first', novelty='retrieval_batch', max_turns=4, query_mode='full_gap_v1')


class PassageMetadata:
    """Released passage title only. Never invent Wikipedia article/version dates."""
    def __init__(self, catalog): self.catalog = catalog

    def metadata(self, document_id):
        chunk = self.catalog[document_id]
        return {'document_id': document_id, 'title': chunk['section_path'],
            'publication_year_as_released': None,
            'year_mentions_in_title': sorted(set(re.findall(r'\b(?:19|20)\d{2}\b', chunk['section_path']))),
            'confirmed_guideline_version': None, 'effective_date': None, 'version_relationship': None}


class FixturePorts(ModelPorts):
    simulation = True

    def __init__(self, retriever, selector, roles):
        self.retriever, self.selector, self.roles = retriever, selector, roles
        self.runtime = {'model_weights_loaded': False, 'gpu_used': False}


def assemble(retriever, setr, llama, judge, output, *, fixture=False):
    """Reuse original SetR, original Judge, source wrapper and full Gap wrappers."""
    router = DOWNSTREAM.DownstreamRouter(llama, judge,
        sink=lambda record: append(output / 'judge_calls.jsonl', {
            **record, **(retriever.question_context or {}), 'turn': retriever.last_turn,
            'cpu_fixture': fixture}))
    backend = SOURCE.SourceContextBackend(router, retriever.catalog, PassageMetadata(retriever.chunks))
    roles = QwenRoles(backend, {k: v for k, v in BUDGETS.items() if k != 'setr'},
                      citation_id_mode='call_local', document_order_mode='per_turn')
    cls = FixturePorts if fixture else online_module().OnlinePartnerPorts
    base = cls(retriever, SetRSelector(setr, BUDGETS['setr']), roles)
    return GAP.ExtractorGapPorts(base)


def run_questions(questions, retriever, ports, output, *, fixture=False):
    """Same state machine in both modes. A missing/invalid answer remains a scored row."""
    records = []
    for row in questions:
        qid, question = row['query_id'], row['Question']
        started = time.monotonic()
        retriever.begin_question(qid, question)
        ports.reset(qid, question)

        def trace_sink(trace):
            ports.accept_trace(trace)
            append(output / 'traces.jsonl', trace)

        try:
            run = run_simulation if fixture else run_pipeline
            state = run(qid, question, LOOP, ports, trace_sink=trace_sink)
            answer = state.final_answer
            record = {'question_id': qid, 'status': 'ok' if answer is not None else 'invalid',
                'answer': answer['answer'] if answer is not None else '',
                'citation_ids': answer['citation_ids'] if answer is not None else [],
                'stop_reason': state.stop_reason, 'turns': len(state.traces),
                'elapsed_seconds': time.monotonic() - started, 'cpu_fixture': fixture}
            append(output / 'predictions.jsonl', record)
            records.append(record)
        except Exception as error:
            append(output / 'critical_failure.jsonl', {'question_id': qid,
                'error_type': type(error).__name__, 'message': str(error), 'cpu_fixture': fixture})
            raise  # No automatic restart, re-query, or replacement answer.
    return records


def source_code():
    paths = [Path(__file__), Path(__file__).with_name('ports.py'),
        ROOT / 'experiments/03_benchmark/common/s2g_partner_service.py',
        ROOT / 'experiments/03_benchmark/common/prepare_s2g_partner.py',
        ROOT / 'experiments/03_benchmark/tempomed/partner_rag/online_retriever.py',
        ROOT / 'experiments/03_benchmark/tempomed/partner_rag/windows_client.py',
        ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py',
        ROOT / 'experiments/02_research/07_gap_selection/preview_inputs.py',
        ROOT / 'experiments/03_benchmark/tempomed/source_context.py']
    paths += sorted((ROOT / 'src/medical_conflict_rag').glob('*.py'))
    # Dynamic imports in the old wrappers also depend on these local experiment helpers.
    for directory in ['experiments/03_benchmark/tempomed', 'experiments/03_benchmark/common',
                      'experiments/02_research/07_gap_selection']:
        paths += sorted((ROOT / directory).glob('*.py'))
    return {str(p.relative_to(ROOT)): fingerprint(p) for p in paths}


def model_paths():
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    study = tomllib.loads(Path(__file__).with_name('study.toml').read_text())
    def resolve(value):
        path = Path(value)
        return (path if path.is_absolute() else ROOT / path).resolve()
    return {'llama': resolve(study['models']['treatment']['path']),
            'setr': resolve(local['models']['setr_round3_epoch1']),
            'judge': resolve(local['models']['qwen3_4b_instruct_2507'])}


def expected_model_files(paths):
    """Read prior identity receipts; full weight rehash occurs before approved execution."""
    assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
    certificate = json.loads((ROOT / assets['qwen3_4b_instruct_2507']['identity_certificate']).read_text())
    if (certificate['status'] != 'hf_runtime_identity_verified'
            or certificate['revision'] != assets['qwen3_4b_instruct_2507']['revision']):
        raise IdentityError('Original Qwen revision certificate required')
    files = {str(paths['judge'] / r['path']): {k: r[k] for k in ['bytes', 'sha256']}
             for r in certificate['checks']}
    inventory = ROOT / 'artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/checksums.jsonl'
    setr = [r for r in read_jsonl(inventory) if r['scope'] == 'setr_round3_engineering_baseline']
    if len(setr) != 8 or any(Path(r['path']).parent != paths['setr'] for r in setr):
        raise IdentityError('Historical SetR identity/path changed')
    files.update({r['path']: {k: r[k] for k in ['bytes', 'sha256']} for r in setr})
    llama = json.loads((paths['llama'] / 'DOWNLOAD.json').read_text())
    if (llama['canonical_revision'] != '8afb486c1db24fe5011ec46dfbe5b5dccdb575c2'
            or llama['status'] != 'downloaded_content_verified' or len(llama['files']) != 13):
        raise IdentityError('Fixed original Llama receipt required')
    files.update({str(paths['llama'] / r['path']): {k: r[k] for k in ['bytes', 'sha256']} for r in llama['files']})
    return files


def prepare(bundle, output, *, paths):
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    checked = check_bundle(bundle, deep=False)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    questions = list(read_jsonl(bundle / 'queries.jsonl'))[:5]
    if len(questions) != 5 or any(set(q) != {'query_id', 'Question', 'time_constraint'} for q in questions):
        raise IdentityError('Use exactly the fixed first five label-free queries')
    # CPU metadata identities; large model files are rehashed by the approved loader later.
    metadata = {}
    for role, path in paths.items():
        path = Path(path).resolve()
        config = path / 'config.json'
        metadata[role] = {'path': str(path), 'config': fingerprint(config)}
        for name in ['DOWNLOAD.json', 'model.safetensors.index.json', 'tokenizer_config.json']:
            if (path / name).exists(): metadata[role][name] = fingerprint(path / name)
    plan = {'schema': 's2g_public_qa_smoke_v1', 'dataset': manifest['dataset'], 'local_check': checked,
        'protocol': 'controlled_extension_not_official_s2g_reproduction',
        'bundle': str(bundle), 'manifest': fingerprint(bundle / 'manifest.json'),
        'queries_file': fingerprint(bundle / 'queries.jsonl'), 'questions': questions,
        'models': metadata, 'judge_variant': 'base', 'judge_profile': 'pipeline_json',
        'model_files': expected_model_files(paths),
        'lora': False, 'generation': {k: asdict(v) for k, v in BUDGETS.items()}, 'loop': asdict(LOOP),
        'topk': 6, 'max_retriever_calls': 20, 'max_generation_calls': 65,
        'active_timeout_seconds': 1800, 'automatic_truncation': False, 'automatic_retry': False,
        'dtype': 'bfloat16', 'attention': 'sdpa', 'decoding': 'greedy', 'batch_size': 1,
        'code': source_code(), 'git_sha': __import__('subprocess').check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'actual_api_calls': 0, 'actual_model_calls': 0, 'gpu_used': False}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    write_json(output / 'expected_ids.json', [q['query_id'] for q in questions])
    write_json(output / 'gpu_approval.json', {'approved': False, 'closed': False,
        'plan': fingerprint(output / 'plan.json'), 'approved_by': '', 'decision_reference': '',
        'physical_gpu': None, 'training': False, 'automatic_retry': False})
    return plan


def check_plan(directory, approval):
    directory = Path(directory).resolve()
    path = directory / 'plan.json'
    plan = json.loads(path.read_text())
    if (approval.get('approved') is not True or approval.get('closed') is not False
            or approval.get('plan') != fingerprint(path)
            or approval.get('physical_gpu') not in (0, 1) or type(approval.get('physical_gpu')) is not int
            or not approval.get('approved_by') or not approval.get('decision_reference')
            or approval.get('training') is not False or approval.get('automatic_retry') is not False):
        raise ValueError('This exact five-question GPU batch is not approved')
    if (plan.get('schema') != 's2g_public_qa_smoke_v1' or len(plan['questions']) != 5
            or plan['generation'] != {k: asdict(v) for k, v in BUDGETS.items()}
            or plan['loop'] != asdict(LOOP) or plan['topk'] != 6
            or plan['max_generation_calls'] != 65 or plan['max_retriever_calls'] != 20
            or plan['active_timeout_seconds'] != 1800 or plan['lora'] is not False
            or plan['judge_variant'] != 'base' or plan['judge_profile'] != 'pipeline_json'
            or plan['code'] != source_code()):
        raise IdentityError('Frozen CPU plan/code/settings changed; prepare a new batch')
    bundle = Path(plan['bundle'])
    if (fingerprint(bundle / 'manifest.json') != plan['manifest']
            or fingerprint(bundle / 'queries.jsonl') != plan['queries_file']
            or list(read_jsonl(bundle / 'queries.jsonl'))[:5] != plan['questions']):
        raise IdentityError('Corpus or question identities changed')
    check_bundle(bundle, deep=False)
    for asset in plan['models'].values():
        for name, identity in asset.items():
            if name != 'path' and fingerprint(Path(asset['path']) / (name if name != 'config' else 'config.json')) != identity:
                raise IdentityError('Model metadata changed')
    if plan['model_files'] != expected_model_files({k: Path(v['path']) for k, v in plan['models'].items()}):
        raise IdentityError('Prior model identity receipt changed')
    for path, identity in plan['model_files'].items():
        if fingerprint(Path(path)) != identity:
            raise IdentityError('Model weights/tokenizer changed before this batch')
    return plan


def execute(directory, approval_file, api_approval_file, session_directory, base_url, collection):
    """Call only after a separately approved batch; never entered by CPU preparation."""
    directory = Path(directory).resolve()
    approval = json.loads(Path(approval_file).read_text())
    plan = check_plan(directory, approval)  # Before sockets, Torch, nvidia-smi or weights.
    try:
        return execute_approved(directory, approval, plan, api_approval_file, session_directory, base_url, collection)
    finally:
        approval.update(approved=False, closed=True)
        Path(approval_file).write_text(json.dumps(approval, ensure_ascii=False, indent=2) + '\n')


def execute_approved(directory, approval, plan, api_approval_file, session_directory, base_url, collection):
    api = json.loads(Path(api_approval_file).read_text())
    bound = binding(plan['bundle'], collection, base_url, api['binding']['embedding_model_requested'])
    with collection_lock(bound):
        session = Session(plan['bundle'], collection, base_url, bound['embedding_model_requested'],
            session_directory, approval=api, execute=True)
        session.require_complete(live=True)
        if 'retrieve' not in api['operations'] or not {q['query_id'] for q in plan['questions']} <= set(api['approved_query_ids']):
            raise ValueError('Five QA questions require a matching API retrieval approval')
        if api['max_api_requests'] - session.calls < 20:
            raise ValueError('Insufficient remaining API request budget for the fixed five questions')
        output = directory / 'execution'
        output.mkdir(exist_ok=False)
        retriever = S2gRetriever(session, output / 'retrieval', query_ids=[q['query_id'] for q in plan['questions']],
                                 topk=6, max_requests=20)
        gpu = approval['physical_gpu']
        watcher = module('public_qa_gpu_watch', ROOT / 'scripts/watch_gpu.py')
        # One pair of idle checks; if busy, stop. Never start an unapproved queue.
        for check in range(2):
            snapshot = watcher.read_snapshot((gpu,))
            append(output / 'gpu_checks.jsonl', {'unix_time': time.time(), 'snapshot': snapshot})
            if not watcher.is_idle(snapshot[gpu]): raise RuntimeError('Approved GPU is busy; stop')
            if check == 0: time.sleep(30)
        count = 0
        started = time.monotonic()

        def sink(record):
            import torch
            append(output / 'model_calls.jsonl', {**record, **(retriever.question_context or {}),
                'turn': retriever.last_turn, 'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(gpu)})

        class BoundedBackend:
            def __init__(self, backend): self.backend = backend
            def __getattr__(self, name): return getattr(self.backend, name)
            def generate(self, *args, **kwargs):
                nonlocal count
                if count >= 65: raise RuntimeError('Generation budget exhausted before generation')
                count += 1
                append(output / 'generation_attempts.jsonl', {'number': count,
                    **(retriever.question_context or {}), 'turn': retriever.last_turn, 'role': kwargs['role']})
                return self.backend.generate(*args, **kwargs)

        def timeout(_sig, _frame): raise TimeoutError('Active QA hard time limit reached')

        old_handler = signal.signal(signal.SIGALRM, timeout)
        try:
            assets = plan['models']
            llama_path = Path(assets['llama']['path'])
            receipt = json.loads((llama_path / 'DOWNLOAD.json').read_text())
            runtime = {'gpu_execution_approved': True, 'approved_run': str(directory),
                'approved_config': str(directory / 'plan.json'), 'training': False, 'automatic_retry': False,
                'verified_files': {str(llama_path / f['path']): f for f in receipt['files']}}
            llama = DOWNSTREAM.LlamaDownstreamBackend.load_approved(llama_path, runtime=runtime,
                planned_run=str(directory), config_path=str(directory / 'plan.json'), device=f'cuda:{gpu}', call_sink=sink)
            setr = TransformersChatBackend.from_local(Path(assets['setr']['path']), asset_id='setr_round3_epoch1',
                model_type='llama', device=f'cuda:{gpu}', compute_dtype='bfloat16', call_sink=sink)
            judge = TransformersChatBackend.from_local(Path(assets['judge']['path']), asset_id='qwen3_4b_instruct_2507',
                model_type='qwen3', device=f'cuda:{gpu}', compute_dtype='bfloat16', call_sink=sink)
            ports = assemble(retriever, BoundedBackend(setr), BoundedBackend(llama), BoundedBackend(judge), output)
            signal.alarm(plan['active_timeout_seconds'])
            records = run_questions(plan['questions'], retriever, ports, output)
            write_json(output / 'completion.json', {'status': 'completed', 'questions': len(records),
                'model_calls': count, 'retriever_calls': retriever.calls,
                'elapsed_seconds_including_weight_load': time.monotonic() - started,
                'cpu_fixture': False, 'accuracy': None})
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            retriever.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--gpu-approval', type=Path)
    parser.add_argument('--api-approval', type=Path)
    parser.add_argument('--session', type=Path)
    parser.add_argument('--collection')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / 'artifacts/runs'):
        raise ValueError('Use an independent artifacts/runs directory')
    if not args.execute:
        if not args.bundle: parser.error('--bundle is needed for CPU preparation')
        plan = prepare(args.bundle, args.output, paths=model_paths())
        print(json.dumps({'dataset': plan['dataset'], 'questions': len(plan['questions']),
            'status': 'cpu_prepared_not_approved', 'model_calls': 0, 'api_calls': 0,
            'gpu_used': False, 'output': str(args.output)}, ensure_ascii=False))
    else:
        if not all([args.gpu_approval, args.api_approval, args.session, args.collection]):
            parser.error('Explicit GPU/API approvals, import ledger and collection required')
        execute(args.output, args.gpu_approval, args.api_approval, args.session,
                os.environ.get('PARTNER_RAG_BASE_URL', ''), args.collection)


if __name__ == '__main__': main()
