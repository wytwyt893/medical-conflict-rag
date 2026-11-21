#!/usr/bin/env python3
"""四次Builder调用的独立运行器；唯一Claim接口来自13目录。默认只做CPU准备。"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from importlib import import_module
from pathlib import Path
import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
I = import_module('experiments.02_research.13_preselection_x2_repair.claim_interface')
D, S, K = I.D, I.S, I.D.K
CFG_PATH = Path(__file__).with_name('experiment.toml')
OLD = ROOT / 'artifacts/runs/02_research/13_preselection_x2_repair/cpu_repair_20261119_02'

MEASUREMENT_RULE = '''Use ORIGINAL QUESTION only to define relevance; it is not source evidence. Extract results and necessary context only from source_spans. Distinguish patient-reported memory change, clinician-reported memory change, and SRT objective memory performance when the source states them. Do not substitute one measurement for another or combine separate outcomes into one result. A study aim or measurement definition is not a treatment result. Do not infer the assessor from an unspecified memory outcome. Multiple spans may support one atomic Claim within the same study; one span may support separate Claims about different outcomes. Preserve uncertainty: a nonsignificant difference is not proof of no treatment effect. Unknown fields remain null/unknown; never copy a question condition into a field without a source anchor.'''


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def config():
    return tomllib.loads(CFG_PATH.read_text())


def record(path):
    path = Path(path)
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=S.file_hash(path))


def verify(records):
    for item in records:
        path = ROOT / item['path']
        if ('bytes' in item and path.stat().st_size != item['bytes']) or S.file_hash(path) != item['sha256']:
            raise I.IdentityError('Protected input/source changed: ' + item['path'])


def old_receipts():
    records = []
    # 11和12的完成包、13的CPU完成包均只读；不检查12旧的未完成初始交付。
    for path in [D.SOURCE / 'delivery_manifest.json', D.RUN / 'gpu_smoke_01/completion_manifest.json', OLD / 'delivery_manifest.json']:
        receipt = json.loads(path.read_text())
        for key in ('code_files', 'files', 'raw_inputs'):
            records.extend(receipt.get(key, []))
        records.append(record(path))
    unique = {r['path']: r for r in records}
    verify(unique.values())
    return list(unique.values())


def fixed_input():
    old = json.loads((D.RUN / 'qid3_fixed_input.json').read_text())
    # 不把历史生成、评分和人工标注复制进本轮模型素材。
    data = {k: deepcopy(old[k]) for k in ('question_id', 'question', 'round', 'selected_ids', 'selected_chunks', 'sentence_map', 'span_registry', 'windows')}
    if data['round'] != 1 or len(data['selected_chunks']) != 2 or len(data['sentence_map']) != 26 or len(data['windows']) != 4:
        raise I.IdentityError('qid3 fixed scope changed')
    if {c['source']['document_id'] for c in data['selected_chunks']} != {'pubmed:15534239', 'pubmed:21519001'}:
        raise I.IdentityError('Selected source identity changed')
    D.clean(data)
    return data


def prepare_jobs(data):
    corpus = {c['candidate_id']: c for c in data['selected_chunks']}
    jobs = []
    for n, window in enumerate(data['windows'], 1):
        spans = S.selected_sources(data, window['sentence_ids'])
        if {s['chunk_id'] for s in spans} != {window['chunk_id']}:
            raise I.IdentityError('Window source mismatch')
        messages = I.builder_messages(spans, corpus)
        # 共享Schema、格式示例与逐条Validator完全复用；这里只补通用任务要求及原问题。
        messages[0]['content'] += '\nTASK_RULES\n' + MEASUREMENT_RULE
        payload = json.loads(messages[1]['content'])
        payload['ORIGINAL QUESTION'] = data['question']
        D.clean(payload)
        messages[1]['content'] = json.dumps(payload, ensure_ascii=False)
        jobs.append(dict(job=f'X2_V2_window_{n}', window=deepcopy(window), messages=messages))
    return jobs


def prepare():
    cfg = config()
    run = ROOT / cfg['run']
    protected = old_receipts()
    data = fixed_input()
    jobs = prepare_jobs(data)
    run.mkdir(parents=True, exist_ok=False)
    tok = S.tokenizer()  # tokenizer-only CPU，不加载模型。
    counts = []
    for job in jobs:
        text = tok.apply_chat_template(job['messages'], tokenize=False, add_generation_prompt=True)
        count = len(tok.encode(text, add_special_tokens=False))
        if count > cfg['input_limit'] or count + cfg['output_limit'] > cfg['context_limit']:
            raise ValueError('Prepared prompt exceeds explicit budget')
        counts.append(count)
        spec, rest = job['messages'][0]['content'].split('\nOUTPUT_SCHEMA\n')[1].split('\nFORMAT_EXAMPLE\n')
        example = rest.split('\nTASK_RULES\n')[0]
        if I.schema_errors(json.loads(example), json.loads(spec)):
            raise ValueError('Shared Schema/example mismatch')
    K.write_json(run / 'fixed_input.json', data)
    K.write_rows(run / 'prepared_inputs.jsonl', jobs)
    K.write_json(run / 'protected_inputs.json', protected)
    code = sorted(set([CFG_PATH, *CFG_PATH.parent.glob('*.py'), ROOT/'tests/research/test_claim_v2_smoke.py', *Path(I.__file__).parent.glob('*.py'), I.SCHEMA_PATH,
                       *Path(S.__file__).parent.glob('*.py'), *Path(K.__file__).parent.glob('*.py'), *(ROOT/'src/medical_conflict_rag').glob('*.py')]))
    sources = [record(p) for p in code]
    with tarfile.open(run / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for p in code:
            archive.add(p, arcname=str(p.relative_to(ROOT)))
    manifest = dict(date=now(), git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(), working_tree_uncommitted=True,
        approval=cfg['approval'], authorized_calls=4, judge_calls=0, selector_calls=0, api=False, training=False,
        code_files=sources, files=[record(run/p) for p in ('fixed_input.json','prepared_inputs.jsonl','protected_inputs.json','source_snapshot.tar.gz')],
        input_tokens=counts, windows_unchanged=True, original_spans_unchanged=True, structured_decoding=False,
        structured_decoding_reason='现有Transformers后端无已验证的JSON-Schema约束生成；共享Prompt加逐条后验检查',
        historical_protected_count=len(protected))
    K.write_json(run/'run_manifest.json', manifest)
    K.write_json(run/'status.json', dict(status='cpu_prepared', calls=0, date=now(), gpu_loaded=False))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('code_files','files')},ensure_ascii=False,indent=2))


def generate_four(data, jobs, backend, limits, save):
    """无Selector/Judge、无重试；只有逐题格式异常可继续。支持CPU假后端测试。"""
    jobs = list(jobs)
    if len(jobs) != 4 or jobs != prepare_jobs(data):
        raise I.IdentityError('Exactly the four prepared original windows are required')
    corpus = {c['candidate_id']: c for c in data['selected_chunks']}
    results = []
    for job in jobs:
        print(f'{now()} START {job["job"]}', flush=True)
        try:
            raw = backend.generate(job['messages'], role=job['job'], config=limits)
            payload = json.loads(job['messages'][1]['content'])
            result = I.receive(raw.text, payload['source_spans'], corpus, raw.finish_reason)
        except I.OutputFormatError as exc:
            result = dict(status='generation_format_error', proposed_count=None, accepted_claims=[], error=str(exc), schema_pass=0, source_pass=0, fields_pass=0, claim_checks=[])
        row = dict(job=job['job'], window=job['window'], validation=result)
        save(row)
        results.append(row)
        print(f'{now()} END {job["job"]} status={result["status"]} proposed={result["proposed_count"]} schema={result["schema_pass"]} source={result["source_pass"]} accepted={len(result["accepted_claims"])}', flush=True)
    return results


def execute(approved):
    cfg = config()
    if not approved or not cfg['gpu_approved'] or cfg['max_calls'] != 4 or any(cfg[k] for k in ('lora','judge_gpu','selector_gpu','api','training')):
        raise PermissionError('Only the explicitly approved four Builder calls may run')
    run = ROOT/cfg['run']
    if json.loads((run/'status.json').read_text())['status'] != 'cpu_prepared':
        raise PermissionError('One-shot execution; no restart/retry')
    manifest = json.loads((run/'run_manifest.json').read_text())
    verify(manifest['code_files'] + manifest['files'])
    verify(json.loads((run/'protected_inputs.json').read_text()))
    def update(status, **extra):
        K.write_json(run/'status.json', dict(status=status,date=now(),**extra))
    def timeout(*_):
        raise TimeoutError(f'{cfg["hard_limit_seconds"]}-second hard limit; no automatic restart')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(cfg['hard_limit_seconds'])
    started = time.monotonic()
    calls = []
    backend = None
    try:
        update('checking_identity',calls=0,gpu_loaded=False)
        receipt = json.loads((D.SOURCE/'asset_check.json').read_text())
        for item in receipt['checked_files']:
            if S.file_hash(S.model_path()/item['path']) != item['sha256']:
                raise I.IdentityError('Readonly base model hash changed')
        GPU = import_module('experiments.02_research.11_medical_evidence_state.annotate')
        first = [i for i in GPU.gpu_state() if i in (0,1)]
        print(f'{now()} IDLE_CHECK_1 {first}',flush=True)
        if not first:
            raise RuntimeError('No strictly idle GPU; no resource preemption')
        time.sleep(30)
        second = [i for i in GPU.gpu_state() if i in first]
        print(f'{now()} IDLE_CHECK_2 {second}',flush=True)
        if not second:
            raise RuntimeError('GPU no longer strictly idle; no retry')
        gpu = second[0]
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
        from medical_conflict_rag.generation import TransformersChatBackend, GenerationConfig
        class Backend(TransformersChatBackend):
            def generation_options(self, role, input_tokens):
                return {'num_beams':1,'use_model_defaults':False}, {'pilot':'claim_v2_four_windows','adapter':None}
        update('loading_model',calls=0,physical_gpu=gpu,gpu_loaded=False)
        with (run/'model_calls.jsonl').open('x',encoding='utf-8') as rawfile, (run/'claim_validation.jsonl').open('x',encoding='utf-8') as validationfile:
            def sink(row):
                calls.append(row)
                rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
            def save(row):
                validationfile.write(json.dumps(row,ensure_ascii=False)+'\n');validationfile.flush();os.fsync(validationfile.fileno())
                update('generating',calls=len(calls),physical_gpu=gpu,gpu_loaded=True)
            backend = Backend.from_local(S.model_path(), asset_id='qwen3_4b_instruct_2507_claim_v2', model_type='qwen3', device='cuda:0',compute_dtype=cfg['compute_dtype'],call_sink=sink)
            backend.torch.cuda.reset_peak_memory_stats('cuda:0')
            limits = GenerationConfig(cfg['input_limit'],cfg['context_limit'],cfg['output_limit'])
            data = json.loads((run/'fixed_input.json').read_text())
            jobs = list(K.read_rows(run/'prepared_inputs.jsonl'))
            generate_four(data,jobs,backend,limits,save)
            peak = backend.torch.cuda.max_memory_allocated('cuda:0')
            reserved = backend.torch.cuda.max_memory_reserved('cuda:0')
            del backend.model
            backend.torch.cuda.empty_cache()
        verify(manifest['code_files'] + manifest['files'])
        verify(json.loads((run/'protected_inputs.json').read_text()))
        for item in receipt['checked_files']:
            if S.file_hash(S.model_path()/item['path']) != item['sha256']:
                raise I.IdentityError('Readonly base model hash changed after inference')
        update('completed', calls=len(calls),physical_gpu=gpu,gpu_loaded=False,elapsed_seconds=time.monotonic()-started,
            peak_allocated_bytes=peak,peak_reserved_bytes=reserved,judge_calls=0,selector_calls=0,model_hash_checked_files=len(receipt['checked_files']))
        print(f'{now()} COMPLETED calls={len(calls)} judge=0 selector=0 peak_allocated={peak}',flush=True)
    except BaseException as exc:
        update('critical_stopped',calls=len(calls),error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-approved',action='store_true')
    args = parser.parse_args()
    if args.execute_approved:
        execute(True)
    else:
        prepare()
