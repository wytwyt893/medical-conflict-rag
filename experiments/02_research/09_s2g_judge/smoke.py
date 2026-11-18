#!/usr/bin/env python3
"""独立Judge Smoke：CPU准备；获批后单/双卡QA、固定输入batch1/2/4与长输入。"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
import repair_qa as shared
qa, online = shared.qa, shared.online
spec = importlib.util.spec_from_file_location('s2g_smoke_assets', HERE / 'prepare.py')
assets = importlib.util.module_from_spec(spec); spec.loader.exec_module(assets)
from medical_conflict_rag.contracts import IdentityError, OutputFormatError, RawOutput
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend, generation_configs
from medical_conflict_rag.retrieval import EncoderSpec
from medical_conflict_rag.s2g_judge import JudgeRouter, QwenJudgeBackend, output_diagnostics, prepare_input

DEFAULT = 'experiments/02_research/09_s2g_judge/smoke.toml'
ROLES = ('setr', 'extractor', 'judge', 'reasoner')
DATASETS = ('tempomed', 'healthcontradict', 'medevidence')
COUNTS = dict(tempomed=721, healthcontradict=81, medevidence=284)
read = lambda p: json.loads(Path(p).read_text())
local = lambda p: (ROOT / p).resolve()
rows = shared.repair.read_rows
fingerprint = shared.repair.fingerprint
write = qa.baseline.write_json
append = shared.shared.shared.replay.append
now = lambda: datetime.now(timezone.utc).isoformat()


def load_config(path):
    cfg = tomllib.loads(Path(path).read_text())
    full = cfg['purpose'] == 's2g_judge_retriever_full'
    expected_groups = ['full'] if full else ['single', 'dual', 'batch', 'long']
    if (cfg['purpose'] not in {'s2g_judge_retriever_performance_smoke','s2g_judge_retriever_full'}
            or not cfg['datasets'] or set(cfg['datasets']) - set(DATASETS)
            or len(set(cfg['datasets'])) != len(cfg['datasets'])
            or cfg['retrievers'] != ['bge', 'partner']
            or not cfg['qa_variants'] or set(cfg['qa_variants']) - {'base', 'lora'}
            or len(set(cfg['qa_variants'])) != len(cfg['qa_variants'])
            or cfg['groups'] != expected_groups
            or cfg['question_count'] != (0 if full else 10) or cfg['fixed_per_role'] != 8 or cfg['long_per_role'] != 2
            or cfg['batch_sizes'] != [1, 2, 4] or cfg['physical_gpus'] != [0, 1]
            or cfg['judge_profile'] != 'official_text_sources_v1'
            or cfg['compute_dtype'] != 'bfloat16' or cfg['generation_batch_size'] != 1
            or cfg['expected_base_url'] != 'http://127.0.0.1:18191'
            or any(cfg['runtime'][k] for k in ('training', 'automatic_retry'))
            or cfg['runtime']['full_benchmark'] is not full
            or (full and (type(cfg.get('full_cards')) is not int or cfg.get('full_cards') not in (1,2)
                          or cfg.get('full_backend') not in ('bge','partner')))):
        raise ValueError('仅登记的独立Judge配置；不含batch8、训练或自动重试')
    local(cfg['planned_run']).relative_to(ROOT / 'artifacts/runs/02_research/09_s2g_judge')
    if full:
        proof=cfg['runtime'].get('full_decision',{})
        if proof.get('approved') is True and (proof.get('cards')!=cfg['full_cards']
                or proof.get('backend')!=cfg['full_backend'] or not proof.get('user_instruction')):
            raise IdentityError('全量批准必须对应用户选择的卡数和后端')
    return cfg


def science(cfg): return {k: v for k, v in cfg.items() if k != 'runtime'}


def job_plan(cfg):
    if cfg['purpose']=='s2g_judge_retriever_full':
        return {f'{ds}:{cfg["full_backend"]}:{variant}:full':
            {'kind':'full','dataset':ds,'retriever':cfg['full_backend'],'variant':variant,
             'cards':cfg['full_cards'],'questions':COUNTS[ds],
             'retrieve_cap':COUNTS[ds]*4 if cfg['full_backend']=='partner' else 0,
             'calls':COUNTS[ds]*13} for ds in cfg['datasets'] for variant in cfg['qa_variants']}
    jobs = {'interface': {'kind': 'interface', 'cards': 1, 'calls': len(cfg['datasets']) * 6}}
    for ds in cfg['datasets']:
        for backend in cfg['retrievers']:
            for variant in cfg['qa_variants']:
                for group in cfg['groups']:
                    key = f'{ds}:{backend}:{variant}:{group}'
                    jobs[key] = {'kind': group, 'dataset': ds, 'retriever': backend, 'variant': variant,
                        'cards': 2 if group == 'dual' else 1,
                        'questions': 10 if group in ('single', 'dual') else 0,
                        'retrieve_cap': 40 if backend == 'partner' and group in ('single', 'dual') else 0,
                        'calls': 130 if group in ('single', 'dual') else 100 if group == 'batch' else 8}
    return jobs


def require_approval(cfg, manifest, key):
    rt = cfg['runtime']
    if (rt['gpu_execution_approved'] is not True or rt['approved_run'] != cfg['planned_run']
            or not rt['approved_config'] or key not in rt['approved_jobs']):
        raise ValueError('此Smoke组尚未获得本批GPU批准')
    if (science(cfg) != manifest['config'] or not set(rt['approved_jobs']) <= set(manifest['jobs'])
            or len(set(rt['approved_jobs'])) != len(rt['approved_jobs'])):
        raise IdentityError('准备后参数或批准组不一致')
    recovery=rt.get('recovery_decision')
    if recovery is not None and (recovery.get('approved') is not True or not recovery.get('user_instruction')):
        raise ValueError('断线后续跑须取得本批明确批准，不能自动重启')
    gate=rt.get('workflow_gate')
    if gate:
        status=read(local(gate['status']))
        if status.get('state')!='running' or status.get('active_stage')!=gate['stage']:
            raise ValueError('此任务不在四板块队列当前阶段，禁止跨过全量人工确认')
        if not set(gate['requires_completed'])<=set(status.get('completed',{})):
            raise ValueError('上一板块尚未完成，不能提前运行')
    job = manifest['jobs'][key]
    if gate and job.get('retriever') and not gate['stage'].startswith(job['retriever']+'_'):
        raise IdentityError('检索后端不属于当前板块')
    if job['kind']=='full':
        proof=rt.get('full_decision',{})
        if (proof.get('approved') is not True or proof.get('backend')!=job['retriever']
                or proof.get('cards')!=job['cards'] or not proof.get('user_instruction')):
            raise ValueError('全量前必须停下，由用户选择并批准配置')
    if job.get('retrieve_cap') and rt['api_execution_approved'] is not True:
        raise ValueError('此组真实检索尚未获得本批API批准')
    return job


def check_files(files):
    for path, expected in files.items():
        if fingerprint(local(path)) != expected: raise IdentityError('输入/代码/模型变化：' + path)


def inputs(ds, cfg):
    data = local(shared.DATA[ds])
    corpus, questions = (qa.baseline.load_inputs(data / 'inputs') if ds == 'tempomed'
                         else qa.task.runtime_inputs(data))
    if ds == 'tempomed': questions = tuple(q for q in questions if q.question_id.endswith(':view:shuffle_1'))
    if len(questions) != COUNTS[ds]: raise IdentityError('Benchmark题数或视图不同')
    selected = tuple(questions) if cfg['purpose']=='s2g_judge_retriever_full' else qa.select_questions(questions, 10)
    frozen = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/frozen_shuffle.toml').read_text())
    original = read(ROOT/'artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01/manifest.json')['config']
    if any(frozen[k]!=original[k] for k in ('baseline_version','retrieval','loop','generation',
            'setr_gap_mode','extractor_gap_mode','source_metadata_mode')):
        raise IdentityError('主链冻结配置发生变化，不能同时改循环或预算')
    if ds == 'tempomed':
        index = local(frozen['index_output']); budgets = generation_configs(frozen['generation'])
        source = local(frozen['source_catalog'])
        catalog = shared.shared.shared.pipeline.SourceCatalog(rows(source / 'sources/documents.jsonl'))
    else:
        reference, _, _ = qa.load_config(f'experiments/03_benchmark/{ds}/full.toml')
        index = local(reference['index_output']); budgets = qa.role_budgets(reference, frozen)
        catalog = qa.TextCatalog(corpus)
    settings = read(local(cfg['partner_reference']))['datasets'][ds]['settings']
    package, _, partner_catalog = online.load_catalog(local(settings['bundle']), settings['collection'], 'full')
    if set(partner_catalog) != set(corpus) or any(partner_catalog[k] != corpus[k].candidate for k in corpus):
        raise IdentityError('合作方与BGE的语料身份不相同')
    return corpus, selected, catalog, frozen, budgets, index, settings, package


def historical(ds, cfg):
    """只取最终Full采用的调用；预测仅判定归属，不看标签或是否答对。"""
    source = tomllib.loads(local(cfg['history_config']).read_text())['sources'][ds]
    final = {r['question_id']: r for r in rows(local(source['final']) / 'predictions.jsonl')}
    owners, files = {}, {}
    def track(p): files[str(p.relative_to(ROOT))] = fingerprint(p)
    track(local(source['final']) / 'predictions.jsonl')
    for attempt in source['attempts']:
        for worker in sorted(local(attempt).glob('gpu[01]')):
            track(worker / 'predictions.jsonl')
            for r in rows(worker / 'predictions.jsonl'):
                if final.get(r['question_id']) == r: owners[r['question_id']] = worker / 'model_calls.jsonl'
    if set(owners) != set(final): raise IdentityError('历史采用题号不完整')
    calls = []
    for path in sorted(set(owners.values())):
        track(path)
        for line, r in enumerate(rows(path), 1):
            if owners.get(r['question_id']) == path:
                calls.append({**r, 'source_log': str(path.relative_to(ROOT)), 'source_line': line})
    return calls, files


def fixed_inputs(calls, per_role=8, long_per_role=2):
    fixed, longest = [], []
    for role in ROLES:
        group = [r for r in calls if r['role'] == role and isinstance(r.get('input_tokens'), int)]
        first = {}
        for r in group: first.setdefault(r['question_id'], r)
        chosen = list(first.values())[:per_role]
        if len(chosen) != per_role: raise IdentityError('固定输入数量不足')
        fixed += chosen
        longest += sorted(group, key=lambda r: (-r['input_tokens'], r['source_log'], r['source_line']))[:long_per_role]
    return {'batch': fixed, 'long': longest}


def adapted_request(row, system, tokenizer):
    result = deepcopy(row)
    if row['role'] == 'judge':
        result['messages'] = prepare_input(row['messages'], 'official_text_sources_v1', system=system)['messages']
    prompt = tokenizer.apply_chat_template(result['messages'], tokenize=False, add_generation_prompt=True)
    result.update(input_tokens=len(tokenizer(prompt, add_special_tokens=False, truncation=False)['input_ids']),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    # 历史输出仅是未微调记录，不是本次Judge的Gold或期望输出。
    return result


def prepare(config_path):
    cfg = load_config(config_path); target = local(cfg['planned_run'])
    if target.exists(): raise FileExistsError('使用新run目录，不能覆盖历史准备/结果')
    _, identity = assets.check_assets()
    from transformers import AutoTokenizer
    local_cfg = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    tokenizers = {key: AutoTokenizer.from_pretrained(str(local(local_cfg['models'][model])),
        local_files_only=True, trust_remote_code=False) for key, model in
        [('qwen', 'qwen3_4b_instruct_2507'), ('setr', 'setr_round3_epoch1')]}
    files = dict(identity['files']); parts, requests = {}, []
    for ds in cfg['datasets']:
        corpus, questions, catalog, frozen, budgets, index, setting, package = inputs(ds, cfg)
        im = read(index / 'manifest.json')
        # 复用原索引的完整CPU身份检查，不做编码或重建。
        qa.DenseIndex.load(index, tuple(corpus.values()), EncoderSpec(**im['encoding']))
        calls, history_files = historical(ds, cfg); files.update(history_files)
        chosen = fixed_inputs(calls, cfg['fixed_per_role'], cfg['long_per_role'])
        judge = sorted((r for r in calls if r['role'] == 'judge'
            and json.loads(r['messages'][1]['content']).get('CONTEXT')),
            key=lambda r: (r['input_tokens'], r['source_log'], r['source_line']))
        if len(judge) < 2: raise IdentityError('非空Judge状态不足')
        chosen['interface'] = [judge[0], judge[-1]]
        for group, selected in chosen.items():
            for row in selected:
                result = adapted_request(row, identity['system'], tokenizers['setr' if row['role']=='setr' else 'qwen'])
                requests.append({'dataset': ds, 'group': group, 'original_messages': row['messages'], **result})
        data = local(shared.DATA[ds]); dm = read(data / 'manifest.json')
        for name in ('inputs/corpus.jsonl', 'inputs/questions.jsonl'):
            if fingerprint(data / name) != dm['outputs'][name]: raise IdentityError('固定输入变化')
        bundle = local(setting['bundle'])
        paths = [data / n for n in ('manifest.json', 'inputs/corpus.jsonl', 'inputs/questions.jsonl')]
        paths += [index / n for n in ('manifest.json', 'vectors.npy')]
        paths += [bundle / 'windows/full' / n for n in ('manifest.json', 'chunks.jsonl', 'queries.jsonl')]
        paths += [bundle / package['linux_source_map']['relative_to_bundle'], local(setting['import_log'])]
        paths += [local(p) for p in setting['prior_approval_queries']]
        if ds == 'tempomed':
            paths += [local(frozen['source_catalog']) / n for n in ('manifest.json','sources/documents.jsonl')]
            for doc in catalog.documents: catalog.metadata(doc)
            files.update(catalog.files)
        parts[ds] = {'question_ids': [q.question_id for q in questions], 'corpus_chunks': len(corpus),
            'data': shared.DATA[ds], 'index': str(index.relative_to(ROOT)), 'partner': setting,
            'budgets': {r: asdict(b) for r,b in budgets.items()}, 'frozen': frozen, 'full_count': COUNTS[ds]}
        api_approval(cfg,parts[ds],package,[q.question_id for q in questions])
        online.client.require_completed_import(local(setting['import_log']),package,setting['collection'],
            cfg['expected_base_url'],'qwen3-embedding-0.6B')
        for p in paths: files[str(p.relative_to(ROOT))] = fingerprint(p)
        print(f'[CPU] {ds}: 同10题、原索引{len(corpus)}块；32固定输入＋8长输入＋2个Judge状态',flush=True)
    for p in [*ROOT.glob('src/medical_conflict_rag/*.py'), *ROOT.glob('experiments/03_benchmark/common/*.py'),
              *ROOT.glob('experiments/03_benchmark/tempomed/*.py'),
              *ROOT.glob('experiments/03_benchmark/tempomed/partner_rag/*.py'),
              *ROOT.glob('experiments/02_research/07_gap_selection/*.py'),
              *HERE.glob('*.py'), HERE/'judge.toml', ROOT/'configs/local.toml',ROOT/'configs/assets.toml',
              ROOT/'experiments/03_benchmark/tempomed/frozen_shuffle.toml',
              *[ROOT/f'experiments/03_benchmark/{ds}/full.toml' for ds in cfg['datasets'] if ds!='tempomed'],
              local(cfg['stress_budget_config']),local(cfg['partner_reference']), ROOT/'scripts/watch_gpu.py']:
        files[str(p.relative_to(ROOT))] = fingerprint(p)
    jobs = job_plan(cfg)
    manifest = {'config': science(cfg), 'datasets': parts, 'jobs': jobs, 'files': files,
        'identity': {'base': str(identity['base']), 'adapter': str(identity['adapter']),
                     'system': identity['system'], 'files': identity['files']},
        'question_selection': 'evenly_spaced_input_order_no_gold', 'labels_read': False,
        'max_retrieve_requests_all_proposed': sum(j.get('retrieve_cap',0) for j in jobs.values()),
        'max_generation_records_all_proposed': sum(j['calls'] for j in jobs.values())}
    check_files(files); target.mkdir(parents=True)
    with (target/'requests.jsonl').open('x') as stream:
        for row in requests: append(stream,row)
    files[str((target/'requests.jsonl').relative_to(ROOT))] = fingerprint(target/'requests.jsonl')
    with tarfile.open(target/'source_snapshot.tar.gz','x:gz') as archive:
        for p in files:
            if not Path(p).is_absolute() and not p.startswith('artifacts/') and p!='configs/local.toml':
                archive.add(local(p),arcname=p,recursive=False)
        archive.add(config_path,arcname=DEFAULT,recursive=False)
    write(target/'manifest.json',manifest)
    print(f'[prepared] {len(jobs)}个候选组；GPU/API未运行。API上限{manifest["max_retrieve_requests_all_proposed"]}，'
          f'调用记录上限{manifest["max_generation_records_all_proposed"]}；只执行后续明确批准的组。',flush=True)
    return manifest


def assemble(ds, frozen, retriever, setr, shared_qwen, judge, budgets, corpus, catalog, *, sink, system, backend, cpu_ports=None):
    router = JudgeRouter(shared_qwen, judge, profile='official_text_sources_v1',system=system,sink=sink)
    factory = cpu_ports or (lambda selector,roles: qa.real_ports(retriever,selector,roles,backend))
    ports,pipeline = shared.assemble(ds,frozen,retriever,setr,router,budgets,corpus,catalog,base_ports=factory)
    return ports,pipeline


def api_approval(cfg, part, package, question_ids, *, approved=False):
    priors = [read(local(p)) for p in part['partner']['prior_approval_queries']]
    for old in priors:
        online.client.require_operation(package,part['partner']['collection'],cfg['expected_base_url'],
            'qwen3-embedding-0.6B','retrieve',old)
    if not set(question_ids) <= {q for old in priors for q in old['approved_query_ids']}:
        raise IdentityError('新Smoke问题不属于原库既有研究范围')
    return {**priors[0], 'approved': approved, 'approved_operations':['retrieve'],
        'approved_query_ids':list(question_ids),'max_retrieve_requests':len(question_ids)*4,
        'planned_run':cfg['planned_run'],'decision_reference':cfg['runtime']['user_instruction']}


def previous_predictions(manifest,key,slot):
    """只读引用已完成题，旧Trace和输出不复制改写；文件身份由manifest固定。"""
    entries=[r for r in manifest.get('continued_predictions',{}).get(key,[]) if r['slot']==slot]
    if len(entries)>1:raise IdentityError('续跑分片来源重复')
    if not entries:return []
    entry=entries[0];path=local(entry['path'])
    if str(path.relative_to(ROOT)) not in manifest['files']:
        raise IdentityError('已完成题必须有旧文件身份')
    values=rows(path)
    if [r['question_id'] for r in values]!=entry['question_ids']:
        raise IdentityError('已完成题的ID或顺序变化')
    return values


def remaining_questions(questions,previous):
    ids=[q.question_id for q in questions];done=[r['question_id'] for r in previous]
    if len(set(done))!=len(done) or done!=ids[:len(done)]:
        raise IdentityError('续跑只能跳过本分片已完成的连续前缀')
    return tuple(questions[len(done):])


def qa_worker(cfg,m,job,out,gpu,slot,streams,loaded,status):
    ds=job['dataset'];corpus,questions,catalog,frozen,budgets,index,setting,package=inputs(ds,cfg)
    questions=tuple(questions[slot::job['cards']])
    total=len(questions)
    key=f'{ds}:{job["retriever"]}:{job["variant"]}:{job["kind"]}'
    previous=previous_predictions(m,key,slot)
    questions=remaining_questions(questions,previous)
    status['questions_reused']=len(previous);status['questions_completed']=len(previous)
    if job['retriever']=='partner':
        grant=api_approval(cfg,m['datasets'][ds],package,[q.question_id for q in questions],approved=True)
        write(out/'api_approval.json',grant)
        retriever=online.PartnerRetriever(local(setting['bundle']),setting['collection'],out/'retrieval',
            base_url_env=cfg['partner_base_url_env'],scope='full',topk=20,timeout_seconds=120,
            max_requests=len(questions)*4,approval_file=out/'api_approval.json',
            import_log=local(setting['import_log']),embedding_model='qwen3-embedding-0.6B')
    else:
        encoder=loaded['encoder']
        retriever=qa.DenseRetriever(qa.DenseIndex.load(index,tuple(corpus.values()),encoder.spec),encoder,top_k=20)
    current={};adapted={}
    def adapter_sink(row):
        adapted.clear();adapted.update(deepcopy(row))
        append(streams['judge_adapter'],dict(row,question_id=current['qid'],turn=ports.turn))
        current['adapted_turn']=ports.turn
    ports,pipeline=assemble(ds,frozen,retriever,loaded['setr'],loaded['qwen'],loaded['judge'],budgets,corpus,catalog,
        sink=adapter_sink,system=m['identity']['system'],backend=job['retriever'])
    def call_sink(row): append(streams['model_calls'],dict(row,question_id=current['qid'],pipeline_turn=ports.turn))
    for key in ('setr','qwen','judge'):loaded[key].call_sink=call_sink
    cache={}
    def trace_sink(trace):
        if adapted and current.get('adapted_turn')==trace['turn']:
            trace['judge_original_messages']=adapted['original_messages']
            trace['judge_messages']=adapted['messages']
            trace['judge_input_profile']=adapted['profile']
        if ds=='tempomed':qa.baseline.save_trace(trace,corpus,cache,streams['traces'])
        else:qa.save_trace(trace,corpus,streams['traces'])
    outputs=[]
    for q in questions:
        current['qid']=q.question_id;adapted.clear()
        if (local(cfg['planned_run'])/'STOP').exists():raise RuntimeError('本批STOP')
        if job['retriever']=='partner':retriever.begin_question(q.question_id,q.question)
        started=time.monotonic();sample_error=None
        try:
            state=pipeline(q.question_id,q.question,qa.LoopConfig(**frozen['loop']),ports,trace_sink=trace_sink)
        except shared.shared.shared.pipeline.ORDINARY_ERRORS as error:
            state=None;sample_error={'type':type(error).__name__,'message':str(error)}
        answer=state.final_answer if state else None
        raw=next((t['reasoner_raw']['text'] for t in reversed(state.traces) if t.get('reasoner_raw')),None) if state else None
        row={'question_id':q.question_id,'answer':answer,'raw_output':raw if answer else None,
            'stop_reason':state.stop_reason if state else 'sample_processing_error','sample_error':sample_error,
            'turns':len(state.traces) if state else None,'elapsed_seconds':time.monotonic()-started,
            'final_evidence':[asdict(e) for e in state.memory.view()] if state else [],
            'document_selection_history':state.document_selection_history if state else [],
            'judge_variant':job['variant'],'mode':'s2g_judge_full_evaluation' if job['kind']=='full' else 's2g_judge_engineering_smoke'}
        append(streams['predictions'],row);outputs.append(row)
        status['questions_completed']=len(previous)+len(outputs);write(out/'status.json',status)
        print(f'[QA] {ds}/{job["retriever"]}/{job["variant"]} {len(previous)+len(outputs)}/{total} '
              f'{q.question_id} {row["stop_reason"]} {row["elapsed_seconds"]:.1f}s',flush=True)
    status['retrieve_requests']=retriever.calls if job['retriever']=='partner' else 0
    return outputs


def generate_batch(backend, requests, config, sink, validator):
    """复用历史trim_generated；本入口支持独立Judge参数与没有历史输出的超长输入。

    原throughput.generate_batch不传Judge生成参数，且要求历史raw非空，因此不直接用它。
    """
    if not requests or len({r['role'] for r in requests})!=1:raise IdentityError('同批只允许一种角色')
    tokenizer,torch=backend.tokenizer,backend.torch
    role=requests[0]['role'];record={'role':role,'asset_id':backend.asset_id,'batch_size':len(requests),
        'request_ids':[f"{r['question_id']}:{r['source_log']}:{r['source_line']}" for r in requests],
        'config':asdict(config),'do_sample':False,'padding_side':'left'}
    started=time.monotonic()
    try:
        tokenizer.padding_side='left'
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:raise IdentityError('Padding/EOS缺失')
            tokenizer.pad_token=tokenizer.eos_token
        stop=set()
        for value in (backend.model.config.eos_token_id,backend.model.generation_config.eos_token_id,tokenizer.eos_token_id):
            stop.update(value if isinstance(value,list) else [value])
        stop.discard(None)
        if '<|eot_id|>' in tokenizer.get_vocab():stop.add(tokenizer.convert_tokens_to_ids('<|eot_id|>'))
        if not stop:raise IdentityError('EOS缺失')
        prompts=[tokenizer.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True) for r in requests]
        if [hashlib.sha256(p.encode()).hexdigest() for p in prompts]!=[r['prompt_sha256'] for r in requests]:
            raise IdentityError('批输入模板/消息变化')
        encoded=tokenizer(prompts,add_special_tokens=False,padding=True,return_tensors='pt',truncation=False)
        counts=encoded['attention_mask'].sum(dim=1).tolist();width=int(encoded['input_ids'].shape[1])
        record.update(input_tokens=counts,padded_input_width=width,padding_tokens=width*len(counts)-sum(counts))
        if counts!=[r['input_tokens'] for r in requests]:raise IdentityError('批输入token不一致')
        if max(counts)>config.input_limit or width+config.max_new_tokens>config.context_limit:
            raise OutputFormatError('超出输入预算，不截断')
        kwargs,metadata=backend.generation_options(role,width);record['generation_options']=metadata
        encoded={k:v.to(backend.device) for k,v in encoded.items()}
        torch.cuda.synchronize(backend.device);torch.cuda.reset_peak_memory_stats(backend.device)
        tick=time.monotonic()
        with torch.inference_mode():
            generated=backend.model.generate(**encoded,do_sample=False,max_new_tokens=config.max_new_tokens,
                eos_token_id=sorted(stop),pad_token_id=tokenizer.pad_token_id,temperature=None,top_p=None,
                top_k=None,use_cache=True,**kwargs)
        torch.cuda.synchronize(backend.device)
        record.update(generation_seconds=time.monotonic()-tick,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(backend.device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(backend.device))
        outputs=[]
        for i,request in enumerate(requests):
            ids,finish=shared.shared.shared.replay.trim_generated(generated[i,width:].tolist(),stop)
            raw=RawOutput(tokenizer.decode(ids,skip_special_tokens=True),finish)
            outputs.append({'request_id':record['request_ids'][i],'question_id':request['question_id'],'raw':asdict(raw),'output_token_ids':ids,
                'output_tokens':len(ids),'view':validator(role,raw,request['messages'])})
        record['outputs']=outputs
        return record
    except BaseException as error:
        record['error']={'type':type(error).__name__,'message':str(error)};raise
    finally:
        record['elapsed_seconds']=time.monotonic()-started;sink(record)


def fixed_worker(cfg,m,job,out,streams,loaded,status):
    ds=job['dataset'];part=m['datasets'][ds];group=job['kind']
    requests=[r for r in rows(local(cfg['planned_run'])/'requests.jsonl') if r['dataset']==ds and r['group']==group]
    profile=tomllib.loads(local(cfg['stress_budget_config']).read_text())
    budgets={r:(shared.repair.budget_for(profile,ds,r) if group=='long' else GenerationConfig(**part['budgets'][r])) for r in ROLES}
    def view(role,raw,messages):
        if role=='judge':return {'valid':output_diagnostics(raw)['pipeline_parseable'],**output_diagnostics(raw)}
        return shared.repair.output_view(ds,role,raw,messages)
    def run_batch(chunk,size,phase):
        role=chunk[0]['role'];engine=loaded['judge' if role=='judge' else 'setr' if role=='setr' else 'qwen']
        def sink(row):
            for field in ('peak_allocated_bytes','peak_reserved_bytes'):
                status[field]=max(status.get(field,0),row.get(field,0))
            append(streams['batches'],dict(row,phase=phase,batch_target=size,
                judge_variant=job['variant'],fixed_input_not_end_to_end=True,
                historical_outputs_not_used_as_gold=True))
        try:
            generate_batch(engine,chunk,budgets[role],sink,view)
        except OutputFormatError:pass
    if group=='batch':
        for role in ROLES:run_batch([next(r for r in requests if r['role']==role)],1,'warmup')
    for size in cfg['batch_sizes'] if group=='batch' else [1]:
        for role in ROLES:
            selected=[r for r in requests if r['role']==role]
            for offset in range(0,len(selected),size):
                if (local(cfg['planned_run'])/'STOP').exists():raise RuntimeError('本批STOP')
                run_batch(selected[offset:offset+size],size,'measured')
                status['batches_completed']=status.get('batches_completed',0)+1;write(out/'status.json',status)
        print(f'[fixed] {ds}/{job["retriever"]} {group} batch={size} complete',flush=True)


def worker(config_path,key,gpu,slot):
    cfg=load_config(config_path);root=local(cfg['planned_run']);m=read(root/'manifest.json')
    job=require_approval(cfg,m,key) # 必须在等卡、API及模型之前。
    if cfg['runtime']['approved_config']!=str(Path(config_path).resolve().relative_to(ROOT)):
        raise IdentityError('批准配置与实际worker入口不符')
    if gpu not in cfg['physical_gpus'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):
        raise IdentityError('物理GPU绑定不符')
    if slot not in range(job['cards']):raise IdentityError('分片越界')
    parent=read(root/'status.json')
    if (parent['state']!='running' or parent.get('active',{}).get('job')!=key
            or parent['active']['gpus'][slot]!=gpu):
        raise IdentityError('worker必须属于本批父队列登记的GPU分配')
    out=root/key.replace(':','/')/f'gpu{gpu}'
    if out.exists():raise FileExistsError('已有子任务，不覆盖、不重试')
    if job.get('retrieve_cap') and os.environ.get(cfg['partner_base_url_env'],'').rstrip('/')!=cfg['expected_base_url']:
        raise ValueError('仅使用显式配置的本机SSH隧道')
    check_files(m['files']);out.mkdir(parents=True)
    status={'state':'running','started_at':now(),'pid':os.getpid(),'physical_gpu':gpu,'slot':slot,
            'job':key,'questions_completed':0}
    write(out/'status.json',status);started=time.monotonic()
    try:
        shared.shared.shared.wait_before_models(gpu,stop_paths=(root/'STOP',))
        local_cfg=tomllib.loads((ROOT/'configs/local.toml').read_text())
        qwen_path,setr_path,certificate,setr_files=qa.baseline.verify_assets(local_cfg,
            tomllib.loads((ROOT/'configs/assets.toml').read_text())['models'])
        write(out/'identity.json',{'qwen':certificate,'setr':setr_files,'judge':m['identity'],
            'job':job,'config':cfg,'adapter_merged':False})
        shared.shared.shared.wait_before_models(gpu,stop_paths=(root/'STOP',))
        import torch
        torch.set_num_threads(4)
        with ExitStack() as stack:
            streams={name:stack.enter_context((out/(name+'.jsonl')).open('x')) for name in
                     (['interface_calls'] if job['kind']=='interface' else
                      ['model_calls','traces','predictions','judge_adapter'] if job['kind'] in ('single','dual','full') else ['batches'])}
            if job['kind']=='interface':
                # 仅18次固定状态，不重跑已完成的600条开发预测。
                for variant,profile in [('base','pipeline_json'),('base','official_text_sources_v1'),('lora','official_text_sources_v1')]:
                    judge=QwenJudgeBackend.load_variant(base=m['identity']['base'],adapter=m['identity']['adapter'],
                        variant=variant,files=m['identity']['files'],runtime=cfg['runtime'],planned_run=cfg['planned_run'],
                        config_path=cfg['runtime']['approved_config'],device='cuda:0',call_sink=lambda _:None)
                    for row in rows(root/'requests.jsonl'):
                        if row['group']!='interface':continue
                        messages=prepare_input(row['original_messages'],profile,system=m['identity']['system'])
                        budget=GenerationConfig(**m['datasets'][row['dataset']]['budgets']['judge'])
                        def sink(call):append(streams['interface_calls'],dict(call,dataset=row['dataset'],
                            question_id=row['question_id'],source_log=row['source_log'],source_line=row['source_line'],
                            profile=profile,variant=variant,original_messages=row['original_messages'],
                            evidence_map=messages['evidence_map'],diagnostics=output_diagnostics(RawOutput(**call['raw'])) if call['raw'] else None))
                        judge.call_sink=sink
                        try:judge.generate(messages['messages'],role='judge',config=budget)
                        except OutputFormatError:pass
                    del judge;torch.cuda.empty_cache()
            else:
                loaded={}
                if job['retriever']=='bge':
                    asset=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']['bge_m3']
                    loaded['encoder']=qa.BgeM3Encoder.from_local(local(local_cfg['models']['bge_m3']),
                        expected_revision=asset['revision'],device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
                for name,path,model_id,kind in [('setr',setr_path,'setr_round3_epoch1','llama'),
                                              ('qwen',qwen_path,'qwen3_4b_instruct_2507','qwen3')]:
                    loaded[name]=TransformersChatBackend.from_local(path,asset_id=model_id,model_type=kind,
                        device='cuda:0',compute_dtype='bfloat16',call_sink=lambda _:None)
                loaded['judge']=QwenJudgeBackend.load_variant(base=m['identity']['base'],adapter=m['identity']['adapter'],
                    variant=job['variant'],files=m['identity']['files'],runtime=cfg['runtime'],planned_run=cfg['planned_run'],
                    config_path=cfg['runtime']['approved_config'],device='cuda:0',call_sink=lambda _:None)
                status['load_seconds']=time.monotonic()-started
                if job['kind'] in ('single','dual','full'):qa_worker(cfg,m,job,out,gpu,slot,streams,loaded,status)
                else:fixed_worker(cfg,m,job,out,streams,loaded,status)
            status.update(peak_allocated_bytes=max(status.get('peak_allocated_bytes',0),torch.cuda.max_memory_allocated()),
                peak_reserved_bytes=max(status.get('peak_reserved_bytes',0),torch.cuda.max_memory_reserved()))
        check_files(m['files']);status['state']='completed'
    except BaseException as error:
        status.update(state='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        status.update(finished_at=now(),wall_seconds=time.monotonic()-started);write(out/'status.json',status)


def child_failure(root,key,gpus):
    details=[]
    for gpu in gpus:
        path=root/key.replace(':','/')/f'gpu{gpu}'/'status.json'
        if path.exists():
            item=read(path)
            if item.get('state')=='failed':
                details.append(f'GPU{gpu} {item.get("error_type")}: {item.get("error")}；详细日志={path.parent.parent / ("gpu"+str(gpu)+".log")}')
    return '子任务关键错误，停止且不重试：'+('；'.join(details) if details else key)


def execute(config_path):
    cfg=load_config(config_path);root=local(cfg['planned_run']);m=read(root/'manifest.json')
    keys=cfg['runtime']['approved_jobs']
    if not keys:raise ValueError('先明确本批批准的组，不能把准备当成运行授权')
    for key in keys:require_approval(cfg,m,key)
    if cfg['runtime']['approved_config']!=str(Path(config_path).resolve().relative_to(ROOT)):
        raise ValueError('本批批准没有对应实际配置文件')
    check_files(m['files'])
    lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (root/'status.json').exists():
        lock.close();raise FileExistsError('已有队列状态，不自动重启')
    completed=deepcopy(m.get('continued_jobs',{}))
    if not set(completed)<=set(keys):raise IdentityError('旧完成组超出当前批准范围')
    state={'state':'running','started_at':now(),'pid':os.getpid(),
           'pending':[k for k in keys if k not in completed],'completed':completed}
    write(root/'status.json',state);children=[]
    try:
        while state['pending']:
            if (root/'STOP').exists():raise RuntimeError('本批STOP')
            pending=state['pending']
            ready=wait_ready(root,all(m['jobs'][k]['cards']==2 for k in pending))
            key=next((k for k in pending if m['jobs'][k]['cards']<=len(ready)),None)
            if key is None:continue
            if m['jobs'][key].get('retrieve_cap'):
                transport=online.client.Transport(cfg['expected_base_url'],root/'service_checks.jsonl',5)
                if transport.request('GET','/healthz').get('ready') is not True:
                    raise RuntimeError('合作方服务未ready；本组尚未加载模型，不重试')
            gpus=list(ready)[:m['jobs'][key]['cards']];children=[];begin=time.monotonic()
            state['active']={'job':key,'gpus':gpus};write(root/'status.json',state)
            with ExitStack() as stack:
                logdir=root/key.replace(':','/');logdir.mkdir(parents=True,exist_ok=True)
                for slot,gpu in enumerate(gpus):
                    log=stack.enter_context((logdir/f'gpu{gpu}.log').open('x'))
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                             TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
                    # 不替用户设置网络；partner必须由外部环境显式给出本机隧道URL。
                    children.append(subprocess.Popen([sys.executable,'-I','-B','-u',str(Path(__file__).resolve()),
                        '--config',str(config_path),'--worker',key,'--gpu',str(gpu),'--slot',str(slot)],
                        cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT))
                while any(p.poll() is None for p in children):
                    if (root/'STOP').exists() or any(p.poll() not in (None,0) for p in children):
                        raise RuntimeError(child_failure(root,key,gpus))
                    time.sleep(1)
                if any(p.returncode!=0 for p in children):raise RuntimeError(child_failure(root,key,gpus))
            state['pending'].remove(key);state['completed'][key]={'gpus':gpus,'wall_seconds':time.monotonic()-begin}
            state.pop('active',None)
            check_files(m['files']);write(root/'status.json',state)
            print('[done]',key,f'{state["completed"][key]["wall_seconds"]:.1f}s',flush=True)
        state['state']='completed'
    except BaseException as error:
        state.update(state='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        for child in children:
            if child.poll() is None:child.terminate() # 仅本队列创建的进程。
        for child in children:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state['finished_at']=now();write(root/'status.json',state);lock.close()
    report(config_path)


def wait_ready(root,require_all):
    """严格归零两次确认；30秒间隔；只读资源，STOP时停止等待。"""
    counts={0:0,1:0};uuids=None;watch=shared.shared.shared.watch_gpu
    while True:
        if (root/'STOP').exists():raise RuntimeError('本批STOP，不再等卡')
        snapshot=watch.read_snapshot((0,1));current={g:d['uuid'] for g,d in snapshot.items()}
        if uuids is not None and current!=uuids:raise IdentityError('GPU身份变化')
        uuids=current
        for g,d in snapshot.items():
            counts[g]=counts[g]+1 if watch.is_idle(d,max_memory_mib=0) else 0
            watch.log(f'Judge Smoke GPU{g} {d["used"]}MiB/{d["util"]}% 进程{len(d["pids"])} 连续空闲{counts[g]}/2')
        ready=[g for g,n in counts.items() if n>=2]
        if len(ready)>=(2 if require_all else 1):return ready
        time.sleep(30)


def estimate_full(parts,statuses,count,cards):
    if len(parts)!=cards or any(not p for p in parts):raise IdentityError('估时分片不完整')
    load=max(s.get('load_seconds',0) for s in statuses)
    return load+max(sum(p['elapsed_seconds'] for p in part)*len(range(slot,count,cards))/len(part)
                    for slot,part in enumerate(parts))


def report(config_path):
    cfg=load_config(config_path);root=local(cfg['planned_run']);m=read(root/'manifest.json')
    state=read(root/'status.json')
    print('| 组 | 题数 | 正确/无效 | QA秒合计 | 加载最长秒 | 实际总秒 | 分配/缓存GiB | 全量粗估小时 |')
    print('|---|---:|---|---:|---:|---:|---|---|')
    for key,done in state['completed'].items():
        job=m['jobs'][key];base=local(done.get('source_run',cfg['planned_run']))/key.replace(':','/')
        statuses=[read(base/f'gpu{g}'/'status.json') for g in done['gpus']]
        peak=lambda name:max(s.get(name,0) for s in statuses)/1024**3
        if job['kind'] not in ('single','dual','full'):
            print(f'| {key} | — | 固定调用，非QA成绩 | — | — | {done["wall_seconds"]:.1f} | '
                  f'{peak("peak_allocated_bytes"):.2f}/{peak("peak_reserved_bytes"):.2f} | — |')
            if job['kind']=='batch':
                for g in done['gpus']:
                    for row in shared.shared.shared.batch_summary(base/f'gpu{g}'/'batches.jsonl'):
                        print('[batch throughput]',key,row)
            continue
        parts=[previous_predictions(m,key,slot)+rows(base/f'gpu{g}'/'predictions.jsonl')
               for slot,g in enumerate(done['gpus'])]
        expected=m['datasets'][job['dataset']]['question_ids']
        ps=shared.shared.shared.merge_predictions(expected,parts)
        labelpath=local(shared.DATA[job['dataset']])/'evaluation/labels.jsonl'
        dm=read(labelpath.parent.parent/'manifest.json')
        if fingerprint(labelpath)!=dm['outputs']['evaluation/labels.jsonl']:raise IdentityError('评分文件变化')
        labels=[r for r in rows(labelpath) if r['question_id'] in set(expected)]
        ds=job['dataset']
        score=qa.baseline.task.score_rows(labels,ps) if ds=='tempomed' else qa.task.score_answers(ds,labels,ps)
        correct=score['counts'].get('correct',0) if ds=='tempomed' else score['correct']
        invalid=score['counts'].get('invalid',0) if ds=='tempomed' else score['invalid_or_missing']
        seconds=sum(p['elapsed_seconds'] for p in ps);load=max(s.get('load_seconds',0) for s in statuses)
        estimate=estimate_full(parts,statuses,m['datasets'][ds]['full_count'],job['cards'])
        print(f'| {key} | {len(ps)} | {correct}/{invalid} | {seconds:.1f} | {load:.1f} | {done["wall_seconds"]:.1f} | '
              f'{peak("peak_allocated_bytes"):.2f}/{peak("peak_reserved_bytes"):.2f} | 约{estimate/3600:.2f} |')
        print('[stop]',key,dict(Counter(p['stop_reason'] for p in ps)),
              'API',sum(s.get('retrieve_requests',0) for s in statuses),'；10题粗估不保证全量耗时。')
        if key in m.get('continued_predictions',{}):
            print('[continued]',key,'复用旧题＋本次新增题；本组总墙钟时间仅为本次续跑，不能当连续单卡测速。')
        if job['kind']=='dual':
            single=base.parent/'single'
            earlier=[p for path in sorted(single.glob('gpu[01]/predictions.jsonl')) for p in rows(path)]
            earlier=previous_predictions(m,key.rsplit(':',1)[0]+':single',0)+earlier
            if earlier:
                old={p['question_id']:p for p in earlier}
                print('[single/dual answer agreement]',key,sum(old[p['question_id']]['answer']==p['answer'] for p in ps),'/10')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/DEFAULT)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--execute',action='store_true')
    mode.add_argument('--report',action='store_true');mode.add_argument('--worker')
    parser.add_argument('--gpu',type=int);parser.add_argument('--slot',type=int,default=0)
    args=parser.parse_args();path=args.config.resolve()
    if path!=ROOT/DEFAULT:
        path.relative_to(ROOT/'artifacts/runs/02_research/09_s2g_judge')
    if args.prepare:prepare(path)
    elif args.execute:execute(path)
    elif args.report:report(path)
    else:worker(path,args.worker,args.gpu,args.slot)
