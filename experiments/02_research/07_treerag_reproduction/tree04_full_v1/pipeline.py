"""Independent Route A QA entry. Reuse the original loop, roles, prompts and scorer.

Default: CPU preparation only. Each real Smoke/Full batch needs a new approval
bound to this manifest, exact question IDs, code, models and resource budget.
"""
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import argparse
import json
import math
import os
import signal
import sys
import tarfile
import time
import tomllib

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
HERE = Path(__file__).parent
B = 'experiments.02_research.07_treerag_reproduction.'
P = import_module(B + 'tree04_full_v1.preflight'); C, S = P.C, P.S
R = import_module('experiments.03_benchmark.tempomed.partner_rag.run_online_pipeline')
Retriever = import_module(B + 'tree04_full_v1.retriever').StructuredRetriever
REFERENCE = 'experiments/03_benchmark/tempomed/partner_rag/bge_multiturn_full.toml'
DATA = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/tree_a_full_readiness_20261124_03'
LABELS = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/tree_a_navigation_20261124_01'


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()


def source_files():
    return list(dict.fromkeys([*R.BASE.source_paths(ROOT / REFERENCE),
        *HERE.glob('*.py'), R.__file__, P.T.__file__, P.C.P.__file__]))


def prepare(run, scope, *, basis=None):
    if scope not in ('smoke', 'full'):
        raise ValueError('Explicit smoke or full scope required')
    cfg, questions, _, _, inputs = basis if basis is not None else R.prepare(REFERENCE)
    selected = questions[:5] if scope == 'smoke' else questions
    ready = json.loads((DATA / 'readiness.json').read_text())
    if not ready['bge_full_index_reusable'] or ready['corpus_chunks'] != 35906 or not ready['all_original_chunks_preserved']:
        raise ValueError('Complete route A data preparation required')
    run.mkdir(parents=True, exist_ok=False)
    files = [DATA / n for n in ['readiness.json', 'row_units.jsonl']]
    files += [LABELS / n for n in ['navigation_labels.jsonl', 'receipt.json']]
    files += [P.NATIVE / n for n in ['manifest.json', 'nodes.jsonl']]
    files += [ROOT / REFERENCE, HERE.parent / 'reranker_asset.json']
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    assets = tomllib.loads((ROOT / 'configs/assets.toml').read_text())['models']
    files += [ROOT / 'configs/assets.toml']
    # Paths only. The real batch verifies existing assets before loading them.
    plan = dict(schema='tree_route_a_pipeline_v1', scope=scope, question_ids=[q.question_id for q in selected],
        question_count=len(selected), corpus_chunks=35906, documents=557,
        retriever='BGE seed20 -> original-parent/topic neighbors -> bounded pool128 -> independent reranker -> final20',
        seed_top_k=20, max_pool=128, final_top_k=20, max_turns=4,
        bounding_policy='keep_seed20_then_BGE_relevance_within_structural_neighbors',
        label_hard_filter=False, qwen_live_tree_calls=0, judge_lora=None,
        models=dict(setr=str(local['models']['setr_round3_epoch1']), qwen=str(local['models']['qwen3_4b_instruct_2507']),
            bge=str(local['models']['bge_m3']), reranker=str(P.C.P.model_path('bge_reranker_v2_m3'))),
        model_revisions=json.loads((P.INDEX / 'manifest.json').read_text())['encoding'],
        qwen_revision=assets['qwen3_4b_instruct_2507']['revision'], setr_checkpoint='round3_zh_e1_parent_ep1_v1/checkpoint-602',
        reranker_revision=json.loads((HERE.parent / 'reranker_asset.json').read_text())['revision'],
        downstream_configuration=cfg, generation=cfg['generation'], loop=cfg['loop'],
        maximum_retrieval_calls=len(selected)*4, maximum_generation_calls=len(selected)*13,
        maximum_rerank_pairs=len(selected)*4*128, qa_batch_size=1, gpu_count=1,
        dtype='bfloat16', attention='sdpa', decoding='greedy', device_policy='GPU0/1 one strictly idle A10080GB; two30s checks',
        estimated_smoke_minutes=[10, 25], hard_limit_seconds=2700 if scope == 'smoke' else 172800,
        per_generation_seconds=300, new_corpus_embeddings=0, api_calls=0, training=False,
        files={str(p): S.identity(p) for p in files}, inputs=inputs,
        code={str(Path(p).resolve()): S.identity(Path(p).resolve()) for p in source_files()},
        scoring='Offline only after all predictions close; medical labels never passed to models',
        comparison_caveat='Retriever-stack comparison. Pure tree effect additionally requires Flat+BGE with the same reranker budget.',
        automatic_retry=False, automatic_next_stage=False)
    if len(selected) != (5 if scope == 'smoke' else 721):
        raise ValueError('Only fixed first5 or complete721 questions supported')
    S.write(run / 'manifest.json', plan)
    S.write(run / 'gpu_approval.json', dict(approved=False, closed=False, scope=scope,
        manifest=S.identity(run / 'manifest.json'), question_ids=plan['question_ids'],
        maximum_retrieval_calls=plan['maximum_retrieval_calls'], maximum_generation_calls=plan['maximum_generation_calls']))
    with tarfile.open(run / 'source_snapshot.tar.gz', 'x:gz') as archive:
        for name in plan['code']:
            path = Path(name); archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    print('CPU Tree QA plan ready:', scope, len(selected), 'questions; GPU not approved', flush=True)


def validate(run, approved=False):
    plan = json.loads((run / 'manifest.json').read_text()); approval = json.loads((run / 'gpu_approval.json').read_text())
    if plan['scope'] not in ('smoke', 'full'):
        raise ValueError('Unknown Tree pipeline scope')
    count = 5 if plan['scope'] == 'smoke' else 721
    if (plan['schema'] != 'tree_route_a_pipeline_v1' or plan['question_count'] != count
            or plan['max_pool'] != 128 or plan['seed_top_k'] != 20 or plan['final_top_k'] != 20
            or plan['max_turns'] != 4 or plan['judge_lora'] is not None or plan['label_hard_filter']
            or len(plan['question_ids']) != count or len(set(plan['question_ids'])) != count
            or plan['maximum_retrieval_calls'] != count*4 or plan['maximum_generation_calls'] != count*13):
        raise ValueError('Tree scope, frozen downstream, or retrieval budget changed')
    if approved and (approval.get('approved') is not True or approval.get('closed') is not False
            or approval.get('manifest') != S.identity(run / 'manifest.json')
            or approval.get('question_ids') != plan['question_ids'] or approval.get('scope') != plan['scope']
            or approval.get('maximum_retrieval_calls') != count*4 or approval.get('maximum_generation_calls') != count*13):
        raise PermissionError('This exact Tree Smoke/Full GPU batch is not approved')
    for name, expected in {**plan['files'], **plan['code']}.items():
        if S.identity(Path(name)) != expected:
            raise ValueError('Prepared code/data changed: ' + name)
    for name, expected in plan['inputs'].items():
        if P.C.P.fingerprint(ROOT / name) != expected:
            raise ValueError('Original baseline input changed: ' + name)
    return plan, approval


def remaining_seconds(deadline, *, now=None):
    remaining=math.floor(deadline-(time.monotonic() if now is None else now))
    if remaining<=0:raise TimeoutError('Approved Tree QA whole-batch budget exhausted')
    return remaining


def execute(run):
    plan, approval = validate(run, approved=True)  # Before GPU probe or weight loading.
    output = run / 'gpu_run_01'; output.mkdir(exist_ok=False)
    status = dict(state='starting', completed=0, total=plan['question_count'])
    lock = None; counts = Counter(); active = {'question_id': None}; started = time.monotonic()
    def state(stage):
        status.update(stage=stage, updated_at=import_module(B+'qwen38_local.run_rows').stamp())
        temporary=output/'status.tmp';temporary.write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n');temporary.replace(output/'status.json')
        print('[stage]',stage,status['completed'],'/',status['total'],flush=True)
    def timeout(*_):raise TimeoutError('Approved Tree QA time limit reached')
    def arm(limit=None):
        remaining=remaining_seconds(deadline)
        signal.alarm(min(limit,remaining) if limit is not None else remaining)
    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        state('idle_check'); physical, lock, checks = C.reserve_idle(); S.write(output/'idle_checks.json',checks)
        os.environ['CUDA_VISIBLE_DEVICES']=str(physical); deadline=time.monotonic()+plan['hard_limit_seconds'];signal.alarm(plan['hard_limit_seconds'])
        cfg, all_questions, corpus, catalog, _ = R.prepare(REFERENCE)
        questions=[q for q in all_questions if q.question_id in plan['question_ids']]
        if [q.question_id for q in questions]!=plan['question_ids']:raise ValueError('Question identity changed')
        state('verify_existing_models')
        local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
        qwen_path,setr_path,_,_=R.BASE.verify_assets(local,assets)
        pilot=import_module(B+'pilot'); check=import_module('scripts.download_public_models').identity
        reranker_asset=json.loads((HERE.parent/'reranker_asset.json').read_text());reranker_path=Path(plan['models']['reranker'])
        for entry in reranker_asset['files']:check(reranker_path/entry['path'],entry)
        from medical_conflict_rag.retrieval import BgeM3Encoder,DenseIndex
        from medical_conflict_rag.generation import TransformersChatBackend,generation_configs
        from medical_conflict_rag.model_ports import ModelPorts,SetRSelector
        from medical_conflict_rag.contracts import LoopConfig
        # Asset hashing can take minutes; repeat the occupancy check immediately
        # before the first GPU load, without touching another user's process.
        from scripts.watch_gpu import read_snapshot,is_idle
        final_device=read_snapshot((physical,))[physical]
        if final_device['uuid']!=checks['second'][physical]['uuid'] or not is_idle(final_device,max_memory_mib=0):
            raise RuntimeError('Chosen GPU became busy during CPU preparation; stop before loading')
        S.write(output/'preload_gpu_check.json',final_device)
        state('load_models')
        encoder=BgeM3Encoder.from_local(Path(plan['models']['bge']),expected_revision=assets['bge_m3']['revision'],device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
        index=DenseIndex.load(P.INDEX,tuple(corpus.values()),encoder.spec)
        tree=P.T.TreeIndex.load(P.NATIVE)
        reranker=pilot.LocalReranker.from_local(reranker_path,device='cuda:0',max_length=8192,batch_size=1)
        with (output/'model_calls.jsonl').open('x') as calls, (output/'traces.jsonl').open('x') as traces, (output/'retrieval_calls.jsonl').open('x') as retrievals, (output/'predictions.jsonl').open('x') as predictions:
            def call_sink(row):
                counts[row['role']]+=1
                if sum(counts.values())>plan['maximum_generation_calls']:raise RuntimeError('Generation call budget exceeded')
                calls.write(json.dumps(dict(question_id=active['question_id'],**row),ensure_ascii=False)+'\n');calls.flush()
                arm(plan['per_generation_seconds'])
            retrieval_count=0
            class LoggedRetriever(Retriever):
                def retrieve(self,query,turn):
                    nonlocal retrieval_count
                    retrieval_count+=1
                    if retrieval_count>plan['maximum_retrieval_calls']:raise RuntimeError('Retrieval budget exceeded')
                    retrievals.write(json.dumps(dict(question_id=active['question_id'],event='attempt',query=query,turn=turn,call=retrieval_count),ensure_ascii=False)+'\n');retrievals.flush()
                    tick=time.monotonic();hit=super().retrieve(query,turn)
                    record=dict(question_id=active['question_id'],**self.last_trace,retrieval_seconds=time.monotonic()-tick,
                                reranker_cost=reranker.records[-1])
                    retrievals.write(json.dumps(record,ensure_ascii=False)+'\n');retrievals.flush()
                    return hit
            retriever=LoggedRetriever(tree,index,encoder,reranker,rows=S.rows(DATA/'row_units.jsonl'),labels=S.rows(LABELS/'navigation_labels.jsonl'),max_pool=128)
            setr=TransformersChatBackend.from_local(setr_path,asset_id='setr_round3_epoch1',model_type='llama',device='cuda:0',compute_dtype='bfloat16',call_sink=call_sink)
            qwen=TransformersChatBackend.from_local(qwen_path,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=call_sink)
            budgets=generation_configs(cfg['generation'])
            roles=R.BASE.task.McqRoles(qwen,{k:budgets[k] for k in ('extractor','judge','reasoner')},citation_id_mode=cfg['generation']['citation_id_mode'],document_order_mode=cfg['generation']['document_order_mode'])
            ports=R.wrap_ports(ModelPorts(retriever,SetRSelector(setr,budgets['setr']),roles),corpus,catalog,setr_output_mode='original',empty_policy='strict')
            status['state']='running';state('models_ready')
            cache={};results=[]
            def trace_sink(row):R.BASE.save_trace(row,corpus,cache,traces)
            for q in questions:
                active['question_id']=q.question_id;state('question_'+q.question_id);tick=time.monotonic()
                arm(plan['per_generation_seconds'])
                try:
                    loop=R.gap.ADAPTER.run_gap_pipeline(q.question_id,q.question,LoopConfig(**cfg['loop']),ports,trace_sink=trace_sink)
                    row=dict(question_id=q.question_id,question=q.question,answer=loop.final_answer,stop_reason=loop.stop_reason,turns=len(loop.traces),final_evidence=[asdict(e) for e in loop.memory.view()])
                except R.ORDINARY_ERRORS as e:
                    row=dict(question_id=q.question_id,answer=None,stop_reason='sample_processing_error',error=dict(type=type(e).__name__,message=str(e)))
                row.update(elapsed_seconds=time.monotonic()-tick,clinical_support_verified=False)
                predictions.write(json.dumps(row,ensure_ascii=False)+'\n');predictions.flush();results.append(row);status['completed']+=1;state('question_done')
                arm()
            validate(run)
            # Gold is read only after inference finishes; never enters the ports.
            label_rows=[x for x in R.read_rows(R.BASE.task.local(cfg['evaluation_labels'])) if x['question_id'] in plan['question_ids']]
            score=R.BASE.task.score_rows(label_rows,results)
            S.write(output/'evaluation.json',score)
        status.update(state='completed',physical_gpu=physical,model_calls=dict(counts),elapsed_seconds=time.monotonic()-started);state('finished')
    except BaseException as error:
        status.update(state='failed',error_type=type(error).__name__,error=str(error));state('stopped_no_retry');raise
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        if lock is not None:lock.close()
        approval.update(approved=False,closed=True);(run/'gpu_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--scope',choices=['smoke','full'],default='smoke')
    mode=p.add_mutually_exclusive_group();mode.add_argument('--execute',action='store_true');mode.add_argument('--check',action='store_true')
    a=p.parse_args();run=a.run.resolve()
    if not run.is_relative_to(ROOT/'artifacts/runs/02_research/07_treerag_reproduction'):p.error('Use an independent Tree run')
    if a.execute:execute(run)
    elif a.check:validate(run);print('CPU plan identity checks passed; no GPU/model/API calls')
    else:prepare(run,a.scope)
