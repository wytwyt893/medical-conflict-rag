"""CPU preparation by default. Repair ONLY the 32 invalid Tree A full questions.

All 32 restart from turn 1. Reuse the actual Tree Retriever and original loop,
roles, source checks, scorers, and the established strict-output backend.
No historical prediction/parser/model is modified; no automatic retry.
"""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
import argparse
import json
import os
import signal
import sys
import tarfile
import time
import tomllib

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
BASE='experiments.02_research.07_treerag_reproduction.'
D=import_module(BASE+'tree04_full_dual_v1.run_full');M=D.M
REPAIR=import_module('experiments.03_benchmark.common.repair_generation')
from medical_conflict_rag.generation import GenerationConfig
HERE=Path(__file__).parent;CONFIG=HERE/'repair.toml'


def config():
    cfg=tomllib.loads(CONFIG.read_text())
    expected=dict(schema='tree_route_a_failed32_full_qa_repair_v1',question_count=32,
        physical_gpus=[0],gpu_count=1,qa_batch_size=1,setr_repetition_penalty=1.05,
        repetition_scope='generated_tokens_only',format_profile='strict_output_v1',
        hard_limit_seconds=21600,per_operation_seconds=600,api_calls=0,new_corpus_embeddings=0,
        automatic_retry=False,automatic_next_stage=False,training=False,**D.budget(32))
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Repair scope/resource budget changed')
    for role in D.ROLE_KEYS:GenerationConfig(**cfg['budgets'][role])
    return cfg


def selected_ids(predictions):
    if len(predictions)!=721 or len({p['question_id'] for p in predictions})!=721:
        raise ValueError('Completed unique721 source predictions required')
    ids=[p['question_id'] for p in predictions if p['stop_reason'].startswith('invalid_')]
    if len(ids)!=32 or any(p['answer'] is not None for p in predictions if p['question_id'] in ids):
        raise ValueError('Only the original32 invalid questions may be repaired')
    return ids


def merge_repair(original, repaired, ids):
    if selected_ids(original)!=ids or len(repaired)!=32:
        raise ValueError('Repair cannot change the question cohort')
    replacements={p['question_id']:p for p in repaired}
    if len(replacements)!=32 or set(replacements)!=set(ids):raise ValueError('Missing/duplicate/foreign repair question')
    return [replacements.get(p['question_id'],p) for p in original]


def requests(source, ids):
    found={};wanted=set(ids)
    for gpu in [0,1]:
        path=source/f'gpu_run_01/gpu{gpu}/model_calls.jsonl'
        for number,row in enumerate(M.R.read_rows(path),1):
            if row['question_id'] in wanted:
                found[row['question_id']]=dict(question_id=row['question_id'],source_log=str(path),
                    source_line=number,role=row['role'],messages=row['messages'],raw=row.get('raw'),
                    original_input_tokens=row.get('input_tokens'),original_output_tokens=row.get('output_tokens'))
    if set(found)!=wanted:raise ValueError('Some original failed calls cannot be traced')
    return [found[q] for q in ids]


def prepare(run):
    cfg=config();source=ROOT/cfg['source_run'];old,_=D.validate(source)
    if json.loads((source/'gpu_run_01/status.json').read_text())['state']!='completed':
        raise ValueError('Original full run must have completed')
    original=M.R.read_rows(source/'gpu_run_01/predictions.jsonl');ids=selected_ids(original)
    cases=requests(source,ids)
    from transformers import AutoTokenizer
    tokenizers={key:AutoTokenizer.from_pretrained(str(ROOT/old['models'][key]),local_files_only=True,
        trust_remote_code=False) for key in ['setr','qwen']}
    checks=[];native_limits={}
    for key in ['setr','qwen']:
        native_limits[key]=json.loads((ROOT/old['models'][key]/'config.json').read_text())['max_position_embeddings']
    for case in cases:
        role=case['role'];guarded=REPAIR.guarded_messages(case['messages'],role)
        assert guarded[1]==case['messages'][1]
        tok=tokenizers['setr' if role=='setr' else 'qwen']
        prompt=tok.apply_chat_template(guarded,tokenize=False,add_generation_prompt=True)
        n=len(tok(prompt,add_special_tokens=False,truncation=False)['input_ids']);b=GenerationConfig(**cfg['budgets'][role])
        if n>b.input_limit or n+b.max_new_tokens>b.context_limit:raise ValueError('An original failed input still does not fit')
        if b.context_limit>native_limits['setr' if role=='setr' else 'qwen']:raise ValueError('Budget exceeds native model context')
        checks.append(dict(question_id=case['question_id'],role=role,old_input_tokens=case['original_input_tokens'],
            guarded_input_tokens=n,budget=asdict(b),unchanged_user_message=True,
            generated_from_current_evidence_whitelist=True,source_log=case['source_log'],source_line=case['source_line']))
    protected={str(p):M.S.identity(p) for p in (source/'gpu_run_01').rglob('*') if p.is_file()}
    protected[str(source/'manifest.json')]=M.S.identity(source/'manifest.json')
    protected[str(source/'gpu_approval.json')]=M.S.identity(source/'gpu_approval.json')
    code=dict(old['code']);code.update({str(p.resolve()):M.S.identity(p.resolve()) for p in
        [Path(__file__),CONFIG,Path(REPAIR.__file__)]})
    plan=dict(schema=cfg['schema'],config=cfg,question_ids=ids,question_count=32,source_run=str(source),
        source_models=old['models'],source_loop=old['loop'],retriever=old['retriever'],judge_lora=None,
        restart_from_turn=1,execution_mode='32_complete_QA_not_failed_module_replay',
        old_invalid_counts=dict(Counter(x['role'] for x in cases)),input_checks=checks,
        protected_history=protected,code=code,**D.budget(32))
    run.mkdir(parents=True,exist_ok=False)
    M.S.write(run/'manifest.json',plan)
    M.S.write(run/'gpu_approval.json',dict(approved=False,closed=False,scope='tree_failed32_complete_qa',
        manifest=M.S.identity(run/'manifest.json'),question_ids=ids,hard_limit_seconds=21600,
        physical_gpus=[0],gpu_count=1,**D.budget(32)))
    M.write_rows(run/'original_failed_calls_cpu_only.jsonl',cases)
    M.write_rows(run/'input_budget_checks.jsonl',checks)
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for name in code:archive.add(name,arcname=str(Path(name).relative_to(ROOT)),recursive=False)
    print('CPU repair prepared:32 complete QA, all32 original guarded inputs fit; GPU not approved',flush=True)


def validate(run,approved=False):
    plan=json.loads((run/'manifest.json').read_text());a=json.loads((run/'gpu_approval.json').read_text());cfg=config()
    if (plan['schema']!=cfg['schema'] or plan['config']!=cfg or plan['question_count']!=32
            or len(plan['question_ids'])!=32 or len(set(plan['question_ids']))!=32
            or plan['judge_lora'] is not None or plan['restart_from_turn']!=1
            or any(plan.get(k)!=v for k,v in D.budget(32).items())):raise ValueError('Repair manifest/scope changed')
    if approved and (a.get('approved') is not True or a.get('closed') is not False
            or a.get('scope')!='tree_failed32_complete_qa' or a.get('manifest')!=M.S.identity(run/'manifest.json')
            or a.get('question_ids')!=plan['question_ids'] or a.get('hard_limit_seconds')!=21600
            or a.get('physical_gpus')!=[0] or a.get('gpu_count')!=1
            or any(a.get(k)!=v for k,v in D.budget(32).items())):raise PermissionError('This32-question repair GPU batch is not approved')
    for name,expected in {**plan['protected_history'],**plan['code']}.items():
        if M.S.identity(Path(name))!=expected:raise ValueError('Protected source/code changed:'+name)
    old,_=D.validate(Path(plan['source_run']))
    original=M.R.read_rows(Path(plan['source_run'])/'gpu_run_01/predictions.jsonl')
    if (plan['question_ids']!=selected_ids(original) or plan['source_models']!=old['models']
            or plan['source_loop']!=old['loop'] or plan['retriever']!=old['retriever']):raise ValueError('Only original invalid32 with unchanged models/retriever/loop allowed')
    return plan,a,old


def reserve_gpu0():
    """Reuse the existing two-check/lock protocol, restrict snapshots to GPU0."""
    from scripts.watch_gpu import read_snapshot
    return M.C.reserve_idle(reader=lambda _:read_snapshot((0,)))


def execute(run):
    plan,a,old=validate(run,approved=True)
    cfg=plan['config'];out=run/'gpu_run_01';out.mkdir(exist_ok=False)
    status=dict(state='running',stage='idle_check',completed=0,total=32,pid=os.getpid(),started_at=D.stamp())
    lock=None;current=dict(question_id=None,turn=None);counts=D.CallBudget(D.budget(32));role_counts=Counter();tokens=Counter()
    start=time.monotonic();deadline=None;latest={}
    def state(stage):
        status.update(stage=stage,active_question=current['question_id'],model_calls=dict(role_counts),
            resource_attempts=dict(counts.used),input_tokens=tokens['input'],output_tokens=tokens['output'],
            elapsed_seconds=time.monotonic()-start)
        D.write_status(out/'status.json',status);print('[stage]',D.stamp(),stage,status['completed'],'/32',flush=True)
    def timeout(*_):raise TimeoutError('Approved repair batch/operation time limit reached')
    def interrupted(*_):raise InterruptedError('Repair stopped; no automatic restart')
    previous={s:signal.signal(s,h) for s,h in [(signal.SIGALRM,timeout),(signal.SIGTERM,interrupted),(signal.SIGINT,interrupted)]}
    def arm(operation=False):
        n=M.remaining_seconds(deadline);signal.alarm(min(n,cfg['per_operation_seconds']) if operation else n)
    try:
        state('idle_check');physical,lock,checks=reserve_gpu0();os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        status['physical_gpu']=physical;M.S.write(out/'idle_checks.json',checks)
        deadline=time.monotonic()+cfg['hard_limit_seconds'];arm()
        _,questions,corpus,catalog,_=M.R.prepare(M.REFERENCE)
        selected=[q for q in questions if q.question_id in set(plan['question_ids'])]
        if [q.question_id for q in selected]!=plan['question_ids']:raise ValueError('Repair question identity changed')
        local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
        state('verify_existing_models');qwen_path,setr_path,_,_=M.R.BASE.verify_assets(local,assets)
        pilot=import_module(BASE+'pilot');check=import_module('scripts.download_public_models').identity
        reranker_path=Path(old['models']['reranker'])
        for entry in json.loads((M.HERE.parent/'reranker_asset.json').read_text())['files']:check(reranker_path/entry['path'],entry)
        from scripts.watch_gpu import read_snapshot,is_idle
        device=read_snapshot((physical,))[physical]
        if device['uuid']!=checks['second'][physical]['uuid'] or not is_idle(device,max_memory_mib=0):raise RuntimeError('Chosen GPU became busy before loading')
        M.S.write(out/'preload_gpu_check.json',device)
        from medical_conflict_rag.retrieval import BgeM3Encoder,DenseIndex
        from medical_conflict_rag.model_ports import ModelPorts,SetRSelector
        class Backend(REPAIR.RepairChatBackend):
            def generate(self,messages,*,role,config):
                counts.take('maximum_generation_calls');arm(True)
                try:return super().generate(messages,role=role,config=config)
                finally:arm()
        class Reranker(pilot.LocalReranker):
            def __call__(self,query,candidates):
                counts.take('maximum_rerank_pairs',len(candidates));return super().__call__(query,candidates)
        state('load_models')
        encoder=BgeM3Encoder.from_local(Path(old['models']['bge']),expected_revision=assets['bge_m3']['revision'],
            device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
        index=DenseIndex.load(M.P.INDEX,tuple(corpus.values()),encoder.spec);tree=M.P.T.TreeIndex.load(M.P.NATIVE)
        reranker=Reranker.from_local(reranker_path,device='cuda:0',max_length=8192,batch_size=1)
        with ExitStack() as stack:
            streams={n:stack.enter_context((out/(n+'.jsonl')).open('x')) for n in ['model_calls','retrieval_calls','traces','predictions']}
            def append(name,row):streams[name].write(json.dumps(row,ensure_ascii=False)+'\n');streams[name].flush()
            def sink(row):
                role_counts[row['role']]+=1;tokens.update(input=row.get('input_tokens',0),output=row.get('output_tokens',0))
                row=dict(question_id=current['question_id'],pipeline_turn=current['turn'],physical_gpu=physical,**row,
                    peak_reserved_bytes=reranker.torch.cuda.max_memory_reserved('cuda:0'))
                latest[row['role']]=row;append('model_calls',row)
                status['peak_allocated_bytes']=max(status.get('peak_allocated_bytes',0),row.get('peak_allocated_bytes',0))
                status['peak_reserved_bytes']=row['peak_reserved_bytes']
            class Retriever(M.Retriever):
                def retrieve(self,query,turn):
                    counts.take('maximum_retrieval_calls');current['turn']=turn;arm(True);tick=time.monotonic()
                    append('retrieval_calls',dict(question_id=current['question_id'],event='attempt',query=query,turn=turn))
                    hits=super().retrieve(query,turn)
                    append('retrieval_calls',dict(question_id=current['question_id'],**self.last_trace,
                        retrieval_seconds=time.monotonic()-tick,reranker_cost=reranker.records[-1]));arm();return hits
            retriever=Retriever(tree,index,encoder,reranker,rows=M.S.rows(M.DATA/'row_units.jsonl'),
                labels=M.S.rows(M.LABELS/'navigation_labels.jsonl'),max_pool=128)
            setr=Backend.from_local(setr_path,asset_id='setr_round3_epoch1',model_type='llama',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            setr.setr_repetition_penalty=cfg['setr_repetition_penalty']
            qwen=Backend.from_local(qwen_path,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            budgets={k:GenerationConfig(**v) for k,v in cfg['budgets'].items()}
            frozen=deepcopy(old['downstream_configuration'])
            roles=M.R.BASE.task.McqRoles(qwen,{k:budgets[k] for k in ['extractor','judge','reasoner']},
                citation_id_mode=frozen['generation']['citation_id_mode'],document_order_mode=frozen['generation']['document_order_mode'])
            ports=M.R.wrap_ports(ModelPorts(retriever,SetRSelector(setr,budgets['setr']),roles),corpus,catalog,setr_output_mode='original',empty_policy='strict')
            cache={};new=[]
            def trace_sink(row):
                row['engineering_repair_profile']=cfg['format_profile']
                for role,call in latest.items():
                    if call['pipeline_turn']==row['turn'] and call.get('raw')==row.get(role+'_raw'):
                        row['actual_'+role+'_messages']=deepcopy(call['messages'])
                M.R.BASE.save_trace(row,corpus,cache,streams['traces'])
            state('models_ready')
            for q in selected:
                current.update(question_id=q.question_id,turn=None);latest.clear();state('question_begin');tick=time.monotonic();arm()
                row=D.question_row(q,frozen,ports,trace_sink)
                row.update(elapsed_seconds=time.monotonic()-tick,clinical_support_verified=False,
                    mode='complete_question_engineering_repair',restart_from_turn=1)
                append('predictions',row);new.append(row);status['completed']+=1;state('question_done')
        validate(run,approved=True)
        original=M.R.read_rows(Path(plan['source_run'])/'gpu_run_01/predictions.jsonl')
        merged=merge_repair(original,new,plan['question_ids']);M.write_rows(out/'merged_predictions_721.jsonl',merged)
        # Only now read gold; no old answer or gold is used to generate replacements.
        labels=M.R.read_rows(M.R.BASE.task.local(old['downstream_configuration']['evaluation_labels']))
        M.S.write(out/'evaluation_32.json',M.R.BASE.task.score_rows([x for x in labels if x['question_id'] in plan['question_ids']],new))
        score=M.R.BASE.task.score_rows(labels,merged);M.S.write(out/'evaluation_merged_721.json',score)
        status.update(state='completed',merged_counts=score['counts'],merged_accuracy=score['accuracy']);state('finished')
    except BaseException as error:
        status.update(state='failed',error_type=type(error).__name__,error=str(error));state('stopped_no_retry');raise
    finally:
        signal.alarm(0)
        for s,h in previous.items():signal.signal(s,h)
        if lock is not None:lock.close()
        a.update(approved=False,closed=True,closed_at=D.stamp());(run/'gpu_approval.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--check',action='store_true');mode.add_argument('--execute',action='store_true')
    args=p.parse_args();run=args.run.resolve()
    if not run.is_relative_to(ROOT/'artifacts/runs/02_research/07_treerag_reproduction'):p.error('Use independent Tree results')
    if args.execute:execute(run)
    elif args.check:validate(run);print('CPU repair plan identity passed; no GPU/API/model calls')
    else:prepare(run)
