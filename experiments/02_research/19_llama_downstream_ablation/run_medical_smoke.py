"""Independent BGE + SetR602 + base Qwen Judge + Llama3.1 downstream Smoke.

Default CPU preparation. GPU1 execution requires a new manifest-bound approval.
No partner API, Tree/Reranker, LoRA, training, corpus encoding or automatic Full.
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
import json
import os
import signal
import sys
import tarfile
import time
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
P=import_module('experiments.02_research.19_llama_downstream_ablation.run_public_qa')
SHARED=import_module('experiments.03_benchmark.common.repair_qa');QA=SHARED.qa
C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')
from medical_conflict_rag.contracts import IdentityError, LoopConfig, OutputFormatError
from medical_conflict_rag.generation import GenerationConfig, TransformersChatBackend, generation_configs
from medical_conflict_rag.model_ports import ModelPorts
from medical_conflict_rag.retrieval import BgeM3Encoder, DenseIndex, DenseRetriever, EncoderSpec
from medical_conflict_rag.s2g_judge import JudgeRouter

HERE=Path(__file__).parent;CONFIG=HERE/'bge_medical_smoke.toml'
DATA=SHARED.DATA
COUNTS={'tempomed':(721,557,35906),'healthcontradict':(81,1840,12905),'medevidence':(284,329,2709)}
REVISION='0e9e39f249a16976918f6564b8830bc894c89659'


def stamp():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def call_record(current,row,cuda):
    return {**current,**row,'physical_gpu':1,'peak_reserved_bytes':cuda.max_memory_reserved('cuda:0')}


def write_status(path,row):
    row['updated_at']=stamp();tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(row,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def config():
    cfg=tomllib.loads(CONFIG.read_text())
    expected=dict(schema='bge_base_judge_llama31_medical_smoke_v1',datasets=list(COUNTS),
        questions_per_dataset=5,selection='first5_model_input_order_no_label_filter',physical_gpu=1,
        qa_batch_size=1,dtype='bfloat16',attention='sdpa',decoding='greedy',model_variant='llama31_8b_instruct',
        model_revision=REVISION,judge_variant='base',judge_profile='pipeline_json',retriever='bge',top_k=20,
        max_turns=4,maximum_retrieval_calls=60,maximum_generation_calls=195,hard_limit_seconds=10800,
        per_operation_seconds=600,automatic_retry=False,automatic_next_stage=False,training=False,api_calls=0,new_corpus_embeddings=0)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Only the submitted GPU1/15-question BGE medical Smoke')
    return cfg


def load_dataset(dataset):
    """Runtime reads model-only inputs; no labels/stance/oracle document lists."""
    if dataset not in COUNTS:raise IdentityError('Unknown medical benchmark')
    frozen_path=ROOT/'experiments/03_benchmark/tempomed/frozen_shuffle.toml'
    frozen=tomllib.loads(frozen_path.read_text());data=ROOT/DATA[dataset]
    paths=[frozen_path,data/'manifest.json',data/'inputs/questions.jsonl',data/'inputs/corpus.jsonl']
    if dataset=='tempomed':
        corpus,all_questions=QA.baseline.load_inputs(data/'inputs')
        questions=tuple(q for q in all_questions if q.question_id.endswith(':view:shuffle_1'))
        index=ROOT/frozen['index_output'];budgets=generation_configs(frozen['generation'])
        source=ROOT/frozen['source_catalog'];registry=source/'sources/documents.jsonl'
        m=json.loads((source/'manifest.json').read_text())
        if P.fingerprint(registry)!=m['outputs']['sources/documents.jsonl']:raise IdentityError('Source registry changed')
        catalog=P.SOURCE.SourceCatalog(P.read_jsonl(registry))
        for doc in catalog.documents:catalog.metadata(doc)
        paths += [source/'manifest.json',registry]
        inputs={str((ROOT/k).resolve()):v for k,v in catalog.files.items()}
    else:
        original=ROOT/f'experiments/03_benchmark/{dataset}/full.toml'
        cfg,_,_=QA.load_config(str(original.relative_to(ROOT)))
        corpus,questions=QA.task.runtime_inputs(data)
        index=ROOT/cfg['index_output'];budgets=QA.role_budgets(cfg,frozen)
        catalog=QA.TextCatalog(corpus);inputs={};paths.append(original)
    actual=(len(questions),len({c.candidate.source.document_id for c in corpus.values()}),len(corpus))
    if actual!=COUNTS[dataset] or len({q.question_id for q in questions})!=len(questions):raise IdentityError('Frozen question/corpus count changed')
    for name in ['inputs/questions.jsonl','inputs/corpus.jsonl']:
        if P.fingerprint(data/name)!=json.loads((data/'manifest.json').read_text())['outputs'][name]:raise IdentityError('Frozen model input changed')
    m=json.loads((index/'manifest.json').read_text());spec=EncoderSpec(**m['encoding'])
    if spec.simulation or spec.revision!='5617a9f61b028005a4858fdac845db406aefb181':raise IdentityError('Real pinned BGE required')
    DenseIndex.load(index,tuple(corpus.values()),spec) # CPU only, full original ID/text/order/vector validation.
    paths += [index/'manifest.json',index/'vectors.npy']
    label_path=data/'evaluation/labels.jsonl'
    # Hash only; answers are not parsed until all inference has ended.
    if P.fingerprint(label_path)!=json.loads((data/'manifest.json').read_text())['outputs']['evaluation/labels.jsonl']:raise IdentityError('Offline score labels changed')
    paths.append(label_path)
    inputs.update({str(p):P.fingerprint(p) for p in paths})
    return corpus,questions[:5],catalog,index,frozen,budgets,inputs


def assemble(dataset,frozen,retriever,setr,llama,judge,budgets,corpus,catalog,*,sink):
    router=MedicalRouter(llama,judge,sink=sink)
    return SHARED.assemble(dataset,frozen,retriever,setr,router,budgets,corpus,catalog,
        base_ports=lambda selector,roles:ModelPorts(retriever,selector,roles))


class MedicalRouter(JudgeRouter):
    def __init__(self,llama,judge,*,sink):
        if getattr(judge,'variant','base')!='base':raise IdentityError('Keep the original Qwen Judge without LoRA')
        super().__init__(llama,judge,profile='pipeline_json',sink=sink)

    def generate(self,messages,*,role,config):
        if role not in ('extractor','judge','reasoner'):raise IdentityError('SetR has a separate model')
        if role!='judge' and config.context_limit>131072:raise OutputFormatError('No implicit native context extension')
        return super().generate(messages,role=role,config=config)


def prepare(run):
    cfg=config();receipt=ROOT/cfg['model_validation'];v=json.loads(receipt.read_text())
    if v['status']!='official_inference_content_verified' or v['revision']!=REVISION or v['context_limit']!=131072:raise IdentityError('Verify original Llama3.1 files first')
    paths=P.model_paths();old_llama=paths['llama'];paths['llama']=Path(v['directory'])
    files={p:i for p,i in P.expected_model_files(P.model_paths()).items() if not Path(p).is_relative_to(old_llama)}
    files.update(v['files']);files[str(receipt)]=P.fingerprint(receipt)
    local=tomllib.loads((ROOT/'configs/local.toml').read_text());paths['bge']=(ROOT/local['models']['bge_m3']).resolve()
    bge=json.loads((paths['bge']/'DOWNLOAD.json').read_text())
    files.update({str(paths['bge']/r['path']):{k:r[k] for k in ['bytes','sha256']} for r in bge['files']})
    datasets={};input_files={}
    for dataset in cfg['datasets']:
        corpus,questions,_,index,frozen,budgets,inputs=load_dataset(dataset)
        if any(b.context_limit>131072 for role,b in budgets.items() if role in ('extractor','reasoner')):raise IdentityError('Native context exceeded')
        datasets[dataset]=dict(questions=[asdict(q) for q in questions],index=str(index),frozen=frozen,
            budgets={r:asdict(b) for r,b in budgets.items()},counts=COUNTS[dataset])
        input_files.update(inputs)
        print('[CPU]',dataset,len(questions),'queries',len(corpus),'original chunks',flush=True)
    code=P.source_code();code.update({str(p.relative_to(ROOT)):P.fingerprint(p) for p in
        [Path(__file__),CONFIG,HERE/'verify_llama31.py',Path(SHARED.__file__),Path(QA.__file__),Path(C.__file__)]})
    plan=dict(schema=cfg['schema'],config=cfg,datasets=datasets,models={k:str(p) for k,p in paths.items()},
        model_files=files,input_files=input_files,code=code,model_revision=REVISION,judge_lora=None,
        git_sha=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        treatment='Llama3.1-8B replaces only extractor and reasoner, retaining original per-dataset budgets',
        comparison_caveat='New model version; not original S2G reproduction. Old Llama3 8K plans remain unchanged.',
        labels_read_for_inference=False,actual_gpu_calls=0,actual_api_calls=0)
    run.mkdir(parents=True,exist_ok=False);P.write_json(run/'plan.json',plan)
    P.write_json(run/'gpu_approval.json',dict(approved=False,closed=False,plan=P.fingerprint(run/'plan.json'),
        physical_gpu=1,maximum_retrieval_calls=60,maximum_generation_calls=195,decision_reference='Not approved; CPU scripts only'))
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for rel in code:archive.add(ROOT/rel,arcname=rel,recursive=False)
    return plan


def validate(run,approved=False):
    cfg=config();plan=json.loads((run/'plan.json').read_text());a=json.loads((run/'gpu_approval.json').read_text())
    if plan['config']!=cfg or plan['judge_lora'] is not None:raise IdentityError('Prepared scope changed')
    if approved and (a.get('approved') is not True or a.get('closed') is not False
            or a.get('plan')!=P.fingerprint(run/'plan.json') or a.get('physical_gpu')!=1
            or a.get('maximum_retrieval_calls')!=60 or a.get('maximum_generation_calls')!=195):raise PermissionError('GPU1 medical Llama batch is not approved')
    for p,i in {**plan['input_files'],**{str(ROOT/k):v for k,v in plan['code'].items()}}.items():
        if P.fingerprint(Path(p))!=i:raise IdentityError('Prepared data/code changed:'+p)
    for dataset in cfg['datasets']:
        _,qs,_,_,frozen,budgets,_=load_dataset(dataset)
        part=plan['datasets'][dataset]
        if part['questions']!=[asdict(q) for q in qs] or part['frozen']!=frozen or part['budgets']!={r:asdict(b) for r,b in budgets.items()}:raise IdentityError('Question/prompt/role budget changed')
    return plan,a


def reserve_gpu1():
    from scripts.watch_gpu import read_snapshot
    return C.reserve_idle(reader=lambda _:read_snapshot((1,)))


def execute(run):
    plan,approval=validate(run,approved=True) # Before GPU access/output/model loading.
    cfg=plan['config'];out=run/'gpu_run_01';out.mkdir(exist_ok=False)
    status=dict(state='running',stage='idle_check',physical_gpu=1,completed=0,total=15,pid=os.getpid(),started_at=stamp())
    lock=None;current={};used=Counter();deadline=None
    def state(stage):
        status.update(stage=stage,current=current,attempts=dict(used));write_status(out/'status.json',status)
        print('[stage]',stamp(),stage,status['completed'],'/15',flush=True)
    def alarm(*_):raise TimeoutError('Llama Smoke operation/batch time limit')
    def stop(*_):raise InterruptedError('Llama Smoke stopped; no automatic retry')
    previous={s:signal.signal(s,h) for s,h in [(signal.SIGALRM,alarm),(signal.SIGTERM,stop),(signal.SIGINT,stop)]}
    def arm(operation=False):
        n=int(deadline-time.monotonic())
        if n<=0:raise TimeoutError('Llama Smoke hard limit')
        signal.alarm(min(n,cfg['per_operation_seconds']) if operation else n)
    def take(kind):
        if used[kind]>=cfg[kind]:raise RuntimeError('Approved call budget exceeded')
        used[kind]+=1
    try:
        state('idle_check');physical,lock,checks=reserve_gpu1()
        if physical!=1:raise IdentityError('GPU1 only')
        os.environ['CUDA_VISIBLE_DEVICES']='1';P.write_json(out/'idle_checks.json',checks)
        deadline=time.monotonic()+cfg['hard_limit_seconds'];arm();state('verify_assets')
        for path,i in plan['model_files'].items():
            if P.fingerprint(Path(path))!=i:raise IdentityError('Model changed:'+path)
        from scripts.watch_gpu import read_snapshot,is_idle
        device=read_snapshot((1,))[1]
        if device['uuid']!=checks['second'][1]['uuid'] or not is_idle(device,max_memory_mib=0):raise RuntimeError('GPU1 occupied before loading')
        P.write_json(out/'preload_gpu_check.json',device)
        with ExitStack() as stack:
            streams={n:stack.enter_context((out/(n+'.jsonl')).open('x')) for n in ['model_calls','retrieval_calls','judge_calls','traces','predictions']}
            def emit(name,row):streams[name].write(json.dumps(row,ensure_ascii=False)+'\n');streams[name].flush()
            def sink(row):
                row=call_record(current,row,encoder._torch.cuda)
                emit('model_calls',row)
                status['peak_allocated_bytes']=max(status.get('peak_allocated_bytes',0),row.get('peak_allocated_bytes',0))
                status['peak_reserved_bytes']=row['peak_reserved_bytes']
            class Backend(TransformersChatBackend):
                def generate(self,messages,*,role,config):
                    if self.asset_id=='llama31_8b_instruct' and role not in ('extractor','reasoner'):raise IdentityError('Llama only serves downstream')
                    take('maximum_generation_calls');arm(True)
                    try:return super().generate(messages,role=role,config=config)
                    finally:arm()
                def generation_options(self,role,input_tokens):
                    return ({'num_beams':1,'use_model_defaults':False},{'variant':'llama31_native128k_no_lora','constrained_decoding':False}) if self.asset_id=='llama31_8b_instruct' else ({},{})
            class Retriever(DenseRetriever):
                def retrieve(self,query,turn):
                    take('maximum_retrieval_calls');current['pipeline_turn']=turn;arm(True);tick=time.monotonic()
                    emit('retrieval_calls',dict(**current,event='attempt',query=query))
                    hits=super().retrieve(query,turn)
                    emit('retrieval_calls',dict(**current,event='response',query=query,hits=[asdict(h) for h in hits],elapsed_seconds=time.monotonic()-tick))
                    arm();return hits
            state('load_models')
            encoder=BgeM3Encoder.from_local(Path(plan['models']['bge']),expected_revision='5617a9f61b028005a4858fdac845db406aefb181',device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
            backends={}
            for key,asset,kind in [('setr','setr_round3_epoch1','llama'),('judge','qwen3_4b_instruct_2507','qwen3'),('llama','llama31_8b_instruct','llama')]:
                backends[key]=Backend.from_local(Path(plan['models'][key]),asset_id=asset,model_type=kind,device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            outputs={}
            for dataset in cfg['datasets']:
                corpus,questions,catalog,index_path,frozen,budgets,_=load_dataset(dataset)
                index=DenseIndex.load(index_path,tuple(corpus.values()),encoder.spec);retriever=Retriever(index,encoder,top_k=20)
                ports,pipeline=assemble(dataset,frozen,retriever,backends['setr'],backends['llama'],backends['judge'],budgets,corpus,catalog,sink=lambda r:emit('judge_calls',dict(**current,**r)))
                rows=[]
                def trace_sink(row):
                    row['dataset']=dataset
                    if dataset=='tempomed':QA.baseline.save_trace(row,corpus,{},streams['traces'])
                    else:QA.save_trace(row,corpus,streams['traces'])
                for q in questions:
                    if (run/'STOP').exists():raise InterruptedError('STOP requested')
                    current.clear();current.update(dataset=dataset,question_id=q.question_id,pipeline_turn=None)
                    state('question_begin');tick=time.monotonic();error=None
                    try:
                        result=pipeline(q.question_id,q.question,LoopConfig(**frozen['loop']),ports,trace_sink=trace_sink)
                    except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError,NotImplementedError) as e:
                        result=None;error=dict(type=type(e).__name__,message=str(e))
                    row=dict(dataset=dataset,question_id=q.question_id,question=q.question,
                        answer=result.final_answer if result else None,stop_reason=result.stop_reason if result else 'sample_processing_error',
                        sample_error=error,turns=len(result.traces) if result else None,elapsed_seconds=time.monotonic()-tick,
                        final_evidence=[asdict(e) for e in result.memory.view()] if result else [],clinical_support_verified=False)
                    emit('predictions',row);rows.append(row);status['completed']+=1;state('question_done')
                outputs[dataset]=rows
            # Gold read only after ALL model calls finish; not a runtime/model dependency.
            for dataset,rows in outputs.items():
                ids={r['question_id'] for r in rows};labels=[r for r in P.read_jsonl(ROOT/DATA[dataset]/'evaluation/labels.jsonl') if r['question_id'] in ids]
                metrics=QA.baseline.task.score_rows(labels,rows) if dataset=='tempomed' else QA.task.score_answers(dataset,labels,rows)
                P.write_json(out/(dataset+'_metrics.json'),metrics)
            status['state']='completed';state('finished')
    except BaseException as e:
        status.update(state='failed',error_type=type(e).__name__,error=str(e));state('stopped_no_retry');raise
    finally:
        signal.alarm(0)
        for s,h in previous.items():signal.signal(s,h)
        if lock:lock.close()
        approval.update(approved=False,closed=True,closed_at=stamp())
        (run/'gpu_approval.json').write_text(json.dumps(approval,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--run',type=Path,required=True)
    mode=a.add_mutually_exclusive_group();mode.add_argument('--check',action='store_true');mode.add_argument('--execute',action='store_true')
    args=a.parse_args();run=args.run.resolve();run.relative_to(ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation')
    if args.execute:execute(run)
    elif args.check:validate(run);print('CPU Smoke data/code identity passed; GPU remains unapproved')
    else:prepare(run)
