#!/usr/bin/env python3
"""E1-Live: frozen G1 first retrieval/selection; live subsequent closed loop.
Independent CPU preparation, durable workers, smoke gate, dual-GPU queue, scoring.
"""
import argparse, copy, csv, fcntl, hashlib, importlib.util, json, os, random
import signal, subprocess, sys, tarfile, time, traceback
from types import SimpleNamespace
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
ROOT=Path('/data/wyt/medical_conflict_rag')
G=ROOT/'artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01'
P=ROOT/'artifacts/ablation_audits/extractor_e1_docwise_pilot50_20261202_01'
O=ROOT/'artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01'
S=O/'frozen_source'
PYTHON=ROOT/'artifacts/envs/inference/bin/python'
SELF=Path(__file__).resolve()

def load(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    t.replace(p)
def append(p,x):
    with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def writel(p,xs):
    with Path(p).open('x') as f:
        for x in xs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
def ck(v,*why):
    if not v:raise RuntimeError(str(why))
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def relocate(value,*args,**kw):
    p=Path(value)
    if p.is_absolute() and p.is_relative_to(S):p=p.relative_to(S)
    p=ROOT/p
    ledger=load(ROOT/'artifacts/data/layout.json')['file_moves']
    if p.is_relative_to(ROOT):
        r=str(p.relative_to(ROOT))
        for old,new in sorted(ledger.items(),key=lambda z:-len(z[0])):
            if r==old or r.startswith(old+'/'):p=ROOT/(new+r[len(old):]);break
    return p.resolve()

def runtime():
    sys.path.insert(0,str(S/'src'));sys.path.insert(0,str(S/'experiments/03_benchmark/tempomed'))
    import run_smoke as base
    import run_gap_selection as gap
    import source_context as source
    # Path relocation only, all inference functions remain the archived G1 code.
    for m in [base,base.task,base.shared,gap,gap.BASE,source,source.SHARED]:
        m.ROOT=ROOT
        if hasattr(m,'local'):m.local=relocate
    base.task.local=relocate
    from medical_conflict_rag.data import load_inputs
    corpus,qs=load_inputs(relocate('artifacts/data/derived/tempomed/mcq_v1/inputs'))
    catalog=source.SourceCatalog(rows(relocate('artifacts/data/derived/tempomed/preparation_v2/sources/documents.jsonl')),root=ROOT)
    for k in catalog.documents:catalog.metadata(k)
    catalog.verify()
    return base,gap,source,corpus,{q.question_id:q for q in qs},catalog

def freeze_assets(gm):
    files={}
    for k,d in gm['models'].items():
        d=ROOT/d
        ck(d.is_dir(),'missing model',d)
        if k=='bge_m3':entries=load(d/'DOWNLOAD.json')['files']
        elif k=='qwen3_4b_instruct_2507':
            cert=load(ROOT/gm['qwen_identity_certificate']) if isinstance(gm['qwen_identity_certificate'],str) else None
            if cert is None:
                import tomllib
                assets=tomllib.loads((S/'configs/assets.toml').read_text())
                # Historical manifest carries the certificate contents on some runs.
                cert=gm['qwen_identity_certificate']
                if 'checks' not in cert:cert=load(ROOT/assets['models'][k]['identity_certificate'])
            entries=cert['checks']
        else:
            entries=[r for r in rows(ROOT/'artifacts/runs/01_baseline/01_assets_and_environment/cpu_readiness_20261105_01/checksums.jsonl') if r['scope']=='setr_round3_engineering_baseline']
            ck(len(entries)==8,'SetR inventory')
        for e in entries:
            p=d/e['path'];ck(p.exists() and sha(p)==e['sha256'],'model checksum',p)
            files[str(p)]={'sha256':e['sha256'],'bytes':p.stat().st_size}
    return files

def prepare():
    ck(not (O/'manifest.json').exists(),'prepared run already exists')
    O.mkdir(parents=True,exist_ok=True);gm=load(G/'manifest.json')
    with tarfile.open(G/'source_snapshot.tar.gz') as t:
        for name,h in gm['source_sha256'].items():
            data=t.extractfile(name).read();ck(hashlib.sha256(data).hexdigest()==h,name)
            dest=S/name;ck(dest.is_relative_to(S) and '..' not in Path(name).parts,name);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
    for rel in ['experiments/03_benchmark/common/audit_public_benchmarks.py','src/medical_conflict_rag/paths.py']:
        dest=S/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    base,gap,source,corpus,questions,catalog=runtime()
    cfg=gm['config'];ck(cfg['loop']['strategy']=='A' and cfg['loop']['old_max']==0 and cfg['loop']['max_turns']==4,'loop')
    ids=gm['question_ids'];ck(len(ids)==len(set(ids))==721 and all(q.endswith(':view:shuffle_1') for q in ids),'ids')
    inputs={str(G/'manifest.json'):sha(G/'manifest.json'),str(G/'source_snapshot.tar.gz'):sha(G/'source_snapshot.tar.gz')}
    for rel,expect in gm['data_outputs'].items():
        p=relocate(Path(cfg['prepared_data'])/rel);ck(sha(p)==expect['sha256'],'data',rel);inputs[str(p)]=expect['sha256']
    for rel,expect in gm['index_files'].items():
        p=ROOT/cfg['index_output']/rel;ck(sha(p)==expect['sha256'],'index',rel);inputs[str(p)]=expect['sha256']
    for rel,expect in gm['source_metadata_files'].items():
        p=relocate(rel);ck(sha(p)==expect['sha256'],'source',rel);inputs[str(p)]=expect['sha256']
    alltraces=defaultdict(list);ecalls={};oldcalls=defaultdict(list)
    for shard in ['gpu0','gpu1']:
        for name in ['traces.jsonl','model_calls.jsonl']:
            p=G/shard/name;inputs[str(p)]=sha(p)
        for t in rows(G/shard/'traces.jsonl'):alltraces[t['question_id']].append(t)
        for i,c in enumerate(rows(G/shard/'model_calls.jsonl'),1):
            if c['role']=='extractor':ecalls[f'{shard}:{i}']=c
            oldcalls[c['question_id']].append(c)
    first={q:sorted(alltraces[q],key=lambda t:t['turn'])[0] for q in ids}
    for q,t in first.items():
        ck(t['turn']==1 and t['retrieval_query']==questions[q].question,'first query',q)
        for hit in t['retrieval_hits']:
            c=hit['candidate'];ck(json.loads(json.dumps(asdict(corpus[c['candidate_id']].candidate)))==c,'first hit identity',q)
        if t['setr_selected_ids'] is not None:
            ck(t['setr_selected_ids']==t['working_set_after']['candidate_ids'],'selected order',q)
    pilots=list(rows(P/'docwise_inputs.jsonl'));systems={}
    for p in pilots:
        old=ecalls[p['key']]['messages'][0]['content'];new=p['messages'][0]['content'];ck(old not in systems or systems[old]==new,'system');systems[old]=new
    ck(len(systems)==1,'E1 system')
    for p in pilots:
        old=ecalls[p['key']]['messages'];m=split_messages(old,p['candidate_id'],systems)
        ck(m==p['messages'],'E1 prompt exact',p['key'])
    inputs[str(P/'docwise_inputs.jsonl')]=sha(P/'docwise_inputs.jsonl')
    # Seeded strata use workload and historical turns only, never correctness/gold.
    rng=random.Random(20261203)
    eligible=[q for q in ids if first[q]['setr_selected_ids']]
    multi=[q for q in eligible if len(alltraces[q])>=3]
    heavy=sorted(eligible,key=lambda q:sum(len(x['text']) for x in first[q].get('sentence_map',[])),reverse=True)[:40]
    smoke=[]
    for pool in [multi,heavy,eligible,eligible]:smoke.append(rng.choice([q for q in pool if q not in smoke]))
    writel(O/'questions.jsonl',[asdict(questions[q]) for q in ids]);writel(O/'first_round.jsonl',[first[q] for q in ids]);save(O/'e1_system_map.json',systems)
    model_files=freeze_assets(gm)
    save(O/'config.json',cfg)
    manifest={'experiment':'B2.2b E1-Live first-round retrieval and SetR fixed, later free closed loop','created':time.strftime('%Y-%m-%d %H:%M:%S %z'),'baseline':str(G),'question_ids':ids,'smoke_ids':smoke,'seed':20261203,'first_round_unavailable_ids':[q for q in ids if first[q]['setr_selected_ids'] is None],'first_round_unavailable_policy':'replay original invalid SetR output, no new selection or invented chunk','config':cfg,'model_files':model_files,'input_hashes':inputs,'snapshot_hashes':gm['source_sha256'],'auxiliary_hashes':{rel:sha(S/rel) for rel in ['experiments/03_benchmark/common/audit_public_benchmarks.py','src/medical_conflict_rag/paths.py']},'script_sha256':sha(SELF),'max_question_model_calls':173,'max_total_model_calls':721*173,'max_extractor_attempts_per_chunk':2,'per_operation_timeout_seconds':600,'gpu_ids':[0,1],'approved':True,'authorization':'2026-12-03 user: smoke then dual GPU full automatically; latest first-round-fixed amendment','no_api':True,'no_training':True,'smoke_reused':True,'gold_in_worker':False}
    for name in ['questions.jsonl','first_round.jsonl','e1_system_map.json','config.json']:manifest['input_hashes'][str(O/name)]=sha(O/name)
    save(O/'manifest.json',manifest)
    # Keep one real multi-turn baseline replay as a CPU proof of unchanged runtime/prompt chain.
    replay_q=multi[0];replay_baseline(base,gap,source,corpus,questions[replay_q],catalog,alltraces[replay_q],oldcalls[replay_q],cfg)
    save(O/'cpu_acceptance.json',{'passed':True,'historical_e1_exact_messages':len(pilots),'baseline_exact_replay_question':replay_q,'baseline_exact_replay_calls':len(oldcalls[replay_q]),'first_round_identity_checked':721,'first_round_invalid':len(manifest['first_round_unavailable_ids']),'models_verified_files':len(model_files),'gold_not_in_model_input':True})
    save(O/'status.json',{'stage':'prepared','completed':0,'total':721,'smoke_ids':smoke})
    print('PREPARED',O,'smoke=',smoke,flush=True)

def split_messages(messages,cid,systems):
    m=copy.deepcopy(messages);m[0]['content']=systems[m[0]['content']];p=json.loads(m[1]['content'])
    p['SENTENCES']=[s for s in p['SENTENCES'] if s['candidate_id']==cid];ck(p['SENTENCES'],'empty chunk')
    meta=p['SOURCE_METADATA'];meta['candidate_sources']=[r for r in meta['candidate_sources'] if r['candidate_id']==cid]
    ck(len(meta['candidate_sources'])==1,'source identity');docs={r['document_id'] for r in meta['candidate_sources']}
    meta['documents']=[r for r in meta['documents'] if r['document_id'] in docs];ck(len(meta['documents'])==len(docs),'document metadata')
    m[1]['content']=json.dumps(p,ensure_ascii=False);return m

def selected(raw,allowed):
    if raw is None or raw.finish_reason!='stop':return [],False,False
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate JSON key')
            d[k]=v
        return d
    try:
        obj=json.loads(raw.text,object_pairs_hook=unique);ids=obj['evidence_global_ids']
        if not isinstance(ids,list) or any(type(i)is not int for i in ids):return [],False,False
        legal=[i for i in ids if i in allowed]
        valid=bool(ids) and len(set(ids))==len(ids) and len(legal)==len(ids)
        filterable=bool(legal) and len(set(ids))==len(ids) and len(legal)<len(ids)
        return ids if valid else legal,valid,filterable
    except (ValueError,KeyError,TypeError):return [],False,False

class E1Backend:
    def __init__(self,backend,systems,current,audit):self.backend,self.systems,self.current,self.audit=backend,systems,current,audit
    def __getattr__(self,k):return getattr(self.backend,k)
    def generate(self,messages,*,role,config):
        if role!='extractor':return self.backend.generate(messages,role=role,config=config)
        from medical_conflict_rag.contracts import RawOutput,OutputFormatError
        sentences=json.loads(messages[1]['content'])['SENTENCES'];cids=list(dict.fromkeys(s['candidate_id'] for s in sentences))
        ids=[];fail=[]
        for cid in cids:
            m=split_messages(messages,cid,self.systems);allowed={s['id'] for s in sentences if s['candidate_id']==cid}
            attempts=[];accepted=[];valid=False;method='failed'
            for attempt in (1,2):
                self.current.update(chunk_id=cid,extractor_attempt=attempt);raw=None;error=None
                try:raw=self.backend.generate(m,role=role,config=config)
                except OutputFormatError as e:error=str(e)
                picked,valid,filterable=selected(raw,allowed)
                attempts.append({'attempt':attempt,'raw':asdict(raw) if raw else None,'error':error,'valid':valid,'filterable':filterable})
                if valid:accepted=picked;method='original' if attempt==1 else 'same_input_retry';break
                if attempt==2 and filterable:accepted=picked;valid=True;method='filter_invalid_ids';break
            self.current.pop('chunk_id',None);self.current.pop('extractor_attempt',None)
            self.audit({'question_id':self.current['question_id'],'turn':self.current['turn'],'chunk_id':cid,'allowed_ids':sorted(allowed),'selected_ids':accepted,'valid':valid,'method':method,'attempts':attempts,'messages':m})
            ids.extend(accepted)
            if not valid:fail.append(cid)
        if fail:raise OutputFormatError('E1 chunk coverage unresolved: '+','.join(fail))
        return RawOutput(json.dumps({'evidence_global_ids':sorted(set(ids))}))

def hits_from(t,base):
    from medical_conflict_rag.contracts import Candidate,SourceRef,RetrievalHit
    out=[]
    for x in t['retrieval_hits']:
        x=copy.deepcopy(x);c=x['candidate'];c['source']['section_path']=tuple(c['source']['section_path']);c['source']=SourceRef(**c['source']);x['candidate']=Candidate(**c);out.append(RetrievalHit(**x))
    return tuple(out)

def make_ports(base,gap,source,corpus,catalog,retriever,setr,qwen,cfg,current,first=None):
    budgets=base.generation_configs(cfg['generation'])
    roles=base.task.McqRoles(qwen,{k:v for k,v in budgets.items() if k!='setr'},citation_id_mode='call_local',document_order_mode='per_turn')
    p=base.ModelPorts(retriever,base.SetRSelector(setr,budgets['setr']),roles)
    roles.backend=source.SourceContextBackend(qwen,{k:v.candidate for k,v in corpus.items()},catalog)
    class Ports(gap.ExtractorGapPorts):
        def retrieve(self,query,turn):
            current['turn']=turn
            if first is not None and turn==1:
                ck(query==first['retrieval_query'],'frozen first query changed');original=self.base.retriever
                class Replayed:
                    def retrieve(self,q,turn):ck(q==query and turn==1,'query');return hits_from(first,base)
                self.base.retriever=Replayed()
                try:return super().retrieve(query,turn)
                finally:self.base.retriever=original
            return super().retrieve(query,turn)
        def select(self,question,candidates):
            if first is not None and self.turn==1:
                ck([c.candidate_id for c in candidates]==[r['candidate_id'] for r in first['candidate_pool']],'first pool changed')
                original=self.base.selector.backend
                class Replayed:
                    def generate(_,messages,**kw):
                        ck(messages==first['setr_messages'],'first SetR messages changed')
                        return base.task.RawOutput(**first['setr_raw'])
                self.base.selector.backend=Replayed()
                try:return super().select(question,candidates)
                finally:self.base.selector.backend=original
            return super().select(question,candidates)
        def accept_trace(self,t):
            super().accept_trace(t)
            if first is not None and self.turn==1:
                ck(json.dumps(t['retrieval_hits'],sort_keys=True,ensure_ascii=False)==json.dumps(first['retrieval_hits'],sort_keys=True,ensure_ascii=False) and t['setr_selected_ids']==first['setr_selected_ids'],'first round differs')
                t['first_round_reused_from']=str(G);t['first_round_new_retriever_calls']=0;t['first_round_new_setr_calls']=0
            if first is not None:t['extractor_mode']='E1_chunkwise';t['extractor_raw_is_cpu_union']=True
            self.traces[-1]=copy.deepcopy(t)
    return Ports(p),gap.ADAPTER.run_gap_pipeline

def replay_baseline(base,gap,source,corpus,q,catalog,ts,calls,cfg):
    current={};ts=sorted(ts,key=lambda t:t['turn']);queue=deque(calls)
    class Ret:
        encoder=SimpleNamespace(spec=SimpleNamespace(simulation=False))
        def retrieve(self,query,turn):
            t=ts[current['turn']-1];ck(query==t['retrieval_query'],'CPU replay query');return hits_from(t,base)
    class Backend:
        model_weights_loaded=True;gpu_used=True
        def generate(self,messages,*,role,config):
            c=queue.popleft();ck(c['role']==role and c['messages']==messages and c['config']==asdict(config),'CPU exact messages',role)
            return base.task.RawOutput(**c['raw'])
    p,pipe=make_ports(base,gap,source,corpus,catalog,Ret(),Backend(),Backend(),cfg,current)
    state=pipe(q.question_id,q.question,base.LoopConfig(**cfg['loop']),p)
    ck(not queue,'unused replay calls')
    ck(len(state.traces)==len(ts),'CPU replay turn count')
    for a,b in zip(state.traces,ts):
        for k in ['retrieval_query','setr_selected_ids','extracted_evidence','judge_evidence_view','sufficiency','gap_items','reasoner_evidence_view']:
            ck(json.dumps(a.get(k),sort_keys=True,ensure_ascii=False)==json.dumps(b.get(k),sort_keys=True,ensure_ascii=False),'CPU trace replay',k)


def verify():
    m=load(O/'manifest.json');ck(sha(SELF)==m['script_sha256'],'runner changed')
    for p,h in m['input_hashes'].items():ck(sha(p)==h,'input hash',p)
    for p,h in {**m['snapshot_hashes'],**m['auxiliary_hashes']}.items():ck(sha(S/p)==h,'snapshot',p)
    for p,h in m['model_files'].items():ck(sha(p)==h['sha256'],'model',p)
    ck(load(O/'cpu_acceptance.json')['passed'],'CPU gate');return m

def gpu_probe(gpu):
    out=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    uuid=out[0].strip();ck(int(out[1])==0 and int(out[2])==0,'GPU busy',gpu,out)
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    ck(not any(uuid in s for s in procs.splitlines()),'GPU processes',gpu);return uuid

def qdir(q):return O/'questions'/q.replace(':','_')
def done(m):
    completed={}
    for q in m['question_ids']:
        p=qdir(q)
        if not (p/'commit.json').exists():continue
        c=load(p/'commit.json');ck(c['manifest_sha256']==sha(O/'manifest.json') and c['question_id']==q,'commit identity')
        for name,h in c['files'].items():ck(sha(p/name)==h,'commit hash',q,name)
        completed[q]=load(p/'prediction.json')
    return completed

def worker(gpu,ids_path):
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu),'physical GPU visibility')
    m=verify();ids=load(ids_path);ck(len(ids)==len(set(ids)) and set(ids)<=set(m['question_ids']),'shard')
    already=done(m);ids=[q for q in ids if q not in already]
    if not ids:return
    locks=ROOT/'artifacts/tmux/tree04_parallel_gpu_locks';locks.mkdir(parents=True,exist_ok=True)
    lock=(locks/f'gpu{gpu}.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    uuid=gpu_probe(gpu);time.sleep(30);ck(gpu_probe(gpu)==uuid,'GPU identity')
    base,gap,source,corpus,qs,catalog=runtime();cfg=m['config'];first={t['question_id']:t for t in rows(O/'first_round.jsonl')}
    ck(gpu_probe(gpu)==uuid,'GPU before load')
    import torch,transformers
    ck(torch.cuda.device_count()==1,'visible devices');ck(str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==str(uuid).lower().removeprefix('gpu-'),'CUDA UUID')
    original_env=load(G/'gpu0/environment.json');ck(torch.__version__==original_env['torch'] and transformers.__version__==original_env['transformers'],'environment mismatch')
    save(O/f'environment_gpu{gpu}.json',{'pid':os.getpid(),'uuid':uuid,'physical_gpu':gpu,'torch':torch.__version__,'transformers':transformers.__version__})
    current={};path=None
    def timeout(signum,frame):raise TimeoutError('operation >600 seconds; no retry')
    signal.signal(signal.SIGALRM,timeout)
    def call_sink(row):
        row={**current,**row,'peak_reserved_bytes':torch.cuda.max_memory_reserved(0)};append(path/'model_calls.jsonl',row)
    models=m['config'];paths=load(G/'manifest.json')['models'];budgets=base.generation_configs(cfg['generation'])
    encoder=base.BgeM3Encoder.from_local(ROOT/paths['bge_m3'],expected_revision='5617a9f61b028005a4858fdac845db406aefb181',device='cuda:0',compute_dtype='bfloat16',batch_size=8,max_length=8192)
    index=base.DenseIndex.load(ROOT/cfg['index_output'],tuple(corpus.values()),encoder.spec)
    retriever=base.DenseRetriever(index,encoder,top_k=20)
    sb=base.TransformersChatBackend.from_local(ROOT/paths['setr_round3_epoch1'],asset_id='setr_round3_epoch1',model_type='llama',device='cuda:0',compute_dtype='bfloat16',call_sink=call_sink)
    qb=base.TransformersChatBackend.from_local(ROOT/paths['qwen3_4b_instruct_2507'],asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=call_sink)
    class Timed:
        model_weights_loaded=True;gpu_used=True
        def __init__(self,b):self.b=b
        def generate(self,*a,**kw):
            signal.alarm(600)
            try:return self.b.generate(*a,**kw)
            finally:signal.alarm(0)
    class Ret:
        encoder=retriever.encoder
        def retrieve(self,q,turn):
            signal.alarm(600);start=time.monotonic()
            try:return retriever.retrieve(q,turn)
            finally:signal.alarm(0);append(path/'retrieval_calls.jsonl',{**current,'query':q,'elapsed_seconds':time.monotonic()-start})
    startworker=time.monotonic()
    for n,q in enumerate(ids,1):
        ck(not (O/'STOP').exists(),'queue stop requested')
        path=qdir(q);ck(not path.exists(),'uncommitted question requires explicit --resume-reviewed',q);path.mkdir(parents=True)
        for name in ['model_calls.jsonl','traces.jsonl','extractor_chunks.jsonl','retrieval_calls.jsonl']:(path/name).touch()
        current.clear();current.update(question_id=q,turn=0);torch.cuda.reset_peak_memory_stats(0);start=time.monotonic()
        e1=E1Backend(Timed(qb),load(O/'e1_system_map.json'),current,lambda r:append(path/'extractor_chunks.jsonl',r))
        ports,pipe=make_ports(base,gap,source,corpus,catalog,Ret(),Timed(sb),e1,cfg,current,first[q])
        cache={}
        def trace_sink(t):
            base.attach_sources(t,corpus,cache)
            append(path/'traces.jsonl',t)
        print(f'[question] gpu{gpu} {n}/{len(ids)} {q}',flush=True)
        try:
            st=pipe(q,qs[q].question,base.LoopConfig(**cfg['loop']),ports,trace_sink=trace_sink)
            pred={'question_id':q,'question':qs[q].question,'answer':st.final_answer,'stop_reason':st.stop_reason,'turns':len(st.traces),'elapsed_seconds':time.monotonic()-start,'final_evidence':[asdict(e) for e in st.memory.view()],'physical_gpu':gpu,'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'first_round_fixed':True}
            save(path/'state.json',st.snapshot());save(path/'prediction.json',pred)
            audit_question(path,first[q],cfg)
            names=['model_calls.jsonl','traces.jsonl','extractor_chunks.jsonl','retrieval_calls.jsonl','state.json','prediction.json']
            save(path/'commit.json',{'question_id':q,'manifest_sha256':sha(O/'manifest.json'),'files':{k:sha(path/k) for k in names}})
            save(O/f'progress_gpu{gpu}.json',{'pid':os.getpid(),'stage':'running','shard_completed':n,'shard_total':len(ids),'last_question':q,'elapsed_seconds':time.monotonic()-startworker})
            print(f'[done] gpu{gpu} {n}/{len(ids)} {q} {pred["stop_reason"]} {pred["elapsed_seconds"]:.1f}s',flush=True)
        except BaseException as e:
            save(path/'failure.json',{'type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()});raise
    save(O/f'progress_gpu{gpu}.json',{'pid':os.getpid(),'stage':'worker_completed','shard_completed':len(ids),'elapsed_seconds':time.monotonic()-startworker})

def audit_question(path,first,cfg):
    ts=list(rows(path/'traces.jsonl'));pred=load(path/'prediction.json');cs=list(rows(path/'extractor_chunks.jsonl'))
    ck(ts and [t['turn'] for t in ts]==list(range(1,len(ts)+1)),'turn continuity')
    ck(ts[0]['retrieval_hits']==first['retrieval_hits'] and ts[0]['setr_selected_ids']==first['setr_selected_ids'],'first fixed')
    seen=set()
    for i,t in enumerate(ts):
        ck(t['config']==cfg['loop'],'loop config')
        if i:ck(t['query_gap_items']==ts[i-1]['gap_items'] and t['retrieval_query'].startswith(pred['question']),'live Gap')
        if t.get('working_set_update',{}).get('committed'):
            expected=set(t['setr_selected_ids'] or []);got={e['candidate_id'] for e in (t['extracted_evidence'] or [])};ck(expected==got,'E1 selected Chunk not covered')
            current={e['evidence_id'] for e in t['judge_evidence_view']};ck(seen<=current,'memory disappeared');seen=current
    ck(all(x['role']!='setr' or x['turn']>1 for x in rows(path/'model_calls.jsonl')),'first SetR rerun')
    ck(len(list(rows(path/'model_calls.jsonl')))<=173,'call budget')
    return True

def launch_worker(gpu,ids,label):
    p=O/f'{label}_gpu{gpu}_ids.json';save(p,ids);log=(O/f'{label}_gpu{gpu}.log').open('a')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
    proc=subprocess.Popen([str(PYTHON),str(SELF),'worker','--gpu',str(gpu),'--ids',str(p)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    return proc,log

def parent(resume=False):
    lock=(O/'queue.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    m=verify();completed=done(m)
    if resume:
        if (O/'STOP').exists():(O/'STOP').rename(O/('STOP_reviewed_'+str(time.time_ns())))
        for q in m['question_ids']:
            p=qdir(q)
            if p.exists() and q not in completed:
                archive=O/'interrupted';archive.mkdir(exist_ok=True);p.rename(archive/(p.name+'_'+str(time.time_ns())))
    children=[]
    try:
        save(O/'status.json',{'stage':'smoke','pid':os.getpid(),'completed':len(completed),'total':721})
        for gpu in (0,1):
            ids=[q for q in m['smoke_ids'][gpu::2] if q not in completed]
            if ids:children.append(launch_worker(gpu,ids,'smoke'))
        wait_children(children);children=[]
        completed=done(m)
        for q in m['smoke_ids']:
            ck(q in completed and completed[q]['answer'] is not None,'Smoke engineering failure; no Full',q)
        save(O/'smoke_acceptance.json',{'passed':True,'question_ids':m['smoke_ids'],'accuracy_not_used_as_gate':True})
        remaining=[q for q in m['question_ids'] if q not in completed]
        save(O/'status.json',{'stage':'full','pid':os.getpid(),'completed':len(completed),'total':721,'remaining':len(remaining)})
        for gpu in (0,1):
            if remaining[gpu::2]:children.append(launch_worker(gpu,remaining[gpu::2],'full'))
        wait_children(children);children=[]
        score();save(O/'status.json',{'stage':'completed','completed':721,'total':721,'finished':time.strftime('%Y-%m-%d %H:%M:%S')})
    except BaseException as e:
        (O/'STOP').touch()
        for p,log in children:
            if p.poll() is None:p.terminate()
        for p,log in children:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()
        save(O/'status.json',{'stage':'stopped','pid':os.getpid(),'completed':len(done(m)),'total':721,'error':str(e),'type':type(e).__name__,'traceback':traceback.format_exc()});raise

def wait_children(children):
    while any(p.poll() is None for p,l in children):
        for p,l in children:
            if p.poll() not in (None,0):raise RuntimeError(f'worker {p.pid} exited {p.returncode}; see worker log')
        time.sleep(5)
    for p,l in children:l.close();ck(p.returncode==0,'worker exit',p.pid,p.returncode)

def score():
    m=load(O/'manifest.json');completed=done(m);ck(len(completed)==721,'not Full')
    base,_,_,_,_,_=runtime();ids=m['question_ids'];labels=[x for x in rows(relocate('artifacts/data/derived/tempomed/mcq_v1/evaluation/labels.jsonl')) if x['question_id'] in set(ids)]
    old={x['question_id']:x for x in rows(G/'predictions.jsonl')};gscore=base.task.score_rows(labels,[old[q] for q in ids]);ck(gscore['counts']['correct']==546,'G1 score')
    new=[completed[q] for q in ids];metrics=base.task.score_rows(labels,new)
    def correct(p,l):return bool(p.get('answer')) and p['answer']['answer']==l['correct_display_option'] and p['answer']['answer']!='E'
    gold={x['question_id']:x for x in labels};trans=Counter();paired=[];calls=Counter();tokens=Counter();latencies=Counter();turns=Counter();stops=Counter();gap_repeat=0;gap_n=0;ret_repeat=0;ret_n=0;evidence_new=0;chunks=Counter();errors=Counter();judge_suff=0;judge_n=0
    for q in ids:
        p=completed[q];a=correct(old[q],gold[q]);b=correct(p,gold[q]);cat=f'{int(a)}->{int(b)}';trans[cat]+=1;paired.append({'question_id':q,'G1_correct':a,'E1_Live_correct':b,'transition':cat,'turns':p['turns'],'stop_reason':p['stop_reason']})
        turns[p['turns']]+=1;stops[p['stop_reason']]+=1;seen=set();prev=None
        for t in rows(qdir(q)/'traces.jsonl'):
            hit={h['candidate']['candidate_id'] for h in t['retrieval_hits']};ret_repeat+=len(hit&seen);ret_n+=len(hit);seen|=hit
            if prev is not None:gap_n+=1;gap_repeat+=int(t['query_gap_items']==prev)
            prev=t.get('query_gap_items');evidence_new+=sum(e.get('change')=='added' or e.get('type')=='added' for e in t.get('evidence_changes',[]))
            if t.get('sufficiency') is not None:judge_n+=1;judge_suff+=int(t['sufficiency'])
            if t.get('format_error'):errors[t['stop_reason']+': '+t['format_error']]+=1
            chunks['selected']+=len(t.get('setr_selected_ids') or [])
        for c in rows(qdir(q)/'extractor_chunks.jsonl'):
            chunks['attempted_chunks']+=1;chunks['accepted_chunks']+=int(c['valid']);chunks['retries']+=len(c['attempts'])-1;chunks[c['method']]+=1
        for c in rows(qdir(q)/'model_calls.jsonl'):
            calls[c['role']]+=1;tokens['input']+=c.get('input_tokens',0);tokens['output']+=c.get('output_tokens',0);latencies[c['role']]+=c['elapsed_seconds']
    # Verify paired correctness against authoritative scorer rather than trusting field guesses.
    ck(sum(x['G1_correct'] for x in paired)==546 and sum(x['E1_Live_correct'] for x in paired)==metrics['counts']['correct'],'paired scoring alignment')
    summary={'score':metrics,'g1_score':gscore,'transitions':dict(trans),'turns':dict(turns),'stops':dict(stops),'mean_turns':mean(p['turns'] for p in new),'mean_seconds':mean(p['elapsed_seconds'] for p in new),'model_calls':dict(calls),'tokens':dict(tokens),'module_seconds':dict(latencies),'chunk_coverage':dict(chunks),'coverage_rate':chunks['accepted_chunks']/chunks['selected'] if chunks['selected'] else None,'judge_sufficient_rate':judge_suff/judge_n if judge_n else None,'gap_exact_repeat_rate':gap_repeat/gap_n if gap_n else None,'retrieval_repeated_id_rate':ret_repeat/ret_n,'errors':dict(errors),'peak_allocated_bytes':max(p['peak_allocated_bytes'] for p in new),'peak_reserved_bytes':max(p['peak_reserved_bytes'] for p in new),'final_evidence_mean':mean(len(p['final_evidence']) for p in new)}
    save(O/'metrics.json',summary)
    if not (O/'predictions.jsonl').exists():writel(O/'predictions.jsonl',new)
    with (O/'per_question_comparison.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
    lines=['# E1-Live首轮固定、后续自由闭环消融','', '首轮严格复用G1 Retriever/SetR；从首轮Extractor起实时执行E1。第二轮起Retriever/SetR/Judge/Gap/Memory/停止全部实时。无新Judge微调。','', '|实验|正确/721|ACC|说明|','|---|---:|---:|---|', '|G1/E0|546/721|75.73%|原始Joint提取|']
    for title,folder in [('E1-Frozen','full_replay_v1'),('E2-Frozen','e2_full_replay_v1')]:
        z=load(P/folder/'score_summary.json');lines.append(f'|{title}|见原评分收据|见原评分收据|705题回放＋16题历史失败沿用；`{P/folder/"score_summary.json"}`|')
    lines.extend([f'|E1-Live|{metrics["counts"]["correct"]}/721|{metrics["accuracy"]:.2%}|4题首轮SetR无效原样保留；未伪造选中Chunk|','', '## 实测统计','', '```json',json.dumps(summary,ensure_ascii=False,indent=2),'```','', '## 解释与局限','', '新增原句/Chunk覆盖不是医学Gold Recall。QA变化同时可能经证据、Judge、Gap、后续检索与回答传递，不能直接归因于Judge改善。固定首轮控制上游起点，不是完全自由首轮重跑。完整原始Trace、逐Chunk重试及来源位置保留在本运行目录。','',f'运行目录：`{O}`'])
    (ROOT/'docs/E1-Live首轮固定消融-2026-12-03.md').write_text('\n'.join(lines)+'\n')
    print('[score]',json.dumps(metrics,ensure_ascii=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','queue','worker','score']);ap.add_argument('--gpu',type=int);ap.add_argument('--ids',type=Path);ap.add_argument('--resume-reviewed',action='store_true');args=ap.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='worker':worker(args.gpu,args.ids)
    elif args.command=='queue':parent(args.resume_reviewed)
    else:score()
