#!/usr/bin/env python3
"""CPU prepare; explicit execute only. Local fullwiki BGE E0 baseline + all-turn frozen E1; paired 8B replay."""
import argparse, copy, fcntl, hashlib, importlib.util, json, os, random, signal, subprocess, sys, time, tomllib
from pathlib import Path
from dataclasses import asdict
from collections import Counter
from types import SimpleNamespace
from statistics import mean

ROOT = Path('/data/wyt/medical_conflict_rag')
HERE = ROOT/'experiments/07_e1_cross_benchmark'
SELF = Path(__file__).resolve()
RUN = ROOT/'artifacts/runs/07_e1_cross_benchmark/cross100_frozen_20261203_01'
H = ROOT/'experiments/03_benchmark/hotpotqa'
T = ROOT/'experiments/03_benchmark/tempomed'
DATA = ROOT/'artifacts/data/derived/hotpotqa/s2g_v1_20261123'
INDEX = ROOT/'artifacts/indexes/hotpotqa/fullwiki_bge_m3_bf16_20261130_01'
BUILD = ROOT/'artifacts/runs/03_benchmark/hotpotqa/bge_full_gpu1_20261130_01'
GOLD_SOURCE = ROOT/'artifacts/runs/03_benchmark/hotpotqa/g2_full_gpu1_20261129_uuidfix_01'
LIVE = ROOT/'artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01'
TEMPO = RUN/'tempo'
FROZEN = ROOT/'artifacts/ablation_audits/extractor_e1_docwise_pilot50_20261202_01'
G1 = ROOT/'artifacts/runs/03_benchmark/tempomed/frozen_shuffle_A_20261108_01'
LABELS = ROOT/'artifacts/data/derived/tempomed/mcq_v1/evaluation/labels.jsonl'
HIST8 = ROOT/'experiments/05_reasoner_ablation/run_overnight_qwen.py'
PY = ROOT/'artifacts/envs/inference/bin/python'
SEED = 20261203
N = 100

def ck(x, *why):
    if not x: raise RuntimeError(str(why))
def load(p): return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open() as f: return [json.loads(s) for s in f if s.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def fp(p):return {'bytes':Path(p).stat().st_size,'sha256':sha(p)}
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
def append(p,x):
    with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def write_rows(p,rs):
    p=Path(p); data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs)
    if p.exists():ck(p.read_text()==data,'existing prepared data differs',p);return
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(data);os.replace(tmp,p)
def imp(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def deps():
    sys.path[:0]=[str(H),str(T),str(ROOT/'src'),str(ROOT/'experiments/03_benchmark/common'),str(ROOT)]
    import run_g2_full as G
    import run_gap_selection as gap
    import source_context as source
    E=imp('cross_e1',ROOT/'experiments/06_extractor_audit/e1_live/run.py')
    return G,gap,source,E

def top_indices(scores,k):
    import numpy as np
    ck(scores.ndim==1 and len(scores)>=k and np.isfinite(scores).all(),'scores')
    cutoff=np.partition(scores,len(scores)-k)[len(scores)-k]
    higher=np.flatnonzero(scores>cutoff);ties=np.flatnonzero(scores==cutoff)[:k-len(higher)]
    ix=np.concatenate((higher,ties));return ix[np.lexsort((ix,-scores[ix]))]

def selftest():
    import numpy as np
    a=np.array([1.,3.,3.,2.,3.,4.],dtype=np.float32)
    ck(top_indices(a,3).tolist()==[5,1,2],'tie order')
    for n in (20,101):
        x=np.random.default_rng(3).integers(0,10,n).astype('float32')
        ck(np.array_equal(top_indices(x,20),np.argsort(-x,kind='stable')[:20]),'top20')
    print('TOPK_CPU_TEST=PASS',flush=True)

def keyed(rs):
    out={}
    for r in rs:
        q=r['question_id'];ck(q not in out,'duplicate qid',q);out[q]=r
    return out

def json_digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def prepare_tempo():
    W=imp('cross_historical_8b',HIST8)
    p=load(HERE/'tempomed_sample100.json');ids=p['question_ids'];ck(len(ids)==len(set(ids))==100,'TempoMed ids')
    ck((ROOT/p['e0_run']).resolve()==G1,'E0 history')
    full=FROZEN/'full_replay_v1';pilot=FROZEN/'reasoner4b_replay_v1'
    pairfile=full/'paired_results.jsonl';paired=keyed(rows(pairfile));summary=load(full/'score_summary.json')
    ck(len(paired)==721 and summary['e0_full_correct']==546 and summary['e1_hybrid_correct']==534,'Frozen history score')
    ck(sum(r['e0']['status']=='correct' for r in paired.values())==546 and sum(r['e1']['status']=='correct' for r in paired.values())==534,'paired receipt')
    sources=[HERE/'tempomed_sample100.json',pairfile,full/'score_summary.json',full/'prepare_summary.json',pilot/'prepare_summary.json',pilot/'run_summary.json',LABELS,G1/'predictions.jsonl']
    ip=pilot/'e1_inputs.jsonl';pp=pilot/'predictions.jsonl';pr=load(pilot/'run_summary.json');ck(sha(ip)==pr['input_sha256'] and sha(pp)==pr['predictions_sha256'],'pilot receipt')
    inp=keyed(rows(ip));pred=keyed(rows(pp));ck(len(inp)==50 and set(inp)==set(pred),'pilot')
    sources.extend([ip,pp]);prep=load(full/'prepare_summary.json')
    for gpu in (0,1):
        stp=full/f'status_gpu{gpu}.json';st=load(stp);ck(st['status']=='complete','frozen worker')
        ip=full/f'e1_inputs_gpu{gpu}.jsonl';pp=full/f'predictions_gpu{gpu}.jsonl'
        for f in (ip,pp):
            # Receipts may use absolute or project-relative paths; compare resolved identities.
            matches=[h for path,h in st['files_sha256'].items() if (ROOT/path).resolve()==f]
            ck(len(matches)==1 and sha(f)==matches[0],'frozen output receipt',f)
        a,b=keyed(rows(ip)),keyed(rows(pp));ck(set(a)==set(b) and not set(a)&set(inp),'shard identity')
        inp.update(a);pred.update(b);sources.extend([stp,ip,pp])
    ck(len(inp)==len(pred)==705 and set(inp)==set(pred),'705 replay input')
    ck(set(inp)=={q for q,r in paired.items() if r['source']!='original_failure_carry_forward'},'paired scope')
    for q,r in inp.items():ck(json_digest(r['messages'])==r['messages_sha256'],'E1 input hash',q)
    gm=load(G1/'manifest.json');ck(sha(LABELS)==gm['data_outputs']['evaluation/labels.jsonl']['sha256'],'historical label identity');sources.append(G1/'manifest.json')
    old=keyed(rows(G1/'predictions.jsonl'));gold={r['question_id']:r['correct_display_option'] for r in rows(LABELS) if r['variant']=='shuffle_1'}
    ck(len(old)==len(gold)==721 and set(old)==set(gold)==set(paired),'population')
    for q,r in paired.items():
        a=(old[q].get('answer') or {}).get('answer');b=(pred.get(q,old[q]).get('answer') or {}).get('answer')
        ck((a==gold[q] and a!='E')==(r['e0']['status']=='correct') and (b==gold[q] and b!='E')==(r['e1']['status']=='correct'),'historical paired prediction disagreement',q)
    original=keyed(W.readl(W.OLD.D/'runtime_inputs.jsonl'));old8=keyed(W.readl(W.RUN/'qwen8/reasoner_outputs.jsonl'))
    ck(len(original)==len(old8)==705 and set(original)==set(old8)==set(inp),'same E0/E1 frozen eligible population')
    for q in original:ck(old8[q]['messages_sha256']==W.fingerprint(original[q]['messages']),'historical 8B prompt hash',q)
    deploy=load(W.RUN/'qwen8_deployment.json');model=Path(deploy['path']);ck(deploy['status']=='complete','8B deployment')
    modelpaths=[model/name for name in deploy['sha256']]
    for name,digest in deploy['sha256'].items():ck(sha(model/name)==digest,'8B model hash',name)
    jobs=[];missing={};base={k:{} for k in ('E0+4B','E1+4B','E0+8B')};e8errors=Counter()
    for q in ids:
        a=(old[q].get('answer') or {}).get('answer');base['E0+4B'][q]=a==gold[q] and a!='E'
        base['E1+4B'][q]=paired[q]['e1']['status']=='correct'
        ck(base['E0+4B'][q]==(paired[q]['e0']['status']=='correct'),'historical E0 disagreement',q)
        v=old8[q]['validation'] if q in old8 else {'valid':False,'answer':None,'error':'no_historical_reasoner'}
        a=v['answer'] if v['valid'] else None;base['E0+8B'][q]=a==gold[q] and a!='E'
        if not v['valid']:e8errors[v['error']]+=1
        if q not in inp:missing[q]='original_failure_carry_forward';continue
        r=inp[q];n=r.get('unresolved_chunks',0);ck(n==paired[q]['unresolved_chunks'],'unresolved count',q)
        if n:missing[q]='E1_unresolved_chunk_coverage';continue
        ck(r['generation_config']=={'input_limit':16384,'context_limit':20480,'max_new_tokens':1024},'original budget')
        jobs.append({'question_id':q,'messages':r['messages'],'messages_sha256':W.fingerprint(r['messages']),'config':r['generation_config'],'over_budget_4b':r['over_budget']})
    ck(sum(base['E0+4B'].values())==81 and sum(base['E0+8B'].values())==62,'previous sample score changed')
    TEMPO.mkdir(parents=True,exist_ok=True);write_rows(TEMPO/'e1_frozen_inputs.jsonl',jobs);save(TEMPO/'missing.json',missing);save(TEMPO/'historical_correctness.json',base)
    result={k:{'correct':sum(v.values()),'n':100,'acc_pct':sum(v.values())} for k,v in base.items()};result['E0+8B']['errors']=dict(e8errors)
    save(TEMPO/'historical_scores.json',result)
    print('TEMPO_FROZEN_PREPARED',json.dumps({'scores':result,'jobs':len(jobs),'missing':dict(Counter(missing.values())),'over_budget_4b_replay':sum(j['over_budget_4b'] for j in jobs)},ensure_ascii=False),flush=True)
    sources += [TEMPO/'e1_frozen_inputs.jsonl',TEMPO/'missing.json',TEMPO/'historical_correctness.json',TEMPO/'historical_scores.json',W.RUN/'qwen8_deployment.json',W.RUN/'qwen8/reasoner_outputs.jsonl',W.OLD.D/'runtime_inputs.jsonl',HIST8,Path(W.OLD.__file__)]
    return model,modelpaths,sources

def prepare():
    ck(not (RUN/'manifest.json').exists(),'already prepared; use check, not overwrite')
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    selftest();G,gap,source,E=deps()
    from medical_conflict_rag.model_ports import EXTRACTOR_SYSTEM_PROMPT
    from medical_conflict_rag.contracts import LoopConfig,RetrievalHit,RawOutput,OutputFormatError,Candidate,SourceRef
    from g2_qa_adapter import WikiSourceCatalog
    from medical_conflict_rag.generation import generation_configs
    dm=load(DATA/'manifest.json')
    for rel in ('queries/validation.jsonl','offline/validation_labels.jsonl','offline/validation_official.csv','corpus.jsonl'):
        ck(fp(DATA/rel)==dm['files'][rel],'dataset hash',rel)
    queries=rows(DATA/'queries/validation.jsonl');labels=rows(DATA/'offline/validation_labels.jsonl')
    by={q['question_id']:q for q in queries};gold={g['question_id']:g for g in labels}
    ck(len(queries)==len(by)==len(labels)==len(gold)==7405 and set(by)==set(gold),'7405 ids')
    ids=random.Random(SEED).sample(sorted(by),N)
    ck(all(q and Path(q).name==q and q not in ('.','..') for q in ids),'question path safety')
    qs=[{'question_id':q,'question':by[q]['question']} for q in ids]
    # Gold quotes are reused from the earlier CPU-verified raw distractor alignment, not predictions.
    old=load(GOLD_SOURCE/'manifest.json');gp=GOLD_SOURCE/'offline/gold.jsonl'
    ck(fp(gp)==old['prepared_files']['offline/gold.jsonl'],'historical gold receipt')
    fullgold=rows(gp);fg={r['question_id']:r for r in fullgold}
    ck(len(fullgold)==len(fg)==7405 and set(fg)==set(gold),'historical gold coverage')
    for q in ids:ck(all(fg[q].get(k)==v for k,v in gold[q].items()),'gold alignment',q)
    cfg=tomllib.loads((T/'frozen_shuffle.toml').read_text());lc=LoopConfig(**cfg['loop']);bud=generation_configs(cfg['generation'])
    ck(lc.strategy=='A' and lc.old_max==0 and lc.max_turns==4 and lc.query_mode=='full_gap_v1','loop')
    ck(cfg['retrieval']['top_k']==20,'top20')
    systems=load(LIVE/'e1_system_map.json');ck(EXTRACTOR_SYSTEM_PROMPT in systems,'E1 prompt mismatch')
    msg=[{'role':'system','content':EXTRACTOR_SYSTEM_PROMPT},{'role':'user','content':json.dumps({'ORIGINAL QUESTION':'test','SENTENCES':[{'id':1,'candidate_id':'a','text':'A.'},{'id':2,'candidate_id':'b','text':'B.'}],'SOURCE_METADATA':{'documents':[{'document_id':'a'},{'document_id':'b'}],'candidate_sources':[{'candidate_id':'a','document_id':'a'},{'candidate_id':'b','document_id':'b'}]}})}]
    ck([x['id'] for x in json.loads(E.split_messages(msg,'b',systems)[1]['content'])['SENTENCES']]==[2],'E1 split')
    # Real source wrapper plus exact historical E1 backend, tested without model loading.
    class Fake:
        def __init__(self,outs):self.outs=iter(outs)
        def generate(self,*a,**kw):return RawOutput(next(self.outs))
    srcs={k:Candidate(k,txt,SourceRef(k,section_path=(k,)),{'title':k,'body_start':0}) for k,txt in [('a','A.'),('b','B.')]}
    bare=copy.deepcopy(msg);pl=json.loads(bare[1]['content']);pl.pop('SOURCE_METADATA');bare[1]['content']=json.dumps(pl)
    aud=[];cur={'question_id':'cpu_test','turn':1}
    e=E.E1Backend(Fake(['{"evidence_global_ids":[1]}','{"evidence_global_ids":[]}','{"evidence_global_ids":[2,999]}']),systems,cur,aud.append)
    wrapped=source.SourceContextBackend(e,srcs,WikiSourceCatalog(srcs))
    got=wrapped.generate(bare,role='extractor',config=bud['extractor'])
    ck(json.loads(got.text)['evidence_global_ids']==[1,2] and len(aud)==2 and aud[1]['method']=='filter_invalid_ids','E1 integration CPU')
    print('E1_WRAPPER_CPU_TEST=PASS',flush=True)
    # Reconstruct independent accumulative memories on fixed selected chunks.
    from medical_conflict_rag.contracts import Evidence,Sentence
    from medical_conflict_rag.pipeline import EvidenceMemory,WorkingSet
    from medical_conflict_rag.adapters import parse_extraction
    sm=(Sentence(1,'a',0,2,'A.'),Sentence(2,'b',0,2,'B.'))
    w=WorkingSet(1,('a','b'));a,b=EvidenceMemory(),EvidenceMemory()
    for mem,raw in [(a,RawOutput('{"evidence_global_ids":[1]}')),(b,got)]:
        picked=parse_extraction(raw,sm);mem.update(tuple(Evidence.from_sentence(x,srcs[x.candidate_id]) for x in picked),w,'accumulate',1)
    ck([x.candidate_id for x in a.view()]==['a'] and [x.candidate_id for x in b.view()]==['a','b'],'frozen independent memory')
    b.update((Evidence.from_sentence(sm[0],srcs['a']),),WorkingSet(2,('a',)),'accumulate',2)
    ck([x.candidate_id for x in b.view()]==['a','b'],'frozen dedup accumulation')
    print('FROZEN_MEMORY_CPU_TEST=PASS',flush=True)
    model8,model8paths,tempo_sources=prepare_tempo()
    im=load(INDEX/'manifest.json');bp=load(BUILD/'manifest.json');bs=load(BUILD/'status.json')
    ck(bs['state']=='completed' and im['schema']=='sharded_dense_index_v1' and im['rows']==5233329 and im['dimension']==1024 and im['storage_dtype']=='float32','index final identity')
    ck(im['plan_sha256']==sha(BUILD/'manifest.json') and Path(im['corpus']['path'])==DATA/'corpus.jsonl','index binding')
    ck(fp(DATA/'corpus.jsonl')=={k:im['corpus'][k] for k in ('bytes','sha256')},'index corpus hash')
    catpath=Path(im['catalog']['path']);ck(fp(catpath)=={k:im['catalog'][k] for k in ('bytes','sha256')},'catalog hash')
    ck(not list((INDEX/'partial').iterdir()),'partial shard')
    # Verify exact full index receipts and bytes once on CPU, before any execution.
    import numpy as np
    stop=0;index_stats={}
    for i,r in enumerate(im['shards']):
        d=INDEX/'shards'/f'{i:05d}'
        ck(load(d/'commit.json')==r and r['ordinal']==i and r['start']==stop and r['stop']-stop==r['rows'],'shard range',i)
        ck(r['plan_sha256']==im['plan_sha256'] and r['encoding_sha256']==sha(INDEX/'encoding.json'),'shard identity',i)
        for f,expected in r['files'].items():
            p=d/f;ck(fp(p)==expected,'shard hash',p);index_stats[str(p)]={'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
        mat=np.load(d/'vectors.npy',mmap_mode='r',allow_pickle=False);ck(mat.shape==(r['rows'],1024) and mat.dtype==np.float32,'matrix',i);del mat
        stop=r['stop']
        if i%100==0:print('INDEX_VERIFIED_SHARD',i,flush=True)
    ck(stop==im['rows'] and len(im['shards'])==len(list((INDEX/'shards').iterdir())),'full index')
    disk=G.DiskCatalog(catpath.parent)
    try:
        ck(disk.db.execute('SELECT COUNT(*), MIN(ordinal), MAX(ordinal) FROM chunks').fetchone()[:]==(im['rows'],0,im['rows']-1),'catalog ordinals')
        cat=G.CandidateCatalog(disk)
        # Verify exact candidate rendering and alignment at spread positions, including both ends.
        for n in (0,100,100000,1000000,im['rows']-1):
            r=im['shards'][n//bp['shard_rows']];m=rows(INDEX/'shards'/f'{r["ordinal"]:05d}'/'rows.jsonl')[n-r['start']]
            row=disk.db.execute('SELECT chunk_id FROM chunks WHERE ordinal=?',(n,)).fetchone();ck(row[0]==m['chunk_id'] and m['ordinal']==n,'catalog map')
            c=cat[row[0]];ck(c.candidate_id==row[0] and hashlib.sha256(c.text.encode()).hexdigest()==m['content_sha256'],'candidate bytes')
            ck(c.structure_refs.get('title') is not None and 'body_start' in c.structure_refs,'wiki structure')
    finally:disk.close()
    local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    qp,sp,cert,sfiles=G.baseline.verify_assets(local,assets)
    model=Path(bp['model']);ck(im['encoding']['revision']==bp['revision'],'BGE revision')
    receipt=load(model/'DOWNLOAD.json');modelpaths=[model/x['path'] for x in receipt['files']]
    for x,p in zip(receipt['files'],modelpaths):ck(fp(p)=={k:x[k] for k in ('bytes','sha256')},'BGE weights',p)
    modelpaths += [qp/x['path'] for x in cert['checks']]+[Path(x['path']) for x in sfiles]+model8paths
    RUN.mkdir(parents=True,exist_ok=True);write_rows(RUN/'questions.jsonl',qs);write_rows(RUN/'offline_gold.jsonl',[fg[q] for q in ids]);save(RUN/'systems.json',systems)
    code={SELF,H/'run_g2_full.py',H/'g2_qa_adapter.py',T/'frozen_shuffle.toml',Path(gap.__file__),Path(source.__file__),Path(E.__file__),HIST8,ROOT/'configs/local.toml',ROOT/'configs/assets.toml'}
    for mod in list(sys.modules.values()):
        f=getattr(mod,'__file__',None)
        if f:
            p=Path(f).resolve()
            if p.is_relative_to(ROOT) and p.suffix=='.py' and '/artifacts/envs/' not in str(p):code.add(p)
    code.update((ROOT/'src/medical_conflict_rag').glob('*.py'))
    inputs=[RUN/'questions.jsonl',RUN/'offline_gold.jsonl',RUN/'systems.json',DATA/'manifest.json',DATA/'queries/validation.jsonl',DATA/'offline/validation_labels.jsonl',DATA/'offline/validation_official.csv',gp,INDEX/'manifest.json',INDEX/'encoding.json',BUILD/'manifest.json',LIVE/'e1_system_map.json']+tempo_sources
    tracked={str(p):{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in modelpaths+[catpath,DATA/'corpus.jsonl']}
    manifest={'seed':SEED,'ids':ids,'smoke_ids':ids[:4],'config':cfg,'budgets':{k:asdict(v) for k,v in bud.items()},'models':{'qwen':str(qp),'setr':str(sp),'bge':str(model),'8b':str(model8)},'index_stats':index_stats,'large_asset_stats':tracked,'hashes':{str(p):sha(p) for p in sorted(set(inputs)|code)},'retriever':'local BGE-M3 fullwiki FP32 exact dot product, original ordinal tie break','protocol':'controlled extension, not official S2G reproduction','E1':'same prior E1 prompt, retry and invalid-ID filter; freeze every E0 Retriever/SetR/Judge/Gap/stop; rebuild memory from original extraction prompts; no retrieval/SetR/Judge for E1','8b':'native context, BF16 SDPA greedy non-thinking, strict citation parsing; no truncation','gpu_started':False,'gold_only_in_cpu_prepare_and_score':True}
    save(RUN/'manifest.json',manifest);save(RUN/'status.json',{'stage':'prepared','gpu_started':False});print('CPU_PREPARE=PASS; HotpotQA=100; TempoMed=100; API/GPU calls=0',flush=True)

def check(quick=False):
    m=load(RUN/'manifest.json');ck(len(m['ids'])==len(set(m['ids']))==N,'ids')
    # Workers never load offline gold contents; the parent checks their hashes on CPU.
    for p,h in m['hashes'].items():
        if quick and ('offline' in p or 'labels' in p or 'predictions' in p or 'runtime_inputs' in p or 'reasoner_outputs' in p or 'paired_results' in p or 'historical_scores' in p or 'historical_correctness' in p):continue
        ck(sha(p)==h,'frozen file changed',p)
    for p,s in {**m['index_stats'],**m['large_asset_stats']}.items():
        st=Path(p).stat();ck((st.st_size,st.st_mtime_ns)==(s['bytes'],s['mtime_ns']),'asset stat changed',p)
    return m

def gpu_probe(gpu):
    s=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
    uuid=s[0].strip();ck(int(s[1])==0 and int(s[2])==0,'GPU busy',gpu,s)
    ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    ck(not any(uuid in r for r in ps.splitlines()),'GPU processes',gpu);return uuid

def bind(gpu):
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu),'GPU visibility');uuid=gpu_probe(gpu)
    import torch
    ck(torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==uuid.lower().removeprefix('gpu-'),'GPU UUID')
    torch.backends.cuda.matmul.allow_tf32=False
    return torch

class LocalRetriever:
    def __init__(self,encoder,disk,cat,torch):
        import numpy as np
        self.encoder,self.disk,self.cat,self.torch=encoder,disk,cat,torch;self.im=load(INDEX/'manifest.json')
        ck(asdict(encoder.spec)==self.im['encoding'],'encoder spec differs from index')
        self.matrix=torch.empty((self.im['rows'],1024),dtype=torch.float32,device='cuda:0')
        for i,r in enumerate(self.im['shards']):
            a=np.load(INDEX/'shards'/f'{i:05d}'/'vectors.npy',mmap_mode='r',allow_pickle=False)
            self.matrix[r['start']:r['stop']].copy_(torch.from_numpy(np.array(a,copy=True)));del a
        torch.cuda.synchronize();print('INDEX_ON_GPU',self.im['rows'],flush=True)
    def retrieve(self,query,turn):
        from medical_conflict_rag.contracts import RetrievalHit
        import numpy as np
        v=self.encoder.encode([query]);ck(v.shape==(1,1024) and np.isfinite(v).all(),'query vector')
        with self.torch.inference_mode():s=(self.matrix @ self.torch.as_tensor(v[0],device='cuda:0',dtype=self.torch.float32)).cpu().numpy()
        ix=top_indices(s,20);out=[]
        for rank,n in enumerate(ix,1):
            row=self.disk.db.execute('SELECT chunk_id FROM chunks WHERE ordinal=?',(int(n),)).fetchone();ck(row is not None,'ordinal',n)
            c=self.cat[row[0]];ck(c.candidate_id==row[0],'candidate id')
            out.append(RetrievalHit(c,rank,float(s[n])))
        return tuple(out)

def qdir(arm,q):return RUN/arm/'questions'/q

def commit_read(arm,q):
    p=qdir(arm,q);c=load(p/'commit.json');ck(c['question_id']==q and c['manifest_sha256']==sha(RUN/'manifest.json'),'commit identity',arm,q)
    for n,h in c['files'].items():ck(sha(p/n)==h,'commit hash',arm,q,n)
    return p

def gate(arm,gpu,receipt):
    d=RUN/'gates'/arm;save(d/f'gpu{gpu}.json',receipt)
    print('SMOKE_LOCAL_DONE',arm,gpu,receipt,flush=True)
    while not (d/'go.json').exists():
        ck(not (RUN/'STOP').exists(),'STOP');time.sleep(2)
    ck(load(d/'go.json')['passed'],'smoke gate')

def plain(x):return json.loads(json.dumps(x,ensure_ascii=False))

class Timed:
    def __init__(self,b):self.b=b
    def __getattr__(self,k):return getattr(self.b,k)
    def generate(self,*a,**kw):
        signal.alarm(600)
        try:return self.b.generate(*a,**kw)
        finally:signal.alarm(0)

def timeout_handler(*_):raise TimeoutError('operation >600 seconds')

def live_worker(arm,gpu):
    ck(arm=='E0','only E0 may run live')
    m=check(quick=True);G,gap,source,E=deps();torch=bind(gpu)
    from medical_conflict_rag.model_ports import ModelPorts,QwenRoles,SetRSelector
    from g2_qa_adapter import WikiSourceCatalog
    from medical_conflict_rag.contracts import LoopConfig
    from medical_conflict_rag.generation import TransformersChatBackend,generation_configs
    from medical_conflict_rag.retrieval import BgeM3Encoder
    im=load(INDEX/'manifest.json');disk=G.DiskCatalog(Path(im['catalog']['path']).parent);catalog=G.CandidateCatalog(disk)
    cfg=m['config'];bud=generation_configs(cfg['generation']);current={};folder=None
    def sink(r):append(folder/'model_calls.jsonl',{**current,**r,'peak_reserved_bytes':torch.cuda.max_memory_reserved(0)})
    signal.signal(signal.SIGALRM,timeout_handler)
    sb=Timed(TransformersChatBackend.from_local(Path(m['models']['setr']),asset_id='setr_round3_epoch1',model_type='llama',device='cuda:0',compute_dtype='bfloat16',call_sink=sink))
    qb=Timed(TransformersChatBackend.from_local(Path(m['models']['qwen']),asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink))
    enc=BgeM3Encoder.from_local(Path(m['models']['bge']),expected_revision=im['encoding']['revision'],device='cuda:0',compute_dtype='bfloat16',batch_size=64,max_length=8192)
    ret=LocalRetriever(enc,disk,catalog,torch)
    queries={r['question_id']:r['question'] for r in rows(RUN/'questions.jsonl')};shard=m['ids'][gpu::2];smoke=0
    try:
        for n,q in enumerate(shard,1):
            ck(not (RUN/'STOP').exists(),'STOP');folder=qdir(arm,q);folder.mkdir(parents=True,exist_ok=False)
            for name in ('model_calls.jsonl','traces.jsonl','retrieval_calls.jsonl'):(folder/name).touch()
            current.clear();current.update(question_id=q,turn=0);cache={}
            roles=QwenRoles(qb,{k:v for k,v in bud.items() if k!='setr'},citation_id_mode='call_local',document_order_mode='per_turn')
            roles.backend=source.SourceContextBackend(qb,cache,WikiSourceCatalog(cache))
            class Ret:
                encoder=ret.encoder
                def retrieve(self,query,turn):
                    current['turn']=turn;start=time.monotonic();signal.alarm(600)
                    try:hits=ret.retrieve(query,turn)
                    finally:signal.alarm(0)
                    for h in hits:
                        c=h.candidate;ck(c.candidate_id not in cache or cache[c.candidate_id]==c,'stable candidate');cache[c.candidate_id]=c
                    append(folder/'retrieval_calls.jsonl',{'turn':turn,'query':query,'elapsed_seconds':time.monotonic()-start});return hits
            ports=gap.ExtractorGapPorts(ModelPorts(Ret(),SetRSelector(sb,bud['setr']),roles));ports.extractor_mode='joint'
            start=time.monotonic();torch.cuda.reset_peak_memory_stats(0)
            print('QUESTION',arm,gpu,n,len(shard),q,flush=True)
            state=gap.ADAPTER.run_gap_pipeline(q,queries[q],LoopConfig(**cfg['loop']),ports,trace_sink=lambda x:append(folder/'traces.jsonl',x))
            traces=rows(folder/'traces.jsonl');calls=rows(folder/'model_calls.jsonl');G.verify_trace({'question_id':q,'question':queries[q]},traces)
            for t in traces:ck(t['config']==cfg['loop'],'loop identity')
            ans=state.final_answer;valid=isinstance(ans,dict) and isinstance(ans.get('answer'),str) and bool(ans['answer'].strip())
            pred={'question_id':q,'status':'ok' if valid else 'invalid','answer':ans['answer'] if valid else '', 'raw_answer':ans,'stop_reason':state.stop_reason,'turns':len(traces),'elapsed_seconds':time.monotonic()-start,'role_calls':dict(Counter(c['role'] for c in calls)),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'final_evidence':[asdict(e) for e in state.memory.view()]}
            save(folder/'prediction.json',pred);save(folder/'state.json',state.snapshot());commit(arm,q,folder)
            print('DONE',arm,gpu,n,len(shard),pred['stop_reason'],round(pred['elapsed_seconds'],2),flush=True)
            if n<=2:smoke+=int(valid)
            if n==2:gate(arm,gpu,{'completed':2,'valid':smoke})
    finally:disk.close()

def commit(arm,q,folder):
    save(folder/'commit.json',{'question_id':q,'manifest_sha256':sha(RUN/'manifest.json'),'files':{f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.name!='commit.json'}})

def frozen_worker(arm,gpu):
    ck(arm=='E1','frozen worker');m=check(quick=True);G,gap,source,E=deps();torch=bind(gpu)
    from medical_conflict_rag.model_ports import QwenRoles
    from medical_conflict_rag.generation import TransformersChatBackend,generation_configs
    from medical_conflict_rag.contracts import Sentence,Evidence,RawOutput,OutputFormatError
    from medical_conflict_rag.adapters import parse_extraction,parse_answer
    from medical_conflict_rag.pipeline import EvidenceMemory,WorkingSet
    from g2_qa_adapter import WikiSourceCatalog
    bud=generation_configs(m['config']['generation']);rolebud={k:v for k,v in bud.items() if k!='setr'}
    systems=load(RUN/'systems.json');current={};folder=None
    def sink(r):append(folder/'model_calls.jsonl',{**current,**r,'peak_reserved_bytes':torch.cuda.max_memory_reserved(0)})
    signal.signal(signal.SIGALRM,timeout_handler)
    qb=Timed(TransformersChatBackend.from_local(Path(m['models']['qwen']),asset_id='qwen3_4b_instruct_2507',model_type='qwen3',device='cuda:0',compute_dtype='bfloat16',call_sink=sink))
    questions={r['question_id']:r['question'] for r in rows(RUN/'questions.jsonl')};shard=m['ids'][gpu::2];smoke=0
    for n,q in enumerate(shard,1):
        ck(not (RUN/'STOP').exists(),'STOP');start=time.monotonic();folder=qdir(arm,q);folder.mkdir(parents=True,exist_ok=False)
        for name in ('model_calls.jsonl','traces.jsonl','extractor_chunks.jsonl'):(folder/name).touch()
        origin=commit_read('E0',q);ts=rows(origin/'traces.jsonl');calls=rows(origin/'model_calls.jsonl');old=load(origin/'prediction.json');oldsha=sha(origin/'commit.json')
        reason=[c for c in calls if c['role']=='reasoner'];ck(len(reason)<=1,'E0 reasoner multiplicity',q)
        current.clear();current.update(question_id=q,turn=0);torch.cuda.reset_peak_memory_stats(0)
        print('QUESTION',arm,gpu,n,len(shard),q,flush=True)
        if not reason:
            ck(old['status']!='ok','missing valid E0 reasoner',q)
            pred={**old,'status':'invalid','answer':'','raw_answer':None,'final_evidence':[],'elapsed_seconds':0,'role_calls':{},'peak_reserved_bytes':0,'frozen_eligible':False,'frozen_source_commit_sha256':oldsha,'frozen_mode':'original_failure_carry_forward'}
        else:
            ck(all(t['working_set_update']['committed'] and t['evidence_view_policy']=='accumulate' for t in ts),'E0 incomplete upstream',q)
            cache={};mem0=EvidenceMemory();mem1=EvidenceMemory();history=[];unresolved=0;ex={}
            for c in calls:
                if c['role']=='extractor':ck(c['turn'] not in ex,'multiple E0 extractor calls');ex[c['turn']]=c
            # Verify E0 reconstruction exactly before replacing any evidence.
            for t in ts:
                turn=t['turn'];ck(t['config']==m['config']['loop'],'frozen config',q,turn)
                for h in E.hits_from(t,None):
                    c=h.candidate;ck(c.candidate_id not in cache or cache[c.candidate_id]==c,'candidate identity');cache[c.candidate_id]=c
                selected=tuple(t['setr_selected_ids']);ck(list(selected)==t['working_set_after']['candidate_ids'],'working set')
                working=WorkingSet(turn,selected);history.append({'turn':turn,'selected_candidate_ids':list(selected)})
                sm=tuple(Sentence(**x) for x in (t.get('sentence_map') or []));ck({x.candidate_id for x in sm}==set(selected),'selected chunk without sentences',q,turn)
                if sm:
                    c=ex.pop(turn);ck(c['messages']==t['extractor_messages'] and c['raw']==t['extractor_raw'] and c['config']==asdict(bud['extractor']),'E0 extractor identity',q,turn)
                    ck(json.loads(c['messages'][1]['content'])['SENTENCES']==[{'id':x.local_id,'candidate_id':x.candidate_id,'text':x.text} for x in sm],'sentence identity')
                    picked=parse_extraction(RawOutput(**c['raw']),sm)
                else:picked=()
                ext=tuple(Evidence.from_sentence(x,cache[x.candidate_id]) for x in picked)
                ck(plain([asdict(x) for x in ext])==t['extracted_evidence'],'E0 extracted identity',q,turn)
                ck(plain(mem0.update(ext,working,'accumulate',turn))==t['evidence_changes'],'E0 memory changes')
                ck(plain([asdict(x) for x in mem0.view()])==t['judge_evidence_view'],'E0 memory identity')
            ck(not ex and history==ts[-1]['reasoner_document_selection_history'],'E0 selections',q)
            ck(plain([asdict(x) for x in mem0.view()])==ts[-1]['reasoner_evidence_view'],'E0 final evidence',q)
            class Capture:
                def generate(self,messages,*,role,config):
                    ck(role=='reasoner' and config==bud['reasoner'],'capture role');return messages
            roles=QwenRoles(source.SourceContextBackend(Capture(),cache,WikiSourceCatalog(cache)),rolebud,citation_id_mode='call_local',document_order_mode='per_turn')
            ck(roles.answer(questions[q],mem0.view(),document_selection_history=history)==reason[0]['messages'],'E0 exact final prompt',q)
            ck(roles.answer_citation_id_map(mem0.view())==ts[-1]['reasoner_citation_id_map'],'E0 exact citations',q)
            for t in ts:
                turn=t['turn'];current.update(turn=turn);selected=tuple(t['setr_selected_ids']);sm=tuple(Sentence(**x) for x in (t.get('sentence_map') or []));working=WorkingSet(turn,selected)
                aud=[]
                def audit(x):aud.append(x);append(folder/'extractor_chunks.jsonl',x)
                if sm:
                    backend=E.E1Backend(qb,systems,current,audit)
                    try:raw=backend.generate(t['extractor_messages'],role='extractor',config=bud['extractor'])
                    except OutputFormatError as err:
                        ck(str(err).startswith('E1 chunk coverage unresolved:'),'unexpected extractor exception',err)
                        raw=RawOutput(json.dumps({'evidence_global_ids':sorted({i for a in aud if a['valid'] for i in a['selected_ids']})}))
                    ck([a['chunk_id'] for a in aud]==list(dict.fromkeys(x.candidate_id for x in sm)),'E1 audit scope',q,turn)
                    unresolved+=sum(not a['valid'] for a in aud);picked=parse_extraction(raw,sm)
                    ck({x.candidate_id for x in picked}=={a['chunk_id'] for a in aud if a['valid']},'E1 coverage match')
                else:picked=()
                ext=tuple(Evidence.from_sentence(x,cache[x.candidate_id]) for x in picked);changes=mem1.update(ext,working,'accumulate',turn)
                append(folder/'traces.jsonl',{'question_id':q,'turn':turn,'config':t['config'],'retrieval_query':t['retrieval_query'],'query_gap_items':t['query_gap_items'],'retrieval_hits':t['retrieval_hits'],'setr_selected_ids':list(selected),'working_set_update':t['working_set_update'],'extracted_evidence':plain([asdict(x) for x in ext]),'evidence_changes':changes,'rebuilt_evidence_view':plain([asdict(x) for x in mem1.view()]),'frozen_original_judge_raw':t.get('judge_raw'),'frozen_original_gap_items':t.get('gap_items'),'frozen_original_sufficiency':t.get('sufficiency'),'frozen_original_stop_reason':t.get('stop_reason'),'frozen_original_trace_sha256':json_digest(t),'new_judge_calls':0,'new_setr_calls':0,'new_retrieval_calls':0})
            msg=roles.answer(questions[q],mem1.view(),document_selection_history=history);cmap=roles.answer_citation_id_map(mem1.view());cfg=bud['reasoner']
            save(folder/'reasoner_input.json',{'question_id':q,'messages':msg,'config':asdict(cfg),'unresolved_chunks':unresolved})
            ans=None;err=None;current.clear();current.update(question_id=q,turn=len(ts))
            if unresolved:err='E1 unresolved chunk coverage'
            else:
                try:ans=asdict(parse_answer(qb.generate(msg,role='reasoner',config=cfg),mem1.view(),citation_id_map=cmap))
                except OutputFormatError as exc:err=str(exc)
            newcalls=rows(folder/'model_calls.jsonl');ck(all(c['role'] in ('extractor','reasoner') for c in newcalls),'forbidden E1 call')
            pred={'question_id':q,'status':'ok' if ans else 'invalid','answer':ans['answer'] if ans else '', 'raw_answer':ans,'stop_reason':old['stop_reason'] if ans else ('invalid_extractor_output' if unresolved else 'invalid_reasoner_output'),'frozen_original_stop_reason':old['stop_reason'],'turns':len(ts),'elapsed_seconds':time.monotonic()-start,'role_calls':dict(Counter(c['role'] for c in newcalls)),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'final_evidence':plain([asdict(x) for x in mem1.view()]),'frozen_eligible':True,'frozen_source_commit_sha256':oldsha,'frozen_mode':'all_turns','error':err,'unresolved_chunks':unresolved}
            # Stop reason describes original control decision separately from E1 output validity.
            if ans:pred['stop_reason']=ts[-1].get('decision_stop_reason') or old['stop_reason']
        save(folder/'prediction.json',pred);commit(arm,q,folder)
        print('DONE',arm,gpu,n,len(shard),pred['stop_reason'],round(pred['elapsed_seconds'],2),flush=True)
        if n<=2:smoke+=int(pred['status']=='ok')
        if n==2:gate(arm,gpu,{'completed':2,'valid':smoke})


def replay_jobs(arm):
    m=load(RUN/'manifest.json')
    if arm=='Tempo8':return rows(TEMPO/'e1_frozen_inputs.jsonl')
    base=arm.removesuffix('8');jobs=[]
    for q in m['ids']:
        p=commit_read(base,q)
        if base=='E1':
            if (p/'reasoner_input.json').exists():
                j=load(p/'reasoner_input.json');ck(j['question_id']==q,'E1 input qid')
                if not j['unresolved_chunks']:jobs.append(j)
        else:
            calls=[c for c in rows(p/'model_calls.jsonl') if c['role']=='reasoner']
            ck(len(calls)<=1,'multiple reasoner',q)
            if calls:jobs.append({'question_id':q,'messages':calls[0]['messages'],'config':calls[0]['config']})
    return jobs

def eight_worker(arm,gpu):
    m=check(quick=True);jobs=replay_jobs(arm)[gpu::2];torch=bind(gpu)
    from transformers import AutoTokenizer,AutoConfig
    import transformers
    W=imp('cross_historical_8b',HIST8);path=Path(m['models']['8b']);tok=AutoTokenizer.from_pretrained(path,local_files_only=True);cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    model=getattr(transformers,cfg.architectures[0]).from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    context=getattr(cfg,'text_config',cfg).max_position_embeddings;out=(RUN/arm)/f'gpu{gpu}';out.mkdir(parents=True,exist_ok=True)
    def expired(*_):raise TimeoutError('8B operation >600s')
    signal.signal(signal.SIGALRM,expired)
    for n,j in enumerate(jobs,1):
        ck(not (RUN/'STOP').exists(),'STOP');q=j['question_id'];target=out/(q.replace(':','_')+'.json');ck(not target.exists(),'refuse overwrite',target)
        tokens=tok.apply_chat_template(j['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        ck(isinstance(tokens,list) and len(tokens)+1024<=context,'native context',q)
        t=time.monotonic();x=torch.tensor([tokens],device='cuda:0');signal.alarm(600)
        try:
            with torch.inference_mode():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,max_new_tokens=1024,use_cache=True)
            torch.cuda.synchronize()
        finally:signal.alarm(0)
        new=y[0,len(tokens):].tolist();eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);raw={'text':tok.decode(new,skip_special_tokens=True).strip(),'finish_reason':'stop' if new and new[-1] in eos else 'length' if len(new)>=1024 else 'unknown'}
        if arm=='Tempo8':v=W.validate(raw,j['messages'])
        else:
            # Same original parser on call-local visible IDs; no MCQ answer restriction.
            parser,Raw=W.frozen_parser();visible=[SimpleNamespace(evidence_id=e['evidence_id']) for e in json.loads(j['messages'][1]['content'])['EVIDENCE']]
            try:
                a=parser(Raw(raw['text'],raw['finish_reason']),visible);v={'valid':True,'answer':a.answer,'citations':list(a.citation_ids),'error':None}
            except Exception as exc:v={'valid':False,'answer':None,'citations':None,'error':f'{type(exc).__name__}: {exc}'}
        save(target,{'question_id':q,'messages_sha256':W.fingerprint(j['messages']),'raw':raw,'validation':v,'input_tokens':len(tokens),'output_tokens':len(new),'output_token_ids':new,'elapsed_seconds':time.monotonic()-t,'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'over_4b_budget_under_8b_tokenizer':len(tokens)>j['config']['input_limit'] or len(tokens)+1024>j['config']['context_limit']})
        print('DONE',arm,gpu,n,len(jobs),'valid',v['valid'],round(time.monotonic()-t,2),flush=True);del x,y
        if n==min(2,len(jobs)):gate(arm,gpu,{'completed':n,'generated':True})
    if not jobs:gate(arm,gpu,{'completed':0,'generated':False})

def score():
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU score');m=check();G,_,_,_=deps();gold=keyed(rows(RUN/'offline_gold.jsonl'));refs,_=G.load_references(DATA,'s2g_csv');ids=m['ids'];hot={}
    W=imp('cross_historical_score',HIST8)
    eligible=set()
    for q in ids:
        p=commit_read('E1',q);e=load(p/'prediction.json');ck(e['frozen_source_commit_sha256']==sha(commit_read('E0',q)/'commit.json'),'frozen E0 source changed',q)
        if e['frozen_eligible']:
            eligible.add(q);original=rows(commit_read('E0',q)/'traces.jsonl');replayed=rows(p/'traces.jsonl')
            ck(len(original)==len(replayed)==e['turns'],'frozen turn count',q)
            for a,b in zip(original,replayed):
                ck(b['frozen_original_trace_sha256']==json_digest(a),'frozen original trace hash',q)
                for k in ('retrieval_query','query_gap_items','retrieval_hits','setr_selected_ids'):
                    ck(a[k]==b[k],'frozen control identity',q,k)
                ck(not any(b[k] for k in ('new_judge_calls','new_setr_calls','new_retrieval_calls')),'frozen new calls')
            ck(all(c['role'] in ('extractor','reasoner') for c in rows(p/'model_calls.jsonl')),'frozen role audit',q)
    for arm in ('E0','E1'):
        preds=[];cov=Counter();chains=[];final_chains=[];coverage=Counter()
        for q in ids:
            p=commit_read(arm,q);pred=load(p/'prediction.json');preds.append(pred)
            if q not in eligible:continue
            ts=rows(p/'traces.jsonl');g=gold[q];c=G.evidence_coverage(g,ts);cov.update(c)
            fs=g['facts_with_raw_quotes'];unresolved=g.get('unresolved_supporting_facts',[])
            if fs and not unresolved:
                chains.append(int(c['extracted_literal_facts']==len(fs)))
                final=pred['final_evidence'];final_chains.append(int(all(any(e['source']['section_path'] and e['source']['section_path'][0]==f['title'] and G.norm(f['quote']) in G.norm(e['text']) for e in final) for f in fs)))
            for t in ts:
                if t.get('working_set_update',{}).get('committed'):
                    selected=set(t['setr_selected_ids'] or []);got={e['candidate_id'] for e in t.get('extracted_evidence') or []};coverage.update(selected=len(selected),covered=len(selected&got))
        em,details=G.evaluate(ids,refs,[{k:p[k] for k in ('question_id','status','answer')} for p in preds]);save(RUN/arm/'details4b.json',details)
        hot[arm+'+4B']={'EM':em['EM_percent'],'F1':em['F1_percent'],'n':N,'invalid':sum(p['status']!='ok' for p in preds),'mean_turns':mean(p['turns'] for p in preds),'mean_seconds':mean(p['elapsed_seconds'] for p in preds),'coverage_counts':dict(cov),'committed_chunk_coverage':dict(coverage),'full_extracted_chain_literal_recall':mean(chains) if chains else None,'final_memory_chain_literal_recall':mean(final_chains) if final_chains else None,'chain_resolvable_n':len(chains),'coverage_paired_n':len(eligible),'carry_original_failures':N-len(eligible),'stops':dict(Counter(p['stop_reason'] for p in preds))}
        jobmap=keyed(replay_jobs(arm+'8'));rmap=keyed(load(p) for p in (RUN/(arm+'8')).glob('gpu*/*.json'));ck(set(rmap)==set(jobmap),'8B completeness',arm)
        pred8=[];errs=Counter()
        for q in ids:
            if q not in rmap:errs['missing_or_unresolved_reasoner_input']+=1;v={'valid':False,'answer':None}
            else:
                r=rmap[q];ck(r['messages_sha256']==W.fingerprint(jobmap[q]['messages']),'8B input hash',q);v=r['validation']
                if not v['valid']:errs[v['error']]+=1
            pred8.append({'question_id':q,'status':'ok' if v['valid'] else 'invalid','answer':v['answer'] if v['valid'] else ''})
        em,d=G.evaluate(ids,refs,pred8);save(RUN/(arm+'8')/'details.json',d);hot[arm+'+8B']={'EM':em['EM_percent'],'F1':em['F1_percent'],'n':N,'invalid':sum(p['status']!='ok' for p in pred8),'errors':dict(errs),'replayed':len(rmap)}
    temp=load(TEMPO/'historical_scores.json');ids_t=load(HERE/'tempomed_sample100.json')['question_ids'];gold_t={r['question_id']:r['correct_display_option'] for r in rows(LABELS) if r['variant']=='shuffle_1'}
    jobs=keyed(replay_jobs('Tempo8'));recs=keyed(load(p) for p in (RUN/'Tempo8').glob('gpu*/*.json'));ck(set(jobs)==set(recs),'Tempo8 completeness')
    missing=load(TEMPO/'missing.json');ck(set(jobs).isdisjoint(missing) and set(jobs)|set(missing)==set(ids_t),'Tempo scope')
    errors=Counter(missing.values());cor={}
    for q in ids_t:
        if q not in recs:a=None
        else:
            r=recs[q];ck(r['messages_sha256']==W.fingerprint(jobs[q]['messages']),'Tempo8 prompt hash',q);v=r['validation'];a=v['answer'] if v['valid'] else None
            if not v['valid']:errors[v['error']]+=1
        cor[q]=a==gold_t[q] and a!='E'
    temp['E1+8B']={'correct':sum(cor.values()),'n':100,'acc_pct':sum(cor.values()),'errors':dict(errors),'replayed':len(recs)};save(TEMPO/'E1_8B_correctness.json',cor);save(TEMPO/'summary.json',temp)
    out={'HotpotQA':hot,'TempoMed':temp,'interaction':{'TempoMed_ACC_pp':(temp['E1+8B']['acc_pct']-temp['E0+8B']['acc_pct'])-(temp['E1+4B']['acc_pct']-temp['E0+4B']['acc_pct']),'HotpotQA_EM_pp':(hot['E1+8B']['EM']-hot['E0+8B']['EM'])-(hot['E1+4B']['EM']-hot['E0+4B']['EM']),'HotpotQA_F1_pp':(hot['E1+8B']['F1']-hot['E0+8B']['F1'])-(hot['E1+4B']['F1']-hot['E0+4B']['F1'])},'protocol':'all-turn frozen E0 trajectory; E1 rebuilds evidence; 8B final input replay','limitations':'Literal supporting fact/chain delivery, not official supporting fact F1; 100 per dataset; 8B native context, 4B explicit historical context limits; missing/invalid count as zero; no E1 re-retrieval/SetR/Judge.'}
    save(RUN/'summary.json',out);print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)


def pair(arm):
    print('STAGE',arm,flush=True);save(RUN/'status.json',{'stage':arm,'gpu_started':True});ps=[]
    try:
        for gpu in (0,1):
            gpu_probe(gpu);env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'}
            log=(RUN/f'{arm}_gpu{gpu}.log').open('x');p=subprocess.Popen([str(PY),'-u',str(SELF),'worker','--arm',arm,'--gpu',str(gpu)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);ps.append((p,log))
        gatepath=RUN/'gates'/arm;released=False
        while any(p.poll() is None for p,l in ps):
            for p,l in ps:ck(p.poll() in (None,0),'worker failed',arm,p.pid,p.poll())
            if not released and all((gatepath/f'gpu{g}.json').exists() for g in (0,1)):
                rec=[load(gatepath/f'gpu{g}.json') for g in (0,1)]
                if arm in ('E0','E1'):ck(sum(r['completed'] for r in rec)==4 and sum(r['valid'] for r in rec)>0,'4B smoke: no valid response')
                else:ck(any(r.get('generated') for r in rec),'8B smoke no generation')
                save(gatepath/'go.json',{'passed':True,'receipts':rec,'accuracy_not_gate':True});released=True;print('SMOKE_PASS',arm,flush=True)
            time.sleep(2)
        ck(released and all(p.returncode==0 for p,l in ps),'pair not completed',arm)
    finally:
        for p,l in ps:
            if p.poll() is None:p.terminate()
        for p,l in ps:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            l.close()

def execute():
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','parent CPU only');m=check();ck(load(RUN/'status.json')['stage']=='prepared','not fresh prepared run')
    ck(not (RUN/'STOP').exists(),'STOP exists');locks=[];started=False
    try:
        for gpu in (0,1):
            p=ROOT/'artifacts/tmux/tree04_parallel_gpu_locks'/f'gpu{gpu}.lock';p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f);gpu_probe(gpu)
        time.sleep(5)
        for gpu in (0,1):gpu_probe(gpu)
        started=True
        for arm in ('E0','E1','Tempo8','E08','E18'):
            pair(arm);time.sleep(5)
        score();save(RUN/'status.json',{'stage':'completed','gpu_started':True,'experiments_completed':8});print('ALL_8=PASS',flush=True)
    except BaseException as e:
        if started:
            (RUN/'STOP').touch();save(RUN/'status.json',{'stage':'stopped','error':str(e),'type':type(e).__name__})
        raise
    finally:
        for f in locks:f.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','prepare-tempo','check','selftest','execute','worker','score']);ap.add_argument('--arm',choices=['E0','E1','Tempo8','E08','E18']);ap.add_argument('--gpu',type=int,choices=[0,1]);a=ap.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='prepare-tempo':
        ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only');ck(not (RUN/'manifest.json').exists(),'already prepared');prepare_tempo()
    elif a.mode=='check':check();selftest();print('CHECK=PASS; no GPU')
    elif a.mode=='selftest':selftest()
    elif a.mode=='execute':execute()
    elif a.mode=='score':score()
    else:
        ck(a.arm is not None and a.gpu is not None and load(RUN/'status.json')['stage']==a.arm,'worker must be launched by parent')
        (live_worker if a.arm=='E0' else frozen_worker if a.arm=='E1' else eight_worker)(a.arm,a.gpu)
