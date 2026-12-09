#!/usr/bin/env python3
"""B2.6: frozen Reasoner-only replay. Run CPU prepare, then explicit execute."""
import argparse, copy, fcntl, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
from collections import Counter
from types import SimpleNamespace

ROOT=Path('/data/wyt/medical_conflict_rag')
HERE=ROOT/'experiments/07_e1_cross_benchmark'
SELF=Path(__file__).resolve()
SOURCE=HERE/'run_cross_benchmark_frozen.py'
OUT=ROOT/'artifacts/runs/07_e1_cross_benchmark/b26_interface_20261203_01'
PY=ROOT/'artifacts/envs/inference/bin/python'
SEED=20261203
STAGES=[('citation4','qwen','citation',False),('citation8','8b','citation',False),('answer4','qwen','answer',False),('answer8','8b','answer',False),('thinking8','8b','answer',True)]
STRATA=[('TempoMed','E0'),('TempoMed','E1'),('HotpotQA','E0'),('HotpotQA','E1')]
import importlib.util
spec=importlib.util.spec_from_file_location('cross_frozen_b26',SOURCE)
M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
ck,load,save,sha,rows,keyed=M.ck,M.load,M.save,M.sha,M.rows,M.keyed

def hist():return M.imp('b26_historical',M.HIST8)
def digest(x):return M.json_digest(x)
def budget(thinking):return 8192 if thinking else 1024

def variant(messages,mode):
    msg=copy.deepcopy(messages)
    ck(len(msg)==2 and [m['role'] for m in msg]==['system','user'],'message layout')
    payload=json.loads(msg[1]['content']);ids=[e['evidence_id'] for e in payload['EVIDENCE']]
    ck(all(isinstance(i,str) for i in ids) and len(set(ids))==len(ids),'evidence ids')
    ck(all(i==f'E{n}' for n,i in enumerate(ids,1)),'expected call-local IDs',ids[:5])
    s=msg[0]['content']
    if mode=='citation':
        msg[0]['content']=s+'\nCitation field rule: citation_ids must contain only exact EVIDENCE[*].evidence_id values from this call. Never cite candidate_id, chunk_id, document_id, PMID, source metadata or document_selection_history IDs. Allowed citation IDs: '+json.dumps(ids)+'. No duplicates. Use [] only if no supporting evidence.'
    else:
        # Preserve original task, evidence-only restriction, abstention and document history instructions.
        old='{"answer": "your answer", "citation_ids": ["exact evidence ID"]}'
        block='Use only exact evidence IDs present in the input, with no duplicate IDs. Cite the evidence\nsupporting the answer; if there is no supporting evidence, return an empty citation array.'
        ck(old in s and block in s,'unexpected original system prompt; inspect before running')
        s=s.replace(old,'{"answer": "your answer"}').replace(block,'Do not output citations or any other fields.').replace(' Keep citation_ids.','')
        msg[0]['content']=s
    ck(msg[1]==messages[1],'payload changed')
    return msg

def parse(raw,messages,dataset,mode,W):
    if mode=='citation':
        if dataset=='TempoMed':return W.validate(raw,messages)
        parser,Raw=W.frozen_parser();visible=[SimpleNamespace(evidence_id=e['evidence_id']) for e in json.loads(messages[1]['content'])['EVIDENCE']]
        try:
            a=parser(Raw(raw['text'],raw['finish_reason']),visible)
            return dict(valid=True,answer=a.answer,citations=list(a.citation_ids),error=None)
        except Exception as e:return dict(valid=False,answer=None,error=f'{type(e).__name__}: {e}')
    try:
        ck(raw['finish_reason']=='stop','Generation did not stop naturally')
        def unique(pairs):
            d={}
            for k,v in pairs:ck(k not in d,'duplicate JSON key');d[k]=v
            return d
        obj=json.loads(raw['text'],object_pairs_hook=unique)
        ck(isinstance(obj,dict) and set(obj)=={'answer'},'answer-only schema')
        a=obj['answer'];ck(isinstance(a,str) and bool(a.strip()),'nonempty answer')
        if dataset=='TempoMed':a=W.OLD.answer(a);ck(a is not None,'invalid displayed MCQ answer')
        return dict(valid=True,answer=a,error=None)
    except Exception as e:return dict(valid=False,answer=None,error=f'{type(e).__name__}: {e}')

def modelspec(path):
    from transformers import AutoTokenizer,AutoConfig
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True);cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    return tok,cfg,int(getattr(cfg,'text_config',cfg).max_position_embeddings)

def tokens(tok,msg,thinking):
    a=tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,enable_thinking=thinking,return_dict=False)
    ck(isinstance(a,list) and bool(a) and isinstance(a[0],int),'chat template tokenization');return a

def prepare():
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only');ck(not OUT.exists(),'output already exists; no overwrite')
    ck(load(M.RUN/'status.json')['stage']=='completed','source run incomplete')
    m=M.check();W=hist();tids=load(M.HERE/'tempomed_sample100.json')['question_ids'];hids=m['ids'];ck(len(set(tids))==len(set(hids))==100,'sample ids')
    old=keyed(W.readl(W.OLD.D/'runtime_inputs.jsonl'));old8=keyed(W.readl(W.RUN/'qwen8/reasoner_outputs.jsonl'))
    t0=[]
    for q in tids:
        if q in old:
            j=old[q];ck(old8[q]['messages_sha256']==W.fingerprint(j['messages']),'historical hash',q);t0.append(j)
    sources={('TempoMed','E0'):t0,('TempoMed','E1'):M.replay_jobs('Tempo8'),('HotpotQA','E0'):M.replay_jobs('E08'),('HotpotQA','E1'):M.replay_jobs('E18')}
    expected=[98,97,99,98];ck([len(sources[k]) for k in STRATA]==expected,'replay population changed')
    jobs=[];missing={};models={k:m['models'][k] for k in ('qwen','8b')};toks={k:modelspec(p) for k,p in models.items()}
    for (ds,arm),rs in sources.items():
        ids=tids if ds=='TempoMed' else hids;mp=keyed(rs);ck(set(mp)<=set(ids),'sample mismatch');missing[ds+'_'+arm]=[q for q in ids if q not in mp]
        for q in ids:
            if q not in mp:continue
            orig=mp[q]['messages'];v={mode:variant(orig,mode) for mode in ('citation','answer')};lengths={}
            for name,model,mode,think in STAGES:
                tok,cfg,ctx=toks[model];n=len(tokens(tok,v[mode],think));ck(n+budget(think)<=ctx,'native context insufficient; no truncation',name,ds,arm,q,n,ctx);lengths[name]=n
            jobs.append(dict(dataset=ds,arm=arm,question_id=q,source_messages_sha256=digest(orig),messages=v,lengths=lengths))
    # First eight jobs cover both datasets and both arms on both GPUs.
    groups=[[j for j in jobs if (j['dataset'],j['arm'])==k] for k in STRATA]
    jobs=[j for g in groups for j in g[:2]]+[j for g in groups for j in g[2:]]
    # CPU parser smoke uses synthetic output only, never answer labels.
    for j in jobs[:8]:
        ds=j['dataset'];answer='A' if ds=='TempoMed' else 'test'
        for mode in ('citation','answer'):
            msg=j['messages'][mode];obj={'answer':answer}
            if mode=='citation':obj['citation_ids']=[]
            ck(parse({'text':json.dumps(obj),'finish_reason':'stop'},msg,ds,mode,W)['valid'],'parser smoke',ds,mode)
            ck(not parse({'text':json.dumps(obj),'finish_reason':'length'},msg,ds,mode,W)['valid'],'length must fail')
    # No labels or correctness in worker input.
    OUT.mkdir(parents=True);M.write_rows(OUT/'jobs.jsonl',jobs)
    manifest=dict(source_manifest_sha256=sha(M.RUN/'manifest.json'),source_summary_sha256=sha(M.RUN/'summary.json'),runner_sha256=sha(SELF),jobs_sha256=sha(OUT/'jobs.jsonl'),models=models,model_contexts={k:v[2] for k,v in toks.items()},stage_configs=STAGES,seed=SEED,missing=missing,ids={'TempoMed':tids,'HotpotQA':hids},input_counts={ds+'_'+a:len(sources[(ds,a)]) for ds,a in STRATA},context_policy='both models native context; no evidence truncation; common replay population; preflight all lengths',thinking='official sampling; 8192 cap, joint configuration contrast, not isolated toggle',upstream_calls=0)
    save(OUT/'manifest.json',manifest);save(OUT/'status.json',dict(stage='prepared',jobs_per_stage=len(jobs)))
    print('B26_CPU_PREPARE=PASS',json.dumps(manifest['input_counts']), 'jobs per stage=',len(jobs),'total=',len(jobs)*len(STAGES),flush=True)

def verified():
    m=load(OUT/'manifest.json');ck(sha(SELF)==m['runner_sha256'] and sha(OUT/'jobs.jsonl')==m['jobs_sha256'],'new replay identity');ck(sha(M.RUN/'manifest.json')==m['source_manifest_sha256'] and sha(M.RUN/'summary.json')==m['source_summary_sha256'],'historical identity');return m

def worker(stage,gpu):
    m=verified();name,modelkey,mode,think=next(x for x in STAGES if x[0]==stage);ck(load(OUT/'status.json')['stage']==name,'parent stage');jobs=rows(OUT/'jobs.jsonl')[gpu::2];torch=M.bind(gpu)
    import transformers
    path=m['models'][modelkey];tok,cfg,ctx=modelspec(path);W=hist()
    model=getattr(transformers,cfg.architectures[0]).from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    gen=dict(do_sample=think,num_beams=1,max_new_tokens=budget(think),use_cache=True)
    if think:gen.update(temperature=0.6,top_p=0.95,top_k=20,min_p=0.0)
    d=OUT/name/f'gpu{gpu}';d.mkdir(parents=True);save(d/'generation.json',dict(requested=gen,model_defaults=model.generation_config.to_dict(),enable_thinking=think,torch=torch.__version__,transformers=transformers.__version__))
    close=tok.convert_tokens_to_ids('</think>') if think else None
    if think:ck(tok.convert_ids_to_tokens(close)=='</think>','thinking close token')
    eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos]);ck(None not in eos,'EOS config')
    def timeout(*_):raise TimeoutError('generation exceeded 900 seconds')
    signal.signal(signal.SIGALRM,timeout)
    print('MODEL_READY',name,gpu,len(jobs),flush=True)
    smoke=[]
    for n,j in enumerate(jobs,1):
        ck(not (OUT/'STOP').exists(),'STOP');q=j['question_id'];msg=j['messages'][mode];a=tokens(tok,msg,think);ck(len(a)==j['lengths'][name] and len(a)+budget(think)<=ctx,'token budget drift')
        key=f"{j['dataset']}|{j['arm']}|{q}";seed=(SEED+int(hashlib.sha256(key.encode()).hexdigest()[:8],16))%(2**32);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        print('QUESTION',name,gpu,n,len(jobs),j['dataset'],j['arm'],q,flush=True);t=time.monotonic();x=torch.tensor([a],device='cuda:0');signal.alarm(900)
        try:
            with torch.inference_mode():y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),**gen)
            torch.cuda.synchronize()
        finally:signal.alarm(0)
        new=y[0,len(a):].tolist();ck(bool(new),'empty generation');finish='stop' if new and new[-1] in eos else 'length' if len(new)>=budget(think) else 'unknown';raw_all=tok.decode(new,skip_special_tokens=False)
        # Qwen3 template opens <think> before generation; require actual close token.
        if think:
            if close in new:
                i=len(new)-1-new[::-1].index(close);answer_text=tok.decode(new[i+1:],skip_special_tokens=True).strip();reasoning_tokens=i+1
            else:answer_text='';reasoning_tokens=len(new);finish='missing_think_close' if finish=='stop' else finish
        else:answer_text=tok.decode(new,skip_special_tokens=True).strip();reasoning_tokens=0
        raw=dict(text=answer_text,finish_reason=finish);v=parse(raw,msg,j['dataset'],mode,W)
        rec=dict(dataset=j['dataset'],arm=j['arm'],question_id=q,stage=name,source_messages_sha256=j['source_messages_sha256'],messages_sha256=digest(msg),raw=raw,raw_all=raw_all,output_token_ids=new,validation=v,input_tokens=len(a),output_tokens=len(new),reasoning_tokens=reasoning_tokens,seed=seed,seconds=time.monotonic()-t)
        target=d/(hashlib.sha256(key.encode()).hexdigest()+'.json');ck(not target.exists(),'no overwrite');save(target,rec);del x,y
        print('DONE',name,gpu,n,len(jobs),v['valid'],finish,round(rec['seconds'],2),flush=True)
        if n<=4:smoke.append({'dataset':j['dataset'],'arm':j['arm'],'valid':v['valid'],'finish':finish})
        if n==4:
            save(d/'smoke.json',dict(generated=4,results=smoke,accuracy_not_gate=True));print('SMOKE_LOCAL_DONE',name,gpu,flush=True)
            while not (OUT/name/'go.json').exists():ck(not (OUT/'STOP').exists(),'STOP');time.sleep(2)
    save(d/'complete.json',dict(completed=len(jobs)))

def score():
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU score');m=verified();jobs=rows(OUT/'jobs.jsonl');expected={(j['dataset'],j['arm'],j['question_id']):j for j in jobs};G,*_=M.deps();refs,_=G.load_references(M.DATA,'s2g_csv');gold={r['question_id']:r['correct_display_option'] for r in rows(M.LABELS) if r['variant']=='shuffle_1'};summary={}
    for name,model,mode,think in STAGES:
        rs=[load(p) for p in (OUT/name).glob('gpu*/*.json') if p.name not in ('generation.json','smoke.json','complete.json')];mp={(r['dataset'],r['arm'],r['question_id']):r for r in rs};ck(len(rs)==len(mp) and set(mp)==set(expected),'result completeness',name)
        for key,r in mp.items():ck(r['messages_sha256']==digest(expected[key]['messages'][mode]) and r['source_messages_sha256']==expected[key]['source_messages_sha256'],'prompt hash',key)
        summary[name]={}
        for ds,arm in STRATA:
            ids=m['ids'][ds];preds=[];errors=Counter();detail=[]
            for q in ids:
                r=mp.get((ds,arm,q));v=r['validation'] if r else dict(valid=False,answer=None,error='upstream_missing');a=v['answer'] if v['valid'] else '';preds.append(dict(question_id=q,status='ok' if v['valid'] else 'invalid',answer=a));detail.append(dict(question_id=q,validation=v))
                if not v['valid']:errors[str(v['error'])]+=1
            if ds=='TempoMed':metric={'ACC':sum(p['answer']==gold[p['question_id']] and p['answer']!='E' for p in preds)}
            else:
                e,dd=G.evaluate(ids,refs,preds);metric={'EM':e['EM_percent'],'F1':e['F1_percent']};save(OUT/name/f'{ds}_{arm}_details.json',dd)
            summary[name][ds+'_'+arm]={**metric,'n':100,'invalid':sum(errors.values()),'errors':dict(errors),'replayed':sum((ds,arm,q) in mp for q in ids)};save(OUT/name/f'{ds}_{arm}_predictions.json',detail)
    save(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

def execute():
    ck(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU parent');verified();ck(load(OUT/'status.json')['stage']=='prepared' and not (OUT/'STOP').exists(),'fresh prepared run required');locks=[];children=[];started=False
    try:
        for gpu in (0,1):
            p=ROOT/'artifacts/tmux/tree04_parallel_gpu_locks'/f'gpu{gpu}.lock';p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f);M.gpu_probe(gpu)
        time.sleep(5)
        for gpu in (0,1):M.gpu_probe(gpu)
        started=True
        for name,*_ in STAGES:
            print('STAGE',name,flush=True);save(OUT/'status.json',dict(stage=name));children=[]
            for gpu in (0,1):
                M.gpu_probe(gpu);env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');log=(OUT/f'{name}_gpu{gpu}.log').open('x');p=subprocess.Popen([str(PY),'-u',str(SELF),'worker','--stage',name,'--gpu',str(gpu)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);children.append((p,log))
            released=False
            while any(p.poll() is None for p,l in children):
                ck(not (OUT/'STOP').exists(),'STOP');ck(all(p.poll() in (None,0) for p,l in children),'worker failed',name)
                if not released and all((OUT/name/f'gpu{g}/smoke.json').exists() for g in (0,1)):
                    records=[r for g in (0,1) for r in load(OUT/name/f'gpu{g}/smoke.json')['results']]
                    ck(len(records)==8 and all(any(r['dataset']==ds and r['valid'] for r in records) for ds in ('TempoMed','HotpotQA')),'Smoke: no valid output in a dataset; inspect logs, no automatic retry')
                    save(OUT/name/'go.json',dict(passed=True,accuracy_not_gate=True,receipts=records));released=True;print('SMOKE_PASS',name,flush=True)
                time.sleep(2)
            ck(released and all(p.returncode==0 for p,l in children),'stage failed',name)
            for p,l in children:l.close()
            children=[];print('STAGE_DONE',name,flush=True);time.sleep(5)
        save(OUT/'status.json',dict(stage='score'));score();save(OUT/'status.json',dict(stage='completed'));print('B26_ALL=PASS',flush=True)
    except BaseException as e:
        if started:(OUT/'STOP').touch();save(OUT/'status.json',dict(stage='stopped',error=repr(e)))
        raise
    finally:
        for p,l in children:
            if p.poll() is None:p.terminate()
        for p,l in children:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            l.close()
        for f in locks:f.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','execute','worker','score']);ap.add_argument('--stage',choices=[s[0] for s in STAGES]);ap.add_argument('--gpu',type=int,choices=[0,1]);a=ap.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='execute':execute()
    elif a.mode=='score':score()
    else:worker(a.stage,a.gpu)
