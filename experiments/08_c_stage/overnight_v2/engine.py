"""One process per GPU stage. Every generated response is independently committed."""
from design import *
import os,time,signal,hashlib,datetime,itertools,collections,fcntl
from protocol import check_judge
from run import gpu_snapshots,idle
from deploy import MODEL,REV
BASE=load(OLD/'config.json')
A3=load(ROOT/'artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/qwen_a3b_deployment.json')
MODELS={k:BASE['models'][k] for k in ['4B','8B']}
MODELS.update({'30B':dict(path=A3['path'],revision=A3['revision'],repo=A3['repo']),
               '35B':dict(path=str(MODEL),revision=REV,repo='Qwen/Qwen3.5-35B-A3B')})
ROWS=readl(OLD/'runtime_inputs.jsonl');EV=readl(OLD/'evidence_tasks.jsonl');LINK=load(OLD/'state_evidence_links.json')
def log(event,**kw):
    row=dict(time=datetime.datetime.now().astimezone().isoformat(),event=event,**kw)
    print(json.dumps(row,ensure_ascii=False),flush=True)
def lines(p,r):
    with p.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def cp(model,v,e):return RUN/'claims'/model/v/(e+'.json')
def get_claims(model,v,row,gate):
    cs=[]
    for k in LINK[row['state_id']]:
        p=cp(model,v,k);a=load(p)['validation'];cs.extend(accepted(a,gate))
    return cs
class Engine:
 def __init__(self,m,i,uuid):
    self.m=m;self.i=i;self.uuid=uuid;self.model=None
 def start(self):
    import torch,transformers
    self.torch=torch;spec=MODELS[self.m];p=spec['path']
    self.tok=transformers.AutoTokenizer.from_pretrained(p,local_files_only=True)
    cfg=transformers.AutoConfig.from_pretrained(p,local_files_only=True)
    s=next(s for s in gpu_snapshots() if s['index']==self.i)
    if s['uuid']!=self.uuid or not idle(s,BASE['gpu']):raise RuntimeError('Changed GPU occupancy before load')
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==self.uuid.lower().removeprefix('gpu-')
    self.model=getattr(transformers,cfg.architectures[0]).from_pretrained(p,local_files_only=True,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    self.ctx=getattr(cfg,'text_config',cfg).max_position_embeddings
    log('model_loaded',model=self.m,architecture=cfg.architectures[0],parameters=sum(p.numel() for p in self.model.parameters()),native_context=self.ctx,torch=torch.__version__,transformers=transformers.__version__,gpu=self.i)
 def call(self,path,messages,kind,validator):
    budget=BASE['judge' if kind=='judge' else 'semantic'];h=digest(dict(model=MODELS[self.m]['revision'],messages=messages,budget=budget,gen=BASE['generation']))
    if path.exists():
        r=load(path);assert r['identity']==h and digest(r['raw'])==r['raw_sha256'];return r
    cache=RUN/'cache'/self.m/(h+'.json')
    if cache.exists():
        r=load(cache);assert r['identity']==h and digest(r['raw'])==r['raw_sha256'];save(path,dict(r,reused=True));return load(path)
    if self.model is None:self.start()
    tok=self.tok;t=self.torch
    ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
    n=len(ids); nt=0;sec=0;peak=0
    if n>budget['input_limit'] or n+budget['max_new_tokens']>min(self.ctx,budget['context_limit']):
        raw=dict(text='',finish_reason='input_over_budget')
    else:
        inp=t.tensor([ids],device='cuda:0');t.cuda.reset_peak_memory_stats();t.cuda.synchronize();start=time.monotonic()
        signal.alarm(600)
        try:
            with t.inference_mode():
                out=self.model.generate(input_ids=inp,attention_mask=t.ones_like(inp),max_new_tokens=budget['max_new_tokens'],do_sample=False,num_beams=1,use_cache=True,pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            t.cuda.synchronize()
        finally:signal.alarm(0)
        sec=time.monotonic()-start;new=out[0,n:].tolist();nt=len(new);eos=self.model.generation_config.eos_token_id
        raw=dict(text=tok.decode(new,skip_special_tokens=True),finish_reason='stop' if new and new[-1] in (eos if isinstance(eos,list) else [eos]) else 'length')
        peak=t.cuda.max_memory_allocated()/2**30
    val=validator(raw)
    r=dict(identity=h,raw=raw,raw_sha256=digest(raw),messages=messages,validation=val,input_tokens=n,output_tokens=nt,seconds=sec,peak_GiB=peak,model=self.m,revision=MODELS[self.m]['revision'],budget=budget,reused=False)
    save(cache,r);save(path,r);return r
def runstage(stage,m,vs,gate,rel,i,uuid):
    eng=Engine(m,i,uuid);bad=0;sem_model=os.environ.get('C_SEM_MODEL',m)
    def timeout(*_):raise TimeoutError('Single call exceeded 600 seconds')
    signal.signal(signal.SIGALRM,timeout)
    for tag in vs.split(','):
        v=tag.split('-enum')[0]
        extra=load(RUN/'enum_plan.json')['enums'] if tag.endswith('-enum') else None
        if stage=='extract':
            for j,e in enumerate(EV,1):
                p=cp(m,tag,e['task_id']);messages=extraction(e,v,extra);r=eng.call(p,messages,'semantic',lambda raw:assess(raw,e,v,extra))
                bad+=not r['validation']['strict']
                if j==2:
                    assert r['messages']==messages and r['raw_sha256']==digest(r['raw'])
                    log('smoke_io_verified',model=m,arm=tag,records=2,data_flow=True)
                log('progress',stage=stage,model=m,arm=tag,done=j,total=len(EV),failures=bad,gpu=i,peak_GiB=r['peak_GiB'])
        else:
            for j,row in enumerate(ROWS,1):
                sid=row['state_id'];cs=get_claims(sem_model,tag,row,gate);relations=[]
                if rel:
                    for left,right in itertools.combinations(cs,2):
                        if left['evidence_id']==right['evidence_id']:continue
                        visible=[e for e in row['input']['CONTEXT'] if e['evidence_id'] in (left['evidence_id'],right['evidence_id'])]
                        pair=[left['claim_id'],right['claim_id']];p=RUN/'pairs'/sem_model/tag/digest([sid,pair]);messages=pair_messages(left,right,visible)
                        if stage=='pair':
                            def validate(raw):
                                try:
                                    x=strict_json(RawOutput(**raw));errors=schema_errors(x,pair_schema())
                                    if x.get('claim_pair')!=pair:errors.append('pair_id_mismatch')
                                    return dict(valid=not errors,parsed=None if errors else x,errors=errors)
                                except ValueError as exc:return dict(valid=False,parsed=None,errors=[str(exc)])
                            rr=eng.call(p,messages,'pair',validate)
                        else:rr=load(p)
                        if rr['validation']['valid']:relations.append(rr['validation']['parsed'])
                        elif stage=='pair':bad+=1
                if stage=='judge':
                    arm=f'{sem_model}_{tag}_{gate}_'+('pair' if rel else 'single')
                    p=RUN/'judge'/arm/(digest(sid)+'.json');r=eng.call(p,judge(row,cs,relations if rel else None),'judge',check_judge)
                    bad+=not r['validation']['valid']
                log('progress',stage=stage,model=m,semantic_model=sem_model,arm=tag,gate=gate,relations=rel,done=j,total=len(ROWS),failures=bad,gpu=i)
if __name__=='__main__':
    stage,m,vs,gate,rel,i,uuid=sys.argv[1:];runstage(stage,m,vs,gate,rel=='1',int(i),uuid)
