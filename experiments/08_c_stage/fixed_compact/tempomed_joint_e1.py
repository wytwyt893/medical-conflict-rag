"""Independent live TempoMed arm. Two idle cards, structured annotation before the original Judge."""
import sys,os,json,time,signal,tomllib,subprocess,fcntl,traceback
from dataclasses import asdict
from pathlib import Path
from contextlib import ExitStack
from collections import Counter
import matched_five as five
from partner_probe import retriever, CONF
import run_online_pipeline as live
import importlib.util
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.contracts import RawOutput, OutputFormatError, IdentityError
q=five.q
EXT='4B'
SHARD=os.environ.get('MCR_SHARD','smoke')
assert SHARD in ('smoke','gpu0','gpu1')

E1_PATH=q.ROOT/'experiments/06_extractor_audit/e1_live/run.py'
E1_PROMPT=q.ROOT/'artifacts/runs/03_benchmark/tempomed/e1_live_first_round_fixed_20261203_01/e1_system_map.json'

spec=importlib.util.spec_from_file_location('historical_e1',E1_PATH)
E1=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=E1
spec.loader.exec_module(E1)

def select_shard(qs):
    if SHARD=='smoke':
        return [x for x in qs if x.question_id==TARGET]
    return qs[int(SHARD[-1])::2]

TOTAL={'smoke':1,'gpu0':361,'gpu1':360}[SHARD]
TARGET='tempomed:74b6f2246dd44df0612e3e1b24d56f6837d6428c:idx:1:view:shuffle_1'
ROOT_OUT=q.ROOT/'artifacts/runs/03_benchmark/tempomed/partner_setr_e1_4b_judge4_reason8_20261209_01'
OUT=ROOT_OUT/SHARD
def status(stage,**kw):q.save(OUT/'status.json',dict(stage=stage,updated=time.time(),**kw))
def versions():
    return {str(p):q.sha(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py')) if p.name in ['structure.py','partner_probe.py','tempomed_live.py','tempomed_joint_e1.py','matched_five.py']}
def prepare():
    cfg,qs,_,_,inputs=live.prepare(CONF)
    data=q.ROOT/'artifacts/data/exports/partner_rag/tempomed/v2/windows/full/queries.jsonl'
    assert len(qs)==len(set(x.question_id for x in qs))==721
    qs=select_shard(qs)
    assert len(qs)==TOTAL
    q.save(OUT/'manifest.json',dict(questions=[x.question_id for x in qs],cfg=cfg,models={k:{f:five.SPECS[k][f] for f in ['path','repo','revision']} for k in ['4B','8B']},inputs=inputs,code=versions(),
        setr='checkpoint-602',retrieval_approval=q.sha(five.OUT/'partner_batch.json'),extractor_variant=EXT,
        extractor_protocol='historical E1Backend',
        e1_code_sha256=q.sha(E1_PATH),
        e1_prompt_sha256=q.sha(E1_PROMPT),
        structured_claim=False,
        structured_relation=False,
        max_calls_retrieve=TOTAL*4,
        sources='question and selected source sentences only',smoke='independent engineering smoke; no prediction reuse in full evaluation',repair='historical E1: at most two attempts per chunk; no extra retries',reference='C1 on original frozen 206 states; new TempoMed live arm has no paired live C1 score'))
    status('TempoMed CPU 预检通过',done=0,total=TOTAL)
def resource_wait():
    from run import gpu_snapshots,idle
    since=None
    while True:
        snaps=sorted(gpu_snapshots(),key=lambda s:s['index'])
        if len(snaps)==2 and all(idle(s,q.BASE['gpu']) for s in snaps):
            if since is None:since=time.monotonic()
            if time.monotonic()-since>=300:
                stack=ExitStack()
                try:
                    for s in snaps:
                        p=q.ROOT/q.BASE['gpu']['lock_directory']/f"gpu{s['index']}.lock"
                        lk=stack.enter_context(p.open('a+'));fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);os.set_inheritable(lk.fileno(),True)
                    current=sorted(gpu_snapshots(),key=lambda s:s['index'])
                    if all(x['uuid']==y['uuid'] and idle(y,q.BASE['gpu']) for x,y in zip(snaps,current)):
                        return stack,snaps
                except BlockingIOError:pass
                stack.close();since=None
        else:since=None
        status('等待两张空卡：27B 独占一卡，SetR、Judge 和 Reasoner 共用另一卡',done=0,total=TOTAL,idle_seconds=int(time.monotonic()-since) if since else 0)
        time.sleep(30)
class Model:
    model_weights_loaded=True
    def __init__(self,path,device,name,sink):
        import torch,transformers
        self.torch=torch;self.name=name;self.device=device;self.sink=sink
        self.tokenizer=transformers.AutoTokenizer.from_pretrained(path,local_files_only=True)
        cfg=transformers.AutoConfig.from_pretrained(path,local_files_only=True)
        self.model=getattr(transformers,cfg.architectures[0]).from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':device}).eval()
        self.context=getattr(cfg,'text_config',cfg).max_position_embeddings
    def generate(self,messages,*,role,config):
        q.save(OUT/'activity.json',dict(role=role,started=time.time()))
        t=self.torch; tok=self.tokenizer;start=time.monotonic()
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        row=dict(role=role,model=self.name,device=self.device,messages=messages,input_tokens=len(ids),config=asdict(config))
        try:
            if len(ids)>config.input_limit or len(ids)+config.max_new_tokens>min(self.context,config.context_limit):
                raise OutputFormatError('Input exceeds explicit token budget; no truncation')
            inp=t.tensor([ids],device=self.device)
            eos=self.model.generation_config.eos_token_id
            stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
            stops.discard(None)
            if '<|eot_id|>' in tok.get_vocab():stops.add(tok.convert_tokens_to_ids('<|eot_id|>'))
            signal.alarm(600)
            try:
                with t.inference_mode():
                    out=self.model.generate(input_ids=inp,attention_mask=t.ones_like(inp),max_new_tokens=config.max_new_tokens,do_sample=False,num_beams=1,use_cache=True,eos_token_id=sorted(stops),pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            finally:signal.alarm(0)
            new=out[0,len(ids):].tolist();raw=RawOutput(tok.decode(new,skip_special_tokens=True),'stop' if new and new[-1] in stops else 'length')
            row.update(raw=asdict(raw),output_tokens=len(new),peak_gib=t.cuda.max_memory_allocated(self.device)/2**30)
            return raw
        except Exception as e:
            row['error']=repr(e);raise
        finally:row['seconds']=time.monotonic()-start;self.sink(row)
class Router:
    model_weights_loaded=True

    def __init__(self,models):
        self.models=models

    def generate(self,messages,*,role,config):
        assert role in ('extractor','judge','reasoner'), role
        return self.models[role].generate(
            messages,role=role,config=config)

def worker(uuids):
    import torch
    from run import gpu_snapshots,idle
    checked=[s for s in gpu_snapshots() if s['uuid'] in uuids]
    assert len(checked)==1 and all(idle(s,q.BASE['gpu']) and s['uuid']==u for s,u in zip(checked,uuids))
    assert torch.cuda.device_count()==1 and all(str(torch.cuda.get_device_properties(i).uuid).lower().removeprefix('gpu-')==u.lower().removeprefix('gpu-') for i,u in enumerate(uuids))
    def timeout(*args):raise TimeoutError('model call timeout 600 seconds')
    signal.signal(signal.SIGALRM,timeout)
    manifest=q.load(OUT/'manifest.json'); assert manifest['code']==versions() and manifest['retrieval_approval']==q.sha(five.OUT/'partner_batch.json')
    cfg,qs,corp,cat,inputs=live.prepare(CONF)
    qs=select_shard(qs)
    assert len(qs)==TOTAL
    assert manifest['inputs']==inputs and [x.question_id for x in qs]==manifest['questions']
    if (OUT/'model_calls.jsonl').exists() or (OUT/'samples').exists():raise RuntimeError('Existing attempt requires reviewed resume; refusing to repeat')
    local=tomllib.loads((q.ROOT/'configs/local.toml').read_text());assets=tomllib.loads((q.ROOT/'configs/assets.toml').read_text())['models']
    qwen,setr,_,_=live.BASE.verify_assets(local,assets)
    assert setr.name=='checkpoint-602' and qwen.resolve()==Path(five.SPECS['4B']['path']).resolve()
    for m in ['8B']:
        sp=five.SPECS[m]
        for n,st in sp['file_stats'].items():
            p=Path(sp['path'])/n;s=p.stat()
            if [s.st_size,s.st_mtime_ns,s.st_ino]!=st and q.sha(p)!=sp['files_sha256'][n]:raise RuntimeError(f'Model identity changed {m}/{n}')
    rt=retriever(OUT/'retrieval',TOTAL*4); assert rt.transport.request('GET','/healthz')['ready'] is True
    current={'qid':None};budget=live.generation_configs(cfg['generation']);roles_seen=Counter()
    def emit(kind,data):q.lines(OUT/(kind+'.jsonl'),dict(question_id=current['qid'],record=data))
    def sink(row):roles_seen[row['role']]+=1;emit('model_calls',row)
    models={}
    for role,path,device in [('setr',setr,0),('judge',qwen,0),('reasoner',five.SPECS['8B']['path'],0)]:
        status('加载 '+role,done=0,total=TOTAL,model=str(path));models[role]=Model(str(path),'cuda:'+str(device),str(path),sink)
        print('LOADED',role,
              'allocated_GiB=',round(torch.cuda.memory_allocated(0)/2**30,3),
              'reserved_GiB=',round(torch.cuda.memory_reserved(0)/2**30,3),
              flush=True)
    models['extractor']=models['judge']
    router=Router(models)

    e1_current={'question_id':None,'turn':0}
    systems=E1.load(E1_PROMPT)

    from medical_conflict_rag.model_ports import EXTRACTOR_SYSTEM_PROMPT
    assert EXTRACTOR_SYSTEM_PROMPT in systems
    assert manifest['e1_code_sha256']==q.sha(E1_PATH)
    assert manifest['e1_prompt_sha256']==q.sha(E1_PROMPT)

    e1=E1.E1Backend(
        router,systems,e1_current,
        lambda r:emit('extractor_chunks',r))
    roles=live.BASE.task.McqRoles(e1,{k:budget[k] for k in ['extractor','judge','reasoner']},citation_id_mode='call_local',document_order_mode='per_turn')
    ports=live.wrap_ports(live.online.OnlinePartnerPorts(rt,live.SetRSelector(models['setr'],budget['setr']),roles),corp,cat)
    original_retrieve=ports.retrieve

    def tracked_retrieve(query,turn):
        e1_current['turn']=turn
        return original_retrieve(query,turn)

    ports.retrieve=tracked_retrieve
    results=[]
    for j,x in enumerate(qs,1):
        current['qid']=x.question_id;e1_current.clear();e1_current.update(question_id=x.question_id,turn=0);rt.begin_question(x.question_id,x.question);before=roles_seen.copy()
        status('TempoMed 首题完整链路 Smoke' if SHARD=='smoke' else 'TempoMed 全量问答',sample=j,done=j-1,total=TOTAL,qid=x.question_id)
        started=time.monotonic()
        try:
            state=live.gap.ADAPTER.run_gap_pipeline(x.question_id,x.question,live.LoopConfig(**cfg['loop']),ports,trace_sink=lambda t:emit('traces',t))
            row=dict(question_id=x.question_id,answer=state.final_answer,stop_reason=state.stop_reason,turns=len(state.traces),calls=dict(roles_seen-before))
        except OutputFormatError as err:
            row=dict(question_id=x.question_id,answer=None,stop_reason='invalid_format_or_budget',error=str(err),calls=dict(roles_seen-before))
        row['elapsed_seconds']=time.monotonic()-started
        q.save(OUT/'samples'/f'{j:04}.json',row);results.append(row)
        if (OUT/'STOP').exists(): raise RuntimeError('STOP requested')
        if SHARD=='smoke' and j==1 and (not row['answer'] or not all(row['calls'].get(k) for k in ['setr','extractor','judge','reasoner'])):
            raise RuntimeError('Initial QA smoke did not pass; inspect original outputs')
    print('PEAK_ALLOCATED_GiB',torch.cuda.max_memory_allocated(0)/2**30,flush=True)
    print('PEAK_RESERVED_GiB',torch.cuda.max_memory_reserved(0)/2**30,flush=True)
    labels=[r for r in live.read_rows(q.ROOT/cfg['evaluation_labels']) if r['question_id'] in set(manifest['questions'])]
    q.save(OUT/'score.json',live.BASE.task.score_rows(labels,results));status('TempoMed 完成',done=len(results),total=TOTAL)
def launch():
    assert (five.OUT/'connectivity_verified.json').exists()
    if (OUT/'attempt_started.json').exists():raise RuntimeError('Already launched')
    q.save(OUT/'attempt_started.json',dict(pid=os.getpid(),time=time.time()))
    stack,snaps=resource_wait()
    with stack:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(str(s['index']) for s in snaps),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2')
        subprocess.run([five.SPECS['27B']['python'],'-Bu',__file__,'worker',*[s['uuid'] for s in snaps]],env=env,check=True)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':worker(sys.argv[2:])
    elif sys.argv[1]=='run':
        try:raise RuntimeError('Use single-GPU smoke worker launcher')
        except Exception as e:
            status('暂停，待检查',error=repr(e),done=len(list((OUT/'samples').glob('*.json'))),total=TOTAL);raise
