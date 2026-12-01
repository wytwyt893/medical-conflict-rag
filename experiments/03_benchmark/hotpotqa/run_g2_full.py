"""GPU1-only G2 HotpotQA: frozen 2+8 gate, then full 7405 validation.

Independent orchestration; shared prompts, parsers, retrieval and pipeline are reused.
No upload, automatic API retry, fallback GPU, model change or error repair.
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(Path(__file__).parent),
               str(ROOT/'experiments/03_benchmark/common'), str(ROOT/'experiments/03_benchmark/tempomed')]
from g2_qa_adapter import OLD_RUN, ExistingIndexSession, assemble_g2_qa, verify_existing_index
from s2g_partner_service import S2gRetriever, CandidateCatalog, collection_lock, approval_template, authorize
from prepare_s2g_partner import DiskCatalog, check_bundle, render_chunk
from prepare_s2g_data import iter_examples, split_queries, raw_directory
from score_open_qa import evaluate, load_references
from medical_conflict_rag.contracts import IdentityError, LoopConfig
from medical_conflict_rag.generation import TransformersChatBackend, generation_configs
from medical_conflict_rag.adapters import build_query
from scripts.watch_gpu import read_snapshot, is_idle
import run_smoke as baseline

RUN = ROOT/'artifacts/runs/03_benchmark/hotpotqa/g2_full_gpu1_20261128_01'
DATA = ROOT/'artifacts/data/derived/hotpotqa/s2g_v1_20261123'
PIPELINE = ROOT/'experiments/03_benchmark/tempomed/frozen_shuffle.toml'
STAGES = ('smoke', 'stress', 'full')
PHYSICAL_GPU = 1


def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def read(path): return json.loads(Path(path).read_text())
def rows(path):
    if not Path(path).exists(): return []
    with Path(path).open() as f: return [json.loads(x) for x in f if x.strip()]
def fp(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return {'bytes':Path(path).stat().st_size,'sha256':h.hexdigest()}
def write(path, obj, *, update=False):
    path=Path(path)
    text=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if update:
        tmp=path.with_name(path.name+'.tmp')
        with tmp.open('w') as f: f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    else:
        with path.open('x') as f: f.write(text); f.flush(); os.fsync(f.fileno())
def append(path, row):
    with Path(path).open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def write_rows(path, values):
    with Path(path).open('x') as f:
        for r in values:f.write(json.dumps(r,ensure_ascii=False)+'\n')


def stage_ids(queries, metadata):
    """Select by type, question/context length only, never answer/supporting facts."""
    smoke=[next(q['question_id'] for q in queries if metadata[q['question_id']]['type']==t)
           for t in ('bridge','comparison')]
    stress=[]
    for t in ('bridge','comparison'):
        pool=[q['question_id'] for q in queries if metadata[q['question_id']]['type']==t and q['question_id'] not in smoke]
        long=sorted(pool,key=lambda q:(-metadata[q]['context_chars'],q))[:2]
        rest=sorted((q for q in pool if q not in long),key=lambda q:(-metadata[q]['question_chars'],q))[:2]
        stress+=long+rest
    assert len(set(smoke+stress))==10
    return {'smoke':smoke,'stress':stress,'full':[q['question_id'] for q in queries]}


def raw_validation(rawpath):
    # Existing CPU parquet environment has pyarrow; inference environment does not.
    # Keep both environments unchanged and exchange only raw JSON, no model import.
    code=('import json,sys,pyarrow.parquet as pq\n'
          'for batch in pq.ParquetFile(sys.argv[1]).iter_batches(batch_size=128):\n'
          ' for row in batch.to_pylist(): print(json.dumps(row,ensure_ascii=False))\n')
    result=subprocess.run([str(ROOT/'artifacts/envs/benchmark_audit/bin/python'),'-B','-c',code,str(rawpath)],
        check=True,capture_output=True,text=True,timeout=120)
    return [json.loads(line) for line in result.stdout.splitlines()]


def prepare(run):
    if run.exists():raise FileExistsError('Do not overwrite a prepared or historical run')
    dm=read(DATA/'manifest.json');queries=rows(DATA/'queries/validation.jsonl');labels=rows(DATA/'offline/validation_labels.jsonl')
    for rel in ['queries/validation.jsonl','offline/validation_labels.jsonl','offline/validation_official.csv','corpus.jsonl']:
        if fp(DATA/rel)!=dm['files'][rel]:raise IdentityError('Derived data hash changed: '+rel)
    rawpath=raw_directory(dm['spec'])/dm['spec']['files'][0]['path']
    if fp(rawpath)!={k:dm['spec']['files'][0][k] for k in ['bytes','sha256']}:raise IdentityError('Raw validation changed')
    raw=raw_validation(rawpath)
    if len(raw)!=7405 or len(queries)!=7405 or len({q['question_id'] for q in queries})!=7405:raise IdentityError('Not full 7405 validation')
    meta={};offline=[];answer_types=Counter();types=Counter();context_missing=0;fact_issues=[]
    for entry,q,g in zip(raw,queries,labels):
        cq,cg=split_queries(entry,'hotpotqa','validation')
        if cq!=q or cg!=g:raise IdentityError('Raw/derived question or offline label mismatch')
        if not q['question'].strip() or not g['answers']:raise IdentityError('Missing QA')
        t=entry['type'];types[t]+=1
        if t not in ['bridge','comparison']:raise IdentityError('Unknown question type')
        ctx=entry['context'];ctx=dict(zip(ctx['title'],ctx['sentences']))
        facts=[];unresolved=[]
        for title,sid in zip(g['supporting_facts']['title'],g['supporting_facts']['sent_id']):
            if title not in ctx or not 0<=sid<len(ctx[title]):
                issue={'question_id':q['question_id'],'title':title,'sentence_id':sid,
                    'available_sentences':len(ctx.get(title,[])),
                    'reason':'missing_title' if title not in ctx else 'sentence_id_out_of_range'}
                unresolved.append(issue);fact_issues.append(issue);continue
            facts.append({'title':title,'sentence_id':sid,'quote':ctx[title][sid]})
        context_missing+=sum(not s for s in ctx.values())
        meta[q['question_id']]={'type':t,'question_chars':len(q['question']),
            'context_chars':sum(len(x) for ss in ctx.values() for x in ss)}
        a=g['answers'][0];answer_types[a.lower() if a.lower() in ['yes','no'] else 'text_or_number']+=1
        offline.append({**g,'facts_with_raw_quotes':facts,'unresolved_supporting_facts':unresolved})
    ids=stage_ids(queries,meta)
    old=read(OLD_RUN/'manifest.json');bound=old['binding'];bundle=Path(bound['bundle']);bm=read(bundle/'manifest.json')
    shardcount=verify_existing_index(bound,bm)
    check_bundle(bundle,deep=False)
    if shardcount!=53 or bm['chunk_count']!=5233329:raise IdentityError('Unexpected imported corpus')
    allowed={q['query_id']:q['Question'] for q in rows(bundle/'queries.jsonl')}
    if any(allowed.get(q['question_id'])!=q['question'] for q in queries):raise IdentityError('Full queries not bound to existing collection')
    # Verify deterministic title/body wrapping against source offsets for fixed spread.
    catalog=DiskCatalog(bundle);mapping=[]
    try:
        sample=catalog.db.execute('SELECT chunk_id FROM chunks WHERE ordinal IN (0,1,100,100000,1000000,5233328)').fetchall()
        with (DATA/'corpus.jsonl').open('rb') as f:
            for key, in sample:
                record=catalog.record(key);f.seek(record['source_offset']);original=json.loads(f.read(record['source_length']))
                chunk,body_start=render_chunk(original)
                if chunk!=catalog[key] or body_start!=record['body_start']:raise IdentityError('Corpus mapping differs')
                mapping.append({'chunk_id':key,'title':original['title'],'body_start':body_start,'verified':True})
    finally:catalog.close()
    cfg=tomllib.loads(PIPELINE.read_text());budgets=generation_configs(cfg['generation'])
    assert cfg['loop']['max_turns']==4 and cfg['retrieval']['top_k']==20
    # Fingerprint all code imported by this CPU entry, plus the runtime/scoring closure.
    code={Path(__file__).resolve(),PIPELINE,ROOT/'configs/local.toml',ROOT/'configs/assets.toml'}
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path:
            p=Path(path).resolve()
            if p.is_relative_to(ROOT) and p.suffix=='.py' and 'artifacts/envs' not in str(p):code.add(p)
    for d in ['src/medical_conflict_rag','experiments/03_benchmark/tempomed/partner_rag']:
        code.update((ROOT/d).glob('*.py'))
    code.update([ROOT/'third_party/S2G-RAG-checkout/utils/evaluation.py',
                 ROOT/'third_party/S2G-RAG-checkout/evaluate_S2G-RAG.py'])
    run.mkdir(parents=True);(run/'offline').mkdir();(run/'completed').mkdir();(run/'attempts').mkdir()
    write_rows(run/'queries.jsonl',[{'question_id':q['question_id'],'question':q['question']} for q in queries])
    write(run/'question_ids.json',ids);write(run/'question_metadata.json',meta)
    write_rows(run/'offline/gold.jsonl',offline)
    write(run/'offline/supporting_fact_issues.json',fact_issues)
    write(run/'config_snapshot.json',cfg)
    request_max=sum(map(len,ids.values()))*4
    plan={'schema':'g2_hotpot_full_v1','created_at':now(),'dataset':'hotpotqa','split':'validation','full_count':7405,
        'stage_ids':ids,'binding':bound,'topk':20,'loop':cfg['loop'],'budgets':{k:asdict(v) for k,v in budgets.items()},
        'models':{k:v for k,v in tomllib.loads((ROOT/'configs/local.toml').read_text())['models'].items()
                  if k in ('qwen3_4b_instruct_2507','setr_round3_epoch1')},
        'physical_gpu':1,'cuda_visible_devices':'1','device':'cuda:0',
        'dtype':'bfloat16','attention':'sdpa','decoding':'greedy','qa_batch_size':1,'extractor_mode':'joint','lora':False,
        'max_api_requests':request_max,'max_generation_attempts':sum(map(len,ids.values()))*13,
        'per_operation_seconds':600,'api_timeout_seconds':120,'whole_run_deadline':None,
        'automatic_retry':False,'new_corpus_upload':False,'smoke_stress_any_anomaly_stops':True,
        'full_normal_invalid_policy':'persist_and_continue_without_retry','gpu_wait_hours':12,
        'full_order':'raw validation order, independent from 10 preliminary QA executions',
        'official_reproduction':False,'budget_reference':str(PIPELINE.relative_to(ROOT)),
        'source_files':{str(p.relative_to(ROOT)):fp(p) for p in sorted(code)},
        'data_files':{str(p.relative_to(ROOT)):fp(p) for p in [DATA/'manifest.json',DATA/'queries/validation.jsonl',
            DATA/'offline/validation_labels.jsonl',rawpath,OLD_RUN/'manifest.json',OLD_RUN/'status.json',OLD_RUN/'completion.json',OLD_RUN/'session/events.jsonl']},
        'prepared_files':{name:fp(run/name) for name in ['queries.jsonl','question_ids.json','question_metadata.json','offline/gold.jsonl','offline/supporting_fact_issues.json','config_snapshot.json']},
        'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    write(run/'manifest.json',plan)
    approval=approval_template(bound,bm)
    approval.update(approved=True,approved_by='user',closed=False,operations=['retrieve'],
        decision_reference='2026-11-28 user explicitly authorizes GPU1 G2 HotpotQA 7405 validation plus 2 smoke and 8 stress; passed gates automatically launch Full',
        max_api_requests=request_max,approved_query_ids=ids['full'],
        external_confirmation_policy='user_deferred_for_this_batch',user_deferred_external_confirmation=True,
        deferral_user_instruction='本次用户授权覆盖HotpotQA全量实验及必要的Smoke/压力测试；遵循项目已有外部参数延期确认机制，如实记录未核实项，不伪造确认状态。',
        physical_gpu=1,max_generation_attempts=plan['max_generation_attempts'],manifest_sha256=fp(run/'manifest.json')['sha256'])
    keys=['capacity_confirmed','english_index_settings_confirmed','embedding_revision_and_truncation_confirmed',
          'request_limits_confirmed','retention_deletion_confirmed','title_only_policy_confirmed']
    approval['deferred_external_checks']=sorted([k for k in keys if approval.get(k) is not True]+['embedding_service_revision'])
    authorize(approval,bound,bm,'retrieve')
    write(run/'approval.json',approval)
    eda={'validation':7405,'types':dict(types),'answer_types':dict(answer_types),'duplicate_ids':0,'missing_qa':0,
        'empty_context_lists':context_missing,'supporting_facts':sum(len(x['supporting_facts']['title']) for x in offline),
        'resolved_supporting_facts':sum(len(x['facts_with_raw_quotes']) for x in offline),
        'unresolved_supporting_facts':len(fact_issues),
        'all_supporting_facts_resolved_in_raw_context':not fact_issues,'raw_derived_equal':True,'imported_shards':shardcount,
        'corpus_count':bm['chunk_count'],'empty_bodies':bm['empty_body_count'],'mapping_samples':mapping,
        'raw_revision':dm['spec']['revision'],'corpus_revision':dm['spec']['corpus_source']['revision'],
        'official_s2g_commit':dm['official_s2g_commit'],'no_gold_in_runtime_queries':True}
    write(run/'eda.json',eda)
    (run/'eda.md').write_text(f'''# HotpotQA G2 Full 数据与协议\n\nValidation 7405题，Bridge {types['bridge']}，Comparison {types['comparison']}；唯一ID7405，无缺失题面/答案。原始Parquet与派生问题和标签逐题一致。答案类型：{dict(answer_types)}。支持事实{eda['supporting_facts']}条，其中{eda['resolved_supporting_facts']}条能定位到原distractor context，{len(fact_issues)}条原标注位置异常（见offline/supporting_fact_issues.json），不修造原句，对应完整事实覆盖记NA并另报可定位子集；只保存在offline目录，绝不送入检索或模型。\n\n语料为BEIR发布方fullwiki镜像5233329段，沿用原段、不重新切块；content=title+换行+body，document_id与chunk_id为原BEIR段ID，94段正文为空，保留原标题。53分片的原导入任务ID、成功回执、总数及Hash已核对；本轮仅retrieve，不重新上传。标题不等于全局文章身份，不假定Gold句与BEIR分句编号一致。\n\n2题Smoke（各类型1题）+8题串行压力测试（各类型2个长context、2个长题面），仅按原context长度/题面长度选择，不按答案、Gold句或旧错因选题。原context只用于选样长度，模型仅看到原问题与实际检索结果。压力测试不能保证触发4轮，按实际观察报告，不强迫Judge继续或改变停止策略。通过后全量仍按原7405题顺序独立执行，不抽样代替Full。\n\n角色：SetR602；原Qwen3-4B-Instruct-2507负责Joint Extractor、原Judge、开放式Reasoner。无LoRA/Llama/27B；Top20、4轮、完整Gap、BF16/SDPA/greedy/batch1；SetR16K/20K/4K，提取/Judge32K/36K/1K，回答16K/20K/1K。不加工程补跑Prompt/惩罚。最多{request_max}次retrieve、{plan['max_generation_attempts']}次生成，无API重试/并发。\n\nEM及逐题Token-F1复用固定S2G纯函数；主分母全部7405，缺失/异常计0，同时单列已完成题进度分数、类型分组、前1000冻结子集。与官方仅预测文件前1000唯一ID评分不同；当前为G2跨数据集适配，不是S2G官方模型/检索器/Top6严格复现。开放式回答不自动裁剪为短答案，解释性长答案会影响EM/F1。支持文档覆盖按原title精确匹配；支持事实覆盖另用原句在实际交付原文内的空白规范化精确子串匹配，不是官方预测sent_id的Supporting Fact F1，匹配不等于推理正确。\n\nGPU仅物理1；最多使用本批题目和预算，未核实的服务revision/限流/保留等按既有延期机制明确保留未知。总耗时先按每题1–3分钟粗估123–370小时，待测试实测更新，不以一晚为截止。运行状态及逐题文件可恢复；异常停止后不得自动重启。\n''')
    write(run/'status.json',{'state':'prepared','stage':'cpu','created_at':now(),'full_completed':0,'model_calls':0,'api_calls':0})
    print(json.dumps({'eda':eda,'api_budget':request_max,'model_budget':plan['max_generation_attempts']},ensure_ascii=False),flush=True)


def validate_plan(run):
    p=read(run/'manifest.json');a=read(run/'approval.json')
    if p['physical_gpu']!=1 or p['full_count']!=7405 or a.get('manifest_sha256')!=fp(run/'manifest.json')['sha256']:
        raise IdentityError('Wrong run/GPU/authorization identity')
    for section in ['source_files','data_files','prepared_files']:
        for name,expected in p[section].items():
            path=(run if section=='prepared_files' else ROOT)/name
            if fp(path)!=expected:raise IdentityError('Frozen file changed: '+name)
    if a.get('approved') is not True or a.get('closed') is True:raise IdentityError('Approval is closed or not granted')
    if a.get('approved_query_ids')!=p['stage_ids']['full'] or a.get('max_api_requests')!=p['max_api_requests']:
        raise IdentityError('Wrong question scope/request budget')
    if a.get('max_generation_attempts')!=p['max_generation_attempts'] or a.get('physical_gpu')!=1:
        raise IdentityError('Wrong generation scope')
    authorize(a,p['binding'],read(Path(p['binding']['bundle'])/'manifest.json'),'retrieve')
    return p,a


def load_completed(run, stage, expected):
    """Only atomic committed records count; never accept partial/truncated JSONL."""
    result=[]
    for path in sorted((run/'completed'/stage).glob('*.json')):
        c=read(path);ordinal=c['ordinal']
        if ordinal!=len(result) or ordinal>=len(expected) or c['question_id']!=expected[ordinal] or c['stage']!=stage:
            raise IdentityError('Completed results are not an exact contiguous prefix')
        for rel,identity in c['files'].items():
            dest=(run/rel).resolve()
            if not dest.is_relative_to(run.resolve()) or fp(dest)!=identity:raise IdentityError('Committed output changed')
        pred=read(run/c['prediction'])
        if pred['question_id']!=c['question_id'] or pred['stage']!=stage:raise IdentityError('Prediction/commit mismatch')
        result.append(c)
    return result


@contextmanager
def deadline(seconds):
    def expired(*_):raise TimeoutError('Operation exceeded '+str(seconds)+' seconds; no retry')
    old=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)


class BoundedBackend:
    def __init__(self, backend, current, totals, limit):self.backend,self.current,self.totals,self.limit=backend,current,totals,limit
    def __getattr__(self,key):return getattr(self.backend,key)
    def generate(self,*args,**kwargs):
        if self.totals['generation_attempts']>=self.limit:raise IdentityError('Generation budget exhausted')
        self.totals['generation_attempts']+=1
        append(self.totals['ledger'],{'event':'generation_started','number':self.totals['generation_attempts'],
            'stage':self.current['stage'],'question_id':self.current['question_id'],'role':kwargs['role'],'time':now()})
        with deadline(600):return self.backend.generate(*args,**kwargs)


def verify_trace(question, traces):
    if not traces or [t['turn'] for t in traces]!=list(range(1,len(traces)+1)) or len(traces)>4:
        raise IdentityError('Missing/noncontiguous trace')
    from medical_conflict_rag.contracts import GapItem
    for t in traces:
        if t['question_id']!=question['question_id']:raise IdentityError('Trace QID mismatch')
        expected=build_query(question['question'],tuple(GapItem(**g) for g in t['query_gap_items']),mode='full_gap_v1')
        if expected!=t['retrieval_query']:raise IdentityError('Actual original question/full Gap query differs')
        hits=t.get('retrieval_hits',[])
        if [h['rank'] for h in hits]!=list(range(1,len(hits)+1)) or len(hits)>20:raise IdentityError('Candidate rank/size')
        if len({h['candidate']['candidate_id'] for h in hits})!=len(hits):raise IdentityError('Duplicate retrieval IDs')
        for e in t.get('extracted_evidence') or []:
            candidates={h['candidate']['candidate_id']:h['candidate'] for prev in traces[:t['turn']] for h in prev.get('retrieval_hits',[])}
            c=candidates[e['candidate_id']]
            if c['text'][e['start']:e['end']]!=e['text']:raise IdentityError('Evidence span no longer matches retrieved text')


def gate_ok(pred, calls, traces):
    # Wrong QA answer is not an engineering exception and never controls this gate.
    return (pred['status']=='ok' and bool(calls) and bool(traces) and all(t.get('retrieval_hits') for t in traces)
            and all(not c.get('error_type') and (c.get('raw') or {}).get('finish_reason')=='stop' for c in calls))


def execute(run, resume=False):
    plan,approval=validate_plan(run)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1' or os.environ.get('PARTNER_RAG_BASE_URL')!=plan['binding']['base_url']:
        raise IdentityError('Must explicitly bind physical GPU1 and approved Base URL')
    prior=read(run/'status.json')
    if prior['state']!='prepared':
        grantpath=run/'resume_approval.json'
        if not resume or not grantpath.exists():raise IdentityError('Existing execution requires explicit reviewed resume grant')
        grant=read(grantpath)
        if (grant.get('approved') is not True or grant.get('manifest_sha256')!=fp(run/'manifest.json')['sha256']
            or grant.get('previous_status_sha256')!=fp(run/'status.json')['sha256']):raise IdentityError('Resume grant identity mismatch')
    known={s:load_completed(run,s,plan['stage_ids'][s]) for s in STAGES}
    if prior['state']!='prepared':
        partial=[]
        committed={str((run/c['prediction']).parent) for cs in known.values() for c in cs}
        for folder in (run/'attempts').glob('*/questions/*'):
            if str(folder) not in committed:partial.append(str(folder.relative_to(run)))
        if sorted(grant.get('reviewed_partial_directories',[]))!=sorted(partial):raise IdentityError('Unreviewed partial question; no silent retry')
    current={'stage':None,'question_id':None,'folder':None};status={'state':'waiting_gpu1','stage':'resource_check',
        'started_at':now(),'pid':os.getpid(),'physical_gpu':1,'full_completed':len(known['full'])}
    write(run/'status.json',status,update=True)
    retriever=None
    with ExitStack() as stack:
        lock=stack.enter_context((run/'run.lock').open('a+'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            # Verify weights on CPU before claiming a shared GPU; no downloads.
            local=tomllib.loads((ROOT/'configs/local.toml').read_text());assets=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
            qwen_path,setr_path,certificate,setrfiles=baseline.verify_assets(local,assets)
            append(run/'resource_checks.jsonl',{'event':'weight_identity_verified','time':now(),
                'qwen_revision':certificate['revision'],'setr_files':setrfiles})
            locks=ROOT/'artifacts/tmux/tree04_parallel_gpu_locks';locks.mkdir(parents=True,exist_ok=True)
            gpu_lock=stack.enter_context((locks/'gpu1.lock').open('a+'))
            fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            first=None;wait_start=time.monotonic()
            while True:
                snap=read_snapshot((1,))[1];append(run/'resource_checks.jsonl',{'event':'gpu1_check','time':now(),**snap})
                if first is not None and snap['uuid']!=first['uuid']:raise IdentityError('GPU1 UUID changed')
                if is_idle(snap) and first is not None and is_idle(first):break
                first=snap
                if time.monotonic()-wait_start>plan['gpu_wait_hours']*3600:raise TimeoutError('GPU1 waiting limit')
                print('[wait] GPU1',snap,flush=True);time.sleep(30)
            stack.enter_context(collection_lock(plan['binding']))
            bound=plan['binding'];session=ExistingIndexSession(Path(bound['bundle']),bound['collection'],bound['base_url'],
                bound['embedding_model_requested'],run/'request_ledger',approval=approval,execute=True,timeout=120)
            attempts=sorted((run/'attempts').glob('attempt_*'));attempt=run/'attempts'/f'attempt_{len(attempts)+1:04d}'
            attempt.mkdir();(attempt/'questions').mkdir()
            retriever=S2gRetriever(session,attempt/'retrieval',query_ids=plan['stage_ids']['full'],topk=20,
                                   max_requests=plan['max_api_requests']-session.calls)
            write(attempt/'identity.json',{'plan':fp(run/'manifest.json'),'approval':fp(run/'approval.json'),'created_at':now()})
            fresh=read_snapshot((1,))[1]
            if fresh['uuid']!=snap['uuid'] or not is_idle(fresh):raise IdentityError('GPU1 changed before model load')
            totals={'generation_attempts':sum(x['event']=='generation_started' for x in rows(run/'generation_ledger.jsonl')),
                    'ledger':run/'generation_ledger.jsonl'}
            def sink(item):
                if current['folder'] is None:raise IdentityError('Model call outside question')
                import torch
                append(current['folder']/'model_calls.jsonl',{'question_id':current['question_id'],'stage':current['stage'],
                    'time':now(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),**item})
            status.update(state='loading_models',stage='smoke');write(run/'status.json',status,update=True)
            load_start=time.monotonic()
            with deadline(1800):
                setr=TransformersChatBackend.from_local(setr_path,asset_id='setr_round3_epoch1',model_type='llama',
                    device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
                qwen=TransformersChatBackend.from_local(qwen_path,asset_id='qwen3_4b_instruct_2507',model_type='qwen3',
                    device='cuda:0',compute_dtype='bfloat16',call_sink=sink)
            import torch
            if torch.cuda.device_count()!=1:raise IdentityError('Only one visible GPU allowed')
            write(attempt/'model_loading.json',{'seconds':time.monotonic()-load_start,'physical_gpu':1,
                'visible_uuid':str(torch.cuda.get_device_properties(0).uuid),'expected_uuid':snap['uuid']})
            if str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').replace('-', '').lower()!=str(snap['uuid']).removeprefix('GPU-').replace('-', '').lower():raise IdentityError('CUDA/nvidia-smi GPU UUID mismatch')
            budget=generation_configs(read(run/'config_snapshot.json')['generation'])
            ports,pipeline=assemble_g2_qa(retriever,BoundedBackend(setr,current,totals,plan['max_generation_attempts']),
                BoundedBackend(qwen,current,totals,plan['max_generation_attempts']),budget,CandidateCatalog(retriever.chunks))
            questions={q['question_id']:q for q in rows(run/'queries.jsonl')}
            for stage in STAGES:
                for prev in STAGES[:STAGES.index(stage)]:
                    if read(run/f'{prev}_gate.json')['passed'] is not True:raise IdentityError('Previous engineering gate not passed')
                ids=plan['stage_ids'][stage];committed=known[stage]
                (run/'completed'/stage).mkdir(exist_ok=True)
                for ordinal,qid in enumerate(ids):
                    if ordinal<len(committed):continue
                    folder=attempt/'questions'/f'{stage}_{ordinal:05d}';folder.mkdir()
                    current.update(stage=stage,question_id=qid,folder=folder)
                    write(folder/'input.json',questions[qid])
                    status.update(state='running',stage=stage,current_question_id=qid,stage_completed=ordinal,
                        stage_total=len(ids),api_calls=session.calls,model_calls=totals['generation_attempts'],updated_at=now())
                    write(run/'status.json',status,update=True)
                    print(f'[begin] {stage} {ordinal+1}/{len(ids)} {qid}',flush=True)
                    torch.cuda.reset_peak_memory_stats(0)
                    retriever.begin_question(qid,questions[qid]['question']);start=time.monotonic();napi=session.calls
                    state=pipeline(qid,questions[qid]['question'],LoopConfig(**plan['loop']),ports,
                        trace_sink=lambda t:append(folder/'traces.jsonl',t))
                    traces=rows(folder/'traces.jsonl');calls=rows(folder/'model_calls.jsonl')
                    verify_trace(questions[qid],traces)
                    answer=state.final_answer
                    valid=isinstance(answer,dict) and isinstance(answer.get('answer'),str) and bool(answer['answer'].strip())
                    prediction={'question_id':qid,'stage':stage,'status':'ok' if valid else 'invalid',
                        'answer':answer['answer'] if valid else '', 'raw_answer':answer,'stop_reason':state.stop_reason,
                        'turns':len(traces),'elapsed_seconds':time.monotonic()-start,'api_requests':session.calls-napi,
                        'model_calls':len(calls),'role_calls':dict(Counter(c['role'] for c in calls)),
                        'input_tokens':sum(c.get('input_tokens',0) for c in calls),'output_tokens':sum(c.get('output_tokens',0) for c in calls),
                        'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),
                        'engineering_gate_passed':False,'created_at':now()}
                    prediction['engineering_gate_passed']=gate_ok(prediction,calls,traces)
                    write(folder/'prediction.json',prediction)
                    commit={'question_id':qid,'stage':stage,'ordinal':ordinal,'prediction':str((folder/'prediction.json').relative_to(run)),
                        'files':{str(p.relative_to(run)):fp(p) for p in sorted(folder.iterdir()) if p.is_file()}}
                    write(run/'completed'/stage/f'{ordinal:05d}.json',commit);committed.append(commit)
                    if stage=='full':status['full_completed']=len(committed)
                    status.update(stage_completed=len(committed),api_calls=session.calls,model_calls=totals['generation_attempts'],updated_at=now())
                    write(run/'status.json',status,update=True)
                    print(f'[done] {stage} {ordinal+1}/{len(ids)} stop={state.stop_reason} turns={len(traces)} '
                        f'seconds={prediction["elapsed_seconds"]:.2f} api={session.calls} gen={totals["generation_attempts"]}',flush=True)
                    if stage!='full' and not prediction['engineering_gate_passed']:
                        raise RuntimeError('Smoke/stress engineering anomaly; preserve and stop before Full')
                    if stage=='full' and len(committed)%50==0:offline_score_subprocess(run)
                if stage!='full':
                    allpred=[read(run/c['prediction']) for c in committed]
                    passed=all(p['engineering_gate_passed'] for p in allpred) and len(allpred)==len(ids)
                    if not (run/f'{stage}_gate.json').exists():
                        write(run/f'{stage}_gate.json',{'passed':passed,'questions':len(allpred),
                            'observed_four_turn_questions':sum(p['turns']==4 for p in allpred),
                            'observed_multi_turn_questions':sum(p['turns']>1 for p in allpred),
                            'mean_question_seconds':mean(p['elapsed_seconds'] for p in allpred),'completed_at':now()})
                    if not passed:raise RuntimeError('Engineering gate did not pass')
                offline_score_subprocess(run)
                print('[stage completed]',stage,flush=True)
            status.update(state='completed',stage='full',full_completed=7405,finished_at=now())
        except BaseException as error:
            status.update(state='failed',failed_stage=current['stage'] or status.get('stage'),error_type=type(error).__name__,
                error=str(error),failed_question_id=current['question_id'],finished_at=now())
            write(run/f'failure_{len(list(run.glob("failure_*.json")))+1:04d}.json',status)
            raise
        finally:
            if retriever is not None:retriever.close()
            write(run/'status.json',status,update=True)
            approval.update(approved=False,closed=True,closed_at=now(),close_reason=status['state'])
            write(run/'approval.json',approval,update=True)
            # CPU score can still report partial evidence without pretending it is full.
            offline_score_subprocess(run,strict=False)


def offline_score_subprocess(run,strict=True):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    p=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--score','--run',str(run)],
        cwd=ROOT,env=env,timeout=300,check=False)
    if strict and p.returncode:raise RuntimeError('Offline scoring failed; stop without changing predictions')


def norm(s):return ' '.join(s.split())
def evidence_coverage(gold, traces):
    """Literal delivery diagnostic, not native supporting-fact precision/F1."""
    documents={};extracted={}
    for t in traces:
        for h in t.get('retrieval_hits',[]):
            c=h['candidate'];title=c['structure_refs']['title'];body=c['text'][c['structure_refs']['body_start']:]
            documents.setdefault(title,[]).append(norm(body))
        for e in t.get('extracted_evidence') or []:
            title=e['source']['section_path'][0] if e['source']['section_path'] else ''
            extracted.setdefault(title,[]).append(norm(e['text']))
    facts=gold['facts_with_raw_quotes'];unresolved=gold.get('unresolved_supporting_facts',[])
    titles=set(gold.get('supporting_facts',{}).get('title',[f['title'] for f in facts]))
    return {'support_documents':len(titles),'retrieved_support_documents':len(titles & documents.keys()),
        'support_facts':len(facts)+len(unresolved),'resolvable_support_facts':len(facts),'unresolved_support_facts':len(unresolved),
        'retrieved_literal_facts':sum(any(norm(f['quote']) in s for s in documents.get(f['title'],[])) for f in facts),
        'extracted_literal_facts':sum(any(norm(f['quote']) in s for s in extracted.get(f['title'],[])) for f in facts)}


def score(run):
    plan=read(run/'manifest.json');gold={g['question_id']:g for g in rows(run/'offline/gold.jsonl')}
    if fp(run/'offline/gold.jsonl')!=plan['prepared_files']['offline/gold.jsonl']:raise IdentityError('Offline Gold changed')
    refs,_=load_references(DATA,'s2g_csv');summary={};errors=[]
    for stage in STAGES:
        commits=load_completed(run,stage,plan['stage_ids'][stage]);preds=[];coverage=[]
        for c in commits:
            p=read(run/c['prediction']);preds.append(p)
            coverage.append(evidence_coverage(gold[p['question_id']],rows((run/c['prediction']).parent/'traces.jsonl')))
        ids=[p['question_id'] for p in preds]
        if not preds:
            summary[stage]={'completed':0,'expected':len(plan['stage_ids'][stage]),'EM':None,'Token_F1':None};continue
        em,details=evaluate(ids,refs,[{k:p[k] for k in ['question_id','status','answer']} for p in preds])
        detail_by={x['question_id']:x for x in details}
        types={}
        for t in ['bridge','comparison']:
            subset=[p for p in preds if gold[p['question_id']]['question_type']==t]
            if subset:
                metrics,_=evaluate([p['question_id'] for p in subset],refs,[{k:p[k] for k in ['question_id','status','answer']} for p in subset])
                types[t]={'completed':len(subset),'EM':metrics['EM_percent'],'Token_F1':metrics['F1_percent']}
        sec=mean(p['elapsed_seconds'] for p in preds)
        n=len(preds);expected=len(plan['stage_ids'][stage]);cov=dict(Counter())
        for row in coverage:
            for k,v in row.items():cov[k]=cov.get(k,0)+v
        failure=Counter(p['stop_reason'] for p in preds if p['status']!='ok')
        summary[stage]={'completed':n,'expected':expected,'scope':'complete' if n==expected else 'completed_subset_not_final',
            'EM':em['EM_percent'],'Token_F1':em['F1_percent'],'full_denominator_partial_EM':em['EM_percent']*n/expected,
            'full_denominator_partial_Token_F1':em['F1_percent']*n/expected,'types':types,'valid':sum(p['status']=='ok' for p in preds),
            'mean_turns':mean(p['turns'] for p in preds),'turn_distribution':dict(Counter(p['turns'] for p in preds)),
            'stop_distribution':dict(Counter(p['stop_reason'] for p in preds)),
            'mean_seconds':sec,'estimated_remaining_seconds':sec*(expected-n),'api_requests':sum(p['api_requests'] for p in preds),
            'model_calls':sum(p['model_calls'] for p in preds),'input_tokens':sum(p['input_tokens'] for p in preds),
            'output_tokens':sum(p['output_tokens'] for p in preds),'peak_allocated_GiB':max(p['peak_allocated_bytes'] for p in preds)/2**30,
            'peak_reserved_GiB':max(p['peak_reserved_bytes'] for p in preds)/2**30,'coverage_counts':cov,
            'support_document_coverage':cov['retrieved_support_documents']/cov['support_documents'] if cov['support_documents'] else None,
            'literal_retrieved_fact_coverage':cov['retrieved_literal_facts']/cov['support_facts'] if cov['support_facts'] and not cov['unresolved_support_facts'] else None,
            'literal_extracted_fact_coverage':cov['extracted_literal_facts']/cov['support_facts'] if cov['support_facts'] and not cov['unresolved_support_facts'] else None,
            'resolvable_subset_retrieved_fact_coverage':cov['retrieved_literal_facts']/cov['resolvable_support_facts'] if cov['resolvable_support_facts'] else None,
            'resolvable_subset_extracted_fact_coverage':cov['extracted_literal_facts']/cov['resolvable_support_facts'] if cov['resolvable_support_facts'] else None,
            'top_engineering_failures':failure.most_common(3),'semantic_failure_cause':'UNVERIFIED; no automatic LLM diagnosis'}
        for p,co in zip(preds,coverage):
            if detail_by[p['question_id']]['EM']!=1:
                errors.append({'stage':stage,'question_id':p['question_id'],'prediction':p['answer'],
                    'gold_offline':refs[p['question_id']],'stop_reason':p['stop_reason'],'turns':p['turns'],
                    'EM':detail_by[p['question_id']]['EM'],'Token_F1':detail_by[p['question_id']]['F1'],'coverage':co})
        if stage=='full':
            fixed=plan['stage_ids']['full'][:1000]
            subset=[p for p in preds if p['question_id'] in set(fixed)]
            first,_=evaluate(fixed,refs,[{k:p[k] for k in ['question_id','status','answer']} for p in subset])
            summary[stage]['frozen_first1000']={'completed':len(subset),'expected':1000,
                'EM':first['EM_percent'],'Token_F1':first['F1_percent'],
                'scope':'complete' if len(subset)==1000 else 'incomplete_missing_zero_not_final'}
            if n==expected and not (run/'predictions.jsonl').exists():write_rows(run/'predictions.jsonl',preds)
    write(run/'metrics.json',{'computed_at':now(),'policy':'s2g_csv','stages':summary,'gpu_used_for_scoring':False},update=True)
    write(run/'offline/error_analysis.json',errors,update=True)
    lines=['# G2 HotpotQA阶段报告','', '|阶段|已完成/总数|EM|Token-F1|平均轮数|单题秒|API请求|峰值allocated GiB|',
           '|---|---|---|---|---|---|---|---|']
    for s,v in summary.items():
        lines.append('|'+ '|'.join(map(str,[s,f"{v['completed']}/{v['expected']}",v.get('EM'),v.get('Token_F1'),v.get('mean_turns'),v.get('mean_seconds'),v.get('api_requests'),v.get('peak_allocated_GiB')]))+'|')
    lines+=['','EM/F1为已完成部分，未完成不当全量成绩；metrics另保留固定全分母下的进度值。',
            'Gold只由本CPU评分进程读取。覆盖为标题/原句字面交付诊断，不是官方Supporting Fact F1。',
            '阶段失败时不自动修复/重启；仅记录实际发生的错误，不凑出三个不存在的原因。',
            '主配置是G2受控跨数据集评测，不是官方S2G严格复现。']
    (run/'stage_report.md').write_text('\n'.join(lines)+'\n')
    print('[CPU score]',{s:(v['completed'],v.get('EM'),v.get('Token_F1')) for s,v in summary.items()},flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN)
    mode=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','check','execute','score']:mode.add_argument('--'+name,action='store_true')
    p.add_argument('--resume',action='store_true');args=p.parse_args();run=args.run.resolve()
    if not run.is_relative_to(ROOT/'artifacts/runs/03_benchmark/hotpotqa'):raise ValueError('Independent HotpotQA run required')
    if args.prepare:prepare(run)
    elif args.check:
        plan,_=validate_plan(run);print('CPU CHECK PASS',len(plan['stage_ids']['full']),plan['max_api_requests'])
    elif args.execute:execute(run,args.resume)
    else:score(run)


if __name__=='__main__':main()
