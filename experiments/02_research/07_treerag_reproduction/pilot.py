#!/usr/bin/env python3
"""三章节组Tree小库；默认CPU准备，真实运行必须绑定独立批准。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import import_module
import json
import os
from pathlib import Path
import signal
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
T = import_module('experiments.02_research.07_treerag_reproduction.tree_index')
R = import_module('experiments.02_research.07_treerag_reproduction.retrieve')
from medical_conflict_rag.adapters import strict_json, build_query, build_setr_messages
from medical_conflict_rag.contracts import IdentityError, OutputFormatError
from medical_conflict_rag.data import CorpusItem, fingerprint, read_rows
from medical_conflict_rag.generation import GenerationConfig

HERE = Path(__file__).resolve().parent


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def path(value):
    result = (ROOT/value).resolve()
    if not result.is_relative_to(ROOT):
        raise IdentityError('Pilot paths must remain in this project')
    return result


def config(config_path):
    cfg = tomllib.loads(config_path.read_text())
    if cfg['execution'] != dict(gpu_execution_approved=False, api_execution_approved=False,
            training=False, full_qa=False, automatic_retry=False):
        raise PermissionError('Use the per-run approval file; CPU config does not grant execution')
    if (cfg['expected_groups'], cfg['expected_chunks'], cfg['question_count'],
        cfg['max_generation_calls'], cfg['initial_top_k'], cfg['final_top_k'], cfg['max_expanded']) != (3,56,5,8,20,20,56):
        raise IdentityError('Small-library scope changed; prepare and review separately')
    if cfg.get('grouping_protocol', 'positions_v1') not in {'positions_v1', 'boundaries_v1'}:
        raise IdentityError('Unknown explicit grouping output protocol')
    return cfg


def model_path(key):
    value = tomllib.loads((ROOT/'configs/local.toml').read_text())['models'].get(key)
    if not value and key=='bge_reranker_v2_m3':
        value=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models'][key]['planned_directory']
    if not value:
        raise FileNotFoundError('Missing local model registration: '+key)
    return (ROOT/value).resolve()


def prepare_reranker(*, download=False):
    """默认只列计划；显式批准后才可下载固定公开资产，无模型加载。"""
    import fcntl
    import urllib.request
    check=import_module('scripts.download_public_models').identity
    asset=json.loads((HERE/'reranker_asset.json').read_text())
    directory=model_path('bge_reranker_v2_m3')
    if not directory.is_relative_to(ROOT/'artifacts/models'):
        raise IdentityError('New model must be stored in project artifacts/models')
    if not download:
        print('Reranker pending download:',asset['model_id'],asset['revision'],
              sum(e['bytes'] for e in asset['files']),'bytes;',directory)
        return
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checked=[]
        for entry in asset['files']:
            local=directory/entry['path']
            if local.name!=entry['path']:raise IdentityError('Unexpected model filename')
            if not local.exists():
                partial=local.with_suffix(local.suffix+'.partial')
                url=f"https://huggingface.co/{asset['model_id']}/resolve/{asset['revision']}/{entry['path']}"
                print('Downloading official pinned file:',entry['path'],flush=True)
                with partial.open('xb') as output:
                    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'medical-conflict-rag/1.0'}),timeout=60) as response:
                        if response.status!=200:raise OSError('Unexpected asset download status')
                        n=0;last=time.monotonic()
                        while block:=response.read(4*1024*1024):
                            output.write(block);n+=len(block)
                            if n>entry['bytes']:raise IdentityError('Download exceeds official file size')
                            if time.monotonic()-last>15:
                                print('Asset download bytes:',n,flush=True);last=time.monotonic()
                check(partial,entry);partial.rename(local)
            checked.append(dict(path=entry['path'],**check(local,entry)))
        write_json(directory/'DOWNLOAD.json',dict(model_id=asset['model_id'],revision=asset['revision'],
            files=checked,model_weights_loaded=False,gpu_used=False))
        print('Official reranker files verified; no model loaded.',flush=True)


def record(file):
    return dict(path=str(file.resolve().relative_to(ROOT)), **fingerprint(file))


def verify(records):
    for row in records:
        if fingerprint(path(row['path'])) != {k:row[k] for k in ('bytes','sha256')}:
            raise IdentityError('Protected file changed: '+row['path'])


def fixed_library(cfg):
    """仅从既有预览所含原ID取56块；不读取评分或题目关联文献。"""
    previews = read_rows(path(cfg['preview']))
    ids = [c['candidate_id'] for row in previews for c in row['request']['chunks']]
    if len(previews) != 3 or len(ids) != 56 or len(set(ids)) != len(ids):
        raise IdentityError('Expected the frozen 4/26/26 chunk preview groups')
    wanted = set(ids); rows = []
    with path(cfg['corpus']).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['candidate_id'] in wanted:
                if set(row) != {'candidate_id','text','embedding_text','source','structure_refs'}:
                    raise IdentityError('Unexpected canonical fields; no labels allowed')
                rows.append(row)
    if {row['candidate_id'] for row in rows} != wanted:
        raise IdentityError('Preview Chunk missing in canonical corpus')
    candidates = []
    for row in rows:
        if row['embedding_text'] != row['text']:
            raise IdentityError('Canonical embedding text changed')
        source = dict(row['source']); source['section_path'] = tuple(source['section_path'])
        candidates.append(T.Candidate(row['candidate_id'], row['text'], T.SourceRef(**source),row['structure_refs']))
    tree = T.TreeIndex.native(tuple(candidates)); requests = []
    for preview in previews:
        first = preview['request']['chunks'][0]['candidate_id']
        parent = tree.nodes[tree.leaf_by_chunk[first]]['parent_id']
        req = tree.grouping_request(parent)
        if req['chunks'] != preview['request']['chunks'] or req['source_key'] != preview['request']['source_key']:
            raise IdentityError('Preview/canonical original text or order mismatch')
        requests.append(req)
    return rows, tree, requests


def make_queries(cfg):
    result = []
    for q in read_rows(path(cfg['questions'])):
        if set(q) != {'question_id','question','language'}:
            raise IdentityError('Unexpected question fields; no labels allowed')
        if q['question_id'].endswith(':view:'+cfg['question_variant']):
            result.append(dict(question_id=q['question_id'],
                query=build_query(q['question'], (), mode='full_gap_v1')))
            if len(result) == cfg['question_count']:
                break
    if len(result) != 5 or len({q['question_id'] for q in result}) != 5:
        raise IdentityError('Expected five fixed original shuffled questions')
    return result


def prepare(config_path):
    cfg = config(config_path); run = path(cfg['run'])
    if not run.is_relative_to(ROOT/'artifacts/runs') or run.exists():
        raise FileExistsError('Use a new independent pilot run')
    source = [record(path(cfg[k])) for k in ('corpus','questions','preview')]
    rows, tree, requests = fixed_library(cfg); queries = make_queries(cfg)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_path(cfg['qwen_asset'])), local_files_only=True, trust_remote_code=False)
    protocol = cfg.get('grouping_protocol', 'positions_v1')
    make_messages = T.boundary_grouping_messages if protocol == 'boundaries_v1' else T.grouping_messages
    jobs = [dict(job=f'group_{i}',kind='grouping',grouping_protocol=protocol,request=req,messages=make_messages(req))
            for i,req in enumerate(requests,1)]
    jobs += [dict(job=f'intent_{i}',kind='intent',question_id=q['question_id'],messages=T.intent_messages(q['query']))
             for i,q in enumerate(queries,1)]
    for job in jobs:
        count = len(tok.apply_chat_template(job['messages'], tokenize=True, add_generation_prompt=True))
        budget = GenerationConfig(**cfg[job['kind']]); job['input_tokens'] = count
        if count > budget.input_limit:
            raise OutputFormatError('Prepared input exceeds explicit budget')
    verify(source)
    run.mkdir(parents=True)
    write_rows(run/'corpus.jsonl',rows); write_rows(run/'nodes.jsonl',tree.nodes.values())
    write_rows(run/'queries.jsonl',queries); write_rows(run/'prepared_jobs.jsonl',jobs)
    files = [record(run/f) for f in ('corpus.jsonl','nodes.jsonl','queries.jsonl','prepared_jobs.jsonl')]
    catalog=tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    code = [record(p) for p in (Path(__file__),HERE/'tree_index.py',HERE/'retrieve.py',config_path,HERE/'reranker_asset.json',
        ROOT/'src/medical_conflict_rag/retrieval.py',ROOT/'src/medical_conflict_rag/generation.py',
        ROOT/'src/medical_conflict_rag/adapters.py',ROOT/'src/medical_conflict_rag/data.py',
        ROOT/'src/medical_conflict_rag/contracts.py',ROOT/'scripts/watch_gpu.py',ROOT/'scripts/download_public_models.py',
        ROOT/'configs/assets.toml',ROOT/'configs/local.toml',
        ROOT/catalog[cfg['qwen_asset']]['identity_certificate'],model_path(cfg['embedding_asset'])/'DOWNLOAD.json')]
    manifest = dict(mode='three_section_group_technical_smoke_not_full_documents',configuration=cfg,
        source=source,files=files,code=code,documents=3,chunks=56,queries=5,
        grouping_calls=3,intent_calls=5,labels_read=False,model_weights_loaded=False,gpu_used=False,
        query_policy='first_five_shuffle_1_in_canonical_order; original MCQ options retained',
        embedding='BGE-M3 CLS L2 dense; augmented index separate',
        reranker='v2-m3 selected; weights and exact pair token lengths require preparation')
    write_json(run/'manifest.json',manifest)
    write_json(run/'gpu_approval.json',dict(gpu_approved=False,manifest_sha256=fingerprint(run/'manifest.json')['sha256']))
    print(f'CPU prepared: 3 section groups / 56 original chunks / 5 queries / 8 planned generations: {run}')
    print('Qwen input tokens:',[(j['job'],j['input_tokens']) for j in jobs])
    return manifest


def apply_grouping(tree, jobs, backend, budget, save):
    failures = []
    for job in (j for j in jobs if j['kind']=='grouping'):
        save(dict(job=job['job'],state='started',chunks=len(job['request']['chunks'])))
        raw = backend.generate(job['messages'],role=job['job'],config=budget)
        try:
            payload = strict_json(raw)
            protocol = job.get('grouping_protocol', 'positions_v1')
            if protocol == 'boundaries_v1':
                normalized = T.boundary_groups_to_positions(job['request'], payload)
            elif protocol == 'positions_v1':
                normalized = payload
            else:
                raise IdentityError('Unknown grouping protocol; no fallback')
            tree = tree.grouped(job['request'],normalized)
            save(dict(job=job['job'],state='completed',accepted=True,grouping_protocol=protocol,
                model_grouping_output=payload,cpu_grouping_positions=normalized))
        except (IdentityError,OutputFormatError,ValueError) as exc:
            failures.append(job['job']); save(dict(job=job['job'],state='completed',accepted=False,reason=str(exc)))
    # 坏分组不能悄悄退回原章节树并宣称真实Tree检索通过。
    if failures:
        raise OutputFormatError('Grouping failed; no index/retrieval fallback: '+','.join(failures))
    return tree


def index_items(tree):
    return tuple(CorpusItem(c,tree.index_text(c.candidate_id)) for c in tree.candidates.values())


class LocalReranker:
    @classmethod
    def from_local(cls,directory,*,device,max_length,batch_size):
        # 调用方必须先按官方固定文件清单校验内容；禁止联网补权重。
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        result = cls(); result.torch = torch; result.device = device
        result.max_length = max_length; result.batch_size = batch_size; result.records = []
        result.tokenizer = AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
        result.model = AutoModelForSequenceClassification.from_pretrained(str(directory),
            local_files_only=True,trust_remote_code=False,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
        return result

    def __call__(self,query,candidates):
        scores=[]; counts=[]; started=time.monotonic()
        for start in range(0,len(candidates),self.batch_size):
            group=candidates[start:start+self.batch_size]
            inputs=self.tokenizer([(query,c.text) for c in group],padding=False,truncation=False,add_special_tokens=True)
            lengths=[len(ids) for ids in inputs['input_ids']]; counts.extend(lengths)
            if max(lengths)>self.max_length:
                raise OutputFormatError('Rerank pair exceeds explicit budget; no truncation')
            batch=self.tokenizer.pad(inputs,padding=True,return_tensors='pt')
            batch={k:v.to(self.device) for k,v in batch.items()}
            with self.torch.inference_mode():
                logits=self.model(**batch).logits.float().reshape(-1).cpu().tolist()
            if len(logits)!=len(group): raise IdentityError('Unexpected reranker output dimension')
            scores.extend(zip((c.candidate_id for c in group),logits))
        self.records.append(dict(query=query,pair_tokens=counts,pairs=len(candidates),seconds=time.monotonic()-started,
                                 scores=[dict(candidate_id=cid,score=s) for cid,s in scores]))
        return scores


def verify_models(cfg):
    check = import_module('scripts.download_public_models').identity
    catalog = tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    for key,revision in ((cfg['qwen_asset'],cfg['qwen_revision']),(cfg['embedding_asset'],cfg['embedding_revision'])):
        if catalog[key]['revision'] != revision: raise IdentityError('Model revision changed')
    cert=json.loads((ROOT/catalog[cfg['qwen_asset']]['identity_certificate']).read_text())
    for entry in cert['checks']:
        if entry['required_for_inference']:
            check(model_path(cfg['qwen_asset'])/entry['path'],entry)
    receipt=json.loads((model_path(cfg['embedding_asset'])/'DOWNLOAD.json').read_text())
    if receipt['canonical_revision'] != cfg['embedding_revision']: raise IdentityError('Embedding receipt changed')
    for entry in receipt['files']: check(model_path(cfg['embedding_asset'])/entry['path'],entry)
    asset=json.loads((HERE/'reranker_asset.json').read_text())
    if (asset['model_id'],asset['revision']) != (cfg['reranker'],cfg['reranker_revision']):
        raise IdentityError('Reranker official revision changed')
    directory=model_path(cfg['reranker_local_key'])
    for entry in asset['files']: check(directory/entry['path'],entry)


def _run_pilot(config_path):
    cfg=config(config_path); run=path(cfg['run']); manifest=json.loads((run/'manifest.json').read_text())
    approval=json.loads((run/'gpu_approval.json').read_text())
    if (approval.get('gpu_approved') is not True or approval.get('manifest_sha256')!=fingerprint(run/'manifest.json')['sha256']):
        raise PermissionError('This exact pilot has no explicit GPU approval')
    if manifest['configuration'] != cfg: raise IdentityError('Prepared configuration changed')
    verify(manifest['source']+manifest['files']+manifest['code']); verify_models(cfg)
    with (run/'execution_started').open('x') as f: f.write('single execution; no automatic restart\n')
    from scripts.watch_gpu import read_snapshot,is_idle
    first=read_snapshot((0,1)); available=[i for i,d in first.items() if is_idle(d,max_memory_mib=0)]
    if not available: raise RuntimeError('No strictly idle GPU; no preemption')
    time.sleep(30); second=read_snapshot((0,1))
    available=[i for i in available if first[i]['uuid']==second[i]['uuid'] and is_idle(second[i],max_memory_mib=0)]
    if not available: raise RuntimeError('No GPU remained strictly idle on both checks')
    physical=available[0]; os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
    from medical_conflict_rag.generation import TransformersChatBackend
    from medical_conflict_rag.retrieval import DenseIndex,DenseRetriever,BgeM3Encoder
    import torch
    started=time.monotonic(); calls=[]; backend=None; encoder=None; reranker=None
    def timeout(*_): raise TimeoutError('Small-library hard limit; stop without retry')
    signal.signal(signal.SIGALRM,timeout); signal.alarm(cfg['hard_limit_seconds'])
    def status(state,**extra):
        write_json(run/'status.json',dict(state=state,physical_gpu=physical,generation_calls=len(calls),**extra))
    try:
        status('loading_qwen')
        with (run/'model_calls.jsonl').open('x') as rawfile,(run/'events.jsonl').open('x') as events:
            def sink(row):
                calls.append(row);rawfile.write(json.dumps(row,ensure_ascii=False)+'\n');rawfile.flush();os.fsync(rawfile.fileno())
                if len(calls)>cfg['max_generation_calls']:raise IdentityError('Generation budget exceeded')
            def save(row):
                events.write(json.dumps(row,ensure_ascii=False)+'\n');events.flush()
                print(json.dumps(row,ensure_ascii=False),flush=True)
            backend=TransformersChatBackend.from_local(model_path(cfg['qwen_asset']),asset_id=cfg['qwen_asset']+'_tree',
                model_type='qwen3',device='cuda:0',compute_dtype=cfg['compute_dtype'],call_sink=sink)
            torch.cuda.reset_peak_memory_stats('cuda:0')
            tree=T.TreeIndex(T.load_corpus(run/'corpus.jsonl'),read_rows(run/'nodes.jsonl'))
            jobs=read_rows(run/'prepared_jobs.jsonl');queries=read_rows(run/'queries.jsonl')
            status('grouping_original_chunks')
            tree=apply_grouping(tree,jobs,backend,GenerationConfig(**cfg['grouping']),save)
            intents={};intent_errors=[]
            status('classifying_query_scope')
            for job in (j for j in jobs if j['kind']=='intent'):
                raw=backend.generate(job['messages'],role=job['job'],config=GenerationConfig(**cfg['intent']))
                try:
                    intents[job['question_id']]=T.parse_intent(raw)
                    save(dict(job=job['job'],accepted=True,expand=intents[job['question_id']]))
                except (ValueError,OutputFormatError) as exc:
                    intent_errors.append(job['job']);save(dict(job=job['job'],accepted=False,reason=str(exc)))
            qwen_cost=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'))
            del backend.model;backend=None;torch.cuda.empty_cache()
            if intent_errors: raise OutputFormatError('Invalid intent; no guessed traversal: '+','.join(intent_errors))
            write_rows(run/'grouped_nodes.jsonl',tree.nodes.values())
            status('building_embedding_index',qwen_cost=qwen_cost)
            torch.cuda.reset_peak_memory_stats('cuda:0')
            encoder=BgeM3Encoder.from_local(model_path(cfg['embedding_asset']),expected_revision=cfg['embedding_revision'],
                device='cuda:0',compute_dtype=cfg['compute_dtype'],batch_size=cfg['embedding_batch_size'],max_length=cfg['embedding_max_length'])
            items=index_items(tree); index=DenseIndex.build(items,encoder);index.save(run/'dense_index')
            reloaded=DenseIndex.load(run/'dense_index',items,encoder.spec)
            seeds=DenseRetriever(reloaded,encoder,top_k=cfg['initial_top_k'])
            reranker=LocalReranker.from_local(model_path(cfg['reranker_local_key']),device='cuda:0',
                max_length=cfg['reranker_max_length'],batch_size=cfg['reranker_batch_size'])
            active_query={}
            retriever=R.TreeRetriever(tree,seeds,lambda _:intents[active_query['id']],reranker,
                max_expanded=cfg['max_expanded'],final_top_k=cfg['final_top_k'])
            with (run/'retrieval_results.jsonl').open('x') as results:
                for q in queries:
                    active_query['id']=q['question_id'];t0=time.monotonic();hits=retriever.retrieve(q['query'],1)
                    for hit in hits:
                        if hit.candidate != tree.candidates[hit.candidate.candidate_id]: raise IdentityError('Candidate source/text changed')
                    messages=build_setr_messages(q['query'],tuple(h.candidate for h in hits))
                    row=dict(**q,hits=[asdict(h) for h in hits],trace=retriever.last_trace,reranker=reranker.records[-1],
                        setr_messages=messages,elapsed_seconds=time.monotonic()-t0,qa_scored=False)
                    results.write(json.dumps(row,ensure_ascii=False)+'\n');results.flush();os.fsync(results.fileno())
                    save(dict(question_id=q['question_id'],returned=len(hits),expanded=len(retriever.last_trace['tree_expansion']['expanded_ids'])))
            stage_cost=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'))
            verify(manifest['source']+manifest['files']+manifest['code'])
            status('completed',qwen_cost=qwen_cost,retrieval_cost=stage_cost,elapsed_seconds=time.monotonic()-started,
                   queries=5,api_calls=0,setr_calls=0,qa_scored=False)
    except BaseException as exc:
        status('stopped',error_type=type(exc).__name__,reason=str(exc),elapsed_seconds=time.monotonic()-started)
        raise
    finally:
        signal.alarm(0)
        if backend is not None and hasattr(backend,'model'): del backend.model
        if reranker is not None: del reranker.model
        if encoder is not None: del encoder._model
        torch.cuda.empty_cache()


def run_pilot(config_path):
    """包括生成前的关键错误，也必须关闭本批批准，不能自动重新执行。"""
    cfg=config(config_path); run=path(cfg['run'])
    approval=json.loads((run/'gpu_approval.json').read_text())
    if approval.get('gpu_approved') is not True:
        raise PermissionError('No GPU batch authorization')
    try:
        return _run_pilot(config_path)
    except BaseException as exc:
        if not (run/'status.json').exists():
            write_json(run/'status.json',dict(state='stopped_before_model_loading',error_type=type(exc).__name__,reason=str(exc)))
        raise
    finally:
        write_json(run/'gpu_approval.json',dict(approval,gpu_approved=False,closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','assets','run'])
    parser.add_argument('--download-reranker',action='store_true',help='仅在本批下载另获批准后使用；默认不联网')
    parser.add_argument('--config',type=Path,default=HERE/'pilot.toml')
    args=parser.parse_args()
    if args.download_reranker and args.mode!='assets':parser.error('Download flag is only valid for assets mode')
    if args.mode=='assets':prepare_reranker(download=args.download_reranker)
    else:(prepare if args.mode=='prepare' else run_pilot)(args.config.resolve())
