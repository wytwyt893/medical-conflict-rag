#!/usr/bin/env python3
"""Health/Med合作方Smoke队列：10题单/双卡、真实长输入、固定输入batch对照。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_classification as qa
ROOT = qa.ROOT
sys.path.insert(0, str(ROOT/'experiments/03_benchmark/tempomed/partner_rag'))
import run_multiturn as shared
import online_retriever as online
from medical_conflict_rag.adapters import strict_json
from medical_conflict_rag.contracts import OutputFormatError, RawOutput

DATASETS = ('healthcontradict', 'medevidence')
GROUPS = ('single', 'dual', 'long', 'batch')
BATCH_SIZES = (1, 2, 4)  # 用户已取消batch8；历史快照保留原计划。
READ = lambda p: json.loads(Path(p).read_text())


def classification_view(dataset, role, raw, messages):
    """沿用主链的严格JSON/引用检查；分类答案不用TempoMed的ABCDE检查。"""
    if role != 'reasoner':
        return shared.replay.output_view(role, raw, messages)
    try:
        value = strict_json(raw)
        payload = json.loads(messages[1]['content'])
        ids = value.get('citation_ids')
        valid = (qa.task.parse_answer(dataset, raw.text) is not None
                 and isinstance(ids, list) and all(type(i) is str for i in ids)
                 and len(ids) == len(set(ids))
                 and set(ids) <= {r['evidence_id'] for r in payload['EVIDENCE']})
        return {'valid': bool(valid), 'value': value}
    except (ValueError, TypeError, KeyError):
        return {'valid': False, 'value': None}


def root_for(dataset, run_id):
    if dataset not in DATASETS or Path(run_id).name != run_id or not run_id.startswith('partner_suite_'):
        raise ValueError('仅两套Benchmark的独立Smoke目录')
    return ROOT/'artifacts/runs/03_benchmark'/dataset/run_id


def check_protected(files):
    for rel, expected in files.items():
        if qa.fingerprint(qa.local(rel)) != expected:
            raise qa.IdentityError('本批输入或代码改变：'+rel)


def prepare(dataset, run_id, *, batch_only=False):
    config = ROOT/f'experiments/03_benchmark/{dataset}/partner_smoke.toml'
    settings = tomllib.loads(config.read_text())
    if (settings['dataset'] != dataset or settings['groups'] != list(GROUPS)
            or settings['batch_sizes'] != list(BATCH_SIZES)
            or settings['timing_questions'] != 10 or settings['replay_questions'] != 8
            or settings['longest_per_role'] != 2):
        raise ValueError('仅固定10题单/双卡、每角色2条长输入、8题四角色batch1/2/4；batch8已取消')
    cfg, ev, frozen = qa.load_config(settings['reference_config'])
    corpus, questions = qa.task.runtime_inputs(qa.local(ev['runtime_data']))
    timing = qa.select_questions(questions, 10)
    budgets = qa.role_budgets(cfg, frozen)
    qa.check_reference(cfg, timing, budgets)
    qa.cpu_check(settings['reference_config'])
    manifest, chunks, catalog = online.load_catalog(qa.local(settings['bundle']), settings['collection'], 'full')
    if set(catalog) != set(corpus) or any(catalog[k] != corpus[k].candidate for k in corpus):
        raise qa.IdentityError('合作方包与原BGE语料ID、正文、来源不同')
    approval = READ(ROOT/settings['approval_file'])
    online.client.require_operation(manifest, settings['collection'], 'http://127.0.0.1:18191',
        'qwen3-embedding-0.6B', 'retrieve', approval)
    ids = [q.question_id for q in timing]
    if approval['approved_query_ids'] != ids or approval['max_retrieve_requests'] != 81:
        raise qa.IdentityError('本批仅同10题两组最多80次检索及1次CPU检索')
    source = qa.local(settings['source_run'])
    refs, longest, files = shared.saved_requests(source, questions, budgets)
    old = READ(source/'gpu0/manifest.json')
    local_models = tomllib.loads((ROOT/'configs/local.toml').read_text())['models']
    if any(local_models[k] != old['models'][k] for k in ('setr_round3_epoch1','qwen3_4b_instruct_2507')):
        raise qa.IdentityError('历史重放与当前SetR/Qwen权重路径不同')
    # 固定原模型身份、标签隔离输入、代码及本地完整包；不归档/上传权重。
    paths = [config, Path(__file__), Path(qa.__file__), Path(qa.task.__file__),
             Path(shared.__file__), Path(shared.replay.__file__), Path(shared.watch_gpu.__file__),
             ROOT/settings['approval_file'], ROOT/'configs/local.toml', ROOT/'configs/assets.toml',
             *qa.baseline.source_paths(qa.local(cfg['pipeline_config'])),
             *list((ROOT/'experiments/02_research/07_gap_selection').glob('*.py')),
             *[Path(online.__file__).parent/n for n in ('online_retriever.py','windows_client.py','export.py')]]
    paths += [qa.local(ev['runtime_data'])/n for n in
              ('manifest.json','inputs/corpus.jsonl','inputs/questions.jsonl')]
    bundle = qa.local(settings['bundle'])
    paths += [bundle/'windows/full'/n for n in ('manifest.json','chunks.jsonl','queries.jsonl')]
    paths += [bundle/'linux_only/chunk_sources.jsonl', qa.local(settings['reference_config'])]
    if settings.get('import_log'):
        paths.append(qa.local(settings['import_log']))
    if settings.get('cpu_retrieval_reference'):
        paths.append(qa.local(settings['cpu_retrieval_reference']))
    # 原BGE索引只读作一致性参照，合作方生成时不加载BGE或这个索引。
    paths += [qa.local(cfg['index_output'])/n for n in ('manifest.json','vectors.npy')]
    files.update({str(p.relative_to(ROOT)): qa.fingerprint(p) for p in paths})
    out = root_for(dataset, run_id)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError('已有队列，不覆盖或重启')
    execution_groups = ['batch'] if batch_only else list(GROUPS)
    data = {'dataset': dataset, 'settings': settings, 'reference_config': cfg,
            'execution_groups': execution_groups,
            'generation': {r: asdict(b) for r,b in budgets.items()}, 'question_ids': ids,
            'replay_requests': refs, 'long_requests': longest, 'files': files,
            'worker_configs': {}, 'groups': {}, 'runtime': {'gpu_execution_approved': False,
                'approved_by': '', 'instruction': '仅CPU准备；待本批GPU确认。只执行execution_groups，不重复旧任务或扩展全量。',
                'training': False, 'automatic_retry': False, 'full_benchmark': False},
            'import_log': settings.get('import_log',str((out/'import/raw_responses.jsonl').relative_to(ROOT)))}
    qa.baseline.write_json(out/'manifest.json', data)
    with tarfile.open(out/'source_snapshot.tar.gz', 'x:gz') as archive:
        for rel in files:
            if not rel.startswith('artifacts/') and rel.endswith(('.py','.toml')) and rel != 'configs/local.toml':
                archive.add(ROOT/rel, arcname=rel, recursive=False)
    print(f'[prepared] {dataset}: groups={execution_groups}；batch1/2/4；long tokens={[r["input_tokens"] for r in longest]}', flush=True)
    return data


def imported(data):
    path = ROOT/data['import_log']
    if not path.exists():
        return False
    rows = online.client.rows(path)
    statuses = [json.loads(r['response_text']) for r in rows
                if r.get('method') == 'GET' and r.get('http_status') == 200
                and '/import-chunks/' in r.get('path','')]
    if not statuses:
        return False
    last = statuses[-1]
    if last.get('status') == 'failed' or last.get('error'):
        raise RuntimeError('合作方建库失败，不自动重试')
    if last.get('status') not in ('succeeded', 'completed'):
        return False
    bundle = ROOT/data['settings']['bundle']
    online.client.require_completed_import(path, READ(bundle/'windows/full/manifest.json'),
        data['settings']['collection'], 'http://127.0.0.1:18191','qwen3-embedding-0.6B')
    return True


def cpu_retrieve(data, out):
    cfg = data['settings']
    _, ev, _ = qa.load_config(cfg['reference_config'])
    _, questions = qa.task.runtime_inputs(qa.local(ev['runtime_data']))
    question = qa.select_questions(questions,10)[0]
    retriever = online.PartnerRetriever(ROOT/cfg['bundle'],cfg['collection'],out/'cpu_retrieval',scope='full',
        topk=20, timeout_seconds=120, max_requests=1, approval_file=ROOT/cfg['approval_file'],
        import_log=ROOT/data['import_log'], embedding_model='qwen3-embedding-0.6B')
    retriever.begin_question(question.question_id, question.question)
    hits = retriever.retrieve(question.question,1)
    if not 1 <= len(hits) <= 20:
        raise qa.IdentityError('CPU检索未返回有效候选')
    print(f'[CPU retrieve] {data["dataset"]}: {len(hits)}条；ID/原文/来源/顺序通过',flush=True)


def replay_worker(config, run_dir):
    path = qa.local(config); cfg = tomllib.loads(path.read_text())
    if cfg.get('batch_sizes') not in ([1], list(BATCH_SIZES)):
        raise ValueError('本次只保留长输入batch1或batch1/2/4；不执行已取消的batch8')
    qa.baseline.shared.require_gpu_approval(cfg['runtime'],run_dir,config)
    parent = qa.local(cfg['parent_run']); data = READ(parent/'manifest.json')
    if data['worker_configs'].get(config) != qa.fingerprint(path) or (parent/'STOP').exists():
        raise qa.IdentityError('固定调用不在批准队列中')
    check_protected(data['files'])
    out = qa.local(run_dir)
    if (out/'status.json').exists():
        raise FileExistsError('已有固定调用记录，不重试')
    shared.wait_before_models(cfg['physical_gpu'],stop_paths=(parent/'STOP',))
    local = tomllib.loads((ROOT/'configs/local.toml').read_text())
    assets = tomllib.loads((ROOT/'configs/assets.toml').read_text())['models']
    qwen,setr,_,_ = qa.baseline.verify_assets(local,assets)
    shared.wait_before_models(cfg['physical_gpu'],stop_paths=(parent/'STOP',))
    requests = shared.load_requests(cfg['requests'])
    budgets = {r:qa.GenerationConfig(**v) for r,v in data['generation'].items()}
    state = {'state':'running','stage':'load_models','pid':os.getpid(),'started_at':shared.now(),
             'fixed_input_replay':True,'qa_accuracy':None,'batches_completed':0}
    qa.baseline.write_json(out/'status.json',state)
    try:
        backends = {asset:qa.TransformersChatBackend.from_local(p,asset_id=asset,model_type=kind,
            device='cuda:0',compute_dtype='bfloat16',call_sink=lambda _:None)
            for asset,p,kind in [('setr_round3_epoch1',setr,'llama'),('qwen3_4b_instruct_2507',qwen,'qwen3')]}
        validator = lambda role,raw,messages:classification_view(data['dataset'],role,raw,messages)
        with (out/'batches.jsonl').open('x') as stream:
            if cfg['batch_sizes'] != [1]:
                # 各角色先预热一次；不把首次生成开销只算给batch1。
                for role in shared.ROLES:
                    request = next(r for r in requests if r['role']==role)
                    try:
                        shared.replay.generate_batch(backends[request['asset_id']],[request],budgets[role],
                            lambda row:shared.replay.append(stream,dict(row,phase='warmup',physical_gpu=cfg['physical_gpu'])),
                            output_validator=validator)
                    except OutputFormatError:
                        pass
            for size in cfg['batch_sizes']:
                for role in shared.ROLES:
                    group = [r for r in requests if r['role']==role]
                    for offset in range(0,len(group),size):
                        if (parent/'STOP').exists(): raise RuntimeError('本批STOP')
                        chunk = group[offset:offset+size]
                        def sink(row):
                            shared.replay.append(stream,dict(row,batch_target=size,phase='measured',physical_gpu=cfg['physical_gpu']))
                        try:
                            shared.replay.generate_batch(backends[chunk[0]['asset_id']],chunk,budgets[role],sink,
                                                         output_validator=validator)
                        except OutputFormatError:
                            pass  # 原输入/输出预算异常已记录，不重试；其他异常全部停止。
                        state.update(batches_completed=state['batches_completed']+1,stage=f'batch{size}_{role}')
                        qa.baseline.write_json(out/'status.json',state)
                print(f'[batch done] {data["dataset"]} size={size}',flush=True)
        check_protected(data['files'])
        for row in shared.batch_summary(out/'batches.jsonl'):
            print('[performance] '+json.dumps(row),flush=True)
        state.update(state='completed',stage='finished')
    except BaseException as exc:
        state.update(state='failed',error_type=type(exc).__name__,error=str(exc)); raise
    finally:
        state['finished_at']=shared.now();qa.baseline.write_json(out/'status.json',state)


def choose(pending, ready, available, completed):
    """跳过等待两卡/尚未建好的库；单卡任务仍可运行。"""
    for dataset,group in pending:
        if group in ('single','dual') and not available[dataset]: continue
        if group == 'dual' and (dataset,'single') not in completed: continue
        if group == 'dual':
            if set(ready)=={0,1}: return dataset,group,[0,1]
        elif ready:
            return dataset,group,[ready[0]]
    return None


def run(run_id, *, datasets=DATASETS, groups=GROUPS):
    if ((tuple(datasets),tuple(groups)) != (DATASETS,GROUPS)
            and not (len(datasets)==1 and datasets[0] in DATASETS and tuple(groups)==('batch',))):
        raise ValueError('仅支持原双Benchmark队列，或单Benchmark剩余batch对照')
    roots = {ds:root_for(ds,run_id) for ds in datasets}
    data = {ds:READ(p/'manifest.json') for ds,p in roots.items()}
    if any(d['runtime'].get('gpu_execution_approved') is not True for d in data.values()):
        raise ValueError('本批GPU执行批准尚未登记；CPU准备不等于可重启失败批次')
    if any(d['settings']['batch_sizes'] != list(BATCH_SIZES) for d in data.values()):
        raise ValueError('旧计划含已取消的batch8；须准备独立的新批次，不能重启历史队列')
    if any(d.get('execution_groups',list(GROUPS)) != list(groups) for d in data.values()):
        raise ValueError('执行组超出本批准备范围，不重复已完成的Smoke或长输入')
    queue = ROOT/'artifacts/tmux'/run_id
    queue.mkdir(parents=True,exist_ok=True)
    lock=(queue/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (queue/'status.json').exists(): raise FileExistsError('已有执行状态，不自动重启')
    pending=[(ds,g) for g in groups for ds in datasets]
    # 同一语料和题单的已完成CPU检查可只读复用，不再消耗一次API。
    completed=[]; checked=set(); children=[]
    for ds, info in data.items():
        reference = info['settings'].get('cpu_retrieval_reference')
        if reference:
            rows = qa.read_rows(qa.local(reference))
            if (len(rows)!=1 or rows[0].get('status')!='ok' or rows[0].get('collection')!=info['settings']['collection']
                    or rows[0].get('question_id')!=info['question_ids'][0] or rows[0].get('turn')!=1
                    or not rows[0].get('retrieval_hits')):
                raise qa.IdentityError('旧CPU检查不属于同一集合/首题')
            checked.add(ds)
    state={'state':'running','stage':'preflight','pid':os.getpid(),'started_at':shared.now(),
           'pending':pending,'completed':completed,'training':False,'automatic_retry':False}
    write=lambda:qa.baseline.write_json(queue/'status.json',state)
    write()
    try:
        while pending:
            if (queue/'STOP').exists():raise RuntimeError('队列STOP')
            for ds in datasets:check_protected(data[ds]['files'])
            available={ds:imported(data[ds]) for ds in datasets}
            # 尚无库时先做无需API的历史输入重放；始终按完全空卡条件等待。
            runnable=[(ds,g) for ds,g in pending if g not in ('single','dual') or
                      (available[ds] and (g=='single' or (ds,'single') in completed))]
            if not runnable:
                print('[waiting import] '+json.dumps(available),flush=True)
                if (queue/'import.failed').exists():raise RuntimeError('导入任务停止，不自动重试')
                shared.watch_gpu.log(str(shared.watch_gpu.read_snapshot((0,1))))
                state.update(stage='waiting_import');write();time.sleep(30);continue
            state.update(stage='waiting_gpu',pending=pending);write()
            ready=shared.watch_gpu.wait_for_idle((0,1),interval=30,confirmations=2,
                require_all=all(g=='dual' for _,g in runnable),max_wait_hours=None,
                max_idle_memory_mib=0,return_ready=True)
            selected=choose(pending,ready,available,completed)
            if selected is None:continue
            ds,group,gpus=selected;out=roots[ds];info=data[ds]
            if group in ('single','dual') and ds not in checked:
                cpu_retrieve(info,out);checked.add(ds)
            target=out/group;target.mkdir(exist_ok=False)
            ids=info['question_ids'];partitions=shared.split_ids(ids,len(gpus))
            replay=group in ('long','batch');children=[]
            with ExitStack() as stack:
                for slot,gpu in enumerate(gpus):
                    child=target/f'gpu{gpu}';child.mkdir()
                    cfg=deepcopy(info['reference_config'])
                    cfg.pop('physical_gpus',None)
                    cfg.update(physical_gpu=gpu,parent_run=str(out.relative_to(ROOT)),
                        execution_question_ids=partitions[slot],retrieval_backend='partner',reuse_index=True)
                    cfg['partner']={k:info['settings'][k] for k in ('bundle','collection','approval_file')}
                    cfg['partner']['import_log']=info['import_log']
                    if replay:
                        cfg.update(requests=info['long_requests'] if group=='long' else info['replay_requests'],
                                   batch_sizes=[1] if group=='long' else list(BATCH_SIZES))
                    rel=str((child/'config.toml').relative_to(ROOT));run_dir=str(child.relative_to(ROOT))
                    cfg['runtime'].update(gpu_execution_approved=True,approved_run=run_dir,planned_run=run_dir,
                        approved_config=rel,user_instruction='2026-11-15用户批准本批两套Smoke/压力/batch；空卡自动跑')
                    shared.write_toml(child/'config.toml',cfg)
                    info['worker_configs'][rel]=qa.fingerprint(child/'config.toml')
                qa.baseline.write_json(out/'manifest.json',info)
                started=time.monotonic()
                for gpu in gpus:
                    child=target/f'gpu{gpu}';log=stack.enter_context((child/'run.log').open('x'))
                    script=Path(__file__).resolve() if replay else Path(qa.__file__).resolve()
                    command=[sys.executable,'-B','-u',str(script),'--config',str((child/'config.toml').relative_to(ROOT)),
                             '--run-dir',str(child.relative_to(ROOT))]
                    if replay:command+=['--worker']
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                        PARTNER_RAG_BASE_URL='http://127.0.0.1:18191',TOKENIZERS_PARALLELISM='false',
                        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
                    children.append(subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT))
                state.update(stage=f'{ds}:{group}',worker_pids=[p.pid for p in children]);write()
                print(f'[start] {ds} {group} GPUs={gpus}',flush=True)
                while any(p.poll() is None for p in children):
                    if (queue/'STOP').exists() or any(p.poll() not in (None,0) for p in children):
                        raise RuntimeError('子任务关键错误/STOP，停止队列，不重试')
                    time.sleep(1)
                if any(p.returncode!=0 for p in children):raise RuntimeError('子任务失败，不继续下一组')
            check_protected(info['files']);wall=time.monotonic()-started
            info['groups'][group]={'gpus':gpus,'wall_seconds':wall}
            if not replay:
                parts=[qa.read_rows(target/f'gpu{g}/predictions.jsonl') for g in gpus]
                rows=shared.merge_predictions(ids,parts)
                with (target/'predictions.jsonl').open('x') as stream:
                    for row in rows:shared.replay.append(stream,row)
                _,ev,_=qa.load_config(info['settings']['reference_config'])
                version=qa.local(ev['runtime_data']);original=READ(version/'manifest.json')
                if qa.fingerprint(version/'evaluation/labels.jsonl')!=original['outputs']['evaluation/labels.jsonl']:
                    raise qa.IdentityError('固定评分标签改变')
                labels=[r for r in qa.read_rows(version/'evaluation/labels.jsonl') if r['question_id'] in ids]
                score=qa.task.score_answers(ds,labels,rows)
                parallel=max(sum(r['elapsed_seconds'] for r in part) for part in parts)
                estimate=max(0,wall-parallel)+parallel*qa.FULL_COUNTS[ds]/10
                info['groups'][group].update(score={k:v for k,v in score.items() if k!='details'},
                    question_ids=ids,estimated_full_seconds=estimate)
                print(f'[done] {ds} {group} wall={wall:.1f}s full_estimate={estimate/3600:.2f}h '+json.dumps(score),flush=True)
                if group=='dual':
                    old=qa.read_rows(out/'single/predictions.jsonl')
                    print(f'[single/dual] speedup={info["groups"]["single"]["wall_seconds"]/wall:.2f}x '
                          f'answer_changes={sum(a["answer"]!=b["answer"] for a,b in zip(old,rows))}',flush=True)
            else:
                for row in shared.batch_summary(target/f'gpu{gpus[0]}/batches.jsonl'):
                    print(f'[done] {ds} {group} '+json.dumps(row),flush=True)
            qa.baseline.write_json(out/'manifest.json',info)
            pending.remove((ds,group));completed.append((ds,group))
            state.update(pending=pending,completed=completed);write()
        state.update(state='completed',stage='finished')
    except BaseException as exc:
        (queue/'STOP').touch()
        for out in roots.values():(out/'STOP').touch()
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        state.update(state='failed',error_type=type(exc).__name__,error=str(exc));raise
    finally:
        state['finished_at']=shared.now();write();lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='partner_suite_20261115_01')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--config');parser.add_argument('--run-dir')
    parser.add_argument('--dataset',choices=DATASETS)
    parser.add_argument('--batch-only',action='store_true',help='仅准备/执行指定Benchmark剩余batch1/2/4，不请求API')
    args=parser.parse_args()
    if args.batch_only and not args.dataset:parser.error('--batch-only须指定--dataset')
    if args.worker:replay_worker(args.config,args.run_dir)
    elif args.prepare:
        for dataset in ((args.dataset,) if args.batch_only else DATASETS):
            prepare(dataset,args.run_id,batch_only=args.batch_only)
    elif args.execute:
        run(args.run_id,datasets=(args.dataset,) if args.batch_only else DATASETS,
            groups=('batch',) if args.batch_only else GROUPS)
    else:parser.error('先--prepare CPU准备；明确批准后--execute启动队列')
