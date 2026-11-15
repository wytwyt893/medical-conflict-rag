#!/usr/bin/env python3
"""分类QA双卡调度：10题Smoke或明确全量；不训练、不自动重试/追加批次。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_classification as worker
ROOT = worker.ROOT


def merge_predictions(questions, parts):
    ids = [q.question_id for q in questions]; found = {}
    for rows in parts:
        for row in rows:
            qid = row['question_id']
            if qid not in ids or qid in found: raise worker.IdentityError('分卡预测含重复/额外问题')
            found[qid] = row
    if set(found) != set(ids): raise worker.IdentityError('分卡预测漏题')
    return [found[qid] for qid in ids]


def prepare(config, *, allow_pending_approval=False):
    cfg, evaluation, frozen = worker.load_config(config)
    if cfg.get('physical_gpus') != [0, 1]: raise ValueError('本入口仅GPU0/1双卡')
    version = worker.local(evaluation['runtime_data'])
    _, questions = worker.task.runtime_inputs(version)
    questions = worker.run_questions(questions, cfg)
    reference = worker.local(cfg['single_gpu_reference'], ROOT / 'artifacts/runs/03_benchmark' / cfg['dataset'])
    old = json.loads((reference / 'manifest.json').read_text())
    status = json.loads((reference / 'status.json').read_text())
    budgets = worker.role_budgets(cfg, frozen)
    previous = old.get('effective_generation') or {r: asdict(v) for r,v in
                                                 worker.generation_configs(old['v2_profile']['generation']).items()}
    if (status['state'] != 'completed' or not worker.reference_questions_match(cfg, questions, old['question_ids'])
            or previous != {r: asdict(b) for r,b in budgets.items()}
            or old['config']['index_output'] != cfg['index_output'] or old['config']['dataset'] != cfg['dataset']):
        raise worker.IdentityError('双卡须沿用单卡题目身份、预算和索引；全量包含原10题')
    local_cfg = tomllib.loads((ROOT / 'configs/local.toml').read_text())
    if any(local_cfg['models'][k] != v for k,v in old['models'].items()):
        raise worker.IdentityError('双卡与单卡模型路径不同')
    roles = worker.ClassificationRoles(cfg['dataset'], worker.FixtureBackend(cfg['dataset']),
        {r:b for r,b in budgets.items() if r != 'setr'}, citation_id_mode='call_local', document_order_mode='per_turn')
    if roles.answer_system_prompt != old['environment']['answer_system_prompt']:
        raise worker.IdentityError('双卡不能改变回答提示词')
    for rel, expected in old['source_files'].items():
        if rel.startswith('src/'):
            worker.check_source_file(cfg, rel, expected)
    watched = dict(old['input_files'])
    watched.update({str((reference/n).relative_to(ROOT)): worker.fingerprint(reference/n) for n in
        ['manifest.json','status.json','source_snapshot.tar.gz','predictions.jsonl','traces.jsonl','model_calls.jsonl']})
    for n, expected in old['index_files'].items():
        watched[str(Path(cfg['index_output'])/n)] = expected
    if cfg.get('retrieval_backend') == 'partner':
        if old['config'].get('retrieval_backend') != 'partner':
            raise worker.IdentityError('合作方全量须引用同后端的已完成单卡Smoke')
        if any(old['config']['partner'][k] != cfg['partner'][k] for k in ('bundle','collection','import_log')):
            raise worker.IdentityError('合作方全量不得切换Smoke的语料包、集合或入库凭据')
        watched.update(worker.partner_full_files(cfg,evaluation,questions,
                                                allow_pending_approval=allow_pending_approval))
        watched['scripts/watch_gpu.py'] = worker.fingerprint(ROOT/'scripts/watch_gpu.py')
    for p in [Path(__file__).resolve(), Path(worker.__file__).resolve(), Path(worker.task.__file__).resolve(),
              worker.local(config), worker.local(cfg['pipeline_config']),
              *worker.baseline.source_paths(worker.local(cfg['pipeline_config'])),
              ROOT / 'experiments/02_research/07_gap_selection/preview_inputs.py']:
        watched[str(p.relative_to(ROOT))] = worker.fingerprint(p)
    for rel, expected in watched.items():
        if worker.fingerprint(worker.local(rel)) != expected: raise worker.IdentityError('参考输入/索引改变')
    return cfg, evaluation, questions, watched, status


def run(config, run_dir):
    cfg, _, _ = worker.load_config(config)
    worker.baseline.shared.require_gpu_approval(cfg['runtime'], run_dir, config)
    if run_dir != cfg['runtime']['planned_run']: raise worker.IdentityError('本批目录不一致')
    cfg, evaluation, questions, watched, reference_status = prepare(config)
    reused, resume = worker.resume_predictions(cfg, evaluation, questions)
    reused_ids = {r['question_id'] for r in reused}
    pending = tuple(q for q in questions if q.question_id not in reused_ids)
    if resume:
        watched.update(resume['files'])
    path = worker.local(run_dir, ROOT / 'artifacts/runs/03_benchmark' / cfg['dataset'])
    path.mkdir(parents=True, exist_ok=True)
    lock=(path/'run.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (path/'status.json').exists(): raise FileExistsError('已有运行状态，不重启')
    started=time.monotonic(); children=[]
    status={'state':'running','pid':os.getpid(),'stage':'preflight','questions_completed':len(reused),
        'reused_questions':len(reused), 'new_questions':len(pending),
        'started_at':datetime.now(timezone.utc).isoformat(),'training':False,'automatic_retry':False}
    write=lambda:worker.baseline.write_json(path/'status.json',status)
    write()
    try:
        saved=os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            for gpu in cfg['physical_gpus']:
                os.environ['CUDA_VISIBLE_DEVICES']=str(gpu); worker.baseline.probe_gpu(gpu)
        finally:
            if saved is None: os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else: os.environ['CUDA_VISIBLE_DEVICES']=saved
        worker.baseline.write_json(path/'manifest.json',{'config':cfg,'question_ids':[q.question_id for q in questions],
            'shards':{str(i):[q.question_id for q in worker.question_shard(pending,i,len(pending))] for i in [0,1]},
            'watched_files':watched,'training':False,'automatic_retry':False,
            'source_patch':worker.SOURCE_PATCH if cfg.get('source_patch') else None,
            'reused_question_ids':[r['question_id'] for r in reused], 'resume':resume,
            'smoke_predictions_reused':False,'single_gpu_reference':cfg['single_gpu_reference'],
            'retrieval_backend':cfg.get('retrieval_backend','bge'), 'official_protocol_reproduction':False})
        print(f'[start] total={len(questions)} reused={len(reused)} new={len(pending)}',flush=True)
        with ExitStack() as stack:
            for shard,gpu in enumerate(cfg['physical_gpus']):
                out=path/f'gpu{gpu}'; out.mkdir()
                log=stack.enter_context((out/'run.log').open('x'))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                    TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                    HF_HOME=str(ROOT/'artifacts/cache/huggingface'))
                if cfg.get('retrieval_backend') == 'partner':
                    env['PARTNER_RAG_BASE_URL']='http://127.0.0.1:18191'
                children.append(subprocess.Popen([sys.executable,'-I','-B','-u',str(Path(worker.__file__).resolve()),
                    '--config',config,'--run-dir',run_dir,'--shard',str(shard)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT))
            status.update(stage='workers',worker_pids=[p.pid for p in children]); write()
            while any(p.poll() is None for p in children):
                if (path/'STOP').exists() or any(p.poll() not in (None,0) for p in children):
                    raise RuntimeError('分卡关键错误/STOP，停止本批，不自动重试')
                time.sleep(.5)
            if any(p.returncode != 0 for p in children): raise RuntimeError('分卡失败，不自动重试')
        parts=[]
        for gpu in cfg['physical_gpus']:
            out=path/f'gpu{gpu}'
            if json.loads((out/'status.json').read_text())['state']!='completed':
                raise worker.IdentityError('子任务未正常完成')
            parts.append(worker.read_rows(out/'predictions.jsonl'))
        predictions=merge_predictions(questions,[reused,*parts])
        for rel,expected in watched.items():
            if worker.fingerprint(worker.local(rel))!=expected: raise worker.IdentityError('运行期间参考/代码/数据改变')
        version=worker.local(evaluation['runtime_data']); data=json.loads((version/'manifest.json').read_text())
        if worker.fingerprint(version/'evaluation/labels.jsonl')!=data['outputs']['evaluation/labels.jsonl']:
            raise worker.IdentityError('标签与固定版本不一致')
        ids={q.question_id for q in questions}
        labels=[r for r in worker.read_rows(version/'evaluation/labels.jsonl') if r['question_id'] in ids]
        score=worker.task.score_answers(cfg['dataset'],labels,predictions)
        if cfg.get('retrieval_backend') == 'partner':
            with (path/'predictions.jsonl').open('x') as stream:
                for row in predictions:
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            manifest=json.loads((path/'manifest.json').read_text())
            manifest['score']={k:v for k,v in score.items() if k!='details'}
            manifest['predictions_file']=worker.fingerprint(path/'predictions.jsonl')
            worker.baseline.write_json(path/'manifest.json',manifest)
        reference=worker.local(cfg['single_gpu_reference'])
        previous={r['question_id']:r for r in worker.read_rows(reference/'predictions.jsonl')}
        compared=[r for r in predictions if r['question_id'] in previous]
        changed=[r['question_id'] for r in compared if any(r.get(k)!=previous[r['question_id']].get(k)
                  for k in ['raw_output','answer','stop_reason'])]
        elapsed=time.monotonic()-started
        print('[score_details] '+json.dumps(score),flush=True)
        print(f'[score] {cfg["dataset"]}: correct={score["correct"]}/{len(questions)}, valid={score["valid"]}/{len(questions)}, '
              f'ACC={score["accuracy_all"]:.1%}',flush=True)
        if cfg['purpose']=='performance_smoke':
            print(f'[performance] single_wall={reference_status["elapsed_seconds"]:.1f}s dual_wall={elapsed:.1f}s '
                  f'speedup={reference_status["elapsed_seconds"]/elapsed:.2f}x',flush=True)
        else:
            print(f'[timing] full_dual_wall={elapsed:.1f}s；不能与单卡10题直接计算加速比',flush=True)
        print(f'[reference_overlap] compared={len(compared)} output_differences={changed}；不复用旧预测',flush=True)
        status.update(state='completed',stage='finished',questions_completed=len(questions))
    except BaseException as exc:
        (path/'STOP').touch()
        for child in children:
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=5)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
        status.update(state='failed',error_type=type(exc).__name__,error=str(exc)); raise
    finally:
        status.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started)
        write(); lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True); parser.add_argument('--run-dir'); parser.add_argument('--check',action='store_true')
    parser.add_argument('--wait-for-idle',action='store_true',help='获批后按0MiB/0%/无进程、30秒两次确认等双卡')
    args=parser.parse_args()
    if args.check:
        cfg,evaluation,questions,_,_=prepare(args.config,allow_pending_approval=True)
        reused,_=worker.resume_predictions(cfg,evaluation,questions)
        reused_ids={r['question_id'] for r in reused}
        pending=tuple(q for q in questions if q.question_id not in reused_ids)
        print('[CPU]',cfg['dataset'],'题目身份/预算/Prompt/模型/索引一致；分卡题数=',
              [len(worker.question_shard(pending,i,len(pending))) for i in [0,1]],
              '；保留',len(reused),'题；剩余',len(pending),'题',
              '；不加载模型、不使用GPU')
    elif args.run_dir:
        if args.wait_for_idle:
            cfg,_,_=worker.load_config(args.config)
            worker.baseline.shared.require_gpu_approval(cfg['runtime'],args.run_dir,args.config)
            if args.run_dir!=cfg['runtime']['planned_run']:raise worker.IdentityError('等卡批次目录不一致')
            sys.path.insert(0,str(ROOT/'scripts'))
            import watch_gpu
            watch_gpu.wait_for_idle((0,1),interval=30,confirmations=2,require_all=True,
                                   max_wait_hours=None,max_idle_memory_mib=0)
        run(args.config,args.run_dir)
    else:parser.error('CPU使用--check；GPU需--run-dir及本批批准')
