#!/usr/bin/env python3
"""等已批准Smoke正常结束，按用户指定的双卡QA batch1，串行跑三套合作方全量。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import importlib.util
import os
from pathlib import Path
import time
import tomllib
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('judge_auto_full_workflow',HERE/'workflow.py')
W=importlib.util.module_from_spec(spec);spec.loader.exec_module(W)
M=W.M;ROOT=W.ROOT
CONFIG=HERE/'auto_full.toml'


def stamp():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def log(message):print(stamp()+' '+message,flush=True)


def load_config(path):
    cfg=tomllib.loads(Path(path).read_text())
    if (cfg['purpose']!='partner_lora_full_after_smoke' or cfg['dataset_order']!=list(M.DATASETS)
            or type(cfg['full_cards']) is not int or cfg['full_cards']!=2 or cfg['qa_batch_supported']!=[1]
            or cfg['module_batch_candidates']!=[1,2,4] or cfg['poll_seconds']!=30
            or cfg['training'] or cfg['new_upload'] or cfg['automatic_retry']
            or not cfg['stop_after_medevidence'] or not cfg['user_instruction']):
        raise ValueError('仅等原Smoke完成后使用双卡、QA batch1，跑合作方三套全量')
    for name in ('source_workflow','planned_run'):
        M.local(cfg[name]).relative_to(ROOT/'artifacts/runs/02_research/09_s2g_judge')
    return cfg


def prepare(path):
    cfg=load_config(path);root=M.local(cfg['planned_run'])
    if root.exists():raise FileExistsError('不覆盖或重启已有全量队列')
    source=M.local(cfg['source_workflow']);old=M.read(source/'manifest.json')
    if old['config']['datasets']!=cfg['dataset_order']:
        raise M.IdentityError('Benchmark顺序不符')
    M.check_files(old['files'])
    root.mkdir(parents=True)
    files={str(p.relative_to(ROOT)):M.fingerprint(p) for p in (
        Path(__file__).resolve(),Path(path).resolve(),source/'manifest.json',source/'workflow.toml')}
    M.write(root/'manifest.json',{'config':cfg,'files':files,
        'authorized_scope':'partner_lora_full_tempomed_healthcontradict_medevidence',
        'full_questions':1086,'max_retrieve_requests':4344,'max_generation_records':14118,
        'source_manifest':str((source/'manifest.json').relative_to(ROOT)),
        'actual_qa_batch_size':1,'new_upload':False,'training':False})
    log('[PREPARED] 只准备CPU等待入口；Smoke失败就停止，不跳过、不自动重启。')


def inspect_source(cfg):
    """等待原进程及监测正常结束，不改运行中的源码、配置或状态。"""
    source=M.local(cfg['source_workflow']);parent=M.read(source/'status.json')
    child=M.read(source/'partner_smoke/status.json')
    if parent.get('state')=='failed' or child.get('state')=='failed':
        raise RuntimeError('前置Smoke关键错误停止；不会启动全量：'+str(child.get('error',parent.get('error'))))
    if child.get('state')!='completed' or child.get('pending'):
        return False,f'Smoke尚未结束，剩余组={len(child.get("pending",[]))}，当前={child.get("active")}'
    if (parent.get('state')!='waiting_for_full_configuration' or parent.get('active_stage')!='partner_full'
            or 'partner_smoke' not in parent.get('completed',{})):
        return False,'等待原四板块队列正常退出到全量确认处'
    for label,pid in [('Smoke父进程',parent.get('pid'))]:
        if pid and process_alive(pid):return False,'等待'+label+'退出'
    tmux=ROOT/'artifacts/tmux'/('s2g_judge_'+source.name)
    pidfile=tmux/'monitor.pid'
    if pidfile.exists() and process_alive(int(pidfile.read_text().strip())):
        return False,'Smoke已结束，等待30秒监测按约定退出'
    return True,'Smoke及监测正常结束'


def process_alive(pid):
    if type(pid) is not int or pid<=0:return False
    try:
        os.kill(pid,0)
        value=Path(f'/proc/{pid}/stat').read_text()
        return value[value.rfind(')')+2:].split()[0]!='Z'
    except (ProcessLookupError,FileNotFoundError):return False


def batch_times(records):
    """只比较相同32条固定输入；被预算挡住或少处理了输入的组不能靠少做事获胜。"""
    result={}
    for size in (1,2,4):
        measured=[r for r in records if r.get('phase')=='measured' and r.get('batch_target',r.get('batch_size'))==size]
        requests=[q for r in measured for q in r.get('request_ids',[])]
        outputs=[q['request_id'] for r in measured for q in r.get('outputs',[])]
        eligible=(len(measured)==32//size and len(requests)==32 and len(set(requests))==32
                  and sorted(requests)==sorted(outputs) and not any(r.get('error') for r in measured))
        result[str(size)]={'seconds':sum(r['elapsed_seconds'] for r in measured),'eligible':eligible,
            'outputs':len(outputs),'peak_reserved_bytes':max((r.get('peak_reserved_bytes',0) for r in measured),default=0)}
    if len({tuple(sorted(q for r in records if r.get('phase')=='measured'
                and r.get('batch_target',r.get('batch_size'))==size for q in r.get('request_ids',[])))
            for size in (1,2,4)})!=1:
        raise M.IdentityError('三档batch使用了不同固定输入')
    valid=[n for n,r in result.items() if r['eligible']]
    return {'measurements':result,'fastest_module_batch':int(min(valid,key=lambda n:result[n]['seconds'])) if valid else None,
            'actual_qa_batch':1,'note':'batch2/4是固定输入模块测速；完整QA目前仅支持每卡batch1。'}


def timing_choice(cfg):
    source=M.local(cfg['source_workflow'])/'partner_smoke'
    manifest=M.read(source/'manifest.json');state=M.read(source/'status.json')
    if state['state']!='completed' or state.get('pending'):
        raise ValueError('必须等全部Smoke正常结束后再选择全量配置')
    table={};totals={1:0.,2:0.}
    for ds in cfg['dataset_order']:
        item={}
        for cards,kind in [(1,'single'),(2,'dual')]:
            key=f'{ds}:partner:lora:{kind}';done=state['completed'][key]
            base=source/key.replace(':','/')
            statuses=[M.read(base/f'gpu{g}/status.json') for g in done['gpus']]
            if len(statuses)!=cards or any(s['state']!='completed' for s in statuses):
                raise M.IdentityError('单/双卡Smoke分片没有完整完成')
            parts=[M.previous_predictions(manifest,key,slot)+M.rows(base/f'gpu{g}/predictions.jsonl')
                   for slot,g in enumerate(done['gpus'])]
            M.shared.shared.shared.merge_predictions(manifest['datasets'][ds]['question_ids'],parts)
            estimated=M.estimate_full(parts,statuses,M.COUNTS[ds],cards)
            totals[cards]+=estimated
            item[str(cards)]={'smoke_wall_seconds':done['wall_seconds'],
                'qa_seconds':sum(r['elapsed_seconds'] for p in parts for r in p),
                'model_load_seconds':max(r.get('load_seconds',0) for r in statuses),
                'estimated_full_seconds':estimated,'reused_questions':sum(r.get('questions_reused',0) for r in statuses)}
        key=f'{ds}:partner:lora:batch';done=state['completed'][key]
        base=source/key.replace(':','/')/f'gpu{done["gpus"][0]}'
        item['batch']=batch_times(M.rows(base/'batches.jsonl'));table[ds]=item
    cards=cfg['full_cards']
    return {'selected_cards':cards,'qa_batch_size':1,'dataset_order':cfg['dataset_order'],
        'estimated_total_seconds_by_cards':{str(k):v for k,v in totals.items()},'benchmarks':table,
        'selection_basis':'用户明确指定双卡、每卡QA batch1；单/双卡与模块batch耗时仅作记录，不用答案选配置。'}


def prepare_full(cfg,decision,controller_config):
    """复用原准备/执行器；只换新的全量配置与最新批准，不动当前Smoke或Baseline。"""
    root=M.local(cfg['planned_run']);source=M.local(cfg['source_workflow'])
    W.CONFIG=source/'workflow.toml';wc=W.config()
    base,template,files,revision=W.prepared_data(wc)
    if base['qa_variants']!=['lora'] or base['datasets']!=cfg['dataset_order']:
        raise M.IdentityError('本批仅批准三套合作方检索＋epoch3 LoRA Judge')
    run=root/'full';path=root/'full.toml'
    if run.exists() or path.exists():raise FileExistsError('已有全量产物，不自动重试')
    child=deepcopy(base)
    child.update(purpose='s2g_judge_retriever_full',planned_run=W.relative(run),groups=['full'],
        question_count=0,full_cards=decision['selected_cards'],full_backend='partner')
    child['runtime']={'gpu_execution_approved':True,'api_execution_approved':True,
        'approved_config':W.relative(path),'approved_run':W.relative(run),'approved_jobs':[],
        'training':False,'automatic_retry':False,'full_benchmark':True,'user_instruction':cfg['user_instruction'],
        'workflow_gate':{'status':W.relative(root/'status.json'),'stage':'partner_full','requires_completed':['partner_smoke']},
        'full_decision':{'approved':True,'backend':'partner','cards':decision['selected_cards'],
            'user_instruction':cfg['user_instruction'],'qa_batch_size':1,'selection_basis':decision['selection_basis']}}
    jobs=M.job_plan(child);child['runtime']['approved_jobs']=list(jobs)
    if (len(jobs)!=3 or sum(j['questions'] for j in jobs.values())!=1086
            or sum(j['retrieve_cap'] for j in jobs.values())!=4344
            or sum(j['calls'] for j in jobs.values())!=14118):
        raise M.IdentityError('全量范围或调用上限不一致')
    parts=deepcopy(template['datasets'])
    for ds in child['datasets']:
        _,questions,_,_,budgets,_,_,_=M.inputs(ds,child)
        if len(questions)!=M.COUNTS[ds] or {r:M.asdict(v) for r,v in budgets.items()}!=parts[ds]['budgets']:
            raise M.IdentityError('全量题数或冻结预算不一致')
        parts[ds]['question_ids']=[q.question_id for q in questions]
    for p in (Path(__file__).resolve(),Path(controller_config).resolve(),root/'manifest.json'):
        files[W.relative(p)]=M.fingerprint(p)
    for p in (source/'partner_smoke').rglob('*'):
        if p.is_file() and p.suffix in {'.json','.jsonl','.log'}:files[W.relative(p)]=M.fingerprint(p)
    run.mkdir();M.shared.shared.shared.write_toml(path,child)
    manifest=deepcopy(template)
    manifest.update(config=M.science(child),datasets=parts,jobs=jobs,files=files,
        workflow_stage='partner_full',source_revision=revision,performance_selection=decision,
        runtime_authorization={'user_instruction':cfg['user_instruction'],'approved_at':stamp()},
        max_retrieve_requests_all_proposed=4344,max_generation_records_all_proposed=14118)
    W.snapshot(run,files,path);M.write(run/'manifest.json',manifest)
    return path


def run(path):
    cfg=load_config(path);root=M.local(cfg['planned_run']);info=M.read(root/'manifest.json')
    if info['config']!=cfg:raise M.IdentityError('准备后自动全量配置变化')
    if not cfg['gpu_execution_approved'] or not cfg['api_execution_approved']:
        raise ValueError('本批自动全量没有批准')
    M.check_files(info['files'])
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'status.json').exists():raise FileExistsError('不自动恢复已停止的全量批次')
        state={'state':'waiting_for_smoke','active_stage':'partner_smoke','started_at':stamp(),
               'pid':os.getpid(),'completed':{}}
        M.write(root/'status.json',state)
        try:
            while True:
                if (root/'STOP').exists():raise RuntimeError('本批STOP')
                ready,message=inspect_source(cfg);log('[WAIT] '+message)
                if ready:break
                time.sleep(cfg['poll_seconds'])
            M.check_files(info['files'])
            decision=timing_choice(cfg)
            info.update(performance_selection=decision,selected_at=stamp());M.write(root/'manifest.json',info)
            log(f'[SELECTED] {decision["selected_cards"]}张卡，每卡QA batch1；'
                f'三套粗估{decision["estimated_total_seconds_by_cards"][str(decision["selected_cards"]) ]/3600:.2f}小时。')
            for ds,item in decision['benchmarks'].items():
                log(f'[BATCH] {ds} 模块最优batch={item["batch"]["fastest_module_batch"]}；完整QA使用已实现的batch1。')
            full_path=prepare_full(cfg,decision,path)
            source=M.local(cfg['source_workflow']);old=M.read(source/'status.json')
            state.update(state='running',active_stage='partner_full',selected_cards=decision['selected_cards'],
                qa_batch_size=1,completed={'partner_smoke':old['completed']['partner_smoke']})
            M.write(root/'status.json',state)
            log('[FULL BEGIN] TempoMed721→HealthContradict81→MedEvidence284；不再等待审批。')
            M.execute(full_path)
            done=M.read(root/'full/status.json')
            if done['state']!='completed' or done.get('pending'):raise RuntimeError('全量未完整结束')
            state.update(state='completed',active_stage=None,finished_at=stamp(),
                next_stage='BGE Smoke留在后续队列；本次夜间执行范围到合作方MedEvidence全量结束')
            state['completed']['partner_full']={'run':W.relative(root/'full'),'finished_at':done['finished_at']}
            M.write(root/'status.json',state)
            log('[COMPLETED] 三套合作方全量结束；本次队列停止，不追加BGE或训练。')
        except BaseException as error:
            state.update(state='failed',error_type=type(error).__name__,error=str(error),finished_at=stamp())
            M.write(root/'status.json',state);log(f'[ERROR] {type(error).__name__}: {error}；停止，不重试。');raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare(args.config)
    else:run(args.config)
