#!/usr/bin/env python3
"""四板块：合作方Smoke→[用户选全量]→合作方Full→BGE Smoke→[用户选全量]→BGE Full。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tomllib
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s2g_workflow_smoke',HERE/'smoke.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
ROOT=M.ROOT
CONFIG=HERE/'workflow.toml'
ORDER=('partner_smoke','partner_full','bge_smoke','bge_full')
SCRIPT='experiments/02_research/09_s2g_judge/smoke.py'


def config():
    cfg=tomllib.loads(CONFIG.read_text())
    if (cfg['purpose']!='judge_four_stage_evaluation' or cfg['stage_order']!=list(ORDER)
            or cfg['datasets']!=list(M.DATASETS) or cfg['smoke_order']!=['single','dual','long','batch']
            or cfg['training'] or cfg['automatic_retry'] or not cfg['pause_before_every_full']
            or not cfg['bge_smoke_requires_partner_full'] or not cfg['user_instruction']):
        raise ValueError('仅当前四板块顺序，不自动选择全量配置、训练或重试')
    M.local(cfg['planned_run']).relative_to(ROOT/'artifacts/runs/02_research/09_s2g_judge')
    return cfg


def status_path(cfg):return M.local(cfg['planned_run'])/'status.json'
def relative(path):return str(path.relative_to(ROOT))


def runtime(cfg,stage,path,run):
    index=ORDER.index(stage);full=stage.endswith('_full')
    return {'gpu_execution_approved':not full and cfg['smoke_authorized'],
        'api_execution_approved':stage=='partner_smoke' and cfg['smoke_authorized'],
        'approved_config':relative(path),'approved_run':relative(run),'approved_jobs':[],
        'training':False,'automatic_retry':False,'full_benchmark':full,
        'user_instruction':cfg['user_instruction'],
        'workflow_gate':{'status':relative(status_path(cfg)),'stage':stage,
                         'requires_completed':list(ORDER[:index])}}


def prepared_data(cfg):
    """复用已检查的题单/适配数据；原CPU准备和历史结果均不改。"""
    template=M.local(cfg['prepared_template']);original=M.read(template/'manifest.json')
    base=M.load_config(ROOT/M.DEFAULT)
    expected={k:v for k,v in original['config'].items() if k!='planned_run'}
    if expected!={k:v for k,v in M.science(base).items() if k!='planned_run'}:
        raise M.IdentityError('原CPU准备与当前基础配置不同')
    changed=SCRIPT
    before=original['files'].get(changed)
    if before is None:raise M.IdentityError('缺少原Smoke代码身份')
    files={p:fp for p,fp in original['files'].items() if p!=changed}
    M.check_files(files) # 数据、底座、LoRA、旧接口等不得改变。
    for p in (HERE/'smoke.py',Path(__file__).resolve(),CONFIG):files[relative(p)]=M.fingerprint(p)
    files[relative(template/'manifest.json')]=M.fingerprint(template/'manifest.json')
    return base,original,files,{'path':changed,'before':before,'after':files[changed]}


def snapshot(run,files,cfgpath):
    with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as archive:
        for p in files:
            if not Path(p).is_absolute() and not p.startswith('artifacts/') and p!='configs/local.toml':
                archive.add(M.local(p),arcname=p,recursive=False)
        archive.add(cfgpath,arcname=relative(cfgpath),recursive=False)


def prepare():
    cfg=config();root=M.local(cfg['planned_run'])
    if root.exists():raise FileExistsError('四板块目录已存在，不覆盖或自动重启')
    base,template,files,revision=prepared_data(cfg);root.mkdir(parents=True)
    info={'config':cfg,'source_revision':revision,'stages':{},'files':files}
    for stage,backend in [('partner_smoke','partner'),('bge_smoke','bge')]:
        run=root/stage;run.mkdir();path=root/(stage+'.toml')
        child=deepcopy(base);child['planned_run']=relative(run)
        child['runtime']=runtime(cfg,stage,path,run)
        jobs=M.job_plan(child)
        approved=(['interface'] if backend=='partner' else [])+[
            f'{ds}:{backend}:lora:{group}' for group in cfg['smoke_order'] for ds in cfg['datasets']]
        child['runtime']['approved_jobs']=approved
        M.shared.shared.shared.write_toml(path,child)
        manifest=deepcopy(template)
        manifest.update(config=M.science(child),files=deepcopy(files),jobs=jobs,
            source_revision=revision,workflow_stage=stage,
            max_retrieve_requests_approved=sum(jobs[k].get('retrieve_cap',0) for k in approved),
            max_generation_records_approved=sum(jobs[k]['calls'] for k in approved))
        shutil.copyfile(M.local(cfg['prepared_template'])/'requests.jsonl',run/'requests.jsonl')
        manifest['files'][relative(run/'requests.jsonl')]=M.fingerprint(run/'requests.jsonl')
        snapshot(run,manifest['files'],path);M.write(run/'manifest.json',manifest)
        info['stages'][stage]={'config':relative(path),'run':relative(run),'approved_jobs':approved,
            'science':M.science(child),'smoke_authorized':True}
        print(f'[prepared] {stage}: {len(approved)}组，60次QA，最多'
              f'{manifest["max_retrieve_requests_approved"]}次retrieve/'
              f'{manifest["max_generation_records_approved"]}条生成尝试',flush=True)
    for stage in ('partner_full','bge_full'):
        info['stages'][stage]={'state':'requires_user_configuration','approved':False,
            'config':relative(root/(stage+'.toml')),'run':relative(root/stage)}
    M.write(root/'manifest.json',info)
    print('[prepared] 两处全量关口未批准；全量之后自动接下一Smoke，不修改冻结Baseline。',flush=True)


def prepare_recovery(source,output):
    """断网后的CPU准备：新目录、复用已完成题；GPU/API批准清空，不启动运行。"""
    source=M.local(source);root=M.local(output)
    for path in (source,root):path.relative_to(ROOT/'artifacts/runs/02_research/09_s2g_judge')
    if root.exists():raise FileExistsError('续跑必须使用新目录，旧结果不覆盖')
    prior=M.read(source/'manifest.json');state=M.read(source/'status.json')
    if state.get('state')!='failed' or state.get('active_stage')!='partner_smoke' or state.get('completed'):
        raise ValueError('本入口仅恢复本次合作方第一Smoke的断线，不复用全量批准')
    part=prior['stages']['partner_smoke'];old_run=M.local(part['run'])
    old_state=M.read(old_run/'status.json');key=old_state.get('active',{}).get('job')
    old_manifest=M.read(old_run/'manifest.json');job=old_manifest['jobs'].get(key,{})
    gpus=old_state.get('active',{}).get('gpus',[])
    if old_state['state']!='failed' or job.get('kind')!='single' or len(gpus)!=1:
        raise ValueError('仅准备单卡QA被断网打断的恢复；其他情况需单独检查')
    worker=old_run/key.replace(':','/')/f'gpu{gpus[0]}'
    worker_state=M.read(worker/'status.json')
    if worker_state.get('error_type') not in {'RemoteDisconnected','ConnectionResetError','TimeoutError','URLError'}:
        raise ValueError('不是已确认的断线问题；不能把OOM等错误当网络故障续跑')
    previous=M.rows(worker/'predictions.jsonl')
    expected=old_manifest['datasets'][job['dataset']]['question_ids']
    # 只按完整记录确认已完成，不按对错选择；出错题从头重新执行，旧部分Trace仍保留。
    M.remaining_questions([SimpleNamespace(question_id=q) for q in expected],previous)
    if worker_state['questions_completed']!=len(previous) or not 0<len(previous)<len(expected):
        raise M.IdentityError('旧完成数与预测记录不一致')
    if set(old_state['completed'])!={'interface'}:
        raise M.IdentityError('预期仅接口组完成，实际旧队列不同')
    changed=(SCRIPT,relative(Path(__file__).resolve()))
    files={p:fp for p,fp in prior['files'].items() if p not in changed}
    M.check_files(files)
    revision={p:{'before':prior['files'].get(p),'after':M.fingerprint(M.local(p))} for p in changed}
    for p in changed:files[p]=revision[p]['after']
    # 只读固定旧状态/调用/来源；无需复制或改写已完成题和接口组。
    for path in source.rglob('*'):
        if path.is_file() and path.suffix in {'.json','.jsonl'}:
            files[relative(path)]=M.fingerprint(path)
    cfg=deepcopy(prior['config']);cfg['planned_run']=relative(root);cfg['recovery_from']=relative(source)
    root.mkdir(parents=True);cfgpath=root/'workflow.toml'
    M.shared.shared.shared.write_toml(cfgpath,cfg)
    files[relative(cfgpath)]=M.fingerprint(cfgpath)
    info={'config':cfg,'files':deepcopy(files),'stages':{},'source_revision':revision,
          'recovery':{'source':relative(source),'reason':worker_state['error_type'],
                      'completed_qa':len(previous),'failed_question_restarts_from_turn':1,
                      'automatic_retry':False,'execution_approved':False}}
    for stage,backend in [('partner_smoke','partner'),('bge_smoke','bge')]:
        old_part=prior['stages'][stage];manifest=deepcopy(M.read(M.local(old_part['run'])/'manifest.json'))
        child=M.load_config(M.local(old_part['config']));run=root/stage;run.mkdir();path=root/(stage+'.toml')
        child['planned_run']=relative(run)
        child['runtime']=runtime(cfg,stage,path,run)
        child['runtime'].update(gpu_execution_approved=False,api_execution_approved=False,
            approved_jobs=list(old_part['approved_jobs']),recovery_decision={
                'approved':False,'user_instruction':'','source_run':relative(source)})
        M.shared.shared.shared.write_toml(path,child)
        manifest.update(config=M.science(child),files=deepcopy(files),source_revision=revision,
                        workflow_stage=stage,recovery=deepcopy(info['recovery']))
        if stage=='partner_smoke':
            done=deepcopy(old_state['completed'])
            for value in done.values():value['source_run']=str(old_run.relative_to(ROOT))
            manifest['continued_jobs']=done
            manifest['continued_predictions']={key:[{'slot':0,'path':relative(worker/'predictions.jsonl'),
                'question_ids':[r['question_id'] for r in previous]}]}
            manifest['max_retrieve_requests_approved']=old_manifest['max_retrieve_requests_approved']-len(previous)*4
            manifest['max_generation_records_approved']=old_manifest['max_generation_records_approved']-18-len(previous)*13
        shutil.copyfile(M.local(old_part['run'])/'requests.jsonl',run/'requests.jsonl')
        manifest['files'][relative(run/'requests.jsonl')]=M.fingerprint(run/'requests.jsonl')
        snapshot(run,manifest['files'],path);M.write(run/'manifest.json',manifest)
        info['stages'][stage]={'config':relative(path),'run':relative(run),
            'approved_jobs':list(child['runtime']['approved_jobs']),'science':M.science(child),
            'smoke_authorized':False}
    for stage in ('partner_full','bge_full'):
        info['stages'][stage]={'state':'requires_user_configuration','approved':False,
            'config':relative(root/(stage+'.toml')),'run':relative(root/stage)}
    M.write(root/'manifest.json',info)
    print(f'[CPU recovery prepared] 新目录={root}；复用接口组及{len(previous)}题；'
          '本组剩余4题＋其余Smoke；GPU/API/recovery_decision均false，不自动启动。',flush=True)


def prepare_full(backend,cards):
    cfg=config();root=M.local(cfg['planned_run']);state=M.read(root/'status.json')
    stage=backend+'_full';previous=ORDER[ORDER.index(stage)-1]
    if state['state']!='waiting_for_full_configuration' or state['active_stage']!=stage or previous not in state['completed']:
        raise ValueError('必须先完成对应Smoke，再由用户选择全量配置')
    if cards not in (1,2):raise ValueError('完整QA目前每卡逐题batch1，可选择单/双卡；模块batch测速不是QA批处理')
    path=root/(stage+'.toml');run=root/stage
    if path.exists() or run.exists():raise FileExistsError('已有全量准备，不覆盖配置或重试结果')
    base,template,files,revision=prepared_data(cfg)
    child=deepcopy(base);child.update(purpose='s2g_judge_retriever_full',planned_run=relative(run),
        groups=['full'],question_count=0,full_cards=cards,full_backend=backend)
    child['runtime']=runtime(cfg,stage,path,run)
    child['runtime']['full_decision']={'approved':False,'backend':backend,'cards':cards,'user_instruction':''}
    jobs=M.job_plan(child);child['runtime']['approved_jobs']=list(jobs)
    parts=deepcopy(template['datasets'])
    for ds in child['datasets']:
        _,questions,_,_,budgets,_,_,_=M.inputs(ds,child)
        parts[ds]['question_ids']=[q.question_id for q in questions]
        if len(questions)!=M.COUNTS[ds] or {r:M.asdict(v) for r,v in budgets.items()}!=parts[ds]['budgets']:
            raise M.IdentityError('全量题数或冻结预算不一致')
    run.mkdir();M.shared.shared.shared.write_toml(path,child)
    manifest=deepcopy(template)
    manifest.update(config=M.science(child),datasets=parts,jobs=jobs,files=files,
        workflow_stage=stage,source_revision=revision,
        max_retrieve_requests_all_proposed=sum(j['retrieve_cap'] for j in jobs.values()),
        max_generation_records_all_proposed=sum(j['calls'] for j in jobs.values()))
    snapshot(run,files,path);M.write(run/'manifest.json',manifest)
    print(f'[prepared only] {stage}: 1086题、{cards}卡、每卡QA batch1。GPU/API及full_decision仍false。',flush=True)


def advance(state,stage,run):
    child=M.read(run/'status.json')
    if child['state']!='completed' or child.get('pending'):
        raise RuntimeError('上一板块未完整完成，不跳到下一板块')
    state['completed'][stage]={'run':relative(run),'finished_at':child['finished_at']}
    index=ORDER.index(stage)
    state.update(active_stage=ORDER[index+1] if index+1<len(ORDER) else None,
                 state='running' if index+1<len(ORDER) else 'completed')


def ready_full(cfg,info,stage):
    path=M.local(info['stages'][stage]['config'])
    if not path.exists():return False
    child=M.load_config(path);rt=child['runtime'];proof=rt.get('full_decision',{})
    return (rt['gpu_execution_approved'] is True and proof.get('approved') is True
        and bool(proof.get('user_instruction')) and (stage=='bge_full' or rt['api_execution_approved'] is True))


def run():
    cfg=config();root=M.local(cfg['planned_run']);info=M.read(root/'manifest.json')
    if info['config']!=cfg:raise M.IdentityError('四板块计划准备后发生变化')
    M.check_files(info['files'])
    lock=(root/'run.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_locked(cfg,root,info)
    finally:
        lock.close()


def run_locked(cfg,root,info):
    status=status_path(cfg)
    state=M.read(status) if status.exists() else {'state':'running','active_stage':ORDER[0],
        'completed':{},'started_at':M.now(),'pid':os.getpid()}
    if state['state'] not in ('running','waiting_for_full_configuration') or (
            state['state']=='running' and status.exists()):
        raise ValueError('仅新队列或人工全量确认关口可启动；失败队列不自动重试')
    state['pid']=os.getpid()
    try:
        while state['active_stage']:
            stage=state['active_stage'];part=info['stages'][stage]
            if stage.endswith('_full') and not ready_full(cfg,info,stage):
                state.update(state='waiting_for_full_configuration',waiting_since=M.now())
                M.write(status,state)
                print(f'[WAIT USER] {stage}：Smoke已完成，已释放显卡；等待用户选择单/双卡及批准全量。'
                      '本队列不会自行开始全量或跳过本板块。',flush=True)
                return
            state.update(state='running',active_stage=stage);M.write(status,state)
            path=M.local(part['config']);child=M.load_config(path)
            backend=stage.split('_')[0]
            if any((':bge:' if backend=='partner' else ':partner:') in k for k in child['runtime']['approved_jobs']):
                raise M.IdentityError('不能把另一个Retriever提前混入本板块')
            if backend=='partner':
                if os.environ.get(child['partner_base_url_env'],'').rstrip('/')!=child['expected_base_url']:
                    raise ValueError('先设置已有本机隧道地址，不创建VPN或转发')
                # 首次占GPU前检查现有隧道；只GET，不上传或绕过401。
                health=M.online.client.Transport(child['expected_base_url'],root/(stage+'_service.jsonl'),15)
                if health.request('GET','/healthz').get('ready') is not True:raise RuntimeError('合作方服务未ready')
            print('[stage]',stage,'begin',M.now(),flush=True)
            M.execute(path);advance(state,stage,M.local(part['run']));M.write(status,state)
        print('[workflow completed] 四板块均完成。',flush=True)
    except BaseException as error:
        state.update(state='failed',error_type=type(error).__name__,error=str(error));M.write(status,state);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true')
    mode.add_argument('--prepare-full',choices=['partner','bge'])
    mode.add_argument('--prepare-recovery',type=Path,help='只做断线恢复的CPU准备，旧目录只读')
    parser.add_argument('--output',type=Path,help='恢复准备的新目录')
    parser.add_argument('--config',type=Path,default=CONFIG,help='独立队列配置；历史配置不改')
    parser.add_argument('--cards',type=int,choices=[1,2])
    args=parser.parse_args()
    CONFIG=args.config.resolve()
    if CONFIG!=HERE/'workflow.toml':CONFIG.relative_to(ROOT/'artifacts/runs/02_research/09_s2g_judge')
    if args.prepare:prepare()
    elif args.run:run()
    elif args.prepare_recovery:
        if not args.output:parser.error('--prepare-recovery需要--output新目录')
        prepare_recovery(args.prepare_recovery,args.output)
    else:prepare_full(args.prepare_full,args.cards)
