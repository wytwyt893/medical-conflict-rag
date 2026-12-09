"""Terminal-only viewer for the frozen C-stage overnight queue. Standard library only."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RUN = Path(__file__).resolve().parents[3] / 'artifacts/runs/08_c_stage/c_dual_20261208_01'
LABELS = {'Compact': '精简字段', 'Full': '完整字段', 'C3a': '结论导向',
          'C3b': '条件导向', 'C3c': '规范化'}
EXPS = {'Compact': ('a', 'c'), 'Full': ('b', 'd'), 'C3a': ('e', 'f')}
OPS = {'extract': '逐条证据提取 Claim', 'pair': '跨证据 Claim 两两比较', 'judge': 'Judge 判断充分性'}
SCALE = {'extract': ('证据', 205), 'pair': ('证据状态', 206), 'judge': ('证据状态', 206)}

def read(path):
    return json.loads(path.read_text()) if path.exists() else {}

def experiment(op, sem, variant, gate, pair, run):
    if variant.endswith('-enum'):
        return '实验四 · 错误字段离散化前后对照'
    if op == 'extract' and sem in ('30B', '35B') and variant in ('C3a', 'C3b', 'C3c'):
        return '实验一 · 大模型复测原始三种结构'
    if (run/'interface_selection.json').exists() and op == 'judge' and not pair:
        return '实验三 · 入选接口的校验标准对照'
    if op == 'judge' and variant in EXPS and sem == '8B':
        return '实验二 · C3-v2' + EXPS[variant][pair] + ' 的 Judge 评估'
    if op == 'pair':
        return '实验二 · C3-v2' + EXPS[variant][1] + ' 的关系提取'
    if op == 'extract' and sem == '8B' and variant in EXPS:
        return '实验二 · 预提取有／无关系两组共用的 Claim'
    return '实验三前置 · 四套接口在 80% 门槛下的比较'

def latest(run, status, pieces):
    op, model, sem, names, gate, rel = pieces
    start = status.get('started', 0)
    log = run/'run.log'
    if not log.exists():return {}, None
    # Read a bounded tail. tqdm writes carriage returns and sometimes appends JSON without a newline.
    with log.open('rb') as f:
        f.seek(max(0, f.seek(0, os.SEEK_END)-131072))
        lines = f.read().decode(errors='replace').splitlines()
    loaded = False
    for line in reversed(lines):
        pos = line.find('{"time":')
        if pos >= 0:
            try: row = json.loads(line[pos:])
            except ValueError: continue
            if datetime.fromisoformat(row['time']).timestamp() < start:break
            if row['event']=='model_loaded' and row['model']==model:
                loaded=True;break
            if (row['event']=='progress' and row['stage']==op and row['model']==model
                and row['arm'] in names.split(',') and row.get('semantic_model',model)==sem
                and row.get('gate',gate)==gate and int(row.get('relations',int(rel)))==int(rel)):
                return row, '已加载'
        if ' WAIT ' in line:break
        if 'Loading weights:' in line:
            match=re.search(r'Loading weights:\s*(\d+)%',line)
            if match:return {}, '加载权重 '+match.group(1)+'%'
    return {}, '已加载' if loaded else None

def screen(run):
    s=read(run/'status.json'); stage=s.get('stage','preparing')
    lines=['C 阶段过夜实验    '+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m-%d %H:%M:%S')+' 北京时间']
    waiting=stage=='waiting_gpu'
    job=s.get('phase','') if waiting else stage
    if '__' in job:
        parts=job.split('__');op,model,sem,names,gate,rel=parts;variants=names.split(',')
        event,load_state=({},None) if waiting else latest(run,s,parts)
        v=event.get('arm',variants[0]);idx=variants.index(v);noun,total=SCALE[op]
        done=event.get('done',0)
        # On transitions only infer the NEXT scheduled item; logs certify completed items.
        if done==total and idx+1<len(variants):
            idx+=1;v=variants[idx];done=0
        lines += [experiment(op,sem,v,gate,bool(int(rel)),run),
          f'小组  {sem} 语义模型 / {v} {LABELS.get(v.split("-")[0],v)} / '+OPS[op],
          '校验  '+('历史严格标准' if gate=='strict' else '关键字段必过' if gate=='core' else f'{float(gate):.0%} 字段门槛')+
          ('    使用关系分析' if rel=='1' else '')]
        if waiting:
            idle='、'.join(f'GPU{k} {sec} 秒' for k,sec in s.get('idle_seconds',{}).items())
            lines += ['正在等卡    '+(idle or '尚无连续空闲记录')+'，需满 300 秒']
        else:
            lines += [f'运行设备  GPU{s["physical_gpu"]}    当前模型 {model}    '+(load_state or '初始化或恢复进度中'),
                f'本组进度  已完成 {done} / {total} 条{noun}'+
                (f'    按顺序下一条为第 {done+1} 条' if done<total else '    本组已处理完')]
            if event:
                lines.append(f'最近落盘  {event["arm"]} 第 {event["done"]} 条    本工作进程累计校验失败 {event["failures"]}    {event["time"][11:19]}')
            if op=='pair':lines.append('此处按证据状态计数，每个状态中可包含零个或多个 Claim 对。')
    else:
        lines.append({'finished':'实验队列已结束','stopped':'队列已停止','waiting_for_verified_35B':'等待 35B 下载并核验',
                      'preparing':'CPU 预检或等待启动'}.get(stage,stage))
        if stage=='pilot35_matched':
            lines[-1]=f'35B 同两题配对小测：已落盘 {s.get("done",0)}/7 次'
        if stage=='waiting_gpu' and job=='pilot35_matched':
            lines[-1]='35B 同两题配对小测正在等待连续空闲的 GPU'
        if stage=='paused_after_e2_pilot':
            lines[-1]='实验二后队列已暂停；35B 两题小测'+('已完成' if s.get('pilot')=='complete' else '因显存不足已跳过')
        if stage=='oom_cooldown':
            lines[-1]='显存不足，已跳过当前组。冷却剩余 '+str(max(0,int(s['resume_after']-time.time())))+' 秒'
        if s.get('error'):lines.append(str(s['error']))
    skips=sorted((run/'oom_policy'/'oom').glob('*.json'),key=lambda p:p.stat().st_mtime)
    if skips:
        last=read(skips[-1]);lines.append(f'显存不足已跳过 {len(skips)} 组，最近一次 {last["model"]} / {last["arm"]}')
    if shutil.which('nvidia-smi'):
        try:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=3)
            lines.append('显卡实测  '+'    '.join(f'GPU{i} 显存 {mem} MiB、利用率 {util}%' for i,mem,util in
                ([x.strip() for x in line.split(',')] for line in raw.splitlines())))
        except (OSError,subprocess.SubprocessError):pass
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');args=p.parse_args()
    try:
        while True:
            if sys.stdout.isatty() and not args.once:print('\033[2J\033[H',end='')
            print(screen(RUN),flush=True)
            if args.once or read(RUN/'status.json').get('stage') in ('finished','stopped','paused_after_e2_pilot'):break
            time.sleep(3)
    except KeyboardInterrupt:pass
