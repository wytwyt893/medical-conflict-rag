"""Read-only terminal view. Use --once for a single snapshot."""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAIR = ROOT / 'artifacts/runs/08_c_stage/fixed_compact_20261209_01'
PILOT = ROOT / 'artifacts/runs/08_c_stage/c_dual_20261208_01/e2_review_boundary/pilot35'
LIVE = ROOT / 'artifacts/runs/03_benchmark/tempomed/partner_setr27_compact_judge4_reason8_20261209_01'
LABELS = {'setr':'SetR 选文段','extractor':'27B 摘原句','compact_claim':'27B 提取单条语义',
          'compact_relation':'27B 比较证据对','judge':'4B 判断证据是否充分','reasoner':'8B 最终回答'}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def show():
    pair = read(PAIR / 'status.json')
    live = read(LIVE / 'status.json')
    total = sum(1 for _ in (PILOT/'claims').rglob('*.json'))
    print(time.strftime('%Y-%m-%d %H:%M:%S'), '  过夜实验进度\n')
    print(f'35B 两题小测     已保存 {total}/7 次模型输出')
    added = sum(1 for _ in (PAIR/'claims/4B').rglob('*.json'))
    print(f'五模型同输入对照  {31+added}/35 次已落盘（历史 31，本次新增 {added}）')
    print('                ', pair.get('stage','待启动'), pair.get('qid',''), pair.get('arm',''))
    samples = sum(1 for _ in (LIVE/'samples').glob('*.json'))
    print(f'TempoMed 问答    {samples}/721 题已落盘，{live.get("stage","准备中")}')
    if live.get('sample'):
        role = read(LIVE/'activity.json').get('role','')
        print(f'                 正在处理第 {live["sample"]} 题  {live.get("qid","")}  最近模型步骤 {LABELS.get(role,role)}')
    if 'idle_seconds' in live:
        print('                 连续观测两卡空闲',live['idle_seconds'],'/ 300 秒')
    if live.get('error') or pair.get('error'):
        print('需检查', live.get('error') or pair.get('error'))
    print('\nCtrl-C 退出视图。实验独立运行。',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--once',action='store_true')
    once = ap.parse_args().once
    while True:
        if not once: print('\033[2J\033[H',end='')
        show()
        if once: break
        time.sleep(3)
