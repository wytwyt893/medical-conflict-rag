#!/usr/bin/env python3
"""每30秒只读检查GPU；支持等空闲退出或持续监测，不启动实验。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import subprocess
import time
from zoneinfo import ZoneInfo


def log(message):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    print(f'{stamp} {message}', flush=True)


def query(fields, kind='gpu'):
    result = subprocess.run(
        ['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def parse_snapshot(gpu_rows, process_rows, requested):
    """未知值/缺失设备按错误处理，不能把查询失败当空卡。"""
    devices = {}
    for row in gpu_rows:
        if len(row) != 5:
            raise ValueError('GPU查询字段不完整')
        index, uuid, used, total, util = [x.strip() for x in row]
        index, used, total, util = map(int, (index, used, total, util))
        if index in devices or not uuid or not (0 <= used <= total and total > 0 and 0 <= util <= 100):
            raise ValueError('GPU身份或资源数值异常')
        devices[index] = {'uuid': uuid, 'used': used, 'total': total, 'util': util, 'pids': []}
    for row in process_rows:
        if len(row) != 2 or not row[0].strip() or int(row[1].strip()) <= 0:
            raise ValueError('计算进程查询字段异常')
        uuid, pid = row[0].strip(), int(row[1].strip())
        for device in devices.values():
            if device['uuid'] == uuid:
                device['pids'].append(pid)
    if any(index not in devices for index in requested):
        raise ValueError('请求的GPU不存在或查询遗漏')
    return {index: devices[index] for index in requested}


def is_idle(device, *, max_memory_mib=0):
    if type(max_memory_mib) is not int or not 0 <= max_memory_mib <= 16:
        raise ValueError('空闲显存容差只能为0—16MiB')
    return device['used'] <= max_memory_mib and device['util'] == 0 and not device['pids']


def read_snapshot(requested):
    return parse_snapshot(query('index,uuid,memory.used,memory.total,utilization.gpu'),
                          query('gpu_uuid,pid', kind='compute-apps'), requested)


def wait_for_idle(requested=(0, 1), *, interval=30, confirmations=2,
                  max_wait_hours=12, once=False, require_all=False, continuous=False,
                  max_idle_memory_mib=0, return_ready=False):
    """返回先满足空闲条件的物理卡；max_wait_hours=None表示不限等待时间。"""
    if (not requested or len(set(requested)) != len(requested) or min(requested) < 0
            or interval <= 0 or confirmations < 1
            or (max_wait_hours is not None and max_wait_hours <= 0)):
        raise ValueError('卡号、检查间隔、确认次数或等待时间不合法')
    if continuous and once:
        raise ValueError('持续监测不能同时指定只检查一次')
    if (type(max_idle_memory_mib) is not int or not 0 <= max_idle_memory_mib <= 16
            or (continuous and return_ready)):
        raise ValueError('空闲容差须为0—16MiB；持续监测不返回卡列表')
    counts = dict.fromkeys(requested, 0)
    identities = None
    last_ready = ()
    deadline = None if continuous or max_wait_hours is None else time.monotonic() + max_wait_hours * 3600
    behavior = '空闲后继续，直到手动停止' if continuous else '确认空闲后返回'
    if deadline is None and not continuous: behavior += '；不限等待时间'
    log(f'开始只读监测 GPU={requested}；间隔={interval:g}s；{behavior}；'
        f'空闲显存容差={max_idle_memory_mib}MiB，不运行模型。')
    while True:
        snapshot = read_snapshot(requested)
        current_ids = {i: d['uuid'] for i, d in snapshot.items()}
        if identities is not None and current_ids != identities:
            raise ValueError('等待期间GPU身份发生变化')
        identities = current_ids
        for index, device in snapshot.items():
            counts[index] = min(counts[index] + 1, confirmations) if is_idle(
                device, max_memory_mib=max_idle_memory_mib) else 0
            log(f'GPU{index} 显存={device["used"]}/{device["total"]}MiB '
                f'利用率={device["util"]}% 计算进程数={len(device["pids"])} '
                f'连续空闲={counts[index]}/{confirmations}')
        ready = [i for i in requested if counts[i] >= (1 if once else confirmations)]
        if ready and (not require_all or len(ready) == len(requested)):
            if not continuous:
                log(f'READY selected_gpu={ready[0]}；仅确认当前空闲，不预留显卡。')
                return tuple(ready) if return_ready else ready[0]
            if tuple(ready) != last_ready:
                log(f'IDLE GPUs={ready}；继续监测，不退出或启动实验。')
            last_ready = tuple(ready)
        else:
            last_ready = ()
        if once:
            return None
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('等待已到上限；未启动实验')
        time.sleep(interval if deadline is None else min(interval, max(0, deadline - time.monotonic())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0,1', help='监测的物理卡编号，默认0,1')
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--confirmations', type=int, default=2, help='连续空闲次数')
    parser.add_argument('--max-wait-hours', type=float, default=12)
    parser.add_argument('--max-idle-memory-mib', type=int, default=0,
                        help='最多容忍16MiB残留；利用率及计算进程仍须为0')
    parser.add_argument('--once', action='store_true', help='只检查一次，不等待')
    parser.add_argument('--all', action='store_true', help='等待指定的所有卡同时满足空闲条件')
    parser.add_argument('--continuous', action='store_true', help='持续监测直到手动停止；空闲不退出，不设等待超时')
    args = parser.parse_args()
    try:
        requested = tuple(int(x) for x in args.gpus.split(','))
        selected = wait_for_idle(requested, interval=args.interval,
            confirmations=args.confirmations, max_wait_hours=args.max_wait_hours,
            once=args.once, require_all=args.all, continuous=args.continuous,
            max_idle_memory_mib=args.max_idle_memory_mib)
        return 0 if selected is not None else 1
    except TimeoutError as exc:
        log(f'TIMEOUT {exc}')
        return 3
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        log(f'CHECK_FAILED {type(exc).__name__}：{exc}；停止监测。')
        return 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log('STOPPED 用户中断监测。')
        raise SystemExit(130)
