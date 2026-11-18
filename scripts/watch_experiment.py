#!/usr/bin/env python3
"""每30秒检查实验状态、进程和新日志；只提醒，不重启、不使用GPU。"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
ERROR = re.compile(r'Traceback \(most recent call last\)|^\w*(?:Error|Exception):|'
                   r'^(?:http\.client\.)?RemoteDisconnected:|CUDA out of memory|'
                   r'\[(?:ERROR|FATAL)\]')


def log(message):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    print(f'{stamp} {message}', flush=True)


def event_time(value):
    """日志前缀是发现时间；状态中有实际结束时间时另行保留，转为北京时间。"""
    if not isinstance(value,str):return '未记录；以前缀发现时间为准'
    try:
        stamp=datetime.fromisoformat(value.replace('Z','+00:00'))
        if stamp.tzinfo is None:return value+'（原记录未注明时区）'
        return stamp.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    except ValueError:return '无法解析；以前缀发现时间为准'


def stop_reason(result,stage):
    if result['state']=='failed' or result.get('parent_dead'):
        return '实验异常停止；报错及发现时间已记录，不自动重启'
    if (result.get('stage_states',{}).get(stage)=='completed'
            and result['state'] in {'waiting_for_full_configuration','completed'}):
        return f'{stage}完成；监测随Smoke结束，全量仍等待用户选择配置'
    return None


def alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        # Zombie processes cannot make progress even though kill(pid, 0) succeeds.
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat[stat.rfind(')') + 2:].split()[0] != 'Z'
    except PermissionError:
        return True  # Permission alone is not proof of exit.
    except (ProcessLookupError, FileNotFoundError):
        return False


def health(base_url, timeout=3):
    """只允许已有本机转发的healthz；不用环境代理，不检索、不重试。"""
    if base_url != 'http://127.0.0.1:18191':
        raise ValueError('健康检查只使用已有127.0.0.1:18191转发，不创建网络连接方案')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base_url + '/healthz', timeout=timeout) as response:
            data = json.loads(response.read(65536))
            if response.status == 200 and isinstance(data, dict) and data.get('ready') is True:
                return 'ready'
            return 'not_ready'
    except (OSError, ValueError, urllib.error.URLError) as error:
        # Do not log response bodies, credentials or query content.
        return 'unavailable:' + type(error).__name__


class LogTail:
    """从每份日志尾部开始，再增量读新行，避免每30秒重扫整份模型输出。"""
    def __init__(self):
        self.positions = {}

    def lines(self, path):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        prior = self.positions.get(path)
        if prior and prior[0] == identity and stat.st_size >= prior[1]:
            position = prior[1]
        else:
            position = max(0, stat.st_size - 65536)
        with path.open('rb') as stream:
            stream.seek(position)
            if position and (not prior or prior[0] != identity or stat.st_size < prior[1]):
                stream.readline()  # Skip a possible truncated first line.
            while True:
                start = stream.tell()
                value = stream.readline()
                if not value:
                    break
                if not value.endswith(b'\n'):
                    stream.seek(start)  # A writer may still be finishing this line.
                    break
                yield value.decode('utf-8', errors='replace').strip()
            self.positions[path] = (identity, stream.tell())


class Watcher:
    def __init__(self, root, queue_log=None, base_url=None):
        self.root, self.queue_log, self.base_url = Path(root), queue_log, base_url
        self.tail = LogTail()
        self.seen = set()
        self.previous_health = None

    def label(self, path):
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def notice(self, key, message):
        if key not in self.seen:
            log(message)
            self.seen.add(key)

    def check(self):
        failed = []
        parent = {};stage_states={};parent_dead=False
        for path in sorted(self.root.rglob('status.json')):
            try:
                data = json.loads(path.read_text())
                if not isinstance(data, dict):
                    raise ValueError('status is not an object')
            except (OSError, ValueError) as error:
                self.notice(('status_read', str(path), type(error).__name__),
                            f'[WARN] 状态文件暂时读不到或未写完：{self.label(path)}')
                continue
            if path == self.root / 'status.json':
                parent = data
            elif path.parent.parent==self.root:
                stage_states[path.parent.name]=data.get('state')
            state = data.get('state')
            if state == 'failed':
                failed.append(path)
                detail = str(data.get('error', '')).replace('\n', ' ')[:240]
                self.notice(('failed', str(path), data.get('finished_at'), detail),
                            f'[ERROR] {self.label(path)}：{data.get("error_type", "failure")} {detail} '
                            f'任务结束时间={event_time(data.get("finished_at"))}')
            elif state == 'running' and data.get('pid') and not alive(data['pid']):
                failed.append(path)
                if path==self.root/'status.json':parent_dead=True
                self.notice(('exit', str(path), data['pid']),
                            f'[ERROR] {self.label(path)}仍写running，但进程{data["pid"]}已退出')
        paths = set(self.root.rglob('*.log')) | set(self.root.rglob('predictions.jsonl'))
        if self.queue_log and self.queue_log.exists():
            paths.add(self.queue_log)
        for path in sorted(paths):
            try:
                for line in self.tail.lines(path):
                    if path.suffix == '.jsonl':
                        try:
                            row = json.loads(line)
                            if row.get('sample_error'):
                                # Ordinary bad samples remain in the results; not a queue failure.
                                self.notice(('sample', str(path), row.get('question_id')),
                                            f'[WARN] 普通样本异常，队列可继续：{self.label(path)} '
                                            f'{row.get("question_id")} {row["sample_error"].get("type")}')
                        except (ValueError, AttributeError):
                            self.notice(('bad_jsonl', str(path)), f'[WARN] 结果行读不到：{self.label(path)}')
                    elif ERROR.search(line):
                        self.notice(('log_error', str(path), line),
                                    f'[ERROR LOG] {self.label(path)}：{line[:240]}')
            except OSError as error:
                self.notice(('log_read', str(path), type(error).__name__), f'[WARN] 日志暂时读不到：{self.label(path)}')
        network = health(self.base_url) if self.base_url else 'not_checked'
        if network != self.previous_health:
            if network == 'ready':
                log('[NETWORK READY] 健康接口正常；已失败的实验仍需人工确认续跑，不会自动重启')
            elif self.base_url:
                log(f'[NETWORK ERROR] 健康接口{network}；端口监听不代表VPN/转发可用')
            self.previous_health = network
        active = parent.get('active_stage', parent.get('active', {}))
        log(f'[CHECK] state={parent.get("state", "not_started")} active={active} '
            f'完成板块={len(parent.get("completed", {}))} 异常状态文件={len(failed)} '
            f'health={network}；只监测，不重启')
        return {'state': parent.get('state'), 'failed_statuses': len(failed), 'health': network,
                'stage_states':stage_states,'parent_dead':parent_dead}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--queue-log', type=Path)
    parser.add_argument('--interval', type=float, default=30)
    parser.add_argument('--base-url-env', help='可选，只读healthz；例如PARTNER_RAG_BASE_URL')
    parser.add_argument('--lock', type=Path, required=True, help='监测自身的独立锁，不能使用实验run.lock')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--stop-after-stage',help='该Smoke完成或实验异常停止后，监测自动退出')
    args = parser.parse_args()
    root, lock_path = args.run.resolve(), args.lock.resolve()
    root.relative_to(ROOT / 'artifacts/runs')
    lock_path.relative_to(ROOT / 'artifacts/tmux')
    if not root.is_dir() or not math.isfinite(args.interval) or args.interval < 1:
        parser.error('实验目录必须存在，检查间隔至少1秒')
    if args.stop_after_stage and not re.fullmatch(r'[A-Za-z0-9_]+',args.stop_after_stage):
        parser.error('阶段名只能用字母、数字和下划线')
    base_url = os.environ.get(args.base_url_env, '').rstrip('/') if args.base_url_env else None
    if args.base_url_env and base_url != 'http://127.0.0.1:18191':
        parser.error('健康检查环境变量须为已有http://127.0.0.1:18191')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watcher = Watcher(root, args.queue_log.resolve() if args.queue_log else None, base_url)
        log(f'[MONITOR START] pid={os.getpid()} interval={args.interval:g}s run={root}；无GPU/检索/自动重试')
        while True:
            started = time.monotonic()
            result=watcher.check()
            reason=stop_reason(result,args.stop_after_stage) if args.stop_after_stage else None
            if reason:
                log('[MONITOR STOP] '+reason)
                return
            if args.once:
                return
            time.sleep(max(0, args.interval - (time.monotonic() - started)))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log('[MONITOR STOP] 用户停止监测，不影响实验')
