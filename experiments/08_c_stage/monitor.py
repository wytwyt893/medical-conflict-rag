"""Read-only live monitor. Use watch -n 10 python3 .../monitor.py."""
import json,time
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'artifacts/runs/08_c_stage/c_judge_semantic_20261207_01'
def get(p):return json.loads(p.read_text()) if p.exists() else {}
s=get(r/'status.json');cfg=get(r/'config.json')
print('阶段',s.get('stage'),s.get('phase',''),'CPU验收',get(r/'cpu_acceptance.json').get('passed'),'队列PID',get(r/'queue_identity.json').get('pid'))
print('更新',s.get('updated_at'),'卡',s.get('gpu'),'连续空闲秒',s.get('idle_seconds'),'原因',s.get('error',s.get('waiting_reason','')))
w=get(r/'current_worker.json')
if w: print('最近worker',w['pid'],get(r/'workers'/w['stage']/'status.json'))
print('实验组           Evidence       Judge     Smoke')
for g in cfg['groups']:
    p=r/'arms'/g
    def count(d):return sum(not f.name.endswith('.started.json') for f in (p/d).glob('*.json'))
    print(f"{g:12} {count('per_evidence'):4} / {205 if g.startswith('C3') else 0:3}    {count('per_state'):3} / 206    "+('失败' if (p/'smoke_failed.json').exists() else '通过' if (p/'smoke_passed.json').exists() else '待完成'))
for name in ['errors.jsonl','run.log']:
    p=r/name
    if p.exists() and p.stat().st_size:
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-2048));print(name,f.read().decode(errors='replace').splitlines()[-1][:400])
