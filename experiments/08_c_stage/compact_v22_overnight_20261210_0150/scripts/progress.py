import statistics
from datetime import datetime
from util import *
now=time.time()
def clock(t):return datetime.fromtimestamp(t).strftime("%m-%d %H:%M:%S")
queue=read(ROOT/"outputs/queue_status.json")
print("时间",clock(now)," 队列",queue["stage"]," 父进程",queue["pid"])
print("生成截止",clock(read(ROOT/"run_manifest.json")["generation_deadline"]))
for m in CFG['models']:
    d=ROOT/"outputs"/m
    if not (d/"status.json").exists(): print(m,"等待启动");continue
    state=read(d/"status.json")
    print(f"{m}  GPU{state['gpu']}  {state['status']}  {state['phase']}  {state.get('prompt','')} {state.get('evidence_id','')}")
    for tag,ids,total in (("开发","G",24),("新集","N",480)):
        files=sorted(p for arm in ("P2","P3") for p in (d/arm).glob(ids+"*.json"))
        if not files:continue
        rs=[read(p) for p in files];avg=statistics.mean(r['seconds'] for r in rs)
        print(f"  {tag} 已保存 {len(rs)}/{total} 次  可解析 {sum(r['parse_ok'] for r in rs)}  长度终止 {sum(r['finish_reason']=='length' for r in rs)}  平均 {avg:.1f}秒/条  此阶段余约 {(total-len(rs))*avg/3600:.2f} 小时")
if queue.get("error"):print("错误",queue["error"])

