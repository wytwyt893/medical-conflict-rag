"""Fixed seven historical extraction calls. Reuse original records; fill only missing 4B cells."""
import sys, os, subprocess, time, json, fcntl, signal, statistics, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'overnight_v2'))
import review_boundary as boundary
import engine
import run
q=boundary.q
OUT=q.ROOT/'artifacts/runs/08_c_stage/fixed_compact_20261209_01'
REPORT=q.ROOT/'docs/C阶段五模型同两题对照-2026-12-09.md'
SPECS={**q.MODELS,'27B':q.BASE['models']['27B']}
MODELS=['4B','8B','27B','30B','35B']
tasks={e['task_id']:e for e in q.EV}
questions={r['question']:r['dev_id'] for r in q.readl(q.OLD/'supplied/question_ledger.jsonl')}
old={(r['model'],r['arm'].split('_')[0],r['key']):r for r in q.readl(q.OLD/'semantic_outputs.jsonl')}

def record(m,t):
    v,k=t['arm'],t['key'];e=tasks[k]; msgs=q.extraction(e,v);historical=old.get((m,v,k))
    if historical:
        p=run.record_path(q.OLD,historical['arm'],'semantic',k)
        r=run.receipt(p,q.sha(q.OLD/'manifest.json'),q.digest(msgs))
        assert r==historical
        sec=r['elapsed_seconds']; peak=r['peak_allocated_bytes']/2**30
    else:
        p=(OUT if m=='4B' else boundary.ROOT/'pilot35' if m=='35B' else q.RUN)/'claims'/m/v/(k+'.json')
        if not p.exists():return None
        r=q.load(p);sec=r['seconds'];peak=r['peak_GiB']
        assert r['identity']==q.digest(dict(model=SPECS[m]['revision'],messages=msgs,budget=q.BASE['semantic'],gen=q.BASE['generation']))
        assert r['raw_sha256']==q.digest(r['raw']) and r['revision']==SPECS[m]['revision']
    assert r['messages']==msgs and r['budget']==q.BASE['semantic']
    val=q.assess(r['raw'],e,v)
    assert (r['validation']==val['strict_details'] if historical else r['validation']==val)
    accepted=q.accepted(val,'strict')
    return dict(model=m,arm=v,task=k,qid=questions[e['question']],evidence_id=e['evidence']['evidence_id'],document=e['evidence']['document_id'],input_hash=q.digest(msgs),evidence_hash=q.digest(e['evidence']),json=val['json_valid'],schema=val['strict_details']['schema_valid'],strict=val['strict'],usable=bool(accepted),claims=len(accepted),input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],seconds=sec,peak_GiB=peak,finish=r['raw']['finish_reason'],errors=val['strict_details']['errors'],path=str(p),sha256=q.sha(p),example=accepted[0]['fields'] if accepted else None)

def summarize():
    rows=[r for m in MODELS for t in boundary.matched() if (r:=record(m,t))]
    q.save(OUT/'paired_records.json',rows)
    lines=['# 五个模型在两题相同证据上的结构化提取','', '每个模型固定 4 条不同证据、7 个“证据 × 字段设计”输入。HealthContradict 105 占 5 次，MedEvidence 77 占 2 次。每次保留同一段原文。', '']
    for name,rs in [('总体',rows)]+[(qid,[r for r in rows if r['qid']==qid]) for qid in sorted({r['qid'] for r in rows})]:
        lines+=['## '+name,'','| 模型 | 已处理题 / 证据 / 调用 | JSON / Schema / 严格通过 | 非空交付率 | 有效 Claim 条数 | 平均生成秒 / 峰值 GiB |','|---|---:|---:|---:|---:|---:|']
        for m in MODELS:
            xs=[r for r in rs if r['model']==m]
            if not xs:continue
            lines.append(f"|{m}|{len(set(r['qid'] for r in xs))} / {len(set(r['task'] for r in xs))} / {len(xs)}|"+' / '.join(str(sum(r[k] for r in xs)) for k in ['json','schema','strict'])+f"|{sum(r['usable'] for r in xs)}/{len(xs)}|{sum(r['claims'] for r in xs)}|{statistics.mean(r['seconds'] for r in xs):.2f} / {max(r['peak_GiB'] for r in xs):.2f}|")
        lines.append('')
    lines+=['## 配置与解释','','| 模型 | 仓库 / revision | 本地权重 |','|---|---|---|']
    for m in MODELS:lines.append(f"|{m}|{SPECS[m]['repo']} @ {SPECS[m]['revision']}|{SPECS[m]['path']}|")
    lines+=['','BF16、SDPA、单卡、batch 1、greedy、关闭思考，输入 16384、上下文 20480、输出 2048。Prompt、Schema、校验器按每个任务对齐。历史执行器显式合并 Tokenizer 和模型 EOS，后续执行器按模型配置识别 EOS；模型原生分词和运行环境有差异。耗时只算生成。','','每段返回空列表可通过历史严格标准。非空交付率另外要求至少一条带来源的合格 Claim。任务是单证据抽取，无跨证据关系调用。核心字段医学准确性、必要条件漏检率、幻觉率和冲突正确性均缺独立人工金标，记 NA。','','## 可溯源的通过及失败样本','']
    for m in MODELS:
        xs=[r for r in rows if r['model']==m]
        for ok in (True,False):
            r=next((x for x in xs if x['usable']==ok),None)
            if not r:
                lines.append(f"- {m}：当前样本无{'非空严格通过' if ok else '失败'}案例。");continue
            detail=('；'.join(f"{k}={v['value']}" for k,v in list(r['example'].items())[:2]) if ok else str(r['errors'][:1])[:240])
            lines.append(f"- {m}，{r['qid']}，{r['arm']}，{r['evidence_id']}：{detail}。[原始输出]({r['path']})")
    complete=len(rows)==35
    lines+=['','## 汇报结论','']
    if complete:
        lines.append('相同七次调用的非空合格交付数为'+ '、'.join(f"{m} {sum(r['usable'] for r in rows if r['model']==m)}/7" for m in MODELS)+'。这一小测只覆盖两题。正式 Extractor 固定使用 27B。')
    else:lines.append(f'阶段结果，已有 {len(rows)}/35 个记录。')
    dest=REPORT if complete else OUT/'comparison_partial.md'
    tmp=dest.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(dest)
    return rows

def prepare():
    boundary.verified();rows=summarize()
    missing=[(m,t) for m in MODELS for t in boundary.matched() if record(m,t) is None]
    assert len(missing)==4 and {m for m,t in missing}=={'4B'}
    q.save(OUT/'paired_plan.json',dict(todo=[t for _,t in missing],models=SPECS['4B']['revision'],historical_manifest=q.sha(q.OLD/'manifest.json'),new_manifest=q.sha(q.RUN/'manifest.json'),source=q.sha(__file__)))
    q.save(OUT/'status.json',dict(stage='prepared',done=31,total=35))
def worker(i,uid):
    q.verify(q.OLD);engine.RUN=OUT
    model=engine.Engine('4B',i,uid)
    def timeout(*_):raise TimeoutError('600s')
    signal.signal(signal.SIGALRM,timeout)
    for j,t in enumerate(q.load(OUT/'paired_plan.json')['todo'],1):
        v,k=t['arm'],t['key'];e=tasks[k];msg=q.extraction(e,v)
        assert q.digest(msg)==t['message_hash']
        q.save(OUT/'status.json',dict(stage='五模型配对补测 4B',sample=j,total=4,arm=v,qid=questions[e['question']],gpu=i))
        model.call(engine.cp('4B',v,k),msg,'semantic',lambda raw:q.assess(raw,e,v))
def launch():
    assert q.load(OUT/'paired_plan.json')['source']==q.sha(__file__)
    lock,g=q.acquire(OUT,q.BASE,'4B 两题配对缺失项',300,30,0)
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g['index']),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        subprocess.run([SPECS['4B']['python'],'-Bu',__file__,'worker',str(g['index']),g['uuid']],env=env,check=True,pass_fds=(lock.fileno(),))
    finally: lock.close()
    assert len(summarize())==35
    q.save(OUT/'status.json',dict(stage='五模型配对验收完成',done=35,total=35))
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='run':
        with (OUT/'pair_queue.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:launch()
            except Exception as ex:
                q.save(OUT/'status.json',dict(stage='配对补测停止',error=repr(ex)));raise
