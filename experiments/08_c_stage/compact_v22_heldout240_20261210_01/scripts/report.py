"""Offline scoring and paired reporting. Read immutable per-Evidence commits only."""
import argparse
import collections
import csv
import statistics
import sys
from evaluation import evaluate, R, A
from pipeline import process, FIELDS
from definitions import DEFS
from diagnostics import classify,repair_effects
from review import decisions
from util import *

COLUMNS=[(m,p,b) for m in CFG['models'] for p in ("P2","P3") for b in (0,1)]
def name(col):
    m,p,b=col
    return m+" "+p+("+Repair" if b else "")
def table(p,fields,rows):
    tmp=p.with_suffix(".tmp."+str(os.getpid()))
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def display(v):
    if isinstance(v,dict):
        if v["value"] is None:return "NA (0 denom.)"
        return f"{v['value']*100:.2f}% ({v['num']}/{v['den']})"
    return "NA" if v is None else str(round(v,4)) if isinstance(v,float) else str(v)
def scalar(v):
    return v.get("value") if isinstance(v,dict) else v
def cost(raw,rr):
    total=sum(r["seconds"] for r in raw);n=len(raw)
    k=sum(len(r["claims"]) for r in raw);outs=sum(r["output_tokens"] for r in raw)
    repair=sum(v["postprocess_seconds"] for v in rr)
    return {"Evidence Count":n,"Inference Calls":n,"Total Generation Time":total,"Mean Evidence Latency":total/n,
        "Mean Claim Latency":total/k if k else None,"Input Tokens":sum(r['input_tokens'] for r in raw),"Output Tokens":outs,
        "Mean Output Tokens":outs/n,"Peak Allocated VRAM":max(r['peak_GiB'] for r in raw),
        "Peak Reserved VRAM":max(r['peak_reserved_GiB'] for r in raw),"Throughput":n/total if total else None,
        "Truncation Rate":R(sum(r['finish_reason']=='length' for r in raw),n),
        "Repair Events":sum(e['deterministic_status']=='changed' for r in rr for e in r['events']),
        "Repair Latency":repair,"End-to-end Latency":(total+repair)/n}
def score(gold,commits,col,cut):
    b=str(col[2]);selected=[(g,commits[g['evidence_id']]) for g in gold if g['evidence_id'] in commits]
    if not selected:return {},[],{}
    gs,raw=zip(*selected);rr=[r['variants'][b] for r in raw]
    values,errors,legacy=evaluate(gs,rr,cut)
    # Historical smoke reported locatability BEFORE audit masking; see its 08_score_smoke_a.py.
    good=den=0
    for g,r in zip(gs,rr):
        for c in r["claims"]:
            if not isinstance(c,dict) or not isinstance(c.get("fields"),dict):continue
            for f,x in c["fields"].items():
                if isinstance(x,dict) and x.get("state")=="observed":
                    den+=1
                    try:good+=A.B.source_ok(c,f,g["evidence"])
                    except (AttributeError,TypeError,ValueError):pass
    values["Source Locatability"]=R(good,den)
    values.update(cost(raw,rr))
    return values, errors, legacy
def cache(split,gs):
    result={}
    for m,p,_ in COLUMNS[::2]:
        items={}
        for g in gs:
            eid=g["evidence_id"]
            if split=="dev24" and p=="P2":
                r=read(HIST/m/"raw"/(eid+".json"))
                f=ROOT/"outputs"/m/"history_P2"/(eid+".json")
                if not f.exists():
                    save(f,{"history_raw":str(HIST/m/"raw"/(eid+".json")),"variants":{str(int(b)):process(r,g,b) for b in (False,True)}})
                r.update(read(f))
            else:
                f=ROOT/"outputs"/m/p/(eid+".json")
                if not f.is_file():continue
                r=read(f)
            items[eid]=r
        result[m,p]=items
    return result
def extra_groups(gs):
    groups=collections.defaultdict(list)
    for g in gs:
        keys=["difficulty/"+g["group"],"claim_count/"+("one" if len(g["claims"])==1 else "multiple"),
              "reference/"+g.get("gold_status","constructed_reference"),
              "length_chars/"+("0-119" if len(g["evidence"])<120 else "120-239" if len(g["evidence"])<240 else "240+")]
        keys+=["contains_type/"+t for t in sorted({c["fields"]["statement_type"]["value"] for c in g["claims"]})]
        for k in keys:groups[k].append(g)
    return groups
def aggregate(split,gs,cut,paired,errors_out,taxonomy,costs,strata,final):
    caches=cache(split,gs);all_metrics={}
    common=set.intersection(*(set(v) for v in caches.values()))
    if split=="new_test":
        fixed=set(read(ROOT/"data/pair48.json"));pools={"paired48":common&fixed,"all_shared_ids":common}
    else:pools={"all_shared_ids":common}
    for col in COLUMNS:
        m,p,b=col;key=name(col);commits=caches[m,p]
        vals,errs,legacy=score(gs,commits,col,cut)
        all_metrics[key]=vals
        if not vals:continue
        available=[g for g in gs if g['evidence_id'] in commits]
        variants={g['evidence_id']:commits[g['evidence_id']]['variants'][str(b)] for g in available}
        errs+=classify(available,variants,cut)
        if b:
            save(ROOT/"reports/repair_effects"/split/(key+".json"),repair_effects(gs,commits,cut))
        save(ROOT/"reports"/"legacy"/split/(key+".json"),legacy)
        costs[split+"/"+key]={k:vals[k] for k in list(DEFS)[-15:]}
        for pool,ids in pools.items():
            sub=[g for g in gs if g['evidence_id'] in ids]
            vs,_,_=score(sub,commits,col,cut)
            if vs:
                paired.append(dict(split=split,pool=pool,group=key,n=len(ids),ids=" ".join(sorted(ids)),**{k:scalar(vs.get(k)) for k in DEFS}))
        group=collections.defaultdict(list)
        for e in errs: group[e["kind"]].append(e)
        for k,events in group.items():
            bucket=dict(occurrences=len(events),affected_evidence=len({x['evidence_id'] for x in events}),
                affected_prediction_claims=len({(x['evidence_id'],x['claim_index']) for x in events if x['claim_index'] is not None}),
                evidence_prevalence=R(len({x['evidence_id'] for x in events}),len(commits)),
                attribution="source verification/manual review" if "source" in k else "alignment/manual review" if "match" in k else "extraction or deterministic grading")
            taxonomy[split+"/"+key+"/"+k]=bucket
            for e in events[:2]:
                eid=e["evidence_id"]; idx=e["claim_index"];r=commits[eid]["variants"][str(b)];g=next(x for x in gs if x["evidence_id"]==eid)
                errors_out.append(dict(split=split,arm=key,evidence=g["evidence"],event=e,reference=g['claims'],
                    prediction=r['claims'][idx] if idx is not None and idx<len(r['claims']) else None,raw_path=str(ROOT/"outputs"/m/p/(eid+".json")) if not(split=="dev24" and p=="P2") else str(HIST/m/"raw"/(eid+".json"))))
        jsonl_dir=ROOT/"reports/semantic_review"/split;jsonl_dir.mkdir(parents=True,exist_ok=True)
        jsonl(jsonl_dir/(key+".jsonl"),errs)
        jsonl(jsonl_dir/(key+"_field_votes.jsonl"),decisions(available,variants,cut))
        if final:
            for k,subset in extra_groups(gs).items():
                metrics,_,_=score(subset,commits,col,cut)
                strata[split+"/"+key+"/"+k]=metrics
    table(ROOT/"reports"/("three_level_metrics_"+split+".csv"),["English","中文","作用及分母"]+[name(c) for c in COLUMNS],
          [{"English":k,"中文":v["zh"],"作用及分母":v["purpose"],**{group:display(ms.get(k)) for group,ms in all_metrics.items()}} for k,v in DEFS.items()])
    return all_metrics
def summary(results,paired,errors,costs,close):
    def v(split,key,metric):return display(results.get(split,{}).get(key,{}).get(metric))
    def delta(split,m,a,b,metric):
        a=next((x for x in paired if x['split']==split and x['pool']=='all_shared_ids' and x['group']==m+' '+a),{})
        b=next((x for x in paired if x['split']==split and x['pool']=='all_shared_ids' and x['group']==m+' '+b),{})
        if a.get(metric) is None or b.get(metric) is None:return 'NA'
        return f"{(b[metric]-a[metric])*100:+.2f}（{a['n']}条）"
    out=["# Stage 1 Claim 提取"+("收尾报告" if close else "阶段快照"),
         "两套本地模型使用同一标准。百分比的分子、分母见三级总表。未生成的组保留 NA；本页生成日期 "+time.strftime("%F %T")+"。","",
         "## 1–2. 优化是否进入在线流程","每份新输出随即保存原文、两个CPU分支、修改事件及屏蔽后的命题。P3约束适用范围、程度与来源。Python仅在能绑定同一命题时修正状态、方向或补引文。两个分支共享同一次生成。","",
         "## 3–5. 实际规模和三层表现","","|样本|模型与条件|完成数|JSON|原文定位|身份F1|字段语义F1代理|严格语义F1代理|","|---|---|---:|---:|---:|---:|---:|---:|"]
    for s,groups in results.items():
        for k in groups:out.append("|"+"|".join([s,k]+[v(s,k,t) for t in ("Evidence Count","JSON Parse Rate","Source Locatability","Identity F1","Semantic Field F1","Strict Claim Semantic F1")])+"|")
    stats=ROOT/"reports/dataset_statistics.json"
    if stats.exists():out+=["",f"新集含 {read(stats)['evidence']} 条确定性合成 Evidence。全部参考值先构造再绑定原文，没有人工金标准或模型合成子组。"]
    out+=["","## 6–8. Prompt、修复与负收益","","下表为完全相同 ID 上字段语义 F1 代理的差（百分点）。相同模板族的收益只能说明合成机制上的迁移。","","|数据|模型|单改Prompt|单改Python|联合|","|---|---|---:|---:|---:|"]
    for s in results:
        for m in CFG["models"]:
            out.append("|"+"|".join([s,m]+[delta(s,m,"P2",b,"Semantic Field F1") for b in ("P3","P2+Repair","P3+Repair")])+"|")
    out+=["","## 9. 主要错误","以下按优化组涉及的 Evidence 数排序，文本评分分歧含待人审项目。"]
    for s in results:
        for m in CFG["models"]:
            prefix=s+"/"+m+" P3+Repair/"
            top=sorted(((k[len(prefix):],t['affected_evidence']) for k,t in errors.items() if k.startswith(prefix)),key=lambda a:-a[1])[:4]
            out.append(f"- {s} / {m}："+("、".join(f"{k}（{n}条）" for k,n in top) or "等待输出"))
    out+=["","## 10–12. 8B 与 27B 的用途及评价边界","8B 是否值得试下一阶段，应结合配对条件召回、极性及绑定待审，而不能凭 JSON 过门槛。27B 可作为待复核的教师候选，尚无独立人工标签证明其医学可靠性。身份匹配使用有限词面与原文特征；语义支持、条件绑定、整体语义及下游就绪度均是参考代理。过拆、合并的真实比例未测。","",
          "## 13–14. 算力和下一步","本次只统计新测试集生成，两种 Repair 条件共享一次生成。24 条开发集的 P2 与 P3 均复用历史记录。耗时为生成累计，不含排队和模型加载。优先人工复核反复出现的方向、数值和条件问题，再决定是否需要训练。"]
    for m in CFG["models"]:
        selected=[vs for k,vs in results.get("new_test",{}).items() if vs and k in (m+" P3",m+" P2")]
        out.append(f"- {m}：新生成 {sum(x['Inference Calls'] for x in selected)} 次，累计 {sum(x['Total Generation Time'] for x in selected)/3600:.2f} GPU生成小时。")
    (ROOT/"reports/FINAL_REPORT.md").write_text("\n".join(out)+"\n")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dev-gate",nargs="+");ap.add_argument("--close",action="store_true");args=ap.parse_args()
    if args.close and (ROOT/"relay27/authorization.json").exists():
        from relay27 import verify
        verify(complete=read(ROOT/"outputs/27B/status.json")["status"]=="complete")
    frozen=read(ROOT/"configs/frozen_pipeline.json")
    for file,digest in frozen.items():
        if sha(ROOT/file)!=digest:raise RuntimeError("protocol identity changed: "+file)
    hist_hash=read(ROOT/"run_manifest.json")['old_hashes']
    for file,digest in hist_hash.items():
        if sha(file)!=digest:raise RuntimeError("historical identity changed: "+file)
    if sha(ROOT/"data/dev_gold.jsonl")!=hist_hash[str(HIST/"data/gold.jsonl")]:
        raise RuntimeError("dev reference identity changed")
    data_lock=ROOT/"configs/new_data_frozen.json"
    if data_lock.exists():
        for file,digest in read(data_lock).items():
            if sha(ROOT/file)!=digest:raise RuntimeError("new data identity changed: "+file)
    cut=read(ROOT/"configs/alignment.json")["threshold"]
    results={};paired=[];examples=[];taxonomy={};costs={};strata={}
    for split,path in [("dev24","dev_gold"),("new_test","new_gold")]:
        f=ROOT/"data"/(path+".jsonl")
        if f.exists():results[split]=aggregate(split,lines(f),cut,paired,examples,taxonomy,costs,strata,args.close)
    tab=ROOT/"reports"
    save(tab/"three_level_metrics.json",results);save(tab/"error_taxonomy.json",taxonomy);save(tab/"efficiency_report.json",costs)
    jsonl(tab/"error_examples.jsonl",examples)
    table(tab/"paired_ablation_metrics.csv",["split","pool","group","n","ids",*DEFS],paired)
    if args.close:save(tab/"stratified_metrics.json",strata)
    summary(results,paired,taxonomy,costs,args.close)
    if args.dev_gate:
        for m in args.dev_gate:
            old=results['dev24'][m+" P2"];r=results['dev24'][m+" P3"];post=results['dev24'][m+" P3+Repair"]
            assert r['Evidence Count']==24 and old['Source Locatability']==read(HIST/m/"protocol_report.json")['raw_source_locatability']
            if any(r[k]['value'] is None or r[k]['value']<old[k]['value']-.15 for k in ("JSON Parse Rate","Identity F1","Semantic Field F1")):
                raise RuntimeError("dev safety stop: >15pp degradation on "+m)
            if post['Semantic Field F1']['value'] < r['Semantic Field F1']['value']-.05:
                raise RuntimeError("dev safety stop: repair regression on "+m)
        checkpoint("2.1","passed",["historical P2","live P3"],["reports/three_level_metrics_dev24.csv"],
            ["completed models="+str(args.dev_gate),"historical pre-mask locatability reproduced","dev degradation gates passed"],["freeze rules for held-out"],[],"2.2")
    if args.close:
        new=results.get("new_test",{});done=all(v.get('Evidence Count')==240 for v in new.values()) and len(new)==8
        for t in ("2.4","2.5","2.6"):
            checkpoint(t,"complete" if done else "partial",["per-Evidence commits"],["reports","logs","outputs"],
                [{k:v.get('Evidence Count',0) for k,v in new.items()}],["no imputation of missing generations"],[] if done else ["see worker status and exit receipts"],"end" if t=="2.6" else "2.6")
if __name__=="__main__":main()

