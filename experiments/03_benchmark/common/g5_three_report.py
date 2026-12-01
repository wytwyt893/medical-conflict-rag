"""CPU-only final/partial G5 report. Original benchmarks and predictions are read-only."""
from collections import Counter
from datetime import datetime
from importlib import import_module
from pathlib import Path
from statistics import mean,median
from zoneinfo import ZoneInfo
import argparse
import csv
import json
import math
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
P='experiments.03_benchmark.evidence_audit_v1'
S=import_module(P+'.sources');T=import_module(P+'.trace_io')
Q=import_module('experiments.03_benchmark.common.classification_qa')
TEMP=import_module('experiments.03_benchmark.tempomed.benchmark')
DATASETS=['tempomed','healthcontradict','medevidence']


def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def text(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(value);tmp.replace(path)
def csvout(path,values):
    with path.with_suffix('.csv.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    path.with_suffix('.csv.tmp').replace(path)
def stats(v):
    if not v:return dict(n=0,mean=None,median=None,p95=None)
    v=sorted(v);x=(len(v)-1)*.95;i=math.floor(x)
    return dict(n=len(v),mean=mean(v),median=median(v),p95=v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i))
def pct(v):return 'NA' if v is None else f'{v*100:.2f}%'
def num(v):return 'NA' if v is None else f'{v:.2f}'
def table(h,rs):
    return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+
        ['| '+' | '.join(str(c).replace('|','／').replace('\n',' ') for c in r)+' |' for r in rs])
def ek(e):return e['candidate_id'],e['start'],e['end'],e['text_sha256']


def metrics(ds,b,ts,calls,data):
    ps=[r[0] for r in b['predictions'].values()]
    if ds=='tempomed':
        raw=TEMP.score_rows([r[0] for r in data['labels'].values()],ps);ct=raw['counts']
        qa=dict(total=raw['denominator'],correct=ct.get('correct',0),valid=raw['denominator']-ct.get('invalid',0)-ct.get('missing',0),
            invalid=ct.get('invalid',0)+ct.get('missing',0),abstain=ct.get('unknown',0),accuracy_all=raw['accuracy'],
            macro_f1_all=Q.macro_f1([data['gold'][r['question_id']] for r in ps],[(r.get('answer') or {}).get('answer') for r in ps],tuple('ABCD')),
            f1_classes=list('ABCD'))
    else:
        raw=Q.score_answers(ds,[r[0] for r in data['labels'].values()],ps)
        qa=dict(total=raw['total'],correct=raw['correct'],valid=raw['valid'],invalid=raw['invalid_or_missing'],abstain=None,
            accuracy_all=raw['accuracy_all'],macro_f1_all=raw['macro_f1_all'],f1_classes=list(Q.CLASSES[ds]))
    per={};stops=Counter();rounds=[];lat=[];selected=[];extracted=[];ev=[];unique=[];novel=[];sourceproxy=[]
    callcount=Counter();token=Counter();covered=Counter();byturn=[]
    for r in ps:
        qid=r['question_id'];turns=ts[qid];n=len(turns);ans=(r.get('answer') or {}).get('answer')
        valid=ans in ('ABCDE' if ds=='tempomed' else Q.CLASSES[ds]) if isinstance(ans,str) else False
        correct=ans==data['gold'][qid];rounds.append(n);stops[r['stop_reason']]+=1
        elapsed=r.get('elapsed_seconds')
        if qid in b['overrides']:
            c=b['overrides'][qid][0];extra=c.get('elapsed_seconds',(c.get('raw') or {}).get('elapsed_seconds'))
            elapsed=elapsed+extra if isinstance(extra,(float,int)) and isinstance(elapsed,(float,int)) else None
        if isinstance(elapsed,(float,int)):lat.append(elapsed)
        seen=set();observed=False
        for t in turns:
            selected.append(len({data['corpus'][cid]['source']['document_id'] for cid in t['selected_ids']}))
            if t['field_availability']['extracted_evidence']=='present':
                now={ek(e) for e in t['extracted']};novel.append(len(now-seen));seen|=now;observed=True;extracted.append(len(t['extracted']))
        view=next((t['accumulated'] for t in reversed(turns) if t['accumulated_view_available']),None)
        if view is not None:
            ev.append(len(view));target=data['targets'][qid]
            if target:sourceproxy.append(len(target&{e['document_id'] for e in view})/len(target))
        if observed:unique.append(len(seen))
        per[qid]=dict(prediction=ans,valid=valid,correct=correct,rounds=n,stop=r['stop_reason'],last_sufficient=turns[-1]['judge']['sufficient'],
            elapsed_seconds=elapsed,final_evidence_count=len(view) if view is not None else None,
            cumulative_unique_evidence=len(seen) if observed else None,invalid_reason=turns[-1]['invalid_reason'])
    for cs in calls.values():
        for c in cs:
            callcount[c['role']]+=1
            for k in ['input_tokens','output_tokens']:
                if isinstance(c.get(k),(int,float)):token[k]+=c[k];covered[k]+=1
    for t in range(1,5):
        vs=[r for r in per.values() if r['rounds']==t]
        byturn.append(dict(turn=t,count=len(vs),proportion=len(vs)/qa['total'],correct=sum(r['correct'] for r in vs),
            valid=sum(r['valid'] for r in vs),accuracy=sum(r['correct'] for r in vs)/len(vs) if vs else None,
            sufficient=sum(r['stop']=='sufficient' for r in vs),max_turns=sum(r['stop']=='max_turns' for r in vs)))
    return dict(qa=qa,rounds=stats(rounds),stops=dict(stops),turn_analysis=byturn,latency=stats(lat),calls=dict(callcount),
        token_recorded_sums=dict(token),token_coverage=dict(covered),
        evidence=dict(selected_documents_per_turn=stats(selected),extracted_sentences_per_observed_turn=stats(extracted),
            final_sentences=stats(ev),cumulative_unique_sentences=stats(unique),new_sentences_per_observed_turn=stats(novel),
            no_new_turns=sum(n==0 for n in novel),observed_turns=len(novel),source_proxy_final_mean=mean(sourceproxy) if sourceproxy else None,
            source_proxy_eligible=len(sourceproxy),medical_gold_recall=None),per_question=per)


def generate(run):
    plan=json.loads((run/'manifest.json').read_text());out=ROOT/plan['config']['analysis'];store=S.ReadOnlyStore(ROOT)
    cfg=tomllib.loads((ROOT/'experiments/03_benchmark/evidence_audit_v1/experiment.toml').read_text())
    results={};provenance={};paired={};perrows=[];turnrows=[];cases=[]
    runtime=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else dict(state='prepared',completed=0,total=721)
    for ds in DATASETS:
        print('[CPU report]',ds,flush=True);data=S.load_data(store,cfg,ds);results[ds]={};provenance[ds]={}
        normals={}
        for g in ['G1','G2','G3','G5']:
            if g=='G5':
                if ds=='tempomed':
                    if runtime.get('state')!='completed' or not (run/'predictions.jsonl').exists():continue
                    pred=S.keyed(store.rows(run/'predictions.jsonl'));owners=json.loads((run/'final_owners.json').read_text())
                    b=dict(predictions=pred,owners={k:dict(folder=v,prediction=pred[k][1]) for k,v in owners.items()},overrides={})
                else:
                    folder=ROOT/plan['reused'][ds]['run'];pred=S.keyed(store.rows(folder/'predictions.jsonl'))
                    b=dict(predictions=pred,owners={k:dict(folder=str(folder.relative_to(ROOT)),prediction=r[1]) for k,r in pred.items()},overrides={})
            else:b=S.load_baseline(store,cfg,ds,g)
            if set(b['predictions'])!=set(data['questions']):raise ValueError('Missing/extra paired IDs')
            ts,_=T.parse_baseline(store,b,data);calls,profiles=T.parse_calls(store,b,data)
            m=metrics(ds,b,ts,calls,data);results[ds][g]=m;normals[g]=ts
            provenance[ds][g]=dict(owners=dict(Counter(r['folder'] for r in b['owners'].values())),
                merge_rules=dict(Counter(r['rule'] for r in b.get('merge',{}).values())),actual_call_profiles=profiles,
                label_tier='Gold answer offline; published source associations are Source Proxy only')
        if 'G5' in results[ds]:
            a=results[ds]['G1']['per_question'];b=results[ds]['G5']['per_question'];counts=Counter()
            for qid in data['questions']:
                aa,bb=a[qid],b[qid]
                counts['not_correct_to_correct']+=not aa['correct'] and bb['correct']
                counts['correct_to_not_correct']+=aa['correct'] and not bb['correct']
                counts['both_correct']+=aa['correct'] and bb['correct'];counts['both_not_correct']+=not aa['correct'] and not bb['correct']
                counts['any_invalid']+=not aa['valid'] or not bb['valid']
            paired[ds]=dict(counts,delta_correct=sum(r['correct'] for r in b.values())-sum(r['correct'] for r in a.values()),
                delta_accuracy_pp=(results[ds]['G5']['qa']['accuracy_all']-results[ds]['G1']['qa']['accuracy_all'])*100,
                t1_sufficient_G1=sum(r['rounds']==1 and r['stop']=='sufficient' for r in a.values()),
                t1_sufficient_G5=sum(r['rounds']==1 and r['stop']=='sufficient' for r in b.values()),
                t4_G1=sum(r['rounds']==4 for r in a.values()),t4_G5=sum(r['rounds']==4 for r in b.values()))
            candidates=[q for q in data['questions'] if a[q]['valid'] and b[q]['valid'] and a[q]['correct']!=b[q]['correct']]
            for qid in candidates[:4]:
                av=next((t['accumulated'] for t in reversed(normals['G1'][qid]) if t['accumulated_view_available']),[])
                bv=next((t['accumulated'] for t in reversed(normals['G5'][qid]) if t['accumulated_view_available']),[])
                am={ek(e):e for e in av};bm={ek(e):e for e in bv}
                def evidence(e):
                    body=data['corpus'][e['candidate_id']]['text'][e['start']:e['end']]
                    if S.digest(body)!=e['text_sha256']:raise ValueError('Case quote mismatch')
                    return dict(e,text=body)
                cases.append(dict(dataset=ds,question_id=qid,question=data['questions'][qid][0]['question'],gold=data['gold'][qid],
                    G1=a[qid],G5=b[qid],added=[evidence(bm[k]) for k in set(bm)-set(am)],lost=[evidence(am[k]) for k in set(am)-set(bm)],
                    G1_last_judge=normals['G1'][qid][-1]['judge'],G5_last_judge=normals['G5'][qid][-1]['judge']))
        for qid in data['questions']:
            row=dict(dataset=ds,question_id=qid,gold=data['gold'][qid])
            for g in ['G1','G2','G3','G5']:
                v=results[ds].get(g,{}).get('per_question',{}).get(qid,{})
                for k in ['prediction','correct','valid','rounds','stop','final_evidence_count','cumulative_unique_evidence']:
                    row[g+'_'+k]=v.get(k,'NA')
            perrows.append(row)
        for g,m in results[ds].items():
            turnrows += [dict(dataset=ds,group=g,**r) for r in m['turn_analysis']]
    overall={}
    for g in ['G1','G2','G3','G5']:
        complete=all(g in results[ds] for ds in DATASETS)
        overall[g]=dict(complete=complete,macro_accuracy=mean(results[ds][g]['qa']['accuracy_all'] for ds in DATASETS) if complete else None,
            micro_accuracy=sum(results[ds][g]['qa']['correct'] for ds in DATASETS)/1086 if complete else None,
            total=1086 if complete else None,correct=sum(results[ds][g]['qa']['correct'] for ds in DATASETS) if complete else None,
            pooled_macro_f1=None,pooled_macro_f1_reason='Different label spaces; not averaged into a pooled score')
    core=table(['Benchmark','G1 ACC','G2 ACC','G3 ACC','G5正确/总数','G5有效/无效','G5 ACC','G5−G1'],[
        [ds,*[pct(results[ds][g]['qa']['accuracy_all']) for g in ['G1','G2','G3']],
         f"{results[ds]['G5']['qa']['correct']}/{results[ds]['G5']['qa']['total']}" if 'G5' in results[ds] else '进行中/NA',
         f"{results[ds]['G5']['qa']['valid']}/{results[ds]['G5']['qa']['invalid']}" if 'G5' in results[ds] else 'NA',
         pct(results[ds].get('G5',{}).get('qa',{}).get('accuracy_all')),
         f"{paired[ds]['delta_correct']:+}题 / {paired[ds]['delta_accuracy_pp']:+.2f}pp" if ds in paired else 'NA'] for ds in DATASETS])
    globaltable=table(['组','三库Macro ACC','1086题Micro ACC','正确/1086'],[[g,pct(v['macro_accuracy']),pct(v['micro_accuracy']),v['correct'] if v['complete'] else 'NA'] for g,v in overall.items()])
    agreed=all(paired[ds]['delta_correct']>0 for ds in DATASETS) if len(paired)==3 else None
    body=f'''# G5 Document-wise Extractor-B：三Benchmark对照

更新：{datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}。当前TempoMed：{runtime.get('state')}，已提交{runtime.get('completed',0)}/721；不将部分进度算全量成绩。

{core}

{globaltable}

HealthContradict和MedEvidence复用已完成旧Run，禁止重复推理；TempoMed为本次新执行。跨数据集一致收益：{'尚不能判断，TempoMed未完成' if agreed is None else '三库均提高' if agreed else '未表现三库一致提高'}。三个不同标签空间的Macro-F1不直接平均成合并F1。

## 配置和归因

G5固定BGE-M3、SetR602、原Qwen3-4B无LoRA，仅按document_id拆分Extractor调用；每题4轮Top20，完整原问题＋上轮全部Gap，原来源和严格ID校验。所有G5沿用已完成Med-B的预算：SetR16K/20K/4K；Extractor/Judge48K/52K/1K；Reasoner32K/36K/1K。无新Prompt、重复惩罚或格式修复。

G1与G5：同BGE索引和SetR602，但Tempo/Med原G1的E/J为32K、回答16K，新G5为48K/32K，不是严格单变量；Health G1原本就是48K/32K，接口与模型保持，仅分文档方式改变，需结合归档源码/实际Prompt差异核查，部署/数值差异仍不能排除。G2/G3另有合作方Retriever、工程补跑；G3还改Judge权重与文本输入协议。旧G1/G2/G3保留11月18日定义，不混用G0命名。

## 逐题变化与停止

配对变化、平均/中位轮次、T1–T4分布、充分/max_turns、P95耗时、逐角色调用、Token及原句统计见metrics.json及两张CSV。G2回答重放保留原Trace停止代码；无效/E不从主ACC分母移除，Tempo E单列合法弃答。Macro-F1沿用既有证据检查口径：Tempo A–D，E/无效计漏答；Health yes/no；Med5类别。

## 尚未完成与恢复

{'全部G5已有完整结果；无需恢复。' if overall['G5']['complete'] else 'TempoMed仍未形成完整721题结果，不生成G5三库总分。'}

检查进度：`cat {run.relative_to(ROOT)}/status.json`。若关键故障停止，先检查日志与原因；不能自动重启。

用户明确同范围恢复后，准确命令：

```bash
artifacts/envs/inference/bin/python -B -u experiments/03_benchmark/tempomed/document_wise_g5.py --run {run.relative_to(ROOT)} --execute --resume --renew-same-scope-approval
```

恢复只选未有完整predictions行的题；所有旧批次/半题Trace保留独立路径。不得未经用户确认自行执行恢复命令。
'''
    ev='# G1→G5证据变化（非Gold Recall）\n\n'
    ev+=table(['Benchmark','组','最终原句均数','累计唯一原句均数','跨轮新句均数','零新增轮/可观测轮'],[
        [ds,g,num(m['evidence']['final_sentences']['mean']),num(m['evidence']['cumulative_unique_sentences']['mean']),
         num(m['evidence']['new_sentences_per_observed_turn']['mean']),f"{m['evidence']['no_new_turns']}/{m['evidence']['observed_turns']}"]
        for ds,groups in results.items() for g,m in groups.items()])
    ev+='\n\n原句按Chunk＋起止位置＋正文Hash去重；无原始视图记NA，不补0。新增Sentence和来源文章覆盖不等于关键证据Recall。以下是保存Trace的诊断观察，不是人工Gold或单模块因果结论。\n'
    for c in cases:
        ev+=f"\n## {c['dataset']} / {c['question_id']}\n\n{c['question']}\n\nGold={c['gold']}；G1={c['G1']['prediction']}（T{c['G1']['rounds']}），G5={c['G5']['prediction']}（T{c['G5']['rounds']}）。\n\n"
        for key,title in [('added','新增'),('lost','丢失')]:
            ev+=f"{title}共{len(c[key])}句，展示最多2句：\n\n"
            for e in c[key][:2]:ev+=f"- `{e['evidence_id']}` / `{e['document_id']}` / `{e['candidate_id']}` [{e['start']},{e['end']})：{e['text'].replace(chr(10),' ')}\n"
        ev+=f"\n末轮Judge G1={json.dumps(c['G1_last_judge'],ensure_ascii=False)}；G5={json.dumps(c['G5_last_judge'],ensure_ascii=False)}。\n\n新增/丢失说明输入发生变化，可能影响充分性与最终综合；不能据此证明新增句帮助或干扰。\n"
    if (run/'smoke_evaluation.json').exists():body+='\n## TempoMed单卡Smoke实测\n\n```json\n'+(run/'smoke_evaluation.json').read_text()+'\n```\n'
    configaudit=f'''# G5配置与已有结果复用检查

新增仅TempoMed721，先原前5题单卡完整链路，成功后复用5条完整结果，仅对剩余题分卡。已有Health81、Med284均完整、最终score与CPU评分一致、文档调用与模型日志对齐且Joint回退0，沿原路径复用。

模型：{json.dumps(plan['models'],ensure_ascii=False)}。

有效预算：{json.dumps(plan['budgets'],ensure_ascii=False)}。SetR身份由原8份文件Hash验证；真实Prompt、源码与输入Hash在新run manifest/source snapshot。没有加载27B/S2G LoRA，没有新Embedding或外部API。

G1/G5在Tempo/Med的预算差异明确保留，不为凑单变量悄悄修改已完成G5。Health长度相同，但不将跨日期运行与部署差异完全当作不存在。G2/G3只做描述性对照。

复用状态：{json.dumps({ds:{k:v for k,v in p.items() if k not in ['files','setr_files']} for ds,p in plan['reused'].items()},ensure_ascii=False,indent=2)}
'''
    save(out/'metrics.json',dict(groups={ds:{g:{k:v for k,v in m.items() if k!='per_question'} for g,m in gs.items()} for ds,gs in results.items()},
        overall_accuracy=overall,G1_to_G5=paired,cross_dataset_consistent_gain=agreed,raw_runtime_status=runtime,
        complete=overall['G5']['complete'],new_execution='TempoMed only',reused_runs={ds:v['run'] for ds,v in plan['reused'].items()},
        gold_evidence_recall=None,api_calls_during_analysis=0,gpu_calls_during_analysis=0))
    csvout(out/'per_question_comparison.csv',perrows);csvout(out/'judge_turn_analysis.csv',turnrows)
    text(out/'three_benchmark_comparison.md',body);text(out/'evidence_analysis.md',ev);text(out/'g5_config_audit.md',configaudit)
    text(out/'execution_status.md',f"# G5过夜执行状态\n\n{runtime}\n\n复用Health65/81、Med135/284。\n\n新Run：`{run.relative_to(ROOT)}`。\n\n"+body[body.index('## 尚未完成与恢复'):body.index('## 尚未完成与恢复')+1500])
    save(out/'run_manifest.json',dict(g5_run=str(run.relative_to(ROOT)),reused=plan['reused'],runtime_status=runtime,
        sources=store.fingerprints(),provenance=provenance,cpu_analysis_only=True,original_files_read_only=True,
        completed_benchmarks=[ds for ds in DATASETS if 'G5' in results[ds]],generated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
    print(core+'\n\n'+globaltable+'\nCross-dataset gain: '+str(agreed),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args();generate(a.run.resolve())
