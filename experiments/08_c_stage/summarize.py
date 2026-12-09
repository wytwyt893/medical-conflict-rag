"""Offline provisional scoring. Only this process reads reference labels after preparation."""
import argparse
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from prepare import ROOT, RUN, load, readl, save
from protocol import digest

def ratio(a,b):
    return a/b if b else None

def mean(xs):
    return statistics.mean(xs) if xs else None

def percentile(xs,q):
    return sorted(xs)[math.ceil(q*len(xs))-1] if xs else None

def records(directory):
    rows={}
    for p in directory.glob('*.json'):
        if p.name.endswith('.started.json'):continue
        r=load(p)
        if r.pop('record_sha256')!=digest(r) or r['key'] in rows:raise ValueError(f'Broken receipt {p}')
        rows[r['key']]=r
    return rows

def score(ids,preds,refs):
    cells=defaultdict(int);questions=defaultdict(list)
    for sid in ids:
        gold=refs[sid]['reference']['sufficient']
        if gold is None:continue
        v=preds[sid]['validation']; y=v['parsed']['sufficient'] if v['valid'] else None
        cells[gold,y]+=1
        questions[refs[sid]['dev_id']].append(gold==y)
    n=sum(cells.values());tp=cells[True,True];fp=cells[False,True];tn=cells[False,False];fn=cells[True,False]
    pos=sum(v for (g,_),v in cells.items() if g);neg=n-pos
    return dict(n=n,correct=tp+tn,accuracy=ratio(tp+tn,n),question_macro=mean([mean(q) for q in questions.values()]),
        precision=ratio(tp,tp+fp),recall=ratio(tp,pos),f1=ratio(2*tp,pos+tp+fp),
        false_sufficient=ratio(fp,neg),false_insufficient=ratio(fn,pos),invalid_rate=ratio(n-tp-tn-fp-fn,n))

def writecsv(p,rows,keys):
    with p.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)

def summarize(run):
    c=load(run/'config.json');refs={r['state_id']:r for r in readl(run/'supplied/reference_labels.jsonl')}
    primary={r['state_id'] for r in readl(run/'supplied/primary_provisional_labels.jsonl')}
    contexts={r['state_id']:r['input'] for r in readl(run/'runtime_inputs.jsonl')}
    cases={r['dev_id']:r for r in readl(run/'supplied/original_cases.jsonl')}
    links=load(run/'state_evidence_links.json');groups=c['groups']
    pred={g:records(run/'arms'/g/'per_state') for g in groups}
    sem={g:records(run/'arms'/g/'per_evidence') for g in groups}
    rows=[];details={};paired=[];examples=[];blind=[]
    for g in groups:
        pp=pred[g];ss=sem[g];active=list(ss.values())+[r for r in pp.values() if r['generated_call']]
        subsets=defaultdict(list); matched=[];semchanges=[]
        for sid,r in pp.items():
            l=refs[sid];ctx=contexts[sid];tags=cases[l['dev_id']]['disagreement_types'] or ['unspecified']
            for name in ['all',l['benchmark'],f"evidence_count_{len(ctx['CONTEXT'])}",*tags]:
                subsets[name].append(sid)
            v=r['validation'];y=v['parsed']['sufficient'] if v['valid'] else None;gold=l['reference']['sufficient']
            base='C1' if g=='C2' else 'C2'
            if g!=base and sid in pred[base] and gold is not None:
                b=pred[base][sid]['validation'];by=b['parsed']['sufficient'] if b['valid'] else None
                transition=('correct' if by==gold else 'wrong')+'_to_'+('correct' if y==gold else 'wrong')
                paired.append(dict(arm=g,base=base,state_id=sid,primary=sid in primary,reference=gold,base_prediction=by,prediction=y,change=transition))
                if by!=y and len(matched)<3 and g.startswith('C3'):
                    matched.append(sid)
        for sid in matched:
            examples.append(dict(arm=g,state_id=sid,question_and_evidence=contexts[sid],reference=refs[sid]['reference'],
                judge_outputs={a:pred[a][sid]['raw'] for a in groups if sid in pred[a]},
                structures={a:[sem[a][k]['validation'] for k in links[sid] if k in sem[a]] for a in groups if a.startswith('C3')},
                interpretation='判断发生变化；是否由具体医学字段造成须盲审'))
        pmetric=score(sorted(primary & pp.keys()),pp,refs)
        checks=[z for r in ss.values() for z in r['validation'].get('field_checks',[])]
        stage='complete' if len(pp)==len(refs) else 'smoke_failed' if (run/'arms'/g/'smoke_failed.json').exists() else 'partial' if pp or ss else 'pending'
        gen_sec=sum(r['elapsed_seconds'] for r in active)
        eo=[r['elapsed_seconds'] for r in ss.values()]
        lat=[r['elapsed_seconds']+sum(ss[k]['elapsed_seconds'] for k in links[s] if k in ss) for s,r in pp.items() if r['generated_call']]
        deltas=[r['input_tokens']-pred['C2'][s]['input_tokens'] for s,r in pp.items() if s in pred['C2']]
        vseq=[]
        for r in ss.values():
            v=r['validation']; vseq.append(v)
        nref=sum(len(links[s]) for s in pp)
        hit=nref-len({k for s in pp for k in links[s]})
        row=dict(arm=g,status=stage,states=len(pp),evidence_tasks=len(ss),primary_n=pmetric['n'],
            primary_accuracy=pmetric['accuracy'] if pmetric['n']==len(primary) else None,
            primary_F1=pmetric['f1'] if pmetric['n']==len(primary) else None,
            input_tokens=sum(r['input_tokens'] for r in active),output_tokens=sum(r['output_tokens'] for r in active),
            generation_seconds=gen_sec,generation_gpu_hours=gen_sec/3600,
            peak_allocated_GiB=max((r['peak_allocated_bytes']/2**30 for r in active),default=None),
            mean_added_judge_tokens=mean(deltas),mean_semantic_s=mean(eo),uncached_serial_state_p50_s=percentile(lat,.5),
            uncached_serial_state_p95_s=percentile(lat,.95),semantic_json_rate=mean([v.get('json_valid',False) for v in vseq]),
            semantic_schema_rate=mean([v.get('schema_valid',False) for v in vseq]),semantic_valid_rate=mean([v['valid'] for v in vseq]),
            anchored_fields_rate=mean([not x['errors'] for x in checks]),cache_reuse_fraction=ratio(hit,nref) if ss else None,
            evidence_per_s=ratio(len(eo),sum(eo)),output_tokens_per_s=ratio(sum(r['output_tokens'] for r in active),gen_sec))
        rows.append(row)
        ambigu=[r for s,r in pp.items() if refs[s]['reference']['sufficient'] is None]
        switches=[]
        for q,items in itertools.groupby(sorted(pp,key=lambda s:refs[s]['dev_id']),key=lambda s:refs[s]['dev_id']):
            for a,b in itertools.combinations(items,2):
                ga,gb=[refs[s]['reference']['sufficient'] for s in (a,b)]
                if None in (ga,gb) or ga==gb:continue
                va,vb=[pp[s]['validation'] for s in (a,b)]
                switches.append(va['valid'] and vb['valid'] and va['parsed']['sufficient']==ga and vb['parsed']['sufficient']==gb)
        details[g]=dict(primary_observed=pmetric,subgroups={k:score(v,pp,refs) for k,v in subsets.items()},
            ambiguous_count=len(ambigu),ambiguous_predicted_true=sum(r['validation']['valid'] and r['validation']['parsed']['sufficient'] for r in ambigu),
            opposite_label_same_question_pairs=len(switches),both_decisions_correct_rate=mean(switches),
            semantic_medical_accuracy=None,gap_semantic_quality=None,invalid_generation_seconds=sum(r['elapsed_seconds'] for r in active if not r['validation']['valid']))
        for sid in sorted(pp,key=digest)[:10]:
            blind.append(dict(review_id=digest([sid,g])[:16],question=contexts[sid]['ORIGINAL QUESTION'],evidence=contexts[sid]['CONTEXT'],
            predicted=pp[sid]['validation'],reference_gap=refs[sid]['reference']['gap_items'],
            structure=[ss[k]['validation'].get('claims',[]) for k in links[sid] if k in ss],review=None))
    complete=[r for r in rows if r['status']=='complete']
    frontier=[r['arm'] for r in complete if not any(s['primary_accuracy']>=r['primary_accuracy'] and s['generation_seconds']<=r['generation_seconds'] and (s['primary_accuracy']>r['primary_accuracy'] or s['generation_seconds']<r['generation_seconds']) for s in complete)]
    save(run/'summary.json',dict(status=load(run/'status.json'),comparison=rows,metrics=details,pareto_primary_accuracy_generation_time=frontier))
    writecsv(run/'comparison.csv',rows,rows[0].keys())
    writecsv(run/'paired_states.csv',paired,['arm','base','state_id','primary','reference','base_prediction','prediction','change'])
    save(run/'case_comparisons.json',examples);save(run/'blind_review.json',sorted(blind,key=lambda x:x['review_id']))
    if load(run/'status.json')['stage'] in ('finished','active_budget_reached','stopped_critical'):
        lines=['# C阶段受控证据状态对照','', '56题共206个状态。主评估为140个 MedEvidence 暂定标签，13个不确定状态仅作诊断。完整医学语义正确率、Gap针对性及专家确认指标待审。','']
        for title,subset in [('Judge 提示词',rows[:2]),('语义接口与模型',rows[2:])]:
            lines += ['## '+title,'','|组|执行状态|状态数|主评估正确率|','|---|---|---:|---:|']
            for r in subset:
                acc=r['primary_accuracy']
                lines.append(f"|{r['arm']}|{r['status']}|{r['states']}|"+('NA' if acc is None else f'{100*acc:.2f}%')+'|')
            lines+=['']
        lines+=['## 成本与复核','','|组|输入 / 输出 Token|生成秒数|峰值 GiB|','|---|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['arm']}|{r['input_tokens']} / {r['output_tokens']}|{r['generation_seconds']:.1f}|{r['peak_allocated_GiB'] or 'NA'}|")
        lines+=['','完整组按主评估正确率和生成时间的 Pareto 候选为 '+(', '.join(frontier) or '暂无完整对照')+'。','',
          f'逐状态变化和逐字段原文见 [{run.name}]({run}) 下的 paired_states.csv、case_comparisons.json、blind_review.json。27B 与小模型架构存在差异，模型选择还需考虑人工语义审核。']
        (ROOT/'docs'/f'C阶段Judge对照-{run.name}.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=RUN);summarize(p.parse_args().run)
