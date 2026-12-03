#!/usr/bin/env python3
"""Offline only. Reports missing runs as NA, never imputes new-model answers."""
import csv
import json
import os
from collections import Counter
from itertools import combinations
from statistics import mean, median
import run_overnight_qwen as W

def fraction(c,n): return f'{c}/{n} ({100*c/n:.2f}%)' if n else 'NA'
def describe(rows, field):
    xs=[r[field] for r in rows if isinstance(r.get(field),(int,float))]
    return dict(n=len(xs),total=sum(xs),mean=mean(xs),median=median(xs),max=max(xs)) if xs else None

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    plan=W.check_sources()
    assert W.sha(W.OLD.LABELS)==plan['scoring_label_sha256']
    labels=W.index(x for x in W.readl(W.OLD.LABELS) if x['variant']=='shuffle_1')
    pred=W.index(W.readl(W.OLD.G/'predictions.jsonl'))
    inputs=W.index(W.readl(W.OLD.D/'runtime_inputs.jsonl'))
    for q,x in labels.items(): assert x['display_to_original'][x['correct_display_option']]==x['correct_original_option']
    gold={q:x['correct_display_option'] for q,x in labels.items()}
    base={q:W.OLD.answer(x.get('answer')) for q,x in pred.items()}
    assert set(base)==set(gold) and sum(base[q]==gold[q] for q in gold)==546
    baseline_audit=W.load(W.RUN/'baseline_audit.json')
    baseline_rows=W.index(baseline_audit['rows'])
    outputs={'4B':baseline_rows,'27B':W.index(W.readl(W.OLD.O/'reasoner_outputs.jsonl'))}
    statuses={'4B':'complete','27B':'complete'}
    for key,name in [('qwen8','8B'),('qwen_a3b','30B-A3B')]:
        out=W.RUN/key
        state=W.load(out/'status.json') if (out/'status.json').exists() else {'stage':'not_run'}
        statuses[name]=state['stage']
        rows={}
        manifest=W.load(out/'manifest.json') if (out/'manifest.json').exists() else None
        if manifest:
            rows=W.completed_rows(out,inputs,W.fingerprint(manifest))
        if state['stage']=='complete':
            assert set(rows)==set(inputs)
            assert W.sha(out/'reasoner_outputs.jsonl')==state['output_sha256']
        outputs[name]=rows
    answers={'4B':{q:base[q] for q in inputs}}
    validation={}
    legacy={}
    for name in ['8B','30B-A3B','27B']:
        answers[name]={}; validation[name]={}; legacy[name]={}
        for q,row in outputs[name].items():
            assert row['messages_sha256']==inputs[q]['messages_sha256']
            v=W.validate(row['raw'],inputs[q]['messages']); validation[name][q]=v
            answers[name][q]=v['answer'] if v['valid'] else None
            parsed,_=W.OLD.parse_raw(row['raw']); legacy[name][q]=W.OLD.answer(parsed)
    all_complete=all(statuses[n]=='complete' for n in ['4B','8B','30B-A3B','27B'])
    eligible={q for q,x in baseline_rows.items() if x['strict_input_eligible']}
    strict=set(eligible)
    # Never exclude bad new-model outputs by quality: only unavailable/changed inputs.
    for name in ['8B','30B-A3B','27B']:
        strict &= set(outputs[name])
    summaries={}; table=[]; transitions=[]; costs=[]; strict_table=[]
    paired_base=sum(base[q]==gold[q] for q in inputs)
    carry_correct=sum(base[q]==gold[q] for q in gold if q not in inputs)
    for name in ['4B','8B','30B-A3B','27B']:
        a=answers[name]; n=len(a); correct=sum(a[q]==gold[q] for q in a)
        complete=statuses[name]=='complete' and n==705
        gain=sum(base[q]!=gold[q] and a[q]==gold[q] for q in a)
        loss=sum(base[q]==gold[q] and a[q]!=gold[q] for q in a)
        both_right=sum(base[q]==gold[q] and a[q]==gold[q] for q in a)
        both_wrong=n-gain-loss-both_right
        rows=list(outputs[name].values())
        cost={field:describe(rows,field) for field in ['elapsed_seconds','input_tokens','output_tokens','peak_allocated_bytes','peak_reserved_bytes']}
        summary=dict(status=statuses[name],completed=n,paired_correct=correct if complete else None,
                     paired_accuracy=correct/705 if complete else None,partial_correct=correct,
                     hybrid_correct=correct+carry_correct if complete else None,carry_forward_n=16,
                     gain=gain,loss=loss,both_correct=both_right,both_wrong=both_wrong,net=gain-loss,
                     strict_correct=sum(a[q]==gold[q] for q in strict) if all_complete else None,
                     strict_n=len(strict) if all_complete else None,cost=cost,
                     invalid=sum(a[q] is None for q in a))
        summaries[name]=summary
        table.append(f'| {name} | {statuses[name]}，{n}/705 | {fraction(correct,705) if complete else "NA"} | {fraction(correct+carry_correct,721) if complete else "NA"} | {gain-loss:+d} ({"完整配对" if complete else "已完成子集"}) | {summary["invalid"]} |')
        transitions.append(f'| {name} vs 4B | {gain} | {loss} | {both_right} | {both_wrong} | {n} |')
        elapsed=cost['elapsed_seconds']; alloc=cost['peak_allocated_bytes']; res=cost['peak_reserved_bytes']
        costs.append(f'| {name} | {elapsed["mean"]:.2f} | {elapsed["total"]/3600:.3f} | {alloc["max"]/2**30:.2f} | '+(f'{res["max"]/2**30:.2f}' if res else 'NA')+' |' if elapsed and alloc else f'| {name} | NA | NA | NA | NA |')
        strict_table.append(f'| {name} | {fraction(summary["strict_correct"],len(strict)) if all_complete else "NA（模型未全部完成）"} |')
    pairwise=[]
    for left,right in combinations(['4B','8B','30B-A3B','27B'],2):
        common=set(answers[left])&set(answers[right])
        pairwise.append(dict(left=left,right=right,n=len(common),
            left_only_correct=sum(answers[left][q]==gold[q] and answers[right][q]!=gold[q] for q in common),
            right_only_correct=sum(answers[right][q]==gold[q] and answers[left][q]!=gold[q] for q in common),
            both_wrong=sum(answers[left][q]!=gold[q] and answers[right][q]!=gold[q] for q in common)))
    W.save(W.RUN/'metrics.json',dict(models=summaries,pairwise=pairwise,baseline_correct=546,
           strict_common_n=len(strict) if all_complete else None,baseline_eligible_n=len(eligible),
           strict_subset_policy='original raw present, full prompt/token count verified, within original input/context limits; no exclusion by correctness or new output validity',
           legacy_27b_answer_only_correct=sum(legacy['27B'][q]==gold[q] for q in legacy['27B']),
           legacy_27b_strict_gate_differences=[q for q in legacy['27B'] if legacy['27B'][q]!=answers['27B'][q]]))
    with (W.RUN/'per_question_comparison.csv').open('w') as f:
        fields=['question_id','gold','strict_input_eligible','exclusion_reasons']+[f'{n}_{v}' for n in ['4B','8B','30B-A3B','27B'] for v in ['answer','correct']]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for q in sorted(inputs):
            r=dict(question_id=q,gold=gold[q],strict_input_eligible=q in eligible,
                   exclusion_reasons=';'.join(baseline_rows[q]['exclusion_reasons']))
            for name in answers:
                r[f'{name}_answer']=answers[name].get(q)
                r[f'{name}_correct']=answers[name][q]==gold[q] if q in answers[name] else 'NA'
            writer.writerow(r)
    errors=[dict(model=name,question_id=q,**v) for name,vs in validation.items() for q,v in vs.items() if not v['valid']]
    W.save(W.RUN/'invalid_samples.json',errors)
    common_wrong=[q for q in inputs if all(q in answers[n] and answers[n][q]!=gold[q] for n in answers)]
    W.save(W.RUN/'common_wrong_questions.json',dict(complete=all_complete,question_ids=common_wrong))
    final=W.ROOT/'docs/G1_Reasoner消融-2026-12-02.md'
    text=['# TempoMed G1：仅替换Reasoner的四模型对照',f'\n统计时间：{W.now()}。本批GPU0，完整冻结messages，不重跑检索/SetR/Extractor/Judge。',
          '\n## 1. 最终成绩',
          '\n| Reasoner | 状态 | 705题配对ACC | 721题混合ACC | 较4B净新增正确 | 无效 |',
          '|---|---|---|---|---|---|',*table,
          '\n721题混合结果仅替换705题，另16题保留原G1预测，不是721题新模型全部重新推理。未完成模型不填全量ACC。E为合法弃答但计未答对。',
          '\n评分复用原G1归档的JSON/EOS/引用校验与shuffle_1标签映射，原基线复算546/721。旧27B结果文件不改；此前27B评分只抽取answer，本表重新执行完整输出门控，并在metrics.json列出与旧简化评分的差异。',
          '\n## 2. 正负收益与共同错误',
          '\n| 比较 | 错→对 | 对→错 | 都对 | 都错 | 配对数 |','|---|---|---|---|---|---|',*transitions,
          f'\n四模型共同未答对：{len(common_wrong) if all_complete else "NA（尚未全部完成）"}。逐题和两两对照保存在结果目录，未用LLM解释错误。',
          '\n## 3. 严格公平子集',
          f'\n原4B可验证完整输入、原始输出存在且未超原预算的题数：{len(eligible)}/705。排除原因（可重叠）：`{baseline_audit["exclusion_counts"]}`。',
          '\n冻结4B代码使用truncation=False，超限直接报错。本轮没有用截断输入替代完整messages；模型Tokenizer不同，因此原预算容纳不了的题必须另列。严格子集不依据正确性筛选，也不因新模型格式错误而剔除题目。',
          '\n| Reasoner | 四模型共同严格子集ACC |','|---|---|',*strict_table,
          '\n## 4. 推理成本',
          '\n| Reasoner | 平均秒/调用 | 调用合计小时 | 峰值allocated GiB | 峰值reserved GiB |',
          '|---|---|---|---|---|',*costs,
          '\n4B计时包含原后端处理，且峰值显存来自上游模型共存的Pipeline；新模型计时为GPU生成，峰值为单Reasoner。27B含旧30题pilot复用，不能将这些显存/耗时差异全部归因于参数规模。下载、校验、等待GPU和加载耗时另见deployment及各worker状态。30B-A3B是总约30B的MoE，激活约3B不意味着只占3B权重显存。',
          '\n## 5. 结论与建议']
    if all_complete:
        accbest=max(summaries,key=lambda n:summaries[n]['strict_correct'])
        text.append(f'\n当前严格子集正确数最高为{accbest}（并列时仅按表中顺序展示，完整数值见表）。这是固定证据的Reasoner能力对照，不代表换模型即可修复上游证据缺失。')
        fast=min(['8B','30B-A3B','27B'],key=lambda n:summaries[n]['cost']['elapsed_seconds']['mean'])
        text.append(f'新模型中实测平均生成最快为{fast}。优先把严格子集成绩与速度一起用于选型；若最高分收益很小，则优先低成本模型做后续配对验证。单次greedy结果不证明统计稳定优势。')
    else:
        text.append('\n本轮存在未完成/失败模型，暂不推荐按不完整数字更换正式Reasoner。已完成结果与失败日志仍可复核；不得把部分题成绩当705题结论，也不自动重试失败模型。')
    text += ['\n## 6. 来源与复现',
             '\n本批配置：BF16、SDPA、batch1、greedy、enable_thinking=false、max_new_tokens=1024；不截断、不量化、不用GPU1。官方模型revision与逐文件SHA见各deployment.json；有效生成配置见各模型目录。',
             '\n[结果目录](../artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/) · [指标JSON](../artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/metrics.json) · [逐题CSV](../artifacts/runs/05_reasoner_ablation/g1_reasoner_overnight_20261202_01/per_question_comparison.csv)',
             '\n只读数据重新评分（不加载模型）：\n```bash\nCUDA_VISIBLE_DEVICES= artifacts/envs/treerag_qwen38/bin/python -B experiments/05_reasoner_ablation/score_overnight_qwen.py\n```']
    final.write_text('\n'.join(text)+'\n')
    print('\n'.join(table),flush=True)
    print('REPORT:',final,flush=True)

if __name__=='__main__': main()
