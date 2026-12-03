#!/usr/bin/env python3
"""CPU-only, gold-independent citation transformation; labels used afterwards."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import run_overnight_qwen as W

MODELS = ['4B','8B','30B-A3B','27B']
MODES = ['strict','answer_only','citation_repaired']

def payload_of(raw):
    if not isinstance(raw,dict): raise ValueError('missing_raw_output')
    W.frozen_parser()
    from frozen_g1.adapters import strict_json
    from frozen_g1.contracts import RawOutput
    return strict_json(RawOutput(raw['text'],raw['finish_reason']))

def diagnose(raw, messages):
    """No Gold argument/access. Only exact current evidence identities are used."""
    strict=W.validate(raw,messages) if isinstance(raw,dict) else dict(valid=False,answer=None,error='missing_raw_output')
    result=dict(strict=strict,answer_only=dict(valid=False,answer=None),
                citation_repaired=dict(strict),mapping=[],duplicate_count=0,changed=False)
    try:
        obj=payload_of(raw)
        ans=W.OLD.answer(obj.get('answer'))
        if not isinstance(obj.get('answer'),str) or ans is None: raise ValueError('invalid_answer_option')
        result['answer_only']=dict(valid=True,answer=ans,error=None)
    except Exception as e:
        result['answer_only']['error']=str(e)
        return result
    citations=obj.get('citation_ids')
    if not isinstance(citations,list) or not all(type(c) is str for c in citations):
        result['repair_error']='citation_ids_not_string_array'
        return result
    evidence=json.loads(messages[1]['content'])['EVIDENCE']
    allowed={e['evidence_id'] for e in evidence}
    assert len(allowed)==len(evidence), 'Duplicated visible Evidence IDs'
    by_chunk=defaultdict(set)
    for e in evidence:
        if isinstance(e.get('candidate_id'),str): by_chunk[e['candidate_id']].add(e['evidence_id'])
    mapped=[];errors=[]
    for c in citations:
        if c in allowed:
            target=c;kind='already_legal'
        else:
            matches=sorted(by_chunk.get(c,set()))
            if len(matches)!=1:
                kind='ambiguous_chunk' if matches else 'unknown_reference'
                result['mapping'].append(dict(original=c,candidates=matches,status=kind))
                errors.append(kind);continue
            target=matches[0];kind='unique_chunk_to_evidence'
        result['mapping'].append(dict(original=c,target=target,status=kind))
        mapped.append(target)
    if errors:
        result['repair_error']=';'.join(sorted(set(errors)))
        return result  # Never drop unresolved references or use partial repairs as valid.
    unique=list(dict.fromkeys(mapped))
    result['duplicate_count']=len(mapped)-len(unique)
    fixed=dict(obj,citation_ids=unique)
    fixed_raw=dict(raw,text=json.dumps(fixed,ensure_ascii=False))
    result['citation_repaired']=W.validate(fixed_raw,messages)
    result['changed']=unique!=citations
    if result['changed']: result['repaired_raw']=fixed_raw
    return result

def fmt(n,d): return f'{n}/{d}（{100*n/d:.2f}%）' if n is not None and d else 'NA'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--update-report',action='store_true');args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    plan=W.check_sources()
    inputs=W.index(W.readl(W.OLD.D/'runtime_inputs.jsonl'))
    audit=W.load(W.RUN/'baseline_audit.json');base=W.index(audit['rows'])
    sources=[W.OLD.D/'runtime_inputs.jsonl',W.RUN/'experiment_manifest.json',W.RUN/'baseline_audit.json',W.OLD.G/'predictions.jsonl',W.OLD.LABELS,W.OLD.O/'reasoner_outputs.jsonl',Path(__file__)]
    outputs={'4B':base,'27B':W.index(W.readl(W.OLD.O/'reasoner_outputs.jsonl'))}
    states={'4B':'complete','27B':'complete'}
    for key,name in [('qwen8','8B'),('qwen_a3b','30B-A3B')]:
        folder=W.RUN/key
        state=W.load(folder/'status.json') if (folder/'status.json').exists() else dict(stage='not_started')
        states[name]=state['stage']
        outputs[name]={}
        if (folder/'manifest.json').exists():
            manifest=W.load(folder/'manifest.json')
            outputs[name]=W.completed_rows(folder,inputs,W.fingerprint(manifest))
            sources += [folder/'manifest.json']+list((folder/'per_question').glob('*.json'))
        if state['stage']=='complete':
            assert set(outputs[name])==set(inputs)
            assert W.sha(folder/'reasoner_outputs.jsonl')==state['output_sha256']
            assert W.index(W.readl(folder/'reasoner_outputs.jsonl'))==outputs[name]
            sources.append(folder/'reasoner_outputs.jsonl')
    for name,rows in outputs.items():
        if name!='4B':
            for q,row in rows.items(): assert row['messages_sha256']==inputs[q]['messages_sha256']
    # Phase 1: all transformations completed and serialized BEFORE opening Gold.
    diagnostic={name:{q:diagnose(row.get('raw'),inputs[q]['messages']) for q,row in rows.items()} for name,rows in outputs.items()}
    with (out/'citation_diagnostics.jsonl').open('x') as f:
        for name,rows in diagnostic.items():
            for q,d in rows.items(): f.write(json.dumps(dict(model=name,question_id=q,**d),ensure_ascii=False)+'\n')
    assert W.sha(W.OLD.LABELS)==plan['scoring_label_sha256']
    labels=W.index(x for x in W.readl(W.OLD.LABELS) if x['variant']=='shuffle_1')
    for x in labels.values(): assert x['display_to_original'][x['correct_display_option']]==x['correct_original_option']
    gold={q:x['correct_display_option'] for q,x in labels.items()}
    oldpred=W.index(W.readl(W.OLD.G/'predictions.jsonl'))
    original={q:W.OLD.answer(x.get('answer')) for q,x in oldpred.items()}
    assert set(gold)==set(original) and sum(original[q]==gold[q] for q in gold)==546
    carry=[q for q in gold if q not in inputs];assert len(carry)==16
    carry_correct=sum(original[q]==gold[q] for q in carry)
    eligible={q for q,x in base.items() if x['strict_input_eligible']};assert len(eligible)==700
    summary={};table=[]
    for name in MODELS:
        rows=diagnostic[name];complete=set(rows)==set(inputs) and states[name]=='complete'
        summary[name]=dict(state=states[name],completed=len(rows),complete=complete,modes={})
        for mode in MODES:
            a={q:(d[mode]['answer'] if d[mode]['valid'] else None) for q,d in rows.items()}
            ref={q:(d[mode]['answer'] if d[mode]['valid'] else None) for q,d in diagnostic['4B'].items()}
            correct=sum(a[q]==gold[q] for q in a)
            stats=dict(correct=correct if complete else None,observed_correct=correct,valid=sum(d[mode]['valid'] for d in rows.values()),
                       invalid=sum(not d[mode]['valid'] for d in rows.values()),paired_n=len(a),
                       accuracy_705=correct/705 if complete else None,hybrid_correct=correct+carry_correct if complete else None,
                       accuracy_721=(correct+carry_correct)/721 if complete else None,
                       fair_700_correct=sum(a[q]==gold[q] for q in eligible) if complete else None,
                       gain=sum(ref[q]!=gold[q] and a[q]==gold[q] for q in a),
                       loss=sum(ref[q]==gold[q] and a[q]!=gold[q] for q in a),
                       both_correct=sum(ref[q]==gold[q] and a[q]==gold[q] for q in a),
                       both_wrong=sum(ref[q]!=gold[q] and a[q]!=gold[q] for q in a))
            stats['net']=stats['gain']-stats['loss'];summary[name]['modes'][mode]=stats
        invalid=[(q,d) for q,d in rows.items() if not d['strict']['valid']]
        summary[name]['invalid_diagnosis']=dict(n=len(invalid),
            answer_correct=sum(d['answer_only']['valid'] and d['answer_only']['answer']==gold[q] for q,d in invalid),
            answer_wrong=sum(d['answer_only']['valid'] and d['answer_only']['answer']!=gold[q] for q,d in invalid),
            answer_unavailable=sum(not d['answer_only']['valid'] for q,d in invalid),
            repaired_valid=sum(d['citation_repaired']['valid'] for q,d in invalid),
            repaired_correct=sum(d['citation_repaired']['valid'] and d['citation_repaired']['answer']==gold[q] for q,d in invalid),
            strict_errors=dict(Counter(d['strict'].get('error') for q,d in invalid)),
            repair_errors=dict(Counter(d.get('repair_error','none') for q,d in invalid)),
            references=dict(Counter(m['status'] for q,d in invalid for m in d['mapping'])))
        costs={}
        for field in ['elapsed_seconds','input_tokens','output_tokens','peak_allocated_bytes','peak_reserved_bytes']:
            vals=[r[field] for r in outputs[name].values() if isinstance(r.get(field),(int,float))]
            costs[field]=dict(n=len(vals),total=sum(vals),mean=mean(vals),max=max(vals)) if vals else None
        summary[name]['cost']=costs
    # Original 4B final predictions and strict replay agree on all 705, including invalids.
    assert all((d['strict']['answer'] if d['strict']['valid'] else None)==original[q] for q,d in diagnostic['4B'].items())
    for q in inputs:
        row=dict(question_id=q,gold=gold[q],fair_input_eligible=q in eligible)
        for name in MODELS:
            d=diagnostic[name].get(q)
            for mode in MODES:
                row[f'{name}_{mode}_answer']=d[mode]['answer'] if d and d[mode]['valid'] else None
                row[f'{name}_{mode}_correct']=(row[f'{name}_{mode}_answer']==gold[q]) if d else None
        table.append(row)
    with (out/'per_question.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    W.save(out/'metrics.json',dict(models=summary,common_input_subset_n=700,
        four_models_complete=all(x['complete'] for x in summary.values()),
        baseline_exclusion_counts=audit['exclusion_counts'],actual_input_truncation=0,
        policy='Same frozen strict JSON/EOS gate; answer-only ignores citation validity; repair exact unique candidate_id->evidence_id in current EVIDENCE plus deduplication, no Gold consulted; ambiguous/unknown unchanged invalid'))
    W.save(out/'provenance.json',dict(time=W.now(),source_sha256={str(p):W.sha(p) for p in sources},
                                   frozen_input_n=705,carry_forward_n=16,model_states=states))
    report=['# TempoMed G1：Reasoner消融与引用协议诊断',f'\n更新：{W.now()}。仅替换Reasoner，705题完整冻结messages；另16题沿用原G1预测组成721题混合结果。',
        '\n## 1. 四模型成绩',
        '\n三种口径对全部模型统一应用。严格评分保留原JSON、结束标记及引用校验；Answer-only仅移除引用要求，仍要求可解析JSON、正常结束和合法选项。引用修复仅允许当前EVIDENCE内唯一的Chunk→E编号映射及引用去重，不修答案，不用Gold、不补证据，不猜歧义映射。修复不证明引用语义支持答案。',
        '\n| Reasoner | 状态 | 口径 | 705题正确率 | 721题混合正确率 | 705题无效 |', '|---|---|---|---|---|---|']
    names={'strict':'原严格','answer_only':'Answer-only','citation_repaired':'唯一引用修复后严格'}
    for name in MODELS:
        for mode in MODES:
            s=summary[name]['modes'][mode]
            report.append(f'| {name} | {states[name]}，{summary[name]["completed"]}/705 | {names[mode]} | {fmt(s["correct"],705)} | {fmt(s["hybrid_correct"],721)} | {s["invalid"] if summary[name]["complete"] else "NA"} |')
    report+=['\n## 2. 无效输出到底错在哪里', '\n| 模型 | 原无效 | 其中答案正确 | 答案错误/弃答 | 答案不可读/无raw | 可修复为有效 | 修复后答对 |','|---|---|---|---|---|---|---|']
    for name in MODELS:
        s=summary[name]['invalid_diagnosis']
        report.append('| '+name+' | '+' | '.join(str(s[k]) if summary[name]['complete'] else 'NA' for k in ['n','answer_correct','answer_wrong','answer_unavailable','repaired_valid','repaired_correct'])+' |')
    for name in MODELS:
        d=summary[name]['invalid_diagnosis']
        if d['n']:report.append(f'\n{name}严格拒收原因：`{d["strict_errors"]}`；引用修复剩余原因：`{d["repair_errors"]}`。')
    report+=['\n“答案正确但引用非法”是协议失败；答案选错且引用非法可能同时存在两种问题，不能将其全部算成纯推理错误。无法唯一映射时，即使选项正确也保留严格无效。','\n## 3. 相对4B的正负收益',
             '\n各行使用同一种评价口径的4B作对照；无效保留在分母。','\n| 模型 | 口径 | 错→对 | 对→错 | 都对 | 都错 | 净新增正确 |','|---|---|---|---|---|---|---|']
    for name in MODELS[1:]:
        for mode in MODES:
            s=summary[name]['modes'][mode]
            report.append('| '+name+' | '+names[mode]+' | '+' | '.join(str(s[k]) if summary[name]['complete'] else 'NA' for k in ['gain','loss','both_correct','both_wrong','net'])+' |')
    report+=['\n## 4. 共同公平输入子集',
        '\n按输入与原始输出记录筛选，不按答对与否筛选：原4B有5题输入超预算并直接拒绝，同5题缺少raw；实际输入截断0题（冻结代码truncation=False、完整messages Hash已核对）。所以共同可比输入为700题。三者是不同概念，5+5不能重复相加。',
        '\n| Reasoner | 原严格/700 | Answer-only/700 | 引用修复严格/700 |','|---|---|---|---|']
    for name in MODELS:report.append('| '+name+' | '+' | '.join(fmt(summary[name]['modes'][m]['fair_700_correct'],700) for m in MODES)+' |')
    if not all(x['complete'] for x in summary.values()):report.append('\n尚有模型未完成：以上为预先冻结700题上的已完成模型结果，四模型完整共同结论仍待补齐。')
    report+=['\n## 5. 推理成本','\n| 模型 | 平均秒/调用 | 总生成/调用分钟 | 输入Token | 输出Token | 峰值allocated/reserved GiB |','|---|---|---|---|---|---|']
    for name in MODELS:
        c=summary[name]['cost'];t=c['elapsed_seconds'];a=c['peak_allocated_bytes'];r=c['peak_reserved_bytes']
        report.append(f'| {name} | {t["mean"]:.2f} | {t["total"]/60:.2f} | {c["input_tokens"]["total"]} | {c["output_tokens"]["total"] if c["output_tokens"] else "NA"} | {a["max"]/2**30 if a else "NA"} / {r["max"]/2**30 if r else "NA"} |' if t else f'| {name} | NA | NA | NA | NA | NA |')
    report+=['\n4B为原完整Pipeline内调用，显存包含上游模型共存；其他为Reasoner单模型，不能将显存差异直接归因于参数规模。27B含旧30题Pilot复用。生成时间不包括下载、完整权重Hash核验、等卡和加载。缺少raw的4B输出Token仍NA，未填0。',
        '\n## 6. 结论',
        '\n主实验仍以原严格协议为准，Answer-only用于分离选项判断和引用协议；引用修复是确定性的离线诊断，不是新模型推理或原成绩替换。只有独立输出且当前可见的唯一映射才接收；同Chunk含多条Evidence时保留歧义。未进行医学Gold证据支持审核。']
    complete=[n for n in MODELS if summary[n]['complete']]
    if complete:
        best=max(complete,key=lambda n:summary[n]['modes']['strict']['correct'])
        report.append(f'\n已完成模型中，原严格协议最高为{best}。最终模型选择还需结合Answer-only、引用适配可靠性与成本；不把协议修复带来的增加称作推理能力提升。')
    display_path=out.relative_to(W.ROOT) if out.is_relative_to(W.ROOT) else out
    report+=['\n## 7. 原始记录与复算',f'\n本次诊断：`{display_path}`。包含逐题三口径、每个引用的映射/歧义原因及文件Hash。原705题输出、旧metrics与历史报告快照均保留。',
             '\nCPU复算（OUTPUT须为尚不存在的新目录）：','```bash','CUDA_VISIBLE_DEVICES= artifacts/envs/treerag_qwen38/bin/python -B experiments/05_reasoner_ablation/diagnose_reasoner_citations.py --output /tmp/reasoner_citation_audit_new','```']
    text='\n'.join(report)+'\n';(out/'comparison_report.md').write_text(text)
    if args.update_report:
        target=W.ROOT/'docs/G1_Reasoner消融-2026-12-02.md'
        if target.exists(): (out/'previous_report.md').write_bytes(target.read_bytes())
        target.write_text(text)
    for name in MODELS:
        print(name,states[name], {m:summary[name]['modes'][m]['correct'] for m in MODES}, 'invalid', summary[name]['invalid_diagnosis'],flush=True)

if __name__=='__main__': main()
