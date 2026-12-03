#!/usr/bin/env python3
"""Offline accounting for the explicitly labelled invalid-only replay."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from collections import Counter
from statistics import mean
import run_overnight_qwen as W
from run_8b_constrained import RUN
from diagnose_reasoner_citations import diagnose,payload_of,fmt

def citation_legal(raw,messages):
    try:
        p=payload_of(raw);cs=p['citation_ids']
        allowed={x['evidence_id'] for x in json.loads(messages[1]['content'])['EVIDENCE']}
        return isinstance(cs,list) and all(type(c)is str for c in cs) and len(cs)==len(set(cs)) and set(cs)<=allowed
    except Exception:return False

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    plan=W.load(RUN/'manifest.json');inputs=W.index(W.readl(W.OLD.D/'runtime_inputs.jsonl'))
    original=W.index(W.readl(W.RUN/'qwen8/reasoner_outputs.jsonl'))
    done=W.completed_rows(RUN,inputs,W.fingerprint(plan));assert set(done)==set(plan['question_ids']) and len(done)==117
    merged=W.index(W.readl(RUN/'merged_705.jsonl'));assert set(merged)==set(original)==set(inputs)
    assert all(merged[q]==(done[q] if q in done else original[q]) for q in inputs)
    receipt=W.load(RUN/'merge_receipt.json');assert W.sha(RUN/'merged_705.jsonl')==receipt['merged_sha256']
    assert W.sha(W.RUN/'qwen8/reasoner_outputs.jsonl')==receipt['original_sha256']
    out=RUN/'evaluation';out.mkdir(exist_ok=False)
    # Gold-independent interpretation first, using identical evaluator as all other models.
    before={q:diagnose(x['raw'],inputs[q]['messages']) for q,x in original.items()}
    after={q:diagnose(x['raw'],inputs[q]['messages']) for q,x in merged.items()}
    W.save(out/'diagnostics.json',after)
    labels=W.index(x for x in W.readl(W.OLD.LABELS) if x['variant']=='shuffle_1')
    assert W.sha(W.OLD.LABELS)==W.load(W.RUN/'experiment_manifest.json')['scoring_label_sha256']
    for l in labels.values():assert l['display_to_original'][l['correct_display_option']]==l['correct_original_option']
    gold={q:x['correct_display_option'] for q,x in labels.items()}
    orig4=W.index(W.readl(W.OLD.G/'predictions.jsonl'))
    carry=sum(W.OLD.answer(x.get('answer'))==gold[q] for q,x in orig4.items() if q not in inputs)
    eligible={x['question_id'] for x in W.load(W.RUN/'baseline_audit.json')['rows'] if x['strict_input_eligible']}
    metrics=dict(replayed_n=117,reused_n=588,merged_n=705,classification='8B-Constrained (invalid-only replay)',modes={})
    for mode in ['strict','answer_only','citation_repaired']:
        def ans(d,q):return d[q][mode]['answer'] if d[q][mode]['valid'] else None
        c=sum(ans(after,q)==gold[q] for q in inputs)
        s=dict(correct=c,accuracy=c/705,hybrid_correct=c+carry,hybrid_accuracy=(c+carry)/721,
            valid=sum(d[mode]['valid'] for d in after.values()),
            fair700_correct=sum(ans(after,q)==gold[q] for q in eligible),
            gain=sum(ans(before,q)!=gold[q] and ans(after,q)==gold[q] for q in inputs),
            loss=sum(ans(before,q)==gold[q] and ans(after,q)!=gold[q] for q in inputs))
        s['net']=s['gain']-s['loss'];metrics['modes'][mode]=s
    metrics['citation_valid_before']=sum(citation_legal(x['raw'],inputs[q]['messages']) for q,x in original.items())
    metrics['citation_valid_after']=sum(citation_legal(x['raw'],inputs[q]['messages']) for q,x in merged.items())
    metrics['answer_changed_replayed']=sum(before[q]['answer_only']['answer']!=after[q]['answer_only']['answer'] for q in done)
    metrics['replay_answer_transitions']=dict(Counter(f'{before[q]["answer_only"]["answer"]}->{after[q]["answer_only"]["answer"]}' for q in done))
    costs={}
    for f in ['elapsed_seconds','input_tokens','output_tokens','peak_allocated_bytes','peak_reserved_bytes']:
        vals=[x[f] for x in done.values()];costs[f]=dict(total=sum(vals),mean=mean(vals),max=max(vals))
    metrics['additional_replay_cost']=costs
    metrics['load_seconds']=W.load(RUN/'environment.json')['load_seconds']
    W.save(out/'metrics.json',metrics)
    with (out/'per_question.csv').open('x') as f:
        fields=['question_id','replayed','gold','old_strict','old_answer_only','new_strict','new_answer_only','answer_changed']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for q in inputs:writer.writerow(dict(question_id=q,replayed=q in done,gold=gold[q],old_strict=before[q]['strict']['answer'],
            old_answer_only=before[q]['answer_only']['answer'],new_strict=after[q]['strict']['answer'],
            new_answer_only=after[q]['answer_only']['answer'],answer_changed=before[q]['answer_only']['answer']!=after[q]['answer_only']['answer']))
    # Refresh the four original model table after A3B finishes; never alter original score artifacts.
    subprocess.run([sys.executable,'-B',str(W.HERE/'diagnose_reasoner_citations.py'),'--output',str(out/'four_model_diagnostics'),'--update-report'],check=True)
    allmodels=W.load(out/'four_model_diagnostics/metrics.json')['models']
    lines=['\n## 8. 8B-Constrained补充：仅117题无效样本重跑',
        '\n保持原messages、权重、非思考、BF16、SDPA、greedy、batch1和1024输出上限；使用现有Transformers的prefix_allowed_tokens_fn逐Token约束，不改Prompt。JSON仅answer和citation_ids两个字段（顺序均允许），答案A–E均可选；引用枚举来自本题EVIDENCE且不允许重复，仍允许空引用。CPU无Gold信息参与约束。',
        '\n本结果为原588题输出＋117题约束重跑的混合结果，明确标记invalid-only replay。由于只重跑历史无效题，不能称8B全量约束解码，也不能将工程修复收益直接称为语义理解提升。引用身份合法不代表医学证据支持答案。',
        '\n| 模型/版本 | 原严格705题 | Answer-only705题 | 离线引用修复705题 | 严格721题混合 |',
        '|---|---|---|---|---|']
    for name in ['4B','8B','30B-A3B','27B']:
        m=allmodels[name]['modes'];lines.append(f'| {name}原始 | {fmt(m["strict"]["correct"],705)} | {fmt(m["answer_only"]["correct"],705)} | {fmt(m["citation_repaired"]["correct"],705)} | {fmt(m["strict"]["hybrid_correct"],721)} |')
    m=metrics['modes'];lines.append(f'| **8B-Constrained（invalid-only replay）** | {fmt(m["strict"]["correct"],705)} | {fmt(m["answer_only"]["correct"],705)} | {fmt(m["citation_repaired"]["correct"],705)} | {fmt(m["strict"]["hybrid_correct"],721)} |')
    lines += [f'\n引用合法率：{fmt(metrics["citation_valid_before"],705)} → {fmt(metrics["citation_valid_after"],705)}；117题中答案选项改变{metrics["answer_changed_replayed"]}题。',
        '\n| 与原8B比较 | 错→对 | 对→错 | 净新增正确 | 共同700题正确数 |','|---|---|---|---|---|']
    for mode in ['strict','answer_only','citation_repaired']:
        s=m[mode];lines.append(f'| {mode} | {s["gain"]} | {s["loss"]} | {s["net"]:+d} | {fmt(s["fair700_correct"],700)} |')
    lines += ['\n严格口径下原117题全部无效，因此不存在原严格正确题被重跑改错；真实选项变化应主要看Answer-only的正负变化，不能只看严格净增。700题子集继续排除原4B同5题超预算且缺raw，无实际截断。',
        f'\n**新增成本**：117次生成，{costs["input_tokens"]["total"]}输入Token、{costs["output_tokens"]["total"]}输出Token，生成合计{costs["elapsed_seconds"]["total"]/60:.2f}分钟，均值{costs["elapsed_seconds"]["mean"]:.2f}秒；峰值allocated/reserved {costs["peak_allocated_bytes"]["max"]/2**30:.2f}/{costs["peak_reserved_bytes"]["max"]/2**30:.2f} GiB。加载{metrics["load_seconds"]:.2f}秒另计。588复用题不重复计入本次成本；不存在实测全705约束生成成本。',
        f'\n逐题结果、成本、Hash：`{out.relative_to(W.ROOT)}`。所有原输出保留，原588题逐字记录一致性已验收。']
    target=W.ROOT/'docs/G1_Reasoner消融-2026-12-02.md';target.write_text(target.read_text()+'\n'.join(lines)+'\n')
    (out/'constrained_report.md').write_text('\n'.join(lines)+'\n')
    W.save(out/'provenance.json',dict(time=W.now(),hashes={str(p):W.sha(p) for p in [RUN/'manifest.json',RUN/'merged_705.jsonl',RUN/'merge_receipt.json',W.RUN/'qwen8/reasoner_outputs.jsonl',W.OLD.LABELS]}))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
