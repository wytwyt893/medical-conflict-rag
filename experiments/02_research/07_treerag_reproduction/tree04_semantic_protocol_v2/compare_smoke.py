#!/usr/bin/env python3
"""CPU finalization of the fixed smoke, including stopped/incomplete runs."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.'
S=import_module(B+'run_smoke');G=S.G;P=S.P;Q=S.Q
U=import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.units')
A=import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.audit')


def signature(row):
    """Compare assertions/states independently of JSON/key/ref ordering."""
    if not isinstance(row,dict) or not isinstance(row.get('topics'),list) or not isinstance(row.get('conditions'),dict):return None
    try:
        topics=sorted({t['label'] for t in row['topics']})
        topic_refs=sorted((t['label'],tuple(sorted(t['refs']))) for t in row['topics'])
        conditions={}
        refs={}
        for f in G.FIELDS:
            if f in row['conditions']:
                c=row['conditions'][f];conditions[f]=('observed',G.normalize_value(f,c['value']));refs[f]=tuple(sorted(c['refs']))
            elif f in row.get('unknown_fields',[]):conditions[f]=('unknown',)
            elif f in row.get('not_applicable_fields',{}):
                conditions[f]=('not_applicable',);refs[f]=tuple(sorted(row['not_applicable_fields'][f]['refs']))
            else:conditions[f]=('missing_output_field',)
        return dict(topics=topics,topic_refs=topic_refs,conditions=conditions,condition_refs=refs)
    except (KeyError,TypeError):return None


def compare(left,right):
    a=signature(left);b=signature(right)
    if a is None or b is None:
        return dict(topic_consistent=None,condition_consistent=None,topic_refs_consistent=None,condition_refs_consistent=None,
            changed_fields=[],reason='one or both arms lack a readable unique unit output')
    return dict(topic_consistent=a['topics']==b['topics'],condition_consistent=a['conditions']==b['conditions'],
        topic_refs_consistent=a['topic_refs']==b['topic_refs'],condition_refs_consistent=a['condition_refs']==b['condition_refs'],
        changed_fields=[f for f in G.FIELDS if a['conditions'][f]!=b['conditions'][f]],
        reason='Agreement is not correctness; both arms may repeat the same unsupported assertion')


def entry(call,uid,unit):
    if call is None:return dict(status='not_executed',row=None,validation=None)
    if call.get('raw') is None:return dict(status='interrupted',row=None,validation=None,error_type=call.get('error_type'))
    raw=G.V1.RawOutput(**call['raw'])
    try:payload=P.strict_json(raw)
    except ValueError:return dict(status='truncated' if raw.finish_reason=='length' else 'batch_format_error',row=None,validation=None)
    if not isinstance(payload.get('units'),list):return dict(status='batch_format_error',row=None,validation=None)
    matching=[r for r in payload['units'] if isinstance(r,dict) and r.get('unit_id')==uid]
    if len(matching)!=1:return dict(status='missing_or_duplicated_unit',row=None,validation=None)
    row=matching[0];check=G.inspect_row(row,unit)
    return dict(status='rejected' if check['errors'] else 'source_reference_valid_semantics_pending',
        row=row,validation=check,call=call['call'],job_id=call['role'])


def yesno(value):return 'NA' if value is None else ('一致' if value else '不同')


def finalize(run):
    manifest,plan,jobs,units=S.validate_plan(run)
    output=run/'qwen_smoke_01'
    calls=Q.rows(output/'model_calls.jsonl') if (output/'model_calls.jsonl').exists() else []
    state=json.loads((output/'status.json').read_text())
    by_job={c['role']:c for c in calls}
    if len(by_job)!=len(calls):raise ValueError('Duplicate role/call records')
    selection=Q.rows(run/'smoke_selection.jsonl');records=[];source_checks=[]
    corpus=P.T.load_corpus(A.T0/'corpus.jsonl');registry=U.SpanRegistry(corpus)
    for selected in selection:
        uid=selected['unit_id'];unit=units[uid];arms={}
        spans=G.compact_spans(unit)
        for ref,s in spans.items():
            for fragment in s['source_spans']:
                original=registry.resolve(fragment['origin'])
                if original!=fragment['quote'] or s['text'][fragment['unit_start']:fragment['unit_end']]!=original:
                    raise ValueError('Local reference cannot roundtrip original XML text')
                source_checks.append(dict(unit_id=uid,ref=ref,origin=fragment['origin'],quote=original,exact_match=True))
        for size in (2,4):
            job=next(j for j in jobs if j['rows_per_call']==size and uid in j['unit_ids'])
            arms[str(size)]=entry(by_job.get(job['job_id']),uid,unit)
        comparison=compare(arms['2']['row'],arms['4']['row'])
        records.append(dict(unit_id=uid,document_id=unit['document_id'],row_number=unit['row_number'],
            selection_reason=selected['selection_reason'],arms=arms,comparison=comparison,
            source_spans=spans,medical_accuracy=None,human_verified=False))
    P.write_rows(output/'per_unit_comparison.jsonl',records)
    P.write_rows(output/'source_roundtrip_checks.jsonl',source_checks)
    costs=[dict(call=c['call'],job_id=c['role'],input_tokens=c.get('input_tokens'),output_tokens=c.get('output_tokens'),
        elapsed_seconds=c['elapsed_seconds'],peak_allocated_bytes=c.get('peak_allocated_bytes'),
        peak_reserved_bytes=c.get('peak_reserved_bytes'),finish_reason=(c.get('raw') or {}).get('finish_reason'),
        error_type=c.get('error_type')) for c in calls]
    P.write_rows(output/'call_costs.jsonl',costs)
    arms_summary={}
    for size in ('2','4'):
        xs=[r['arms'][size] for r in records];cs=[c for c in costs if c['job_id'].startswith('rows'+size+'_')]
        arms_summary[size]=dict(planned_rows=8,calls=len(cs),status_counts=dict(Counter(x['status'] for x in xs)),
            raw_schema_passed=sum(bool((x['validation'] or {}).get('raw_schema_valid')) for x in xs),
            normalized_schema_passed=sum(bool((x['validation'] or {}).get('normalized_schema_valid')) for x in xs),
            source_gate_passed=sum(x['status']=='source_reference_valid_semantics_pending' for x in xs),
            unknown_fields=sum(len((x['row'] or {}).get('unknown_fields',[])) for x in xs),
            unresolved_output_fields=sum(e['code']=='missing_output_field' for x in xs for e in (x['validation'] or {}).get('errors',[])),
            input_tokens=sum(c['input_tokens'] or 0 for c in cs),output_tokens=sum(c['output_tokens'] or 0 for c in cs),
            generation_seconds=sum(c['elapsed_seconds'] for c in cs),
            allocated_peak_bytes=max((c['peak_allocated_bytes'] or 0 for c in cs),default=0) or None,
            reserved_peak_bytes=max((c['peak_reserved_bytes'] or 0 for c in cs),default=0) or None)
    all_pass=all(r['arms'][size]['status']=='source_reference_valid_semantics_pending' for r in records for size in ('2','4'))
    complete=state['state']=='completed' and len(calls)==6
    agreement={key:sum(r['comparison'][key] is True for r in records) for key in (
        'topic_consistent','condition_consistent','topic_refs_consistent','condition_refs_consistent')}
    comparable=sum(r['comparison']['topic_consistent'] is not None for r in records)
    recommendation=('可进入人工语义审核，审核通过后再单独申请完整106行；当前不自动扩大' if complete and all_pass else
        '暂不建议完整106行；先检查本轮具体失败/差异，不自动追加GPU调用')
    table='\n'.join('| `{}` | {} | {} | {} | {} | {} | {} | {} |'.format(
        r['unit_id'],r['document_id'].split(':')[-1]+'/Row'+str(r['row_number']),r['arms']['2']['status'],r['arms']['4']['status'],
        yesno(r['comparison']['topic_consistent']),yesno(r['comparison']['condition_consistent']),
        yesno(r['comparison']['topic_refs_consistent']),yesno(r['comparison']['condition_refs_consistent'])) for r in records)
    arm_table='\n'.join(f'| {size}行 | {v["calls"]} | {v["raw_schema_passed"]}/8 | {v["normalized_schema_passed"]}/8 | '
        f'{v["source_gate_passed"]}/8 | {v["input_tokens"]} / {v["output_tokens"]} | {v["generation_seconds"]:.2f} | '
        f'{(v["allocated_peak_bytes"] or 0)/2**30:.2f} / {(v["reserved_peak_bytes"] or 0)/2**30:.2f} |' for size,v in arms_summary.items())
    md=f'''# Tree04 T3 V2：固定8行GPU Smoke

运行状态：**{state['state']}**；实际调用{len(calls)}/6，未执行调用不补跑。{state.get('reason','')}

锁定原Qwen3-4B、无LoRA、单A100、BF16/SDPA/greedy/batch1；同8行，2行×4次＋4行×2次，16K/20K输入上下文、输出1024/2048。Prompt/Schema/原Manifest未改。

| 每次输入行数 | 实际调用 | 原始Schema | 规范化后Schema | 来源门控 | 输入/输出Token | 生成秒 | allocated/reserved峰值GiB |
|---|---:|---:|---:|---:|---|---:|---|
{arm_table}

分母固定8个计划Unit；未执行、截断、JSON不可解析均不能计通过。每行512输出token预算相同，固定顺序有预热/上下文效应，不能用一次测量证明稳定医学收益。

## 同一Unit在2行/4行下的对照

| Unit | 来源 | 2行状态 | 4行状态 | Topic | Condition/状态 | Topic引用 | Condition引用 |
|---|---|---|---|---|---|---|---|
{table}

可比较{comparable}/8。Topic一致{agreement['topic_consistent']}/{comparable}，条件及unknown/漏写状态一致{agreement['condition_consistent']}/{comparable}；Topic引用一致{agreement['topic_refs_consistent']}/{comparable}，条件引用一致{agreement['condition_refs_consistent']}/{comparable}。NA表示没有成对可读输出；一致不代表正确。

## 原文支持与限制

CPU从稳定Unit ID恢复短引用，{len(source_checks)}条源片段逐字回溯XML通过；字段仍要单独通过scope/字面支持检查。引用位置合法不等于对应标签语义正确。全部human_verified=false，医学准确率/Recall为NA。

逐行原文、两臂完整输出、错误原因、原文支持短语及XML位置见[人工审核页](review.html)。对照文件为`per_unit_comparison.jsonl`；完整生成与Token、延迟、显存在`model_calls.jsonl`和`call_costs.jsonl`。截断/疑似跨行污染停止检查另存每次`*_stop_checks.json`。

**建议：{recommendation}。** 人工还需确认主题、人口/场景、WHO量表、吸氧条件及否定排除；程序门控不能替代医学审核。

本批结束即关闭GPU批准，无完整106行、8B、新索引、Retriever或QA衔接。
'''
    (output/'smoke_results.md').write_text(md)
    cards=[]
    def pre(value):return '<pre>'+escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'
    for r in records:
        unit=units[r['unit_id']]
        source='<table><tr><th>短引用</th><th>原文</th></tr>'+''.join('<tr><td>'+escape(ref)+'</td><td>'+escape(s['text'])+'</td></tr>' for ref,s in r['source_spans'].items())+'</table>'
        panels=''.join('<div><h3>'+size+'行分批：'+escape(r['arms'][size]['status'])+'</h3>'+pre(r['arms'][size])+'</div>' for size in ('2','4'))
        cards.append('<section id="'+escape(r['unit_id'])+'"><h2>'+escape(r['unit_id'])+' · '+escape(r['document_id'])+' / Row '+str(r['row_number'])+'</h2>'
            '<p>原Chunk：'+escape(', '.join(unit['parent_chunk_ids']))+'</p>'+source+'<h3>一致性（不是医学正确率）</h3>'+pre(r['comparison'])+
            '<div class="arms">'+panels+'</div><details><summary>CPU恢复的原文来源/XML节点（两臂均可核查）</summary>'+pre(r['source_spans'])+'</details></section>')
    nav=' '.join('<a href="#'+escape(r['unit_id'])+'">Row '+str(r['row_number'])+' '+escape(r['document_id'])+'</a>' for r in records)
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Tree04 T3 V2：人工审核</title><style>body{font:16px/1.6 sans-serif;margin:24px;max-width:1600px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:8px;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:10px}.arms{display:grid;grid-template-columns:1fr 1fr;gap:20px}section{border-top:3px solid #456;margin-top:32px}nav a{display:inline-block;margin:8px}</style><h1>固定8行：2行与4行分批对照</h1><p>只读审核页。没有人工Gold；Schema/原文定位通过≠医学正确。请逐项检查Topic、Condition、unknown/漏写、实际引用是否支持；注意风险因素不等于当前严重程度，WHO编号不等于体能状态。</p><nav>'+nav+'</nav>'+''.join(cards)+'</html>'
    (output/'review.html').write_text(html)
    P.verify(manifest['files']+manifest['code']+manifest['protected_history'])
    acceptance=dict(history_hashes_unchanged=True,source_fragments_verified=len(source_checks),
        original_chunk_fragments_verified=registry.checked_fragments,actual_calls=len(calls),
        unique_units=len(records),arms=arms_summary,comparable_units=comparable,agreement_counts=agreement,
        all_source_gates_passed=all_pass,full106_recommended_now=False,
        recommendation=recommendation,new_CPU_only_finalization=True,human_verified=False,medical_accuracy=None,
        raw_calls=P.record(output/'model_calls.jsonl') if calls else None,
        report=P.record(output/'smoke_results.md'),review_page=P.record(output/'review.html'))
    P.write_json(output/'final_acceptance.json',acceptance)
    print(json.dumps(acceptance,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();finalize(args.run.resolve())
