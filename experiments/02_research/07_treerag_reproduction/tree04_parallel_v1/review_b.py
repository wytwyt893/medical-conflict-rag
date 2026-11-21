"""CPU-only report for completed or stopped T3-Lite; no model calls."""
from importlib import import_module
from html import escape
import json

C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def finalize(run):
    C.validate_branch(run)
    out=run/'gpu_run_01';calls=C.P.read_rows(out/'model_calls.jsonl') if (out/'model_calls.jsonl').exists() else []
    checks=C.P.read_rows(out/'per_unit_validation.jsonl') if (out/'per_unit_validation.jsonl').exists() else []
    by_check={x['unit_id']:x for x in checks};jobs=C.P.read_rows(run/'model_jobs.jsonl')
    sources={s['unit_id']:s for s in C.P.read_rows(run/'unit_sources.jsonl')}
    by_role={c['role']:c for c in calls};table=[];cards=[]
    for j in jobs:
        uid=j['unit_id'];record=by_check.get(uid);call=by_role.get(j['job_id']);raw=(call or {}).get('raw')
        try:json.loads(raw['text']);json_parseable=True
        except (TypeError,KeyError,ValueError):json_parseable=False if raw is not None else None
        check=record['validation'] if record else {};payload=record['payload'] if record else None
        passed=check.get('accepted_by_source_gate');meaningful=bool(payload and (payload.get('topics') or payload.get('observed_conditions')))
        observed=len(payload.get('observed_conditions',[])) if payload else None
        errors=check.get('errors');omissions=check.get('lexical_omission_candidates')
        table.append(f'| `{uid}` | {json_parseable} | {check.get("schema_valid")} | {passed} | {observed} | {omissions} |')
        view=dict(raw=raw,format_JSON_parseable=json_parseable,validated_result=record,
            source_gate_passed=passed,has_extracted_content=meaningful,source=sources[uid],
            medical_accuracy=None,human_verified=False)
        cards.append('<section><h2>'+escape(uid)+'</h2><pre>'+escape(json.dumps(view,ensure_ascii=False,indent=2))+'</pre></section>')
    accepted=sum(bool(x['validation'].get('accepted_by_source_gate')) for x in checks)
    complete=len(calls)==4 and len(checks)==4
    decision='先人工核对具体标签与遗漏，不能直接进行语义建树' if complete and accepted else '先记录失败机制并停止，暂不进入语义建树'
    report=f'''# T3-Lite：固定4行真实结果

实际调用{len(calls)}/4，来源门控通过{accepted}；{decision}。

| Unit | JSON语法 | Schema | 来源门控 | 已报告条件数 | 未提取的有限字面候选（非Gold） |
|---|---|---|---|---|---|
{chr(10).join(table)}

None表示尚未执行或不能评价。空数组是有效弃提，不代表医学证据已充分。Schema、来源定位和医学正确性分别看，human_verified=false，医学准确率/遗漏率NA。

旧V2双行输出失败记录见父目录historical_regression.jsonl。新实验同时改变单行输入、稀疏协议与合法表头/量表标题上下文，不能把差别单独归因于批大小；先判断该最小任务能否完成，不自动追加旧协议单行对照。

成本：输入{sum(c.get('input_tokens',0) for c in calls)} / 输出{sum(c.get('output_tokens',0) for c in calls)}token，实际调用耗时{sum(c['elapsed_seconds'] for c in calls):.2f}秒。逐次allocated/reserved与原始输出在model_calls.jsonl。结束后停止，不衔接A、106行或其他模型。

[四行原文/字段/完整输出审核](review.html)
'''
    (out/'semantic_results.md').write_text(report)
    (out/'review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T3-Lite真实结果审核</title><style>body{font:16px/1.6 sans-serif;margin:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px}section{border-top:2px solid #567}</style><h1>单行结果人工核对</h1><p>来源门控通过不等于医学正确；检查遗漏、量表身份、无据补条件。旧/新协议同时有多处变化，不能当纯批大小因果对照。</p>'+''.join(cards)+'</html>')
