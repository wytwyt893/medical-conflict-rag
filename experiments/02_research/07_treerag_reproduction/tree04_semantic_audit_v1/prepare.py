#!/usr/bin/env python3
"""CPU T2/T3 candidates, diagnostics, annotation queries, and one locked GPU plan."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from html import escape
from importlib import import_module
import json
from pathlib import Path
import time

B='experiments.02_research.07_treerag_reproduction.tree04_semantic_audit_v1.'
try:A=import_module(B+'audit')
except ModuleNotFoundError:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]));A=import_module(B+'audit')
U=import_module(B+'units');G=import_module(B+'grouping');M=import_module(B+'metrics')
P=A.P;ROOT=A.ROOT;HERE=A.HERE


def queries_for_review(units,facets):
    fs={f['unit_id']:f for f in facets};seen=set();queries=[]
    for u in units:
        if u.get('table_layout')!='pico_recommendation' or u['equivalence_id'] in seen:continue
        question=u['columns'][1]['text']
        if not question or not question.rstrip().endswith('?'):continue
        seen.add(u['equivalence_id']);f=fs[u['unit_id']]
        queries.append(dict(query_id='published_pico:'+u['equivalence_id'],query=question,
            origin='verbatim_published_guideline_PICO_question_not_Benchmark_gold',
            source_unit_id=u['unit_id'],condition_candidates={k:v['value'] for k,v in f['conditions'].items()},
            candidate_target_unit_ids=[x['unit_id'] for x in units if x['equivalence_id']==u['equivalence_id']],
            human_verified=False,gold_complete=False,required_evidence_groups=[],review_status='pending',
            caution='targets are source-derived suggestions; do not count them as independently annotated retrieval Gold'))
        if len(queries)==12:break
    specs=[('ambulatory','Antiviral or immunomodulatory treatment: Ambulatory cancer patients with COVID-19',dict(setting='ambulatory')),
        ('hospital_no_oxygen','Antiviral or immunomodulatory treatment: Hospitalised cancer patients with COVID-19, no oxygen therapy',dict(setting='hospitalized',oxygen_status='no_oxygen_therapy')),
        ('hospital_oxygen','Antiviral or immunomodulatory treatment: Hospitalised cancer patients with COVID-19, oxygen therapy (WHO 4–7)',dict(setting='hospitalized',oxygen_status='oxygen_therapy',who_scale='WHO 4–7')),
        ('anticoagulation','Anticoagulation: Hospitalised cancer patients with COVID-19',dict(setting='hospitalized'))]
    for name,q,conditions in specs:
        topic='anticoagulation' if name=='anticoagulation' else 'antiviral_or_immunomodulatory_treatment'
        targets=[f['unit_id'] for f in facets if any(t['label']==topic for t in f['topics']) and M.condition_status(f,conditions)=='matched']
        queries.append(dict(query_id='authored_condition_probe:'+name,query=q,
            origin='researcher_authored_source_grounded_probe_not_real_user_query',
            condition_candidates=conditions,candidate_target_unit_ids=targets,
            human_verified=False,gold_complete=False,required_evidence_groups=[],review_status='pending',
            caution='diagnostic source-derived probe; human must confirm all necessary evidence and comparability'))
    return queries


def render_review(output,candidates,bindings,units,facets,overlay,stats):
    h=lambda x:escape(str(x),quote=True)
    by_id={u['unit_id']:u for u in units};by_chunk=defaultdict(list);fs={f['unit_id']:f for f in facets}
    old_by_chunk=defaultdict(list)
    for b in bindings:
        for cid in b['member_chunk_ids']:old_by_chunk[cid].append(b)
    for u in units:
        for cid in u['parent_chunk_ids']:by_chunk[cid].append(u)
    jobs=P.read_rows(A.T0/'prepared_jobs.jsonl');positions={c['candidate_id']:(j['job'],c['position']) for j in jobs if j['kind']=='grouping' for c in j['request']['chunks']}
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Tree04语义建树审计V2</title>',
        '<style>body{font:16px/1.6 system-ui;max-width:1250px;margin:24px auto;padding:0 20px;color:#243447}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #cbd5df;padding:8px;text-align:left;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:12px;max-height:400px;overflow:auto}article{border:1px solid #ccd4dc;margin:20px 0;padding:16px;border-radius:8px}code{overflow-wrap:anywhere}details{margin:10px 0}.warning{padding:12px;background:#fff0cd}.note{color:#566573}a{color:#075da8}</style><body>',
        '<h1>Tree04：原块 → 推荐行 → 主题/条件</h1>',
        '<p class="warning">T0历史结果未改；T1与T0行为相同。T2为真实XML行恢复；此页T3是有限字面规则生成的待审组织，尚未运行新版Qwen，也未证明检索提升。所有医学Gold/人工核验均为空。106条推荐行只是53种不同正文的两个原始出现位置，全部保留。</p>',
        '<table><tr><th>版本</th><th>本页能看到什么</th></tr><tr><td>T0/T1</td><td>旧标题、旧组员、稳定ID绑定；没有自动修正旧标题。</td></tr><tr><td>T2</td><td>每行原文、列含义、跨行继承及XML/Chunk出处。未解读推荐等级。</td></tr><tr><td>T3 CPU候选</td><td>原文明确写出的主题和条件；不同推荐仍独立，同块可关联多个组。Unknown不等于原文一定未报告。</td></tr></table>',
        '<h2>优先看三个例子</h2>']
    wanted=[('group_2',4,'标题错配：鼻咽标题与排除鼻咽的原文'),('group_2',6,'一个块两行：超过7天、儿童<12分别保留'),('group_3',4,'住院且不吸氧：跨行Population继承')]
    for job,p,title in wanted:
        cid=next(cid for cid,v in positions.items() if v==(job,p))
        html.append(f'<p><a href="#chunk-{h(cid)}">{h(job)}位置{p}：{h(title)}</a></p>')
    html.append('<h2>原56块逐项核对</h2>')
    for c in candidates:
        job,pos=positions[c.candidate_id]
        html.extend([f'<article id="chunk-{h(c.candidate_id)}"><h3>{h(job)} / 位置{pos}</h3><code>{h(c.candidate_id)}</code>',
            '<p>旧标题：'+h(' / '.join(b['generated_title'] for b in old_by_chunk[c.candidate_id]))+'</p>',
            '<p>新主题关联数：'+str(len(overlay['chunk_memberships'].get(c.candidate_id,[])))+'；同一原Chunk只存一份。</p>',
            f'<details><summary>完整原Chunk（保留重复表头、注释及全部正文）</summary><pre>{h(c.text)}</pre></details>'])
        for u in by_chunk[c.candidate_id]:
            f=fs.get(u['unit_id'],{})
            html.extend([f'<section><b>{h(u["unit_id"])} · 原表行{h(u.get("row_number","图注"))} · {h(u["extraction_status"])}</b>',
                f'<pre>{h(u["evidence_quote"])}</pre>',
                f'<p>字面主题：{h([t["label"] for t in f.get("topics",[])])}<br>条件：{h({k:v["value"] for k,v in f.get("conditions",{}).items()})}<br>'
                f'Unknown：{h(list(f.get("unknown_conditions",{})))}</p>',
                '<p class="note">以上是原文定位及有限字面匹配，不是人工确认的医学可比性或正确答案。</p>',
                f'<details><summary>列值及跨行继承</summary><pre>{h(json.dumps(u["columns"],ensure_ascii=False,indent=2))}</pre></details>',
                f'<details><summary>精确XML与Chunk出处</summary><pre>{h(json.dumps(u["source_spans"],ensure_ascii=False,indent=2))}</pre></details></section>'])
        html.append('</article>')
    html.append('<h2>新主题/条件组（CPU候选，尚未验收检索收益）</h2>')
    for g in overlay['groups']:
        html.append(f'<details><summary>{h(g["topic"])} · {h(g["conditions"])} · {len(g["member_unit_ids"])}行/{len(g["member_chunk_ids"])}块</summary><pre>{h(json.dumps(g,ensure_ascii=False,indent=2))}</pre></details>')
    html.append('<p>必要的目标证据、条件是否可比以及标签是否完整，请在query_review.jsonl中人工确认；尚未确认前Recall一律NA。</p></body></html>')
    (output/'review_v2.html').write_text('\n'.join(html),encoding='utf-8')


def prepare(output):
    manifest=json.loads((output/'manifest.json').read_text());P.verify(manifest['logical_freeze'])
    if (output/'evidence_units.jsonl').exists():raise FileExistsError('CPU preparation is single-use; use a fresh version')
    candidates=P.T.load_corpus(A.T0/'corpus.jsonl');corpus={c.candidate_id:c for c in candidates}
    bindings=P.read_rows(output/'group_bindings.jsonl')
    for b in bindings:A.validate_binding(b,corpus)
    start=time.monotonic();units,excluded,stats,registry=U.recover(candidates);t2_seconds=time.monotonic()-start
    start=time.monotonic();facets=[G.grounded_literal_facets(u) for u in units if u['kind']=='table_recommendation']
    overlay=G.build_overlay(units,facets,corpus);t3_seconds=time.monotonic()-start
    fs={f['unit_id']:f for f in facets};by_chunk=defaultdict(list)
    for u in units:
        for cid in u['parent_chunk_ids']:by_chunk[cid].append(u)
    mixed=[]
    for cid,us in by_chunk.items():
        values=defaultdict(set)
        for u in us:
            for dim,c in fs.get(u['unit_id'],{}).get('conditions',{}).items():values[dim].add(c['value'])
        differences={k:sorted(v) for k,v in values.items() if len(v)>1}
        if differences:mixed.append(dict(chunk_id=cid,different_explicit_row_conditions=differences))
    noise=[]
    for c in candidates:
        row_chars=sum(len(m.group()) for m in __import__('re').finditer(r'^Row \d+:.*$',c.text,__import__('re').M))
        noise.append(dict(chunk_id=c.candidate_id,total_characters=len(c.text),rendered_body_row_characters=row_chars,
            non_body_fraction=1-row_chars/len(c.text),interpretation='repeated_context_or_caption_or_formatting; not all irrelevant_noise'))
    checks=[]
    for u in units:
        valid=u['kind']=='navigation_caption' or U.is_unit_covered(u,set(corpus)) is True
        checks.append(dict(unit_id=u['unit_id'],status='PASS' if valid else 'UNRESOLVED',
            source_span_count=len(u['source_spans']),parent_chunk_ids=u['parent_chunk_ids'],human_verified=False))
    P.write_rows(output/'evidence_units.jsonl',units);P.write_rows(output/'excluded_structure.jsonl',excluded)
    P.write_rows(output/'t3_literal_facets.jsonl',facets);P.write_json(output/'topic_groups.json',overlay)
    P.write_rows(output/'source_mapping_checks.jsonl',checks)
    P.write_rows(output/'query_review.jsonl',queries_for_review(units,facets))
    P.write_rows(output/'input_diagnostics.jsonl',[dict(record_type='mixed_conditions_in_original_chunk',**r) for r in mixed]
        +[dict(record_type='context_character_share',**r) for r in noise])
    clinical=[u for u in units if u['kind']=='table_recommendation' and u['extraction_status']=='supported']
    batches=[]
    for doc in dict.fromkeys(u['document_id'] for u in clinical):
        rows=[u for u in clinical if u['document_id']==doc]
        for i in range(0,len(rows),8):batches.append(rows[i:i+8])
    # Tokenizer only: local files, no model weights, no network or GPU.
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(P.model_path('qwen3_4b_instruct_2507')),local_files_only=True,trust_remote_code=False)
    jobs=[]
    for n,rows in enumerate(batches,1):
        msgs=G.messages(rows);tokens=len(tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True))
        if tokens>16384:raise ValueError('Prepared T3 input exceeds fixed budget; do not truncate')
        jobs.append(dict(job_id=f'topic_conditions_{n:02d}',unit_ids=[u['unit_id'] for u in rows],messages=msgs,input_tokens=tokens))
    P.write_rows(output/'model_jobs.jsonl',jobs);P.write_json(output/'semantic_output.schema.json',G.output_schema())
    token_counts={c.candidate_id:len(tokenizer.encode(c.text,add_special_tokens=False)) for c in candidates}
    P.write_json(output/'context_token_counts.json',dict(tokenizer='original_Qwen3-4B',counts=token_counts,context_budget=16384))
    with (output/'tree04_semantic_comparison.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        fields=['version','old_group_id','source_document','old_title','original_positions','original_chunk_ids',
            'evidence_unit_count','new_group_ids','mapping_errors','semantic_review','retrieval_status']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for b in bindings:
            us=[u for u in units if set(u['parent_chunk_ids'])&set(b['member_chunk_ids'])]
            new=[g['node_id'] for g in overlay['groups'] if set(g['member_unit_ids'])&{u['unit_id'] for u in us}]
            for version in ('T0','T1','T2','T3_literal_candidate'):
                writer.writerow(dict(version=version,old_group_id=b['group_id'],source_document=b['source_document'],old_title=b['generated_title'],
                    original_positions=json.dumps(b['original_positions']),original_chunk_ids=json.dumps(b['member_chunk_ids']),
                    evidence_unit_count=len(us) if version.startswith(('T2','T3')) else '',
                    new_group_ids=json.dumps(new if version.startswith('T3') else [b['group_id']]),mapping_errors=0,
                    semantic_review=b['review_finding'] if version in ('T0','T1') else 'not_human_verified',
                    retrieval_status='historical_5_query_trace_replay' if version in ('T0','T1') else 'not_run'))
    unknown=Counter(k for f in facets for k in f['unknown_conditions'])
    calls=P.read_rows(A.T0/'model_calls.jsonl');old_status=json.loads((A.T0/'status.json').read_text())
    retrieval=P.read_rows(A.T0/'retrieval_results.jsonl')
    metrics=dict(scope='CPU_replay_and_structure_only; no_new_model_retrieval',
        definitions=dict(original_chunk='frozen full original text/ID; multi-row chunks remain intact',
            evidence_unit='one original XML recommendation row with inherited cells and exact spans; not a human Gold fact',
            recall='matched required human evidence groups / all required groups; alternatives and repeated occurrences count once',
            condition_mismatch='report row mismatch and mixed-Chunk contexts separately; unknown is not a match or mismatch',
            equal_context_budget='ranked unique original chunks; Qwen tokenizer; stop before first over 16384 tokens; no truncation',
            semantic_unknown='not identified by finite rules/model; does not imply not reported in article'),
        structure=dict(**stats,t1_group_mappings=25,mapping_errors=0,original_id_coverage=1.0,
            clinical_row_provenance_coverage=stats['supported_units']/stats['clinical_units'],
            explicit_different_conditions_in_original_chunks=len(mixed),
            t3_literal_groups=len(overlay['groups']),multi_group_chunks=sum(len(gs)>1 for gs in overlay['chunk_memberships'].values()),
            unknown_conditions=dict(unknown),unknown_condition_field_fraction=sum(unknown.values())/(len(facets)*len(G.VALUES)),
            literal_conflicting_condition_groups=0,literal_group_metric_caveat='constructed from exact condition signatures; not independent medical accuracy'),
        semantic=dict(human_verified=0,title_member_accuracy=None,medical_condition_accuracy=None,unsupported_medical_condition_rate=None),
        retrieval={v:dict(recall_at_5=None,recall_at_10=None,recall_at_20=None,condition_mismatch_fraction=None,
            status='historical_trace_replayed_no_Gold' if v in ('T0','T1') else 'not_run_no_Gold',reason='no_complete_human_evidence_labels')
            for v in ('Flat_BGE','T0','T1','T2','T3_literal','T3_Qwen')},
        costs=dict(t0=dict(input_tokens=sum(c['input_tokens'] for c in calls),output_tokens=sum(c['output_tokens'] for c in calls),
            generation_calls=len(calls),generation_seconds=sum(c['elapsed_seconds'] for c in calls),
            gpu_activity_seconds=old_status.get('elapsed_seconds'),mean_retrieval_seconds=sum(r['elapsed_seconds'] for r in retrieval)/len(retrieval),
            qwen_memory=old_status.get('qwen_cost'),retrieval_memory=old_status.get('retrieval_cost')),
            t1_new_model_calls=0,t2_cpu_seconds=t2_seconds,t3_literal_cpu_seconds=t3_seconds,
            new_gpu_calls=0,new_api_calls=0,t3_qwen=dict(status='prepared_not_run',planned_calls=len(jobs),
                prepared_input_tokens=sum(j['input_tokens'] for j in jobs),max_prepared_input_tokens=max(j['input_tokens'] for j in jobs),
                input_limit=16384,context_limit=20480,max_output_tokens_per_call=4096)))
    P.write_json(output/'retrieval_smoke_metrics.json',metrics)
    render_review(output,candidates,bindings,units,facets,overlay,stats)
    decision=f'''# Tree04：当前结论与下一步\n\n| 版本 | 实际完成 | 能说明什么 |\n|---|---|---|\n| T0 | 历史56块、25组及5题检索，已CPU重放 | 技术链通，但19组存在标题/条件问题待处理 |\n| T1 | 25组稳定ID与来源绑定审计 | 未发现映射Bug，因此与T0行为相同，不声称标题已修好 |\n| T2 | 106条原表推荐行（53种正文）＋4图注；56/56块可回溯 | 可以拆开一块里的不同推荐，并恢复104处跨行单元格继承；不能证明医学语义完整 |\n| T3 CPU候选 | {len(overlay['groups'])}个主题/条件组，{sum(len(v)>1 for v in overlay['chunk_memberships'].values())}个原Chunk关联多个组 | 只用原文有限字面规则，未运行新版Qwen，未证明检索收益 |\n\n## 七个决策问题\n\n1. **多少是映射错误？** 本次25组中确认映射错误0；19组为标题/成员语义问题的助手审查记录。{len(mixed)}个原Chunk内存在不同的显式行条件，不能把这个数量与19组相加或视为唯一根因。重复表和大量重复上下文已确认存在，但其造成多少错误仍需受控模型对照。\n2. **T1修好了标题吗？** 没有。CPU没有把模型已写错的标题贴到别处，T1只补防错记录。\n3. **T2够不够？** 已解决本批表格行的机械分离与来源恢复；同块中的>7天和儿童<12不会被组装成一个联合条件。但某一行是否为完整、可比较医学证据仍待审。最终SetR仍读原Chunk，因此同块带来的其他条件内容不会凭空消失。\n4. **T3比T2检索更好吗？** 未知。新检索未运行，人工Evidence Gold为0，Recall与错条件比例均NA；不能拿规则分组更整齐当召回提升。\n5. **能扩库吗？** 暂不建议。这里只覆盖3篇局部图表，既没有全文章节压力结果，也没有可靠检索对照。\n6. **单一优先瓶颈是什么？** 从完整推荐行得到有原文依据的主题/条件关联。先别再改编号或加大输出预算。\n7. **下一步选什么？** 先审核少量目标证据，验证行级单元和条件组织；再做同56块、同BGE、同Top20、同16384-token最终原文预算的检索对照。先不扩库、不接完整SetR QA。\n\n## 三个白话例子\n\n- 检测指南位置6的第8行说发病>7天，第9行说儿童<12：保留两行和两条关联，不能合成“发病>7天的儿童”。\n- 检测指南位置4明确排除鼻咽/唾液：T0标题是鼻咽，属于生成标题错配；T2保留完整问句及推荐，T3字面候选识别“其他呼吸道样本、排除两者”。这不是一次真实Qwen修复结果。\n- 治疗指南住院不吸氧行的Population跨10行：CPU按XML rowspan恢复到每行，同时保留其原始node_path；不能靠上一段标题推测所有患者都吸氧或都不吸氧。\n\n## 标签与GPU关口\n\nquery_review.jsonl包含12条文献真实PICO问题及4条研究者编写的条件探针，后4条不冒充真实用户问题。所有目标行仅是候选，等待人工确认必要证据及完整性。不能把Benchmark选择题答案当行级Gold。\n\n已准备{len(jobs)}次Qwen主题/条件调用（原4B无LoRA、每批≤8行、16K/20K/4K），尚未批准或运行；GPU批准文件为false。不训练、不调用Retriever/API、不重跑T0、不开全库、不修改正式Pipeline。额外BGE编码/重排与检索另行给出明确预算后批准。\n'''
    (output/'decision_report.md').write_text(decision,encoding='utf-8')
    plan=dict(gpu_approved=False,api_approved=False,scope='T3_only_original_106_recommendation_rows_of_fixed_56_chunks',
        manifest_sha256=None,model='qwen3_4b_instruct_2507',revision=manifest['original_configuration']['qwen_revision'],
        lora=None,max_calls=len(jobs),generation_batch_size=1,compute_dtype='bfloat16',attention='sdpa',do_sample=False,
        input_limit=16384,context_limit=20480,max_new_tokens=4096,hard_limit_seconds=1200,
        input_tokens=sum(j['input_tokens'] for j in jobs),max_input_tokens=max(j['input_tokens'] for j in jobs),
        idle_policy='GPU0_or_1;0MiB/0percent/no_processes;twice_30_seconds_apart',
        no_training=True,no_retriever=True,no_embedding_or_reranker=True,no_full_qa=True,automatic_retry=False)
    P.verify(manifest['logical_freeze'])
    files=[P.record(p) for p in sorted(output.iterdir()) if p.is_file() and p.name not in {'cpu_preparation_manifest.json','gpu_approval.json'}]
    code=[P.record(p) for p in sorted(HERE.glob('*.py'))]
    P.write_json(output/'cpu_preparation_manifest.json',dict(source_manifest=P.record(output/'manifest.json'),
        files=files,code=code,logical_freeze=manifest['logical_freeze'],stats=stats,planned_calls=len(jobs),gpu_used=False,new_api_calls=0))
    plan['manifest_sha256']=P.fingerprint(output/'cpu_preparation_manifest.json')['sha256']
    P.write_json(output/'gpu_approval.json',plan)
    P.verify(manifest['logical_freeze'])
    print(f'CPU T2/T3: {len(units)} units, {len(overlay["groups"])} literal groups, {len(mixed)} original chunks with different explicit conditions; {len(jobs)} Qwen calls PREPARED NOT RUN')
    print('Token preflight:',[j['input_tokens'] for j in jobs]);return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();prepare(args.output.resolve())
