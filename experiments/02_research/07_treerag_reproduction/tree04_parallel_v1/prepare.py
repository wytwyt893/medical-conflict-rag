#!/usr/bin/env python3
"""CPU preparation of independent T2 retrieval and single-row T3-Lite branches."""
from __future__ import annotations
import argparse
from datetime import datetime
from html import escape
from importlib import import_module,util
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.'
C=import_module(B+'common');RA=import_module(B+'route_a');RB=import_module(B+'route_b')
HERE=Path(__file__).parent


def prepare(output):
    preparation_started=time.monotonic()
    protected=C.freeze();candidates,units,queries=C.inputs();public=C.public_queries(queries)
    started=time.monotonic();structure=RA.build(candidates,units);build_seconds=time.monotonic()-started
    groups=structure['groups'];lookup={u['unit_id']:u for u in units};by_chunk={c.candidate_id:c for c in candidates}
    from transformers import AutoTokenizer
    qtok=AutoTokenizer.from_pretrained(C.P.model_path('qwen3_4b_instruct_2507'),local_files_only=True,trust_remote_code=False)
    btok=AutoTokenizer.from_pretrained(C.P.model_path('bge_m3'),local_files_only=True,trust_remote_code=False)
    qcount={c.candidate_id:len(qtok.encode(c.text,add_special_tokens=False)) for c in candidates}
    btexts=[c.text for c in candidates]+[g['embedding_text'] for g in groups]+[q['query'] for q in public]
    bcounts=[len(btok.encode(s,add_special_tokens=True)) for s in btexts]
    if max(bcounts)>8192:raise ValueError('BGE text exceeds8192; no truncation')
    output.mkdir(parents=True,exist_ok=False);a=output/'route_a_t2_only';b=output/'route_b_t3_lite';a.mkdir();b.mkdir()
    C.write_new_json(output/'shared_freeze_manifest.json',dict(protected_files=protected,
        code_git_sha_at_preparation=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        note='Working files may differ from HEAD; per-branch source hashes are the actual code identity',
        prepared_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),raw_corpus_chunks=56,clinical_units=106,
        GPU_calls=0,API_calls=0,model_weights_loaded=False))
    for name,rows in [('hierarchy_nodes.jsonl',structure['nodes']),('hierarchy_edges.jsonl',structure['edges']),
        ('row_index_inputs.jsonl',groups),('unit_chunk_mapping.jsonl',structure['unit_mapping']),('queries.jsonl',public)]:C.P.write_rows(a/name,rows)
    # Annotation file is intentionally separate; no target IDs/conditions in embedding requests.
    C.P.write_rows(a/'annotation_pending.jsonl',[dict(q,required_chunk_groups=[],unit_condition_labels={},
        unit_condition_judgments={},condition_labels_human_verified=False,query_conditions={},annotation_status='pending') for q in queries])
    C.write_new_json(a/'token_counts.json',dict(tokenizer='original Qwen3-4B tokenizer; original text only',counts=qcount,unit='sum token count of full Chunk text excluding serialization overhead'))
    C.P.write_rows(a/'historical_t0_reference.jsonl',[{k:r[k] for k in ('question_id','query','hits','trace','elapsed_seconds')} for r in C.P.read_rows(C.A.T0/'retrieval_results.jsonl')])
    C.P.write_rows(a/'candidate_results.jsonl',[dict(query_id=q['query_id'],kind=q['kind'],method=method,
        status='not_run_waiting_for_GPU',recall_at_5=None,recall_at_10=None,recall_at_20=None,
        condition_match_rate=None,condition_mismatch_rate=None) for q in public for method in ('flat_bge','t0_frozen_title_control','t2_rows')])
    RA.review_page(a/'candidate_comparison.html',public,queries,units)
    aplan=dict(gpu_approved=False,API_approved=False,branch='A',models=[dict(asset='bge_m3',revision='5617a9f61b028005a4858fdac845db406aefb181')],
        model='bge_m3',revision='5617a9f61b028005a4858fdac845db406aefb181',qwen_generation_calls=0,
        flat_chunks=56,clinical_units=106,navigation_fallback_units=4,row_vector_groups=len(groups),query_count=16,
        published_PICO=12,authored_probes=4,new_encoding_texts=len(btexts),encoding_batch_size=8,
        max_length=8192,max_actual_input_tokens=max(bcounts),input_tokens_total=sum(bcounts),
        compute_dtype='bfloat16',pooling='CLS',normalization='L2',score='dot product',
        final_top_k=20,final_token_budgets=[4096,16384],unit_rank_k=[5,10,20],
        final_token_measure='exact Qwen tokenizer count of original Chunk texts joined with two newlines; strict ranked prefix',
        mapping_policy='all scored row groups -> max row score per original Chunk; ties original corpus order; ranked prefix stop at budget',
        cached_T0_vectors=str((C.A.T0/'dense_index').relative_to(ROOT)),
        T0_control='same16 queries against frozen old title vectors; no fresh Qwen intent/expansion/reranker; not full historical T0 reproduction',
        reranker=False,gpu_count=1,gpu_selection='GPU0 or1;0MiB/0%/no processes twice30s',
        estimated_minutes=[2,5],hard_limit_seconds=600,estimated_peak_memory_gib=[2,6],
        automatic_retry=False,automatic_next_stage=False,random_setting='no sampling;stable original-order ties',
        random_seed=None,deterministic_algorithms_enforced=False,
        retrieval_metrics='Gold metrics NA until complete human labels; no source proxy presented as Gold',
        note='CPU exact structural build done; no real new embedding or retrieval performed')
    C.write_new_json(a/'structural_stats.json',dict(clinical_units=106,navigation_units=4,index_groups=len(groups),
        hierarchy_nodes=len(structure['nodes']),hierarchy_edges=len(structure['edges']),
        mapped_original_chunks=len({cid for g in groups for cid in g['parent_chunk_ids']}),
        groups_to_original_units=sum(len(g['alias_unit_ids']) for g in groups),source_fragments_checked=structure['source_fragments_checked'],
        cpu_build_seconds=build_seconds,estimated_float32_vector_payload_bytes=(56+len(groups)+16)*1024*4,
        estimated_index_vector_payload_bytes=(56+len(groups))*1024*4,
        estimated_query_vector_payload_bytes=16*1024*4,
        index_metadata_bytes=sum((a/f).stat().st_size for f in ['hierarchy_nodes.jsonl','hierarchy_edges.jsonl','row_index_inputs.jsonl','unit_chunk_mapping.jsonl']),
        metadata_file_bytes=sum(p.stat().st_size for p in a.iterdir() if p.is_file()),new_model_encodings=0))
    (a/'retrieval_comparison.md').write_text(f'''# A：T2-only CPU准备与检索对照

106条推荐行＋4个图注原文回退，恢复56/56原Chunk；同来源同编码原文精确去重后{len(groups)}个向量组，所有110个Unit身份仍在映射中。Document→有原文锚点的章节/表格→行，未编造章节或新医学标题。

| 对照 | 编码/排序 | 当前状态 |
|---|---|---|
| Flat BGE | 原56Chunk正文 | 新编码尚未运行 |
| 冻结T0标题控制版 | 复用旧56条标题增强向量，同16个新Query | 新Query编码尚未运行；不含完整旧意图/重排，不冒称完整T0 |
| T2-only | 推荐行＋真实表头/栏目/表格标题；最大行分数映射原Chunk | 新编码尚未运行 |
| 历史完整T0 | 原5个选择题、旧扩展/前级重排 | 已保存为独立历史参照；不能与新16题直接算提升 |

三种控制对照共享最终≤20原Chunk，按相同4096和16384个原文Token分别截取排名前缀；不截断Chunk，不跳过超预算项偷补后面的短块。行级Top5/10/20单列，映射后按原Chunk ID去重，重复来源身份保留。实际文字Token和上下文混合条件分别记录。

没有人工Gold：目标证据Recall、正确条件命中率和错条件比例均NA。`annotation_pending.jsonl`提供16题空白审核位；原来源提示未当Gold。12条原文PICO存在与索引原文自匹配，4个人工条件探针另列，不能当独立临床泛化成绩。

指标口径：原生行Recall@k为前k个精确去重向量组命中的人工必需证据组数/全部必需组数；等价原位置只计一次。最终原文Evidence覆盖率要求某个替代Unit的全部必要原文/继承上下文Span都在前k个Chunk的并集中，单篇命中或半条行不算完整覆盖。Chunk Recall需独立的人工可接受Chunk组，不能由PMID代替。条件指标仅用人工确认的query/Unit标签或人工兼容判断；匹配率/不匹配率分母为已知可比较单位，unknown另计。WHO区间部分重叠默认unknown，不制造冲突。原生行指标和映射后Chunk上下文指标分开，后者包含带回的其他表格行。

本首版层级用于原文上下文和反向映射，没有另做沿树语义扩展；若有收益，应先归因检索粒度/原生标题变化，不能直接归因树遍历。最终原文Token用原Qwen tokenizer对完整Chunk以双换行拼接后精确计数，不含未来QA的消息包装。

结构构建CPU耗时{build_seconds:.3f}秒；拟编码{len(btexts)}段，BGE最长{max(bcounts)}token；原始向量payload预计{(56+len(groups)+16)*4096:,}字节，实际文件大小/构建与检索耗时等真实运行后记录。

[逐题候选审查页](candidate_comparison.html)现展示原文来源提示及三路待运行状态；未伪造BGE结果。现只证明结构映射可用，尚不能判断提高召回；暂不建议接SetR，先批准该分支编码/检索并审核目标证据。
''')
    # Four rows actually attempted in V2, not the four cancelled rows.
    selected=['eu:1c8b4621d8d8ac78ce34c1de','eu:4b4143ad13c5b2e50907d63a',
        'eu:d3f506c86e4987f1ad32225e','eu:493d8fa8d25ce59f758715f4']
    registry=C.U.SpanRegistry(candidates);span_lookup={uid:C.source_context(lookup[uid],registry,by_chunk) for uid in selected}
    jobs=[]
    for i,uid in enumerate(selected,1):
        spans=span_lookup[uid];msgs=RB.messages(lookup[uid],spans)
        count=len(qtok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True))
        if count>8192:raise ValueError('Single-row prompt exceeds budget')
        jobs.append(dict(job_id=f'single_unit_{i:02}',unit_id=uid,messages=msgs,input_tokens=count,
            schema=RB.schema(lookup[uid],spans),input_limit=8192,context_limit=10240,max_new_tokens=512))
    C.P.write_rows(b/'model_jobs.jsonl',jobs)
    C.P.write_rows(b/'unit_sources.jsonl',[dict(unit_id=uid,unit=lookup[uid],spans=span_lookup[uid]) for uid in selected])
    legacy=RB.legacy_replay(C.P.read_rows(C.V2/'qwen_smoke_01/model_calls.jsonl'),selected,lookup,span_lookup)
    C.P.write_rows(b/'historical_regression.jsonl',legacy)
    C.P.write_rows(b/'evaluation_pending.jsonl',[dict(unit_id=uid,status='new_single_row_not_run',JSON_valid=None,
        schema_valid=None,source_valid=None,unsupported_condition_count=None,important_omission_rate=None,
        WHO_and_performance_discrimination=None,comparison_to_old_double_row=None,human_verified=False) for uid in selected])
    packages={name:util.find_spec(name) is not None for name in ['xgrammar','outlines','lmformatenforcer','guidance','jsonschema']}
    C.write_new_json(b/'structured_generation_audit.json',dict(installed_packages=packages,constrained_decoding_enabled=False,
        backend_source=C.P.record(ROOT/'src/medical_conflict_rag/generation.py'),
        finding='Current TransformersChatBackend has no JSON-schema-to-token constraint adapter. Optional prefix_allowed_tokens_fn exists at Transformers level but is not a schema decoder by itself. No new installation or inference attempted.'))
    bplan=dict(gpu_approved=False,API_approved=False,branch='B',models=[dict(asset='qwen3_4b_instruct_2507',revision='cdbee75f17c01a7cc42f958dc650907174af0554')],
        model='qwen3_4b_instruct_2507',revision='cdbee75f17c01a7cc42f958dc650907174af0554',lora=None,
        unit_ids=selected,max_calls=4,units_per_call=1,generation_batch_size=1,
        input_limit=8192,context_limit=10240,max_new_tokens=512,total_output_limit=2048,
        actual_input_tokens=[j['input_tokens'] for j in jobs],input_tokens_total=sum(j['input_tokens'] for j in jobs),
        compute_dtype='bfloat16',attention='sdpa',do_sample=False,
        gpu_count=1,gpu_selection='GPU0 or1;0MiB/0%/no processes twice30s',
        hard_limit_seconds=600,per_call_limit_seconds=120,estimated_minutes=[3,6],estimated_peak_memory_gib=[8,11],
        automatic_retry=False,automatic_next_stage=False,random_setting='greedy; no sampling or checkpoint selection',
        random_seed=None,deterministic_algorithms_enforced=False,
        structured_decoding=False,scope='only four single rows; no BGE/Retriever/QA/API/8B or training',
        quality='Format/source gates and lexical omission diagnostics separate from human medical accuracy; no Gold yet')
    cards=[]
    for j in jobs:
        uid=j['unit_id'];spans=span_lookup[uid]
        cards.append('<section id="'+uid+'"><h2>'+uid+'</h2><p>新单行生成尚未执行；请核对主题和明确条件。字段未输出表示未观察到，不能解释为临床不适用。</p><pre>'+escape(json.dumps(spans,ensure_ascii=False,indent=2))+'</pre><details><summary>完整单行Prompt及Schema（不含旧错误/期望标签）</summary><pre>'+escape(json.dumps(j,ensure_ascii=False,indent=2))+'</pre></details></section>')
    (b/'sample_review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T3-Lite单行审核</title><style>body{font:16px/1.6 sans-serif;margin:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:12px}section{border-top:2px solid #567}</style><h1>4条原文：单行语义任务，待GPU批准</h1><p>没有人工Gold。WHO ordinal patient state与WHO/ECOG performance status分开；注意原文没写的年龄、病程、症状不能靠常识补上。</p>'+''.join(cards)+'</html>')
    (b/'protocol_and_regression.md').write_text(f'''# B：T3-Lite单行协议与CPU回归

仅选择V2实际尝试过的4条：Any patient、未感染WHO0、门诊WHO1–2、住院不吸氧WHO3。每个Prompt只有本行原文和合法继承标题/列名/表格标题。旧错误记录、参考答案与人工期望标签未进入输入。

| 项目 | 新协议 |
|---|---|
| 输出 | unit_id、topics、observed_conditions；没有全部unknown字段清单 |
| 无证据 | 不生成该条件；CPU记为本次未观察到，不推断不适用 |
| 条件 | field/value/单个短ref；Schema用字段对应枚举约束，CPU逐字支持与scope另验 |
| 量表 | who_ordinal_scale须有原文量表身份；performance_status须明确体能状态措辞 |
| 验收 | JSON、Schema、ID/引用、原文支持、遗漏候选分开；全部human_verified=false |
| 生成约束 | 本地可选约束库均未安装，当前后端无Schema解码器；使用严格生成后校验，没有伪称启用约束解码 |

历史V2回归：首批错误JSON仍拒绝修复；第二批两个旧行逐字段保持无据值、空引用和歧义引用，转换仅为离线诊断，不计为新单行接收结果。新Prompt尚未生成，不能说单行比双行更可靠。遗漏只列有限字面候选，不当医学Gold。

新旧同时改变输入行数、稀疏协议与合法标题上下文；即使新输出改善，也只能先说明最小任务可完成，不能把收益单独归因于单行。4条真实原文没有明确WHO/ECOG体能状态表达，该项仅用模拟CPU例子检查，不冒充真实模型已验证。

字段表仍是有限集合：没有自由Population字段，感染状态沿用旧定义只含uninfected，不能完整表示癌症患者/明确COVID-19等全部条件。这些原文仍完整保留；缺少可表达字段属于协议覆盖限制，不能记为模型医学漏检。当前只验证已有字段的有据输出；字面遗漏候选不是完整的临床必要条件集合。

拟4次原Qwen4B/无LoRA生成，每次仅1行；输入8K、上下文10K、输出512，总输出≤2048，与旧V2每行512预算相同；实际输入{[j['input_tokens'] for j in jobs]}token。单A100，batch1/BF16/SDPA/greedy；活动≤10分钟、单次≤120秒，预计3—6分钟，显存粗估8—11GiB待实测。普通格式/字段错误留存；截断/超时/OOM/设备/身份/I/O关键错误停止，不自动重试/改Prompt。

[四行原文与完整Prompt审核](sample_review.html)。协议/引用可由CPU测试，但语义可靠性待新GPU与人工核对；当前暂不能建议将标签接入A的索引。该分支GPU批准为false，可与A独立批准/停止。
''')
    common_code=[Path(C.__file__),Path(__file__),ROOT/'scripts/watch_gpu.py',
        ROOT/'src/medical_conflict_rag/retrieval.py',ROOT/'src/medical_conflict_rag/generation.py',
        ROOT/'tests/research/test_tree_parallel_routes.py']
    C.register_branch(a,output/'shared_freeze_manifest.json',list(a.iterdir()),common_code+[Path(RA.__file__),HERE/'run_a.py'],aplan)
    C.register_branch(b,output/'shared_freeze_manifest.json',list(b.iterdir()),common_code+[Path(RB.__file__),HERE/'run_b.py',HERE/'review_b.py'],bplan)
    C.P.verify(protected)
    report=f'''# Tree04两条独立路线：CPU准备结果

| 路线 | 本轮完成 | 尚未证明 | 新GPU预算（尚未批准） |
|---|---|---|---|
| A T2-only | 106行＋4原文回退、{len(groups)}个精确去重向量输入、层级与56Chunk映射、16查询/原文候选审核、Gold指标接口和统一Token预算 | 未做新BGE编码，不能判断正确证据召回提高 | BGE-M3编码{len(btexts)}段，单空闲A100、batch8/8192/BF16；预计2—5分钟、硬限10分钟 |
| B T3-Lite | 4个固定失败Unit的独立单行Prompt/Schema、原文门控、旧失败回归、审核页 | 真实单行可靠性未知，与旧双行比较待同Unit新输出 | 原Qwen4B无LoRA、4次batch1/greedy/BF16/SDPA，8K/10K/512，预计3—6分钟、活动硬限10分钟/单次120秒 |

A不使用B的语义标签，B不依赖A成功。两条批准文件均false，不自动运行GPU或API。

A主对照是Flat BGE、冻结旧标题控制、T2行级，共用16查询、最终≤20个原Chunk和4096/16384原文Token前缀预算。旧完整T0只有不同的5题，单独保存；不假装同协议完整复现。12条文献PICO与4条编写条件探针分列；前者存在索引内原句自匹配。目标证据未人工确认，所有正式Recall/医疗条件指标NA。

B删去旧全字段unknown清单，允许空数组；未提取与不适用分开。硬Schema约束解码当前环境不可直接复用，保留后验校验。只有A的检索价值获验证、B的标签有原文支持且通过人工核查后，才讨论组合；当前不能下结论A/B已有效，也不应据两个待运行准备包判TreeRAG无收益。若后续仍无收益可冻结树检索，保留T2行级来源供Evidence State/Conflict复用。

[A检索与结构报告](route_a_t2_only/retrieval_comparison.md) · [A逐题审查](route_a_t2_only/candidate_comparison.html) · [B协议与回归](route_b_t3_lite/protocol_and_regression.md) · [B四行审核](route_b_t3_lite/sample_review.html)
'''
    (output/'parallel_readiness.md').write_text(report)
    import resource
    C.write_new_json(output/'cpu_resource_cost.json',dict(preparation_seconds=time.monotonic()-preparation_started,
        max_process_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,API_calls=0,model_weights_loaded=False,tokenizers_loaded=['BGE-M3','Qwen3-4B']))
    return dict(output=str(output),history_files=len(protected),row_groups=len(groups),A_plan=aplan,B_plan=bplan)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=C.DEFAULT)
    args=ap.parse_args();print(json.dumps(prepare(args.output.resolve()),ensure_ascii=False,indent=2))
