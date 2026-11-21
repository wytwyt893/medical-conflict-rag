#!/usr/bin/env python3
"""Tree04 read-only replay. No model loading and no changes to the frozen pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib import import_module
import json
import inspect
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
P = import_module('experiments.02_research.07_treerag_reproduction.pilot')
A = import_module('experiments.02_research.07_treerag_reproduction.content_audit')
D = import_module('medical_conflict_rag.retrieval')
from medical_conflict_rag.contracts import IdentityError, RawOutput, RetrievalHit

HERE = Path(__file__).resolve().parent
T0 = ROOT/'artifacts/runs/02_research/07_treerag_reproduction/small_library_20261120_04'
OLD_AUDIT = T0.parent/'content_audit_20261120_01'
DEFAULT_OUTPUT = T0.parent/'tree04_semantic_audit_v1_20261120_01'


def make_binding(job, title, member_ids, node_id):
    inputs = job['request']['chunks']
    row = dict(group_id=node_id, job_id=job['job'], generated_title=title,
        generation_request_sha256=P.T.digest(job['request']),
        title_source_chunk_ids=[c['candidate_id'] for c in inputs],
        title_support_chunk_ids=None, # The model did not emit evidence anchors.
        member_chunk_ids=list(member_ids),
        original_positions=[c['position'] for c in inputs if c['candidate_id'] in member_ids],
        source_document=job['request']['source_key'][0], source_key=job['request']['source_key'],
        input_binding=[dict(position=c['position'],chunk_id=c['candidate_id'],text_sha256=P.T.digest(c['text'])) for c in inputs],
        title_generation_scope='whole_supplied_section_not_a_separate_member_only_call',
        semantic_status='needs_review_not_automatically_verified')
    row['binding_sha256'] = P.T.digest(row)
    return row


def validate_binding(row, candidates):
    """T1 detects changed membership/order/title, without pretending to validate semantics."""
    copied = {k:v for k,v in row.items() if k!='binding_sha256'}
    if P.T.digest(copied)!=row['binding_sha256']:
        raise IdentityError('Title/member binding changed; no reuse after merge/reordering')
    ids=row['title_source_chunk_ids']; members=row['member_chunk_ids']
    if len(set(ids))!=len(ids) or len(set(members))!=len(members) or not members or not set(members)<=set(ids):
        raise IdentityError('Missing, duplicate or unknown stable Chunk ID')
    positions=[]
    for b in row['input_binding']:
        c=candidates.get(b['chunk_id'])
        if c is None or c.source.document_id!=row['source_document'] or list(P.T.source_key(c))!=row['source_key']:
            raise IdentityError('Cross-source/version/missing input binding')
        if P.T.digest(c.text)!=b['text_sha256']:
            raise IdentityError('Input text identity changed')
        if b['chunk_id'] in members:positions.append(b['position'])
    if [b['chunk_id'] for b in row['input_binding']]!=ids or positions!=row['original_positions']:
        raise IdentityError('Position/stable ID association changed')
    if [b['position'] for b in row['input_binding']]!=list(range(1,len(ids)+1)):
        raise IdentityError('Noncanonical original positions')
    expected_node='tree:generated:'+P.T.digest([row['generation_request_sha256'],
        dict(title=row['generated_title'],positions=row['original_positions'])])[:24]
    if row['group_id']!=expected_node:
        raise IdentityError('Title/members changed while reusing an old generated node ID')
    return True


def replay(output):
    if not output.is_relative_to(T0.parent) or output.exists():
        raise FileExistsError('Use a new independent audit directory')
    old = json.loads((OLD_AUDIT/'manifest.json').read_text())
    protected = old['source_files']+old['original_bioc_files']+[old['review_file'],P.record(OLD_AUDIT/'manifest.json')]
    P.verify(protected)
    original = json.loads((T0/'manifest.json').read_text())
    candidates=P.T.load_corpus(T0/'corpus.jsonl');corpus={c.candidate_id:c for c in candidates}
    native=P.T.TreeIndex(candidates,P.read_rows(T0/'nodes.jsonl'))
    stored=P.T.TreeIndex(candidates,P.read_rows(T0/'grouped_nodes.jsonl'))
    jobs={j['job']:j for j in P.read_rows(T0/'prepared_jobs.jsonl') if j['kind']=='grouping'}
    calls={c['role']:c for c in P.read_rows(T0/'model_calls.jsonl')}
    events={e['job']:e for e in P.read_rows(T0/'events.jsonl') if e.get('grouping_protocol')=='boundaries_v1'}
    reviews=P.read_rows(OLD_AUDIT/'content_review.jsonl')
    reviewed={(r['job'],r['group_number']):r for r in reviews if r['record_type']=='group_review'}
    checks=[];bindings=[];tree=native
    for jid,job in jobs.items():
        call=calls[jid]
        if call['messages']!=job['messages'] or json.loads(call['messages'][1]['content'])['chunks']!=job['request']['chunks']:
            raise IdentityError('Actual model input differs from the prepared stable IDs/text/order')
        if job['messages']!=P.T.boundary_grouping_messages(job['request']):
            raise IdentityError('Current replay Prompt differs from frozen Prompt')
        raw=P.strict_json(RawOutput(**call['raw'])); positions=P.T.boundary_groups_to_positions(job['request'],raw)
        if raw!=events[jid]['model_grouping_output'] or positions!=events[jid]['cpu_grouping_positions']:
            raise IdentityError('Generated boundary/title differs from saved event')
        tree=tree.grouped(job['request'],positions)
        for number,g in enumerate(positions['groups'],1):
            ids=[job['request']['chunks'][p-1]['candidate_id'] for p in g['positions']]
            node_id='tree:generated:'+P.T.digest([P.T.digest(job['request']),g])[:24]
            node=stored.nodes[node_id]
            if node['title']!=g['title'] or stored.leaf_descendants(node_id)!=ids:
                raise IdentityError('Generated group title/membership differs from stored tree')
            b=make_binding(job,g['title'],ids,node_id);validate_binding(b,corpus)
            review=reviewed[jid,number]
            b.update(source_rows=review['chunk_sources'],review_finding=review['finding'],review_note=review['note'],
                model_call_id=call['call'],raw_call_file=str((T0/'model_calls.jsonl').relative_to(ROOT)),
                actual_prompt_sha256=call['prompt_sha256'])
            # Added audit fields are covered too; keep the binding self-contained.
            b['binding_sha256']=P.T.digest({k:v for k,v in b.items() if k!='binding_sha256'})
            validate_binding(b,corpus);bindings.append(b)
        checks.append(dict(check='raw_prompt_boundary_membership_roundtrip',job_id=jid,status='PASS'))
    if list(tree.nodes.values())!=list(stored.nodes.values()):
        raise IdentityError('Replayed tree differs from stored grouped_nodes')
    idx=json.loads((T0/'dense_index/manifest.json').read_text())
    if idx['candidate_ids']!=list(tree.candidates) or idx['corpus_sha256']!=D._items_identity(P.index_items(tree)):
        raise IdentityError('BGE row/augmented text identity differs')
    # Saved scores can verify wiring/sorting, not reproduce fresh model scores.
    for row in P.read_rows(T0/'retrieval_results.jsonl'):
        trace=row['trace'];rr_scores=[(s['candidate_id'],s['score']) for s in trace['rerank_scores']]
        class Seeds:
            def retrieve(self,q,t):
                return tuple(RetrievalHit(corpus[s['candidate_id']],s['rank'],s['score']) for s in trace['seeds'])
        rr=P.R.TreeRetriever(tree,Seeds(),lambda _:trace['tree_expansion']['intent'],lambda q,c:rr_scores,
            max_expanded=56,final_top_k=20)
        hits=rr.retrieve(row['query'],1)
        # JSON persisted tuples (e.g. section_path) as arrays; compare canonical JSON values.
        if P.T.digest([asdict(h) for h in hits])!=P.T.digest(row['hits']) or P.T.digest(rr.last_trace)!=P.T.digest(trace):
            raise IdentityError('Saved expansion/reranking wiring differs')
        if P.build_setr_messages(row['query'],tuple(h.candidate for h in hits))!=row['setr_messages']:
            raise IdentityError('SetR message preparation differs')
    with tarfile.open(T0/'source_snapshot.tar.gz') as tar:
        snapshot_files=[dict(path=m.name,bytes=m.size) for m in tar.getmembers() if m.isfile()]
        for relative in ('pilot.py','tree_index.py','retrieve.py'):
            name='experiments/02_research/07_treerag_reproduction/'+relative
            if tar.extractfile(name).read()!=(ROOT/name).read_bytes():
                raise IdentityError('Historical Tree source differs; do not replay using changed code')
    body_counts=Counter(c.text for c in candidates)
    cases=[
        ('dedup_index_shift','RULED_OUT','Tree04 has no text dedup before grouping; all 56 stable IDs and their original positions match actual prompts, events, nodes and BGE row identity.'),
        ('positional_binding_after_reorder','RULED_OUT','Model end_position explicitly denotes a 1-based input position; CPU expansion resolves the frozen request IDs. Replaying all 25 groups reproduces the stored tree exactly.'),
        ('title_list_member_list_count_mismatch','RULED_OUT','Each title and end_position are in the same output object; 25 objects remain 25 generated nodes, without a separate topic list join.'),
        ('post_generation_boundary_or_merge_bug','RULED_OUT','Raw output → event → generated node → augmented index input → 5 saved retrieval traces roundtrip. No post-generation regrouping/reordering was found.'),
        ('unsupported_titles_and_mixed_conditions','CONFIRMED','14 local title condition mismatches, 1 broad title, 1 narrow title and 3 mixed-condition groups are visible in saved model outputs and source comparisons; these are assistant reviews, not human Gold.'),
        ('repeated_source_tables','CONFIRMED','3 pairs of same-source, same-table-ID, identical-XML passages yield 56 original positions but 30 distinct bodies. No original positions were removed.'),
        ('repeated_headers_notes_as_noise','SUSPECTED','Full table headers/captions/notes recur in prompts. Their character share is measured later; an isolated generation ablation is required to establish an effect.'),
        ('duplicate_content_weight_caused_error','SUSPECTED','The model sees repeated content; 21/26 same-body pairs have different generated titles. The magnitude or direction of its causal effect is not measured.'),
        ('model_internal_alignment_or_medical_reasoning_cause','UNKNOWN','Trace shows where the wrong title/boundary was emitted, but not whether topic-list imitation, ordinal confusion, attention, or medical understanding caused it.'),
        ('title_evidence_support_ids','UNKNOWN','The model returned no title-support anchors. Every title saw the whole section, not only its assigned members; do not invent support Chunk IDs.'),
    ]
    code_evidence=[dict(path=str(Path(inspect.getsourcefile(f)).relative_to(ROOT)),function=f.__qualname__,
        line=inspect.getsourcelines(f)[1]) for f in (P.fixed_library,P.apply_grouping,P.T.boundary_groups_to_positions,
            P.T.TreeIndex.grouped,P.T.TreeIndex.index_text,P.R.TreeRetriever.retrieve)]
    roots=[dict(issue=i,status=s,evidence=e,code_evidence=code_evidence,
        trace_files=[str((T0/name).relative_to(ROOT)) for name in ('prepared_jobs.jsonl','model_calls.jsonl','events.jsonl','grouped_nodes.jsonl','dense_index/manifest.json','retrieval_results.jsonl')]) for i,s,e in cases]
    P.verify(protected)
    output.mkdir(parents=True,exist_ok=False)
    P.write_rows(output/'group_bindings.jsonl',bindings)
    P.write_rows(output/'root_cause_findings.jsonl',roots)
    manifest=dict(version='tree04_semantic_audit_v1',t0_run=str(T0.relative_to(ROOT)),logical_freeze=protected,
        snapshot_policy='logical_sha256_freeze; existing_source_snapshot_reused; no_large_physical_copy',
        t0_bytes=sum(r['bytes'] for r in old['source_files']),existing_code_snapshot=P.record(T0/'source_snapshot.tar.gz'),
        source_snapshot_inventory=snapshot_files,historical_git_sha=None,
        historical_git_sha_reason='not recorded in T0 manifest; current HEAD is not substituted',
        current_audit_git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        random_seed=None,seed_status='not explicitly recorded; do_sample=false greedy confirmed in all 8 calls',
        original_configuration=original['configuration'],cpu_replayed_groups=len(bindings),mapping_errors=0,
        t1_behavior='identical_to_T0; stable_binding_audit_only; no_confirmed_mapping_bug_to_repair',
        title_source_scope='all original input chunks in each section; semantic support IDs unknown',
        original_positions=len(candidates),distinct_texts=len(body_counts),raw_calls=P.record(T0/'model_calls.jsonl'),
        original_weights_loaded=False,new_model_calls=0,new_api_calls=0,gpu_used=False,
        checks=checks,code=[P.record(Path(__file__))])
    P.write_json(output/'manifest.json',manifest)
    report='''# Tree04 根因与最小修复审计\n\n本次先重放历史输出，不运行模型。T0的56块、25组、原始响应、树节点、BGE输入身份和5条检索Trace全部对应，发现的工程映射错误为 **0**。这只排除了本次已检查路径的错位，不等于模型语义正确。\n\n| 问题 | 状态 | 证据与边界 |\n|---|---|---|\n'''
    descriptions={
        'dedup_index_shift':('去重后编号错位','已排除：实际Prompt、事件、树和BGE行身份都保留56个原ID，没有按正文去重后重排。'),
        'positional_binding_after_reorder':('列表顺序导致绑定错位','已排除：模型明确返回原输入位置，CPU按被冻结的请求映射稳定ID；25组重放一致。'),
        'title_list_member_list_count_mismatch':('标题与成员数量/列表错配','已排除：标题和结束位置来自同一个输出对象，没有把另一份主题列表按下标拼上去。'),
        'post_generation_boundary_or_merge_bug':('落盘时改了边界或合并节点','已排除：原始响应→事件→树→编码文本→5条检索Trace能完整对应。'),
        'unsupported_titles_and_mixed_conditions':('模型输出已含标题/条件问题','已确认可见问题：14组条件错配、1宽、1窄、3混组；是助手原文对照，不是医学Gold。'),
        'repeated_source_tables':('原文重复表格','已确认：3张表在同一原BioC文件中重复记录；56个位置只有30种正文，原位置全部保留。'),
        'repeated_headers_notes_as_noise':('重复表头和注释的影响','怀疑：它们确实重复出现在Prompt里，但未做单因素生成对照，不能说已证明是原因。'),
        'duplicate_content_weight_caused_error':('重复正文是否改变分组权重','怀疑：26对同正文中21对标题不同；未测量重复输入究竟影响了多少错误。'),
        'model_internal_alignment_or_medical_reasoning_cause':('模型内部为何错配','未知：输出能定位问题出现在哪一步，无法区分模仿主题顺序、注意力或医学理解等内部原因。'),
        'title_evidence_support_ids':('标题究竟依据哪几块生成','未知：旧模型未给支持句；标题看到了整组输入，不能把分配成员当成已确认支持来源。'),
    }
    report+=''.join(f'| {descriptions[r["issue"]][0]} | {r["status"]} | {descriptions[r["issue"]][1]} |\n' for r in roots)
    report+='\n实际源码位置：\n\n'+''.join(f'- `{c["path"]}:{c["line"]}` — `{c["function"]}`。\n' for c in code_evidence)
    report+=f'\n旧T0文件合计{manifest["t0_bytes"]:,}字节；本轮不做物理复制，模型文件不在复制范围。\n'
    report+='''\n## T1做什么\n\n不假造一次“修复提升”：T1仅增加稳定ID绑定、成员/标题Hash和完整性审计，实际树与T0一致。`group_bindings.jsonl`记录全部25组的标题、实际生成输入ID、成员ID、位置和原始表格行。标题的真正支持句没有被旧模型输出，仍为NA；不能拿全部输入ID冒充支持证据。\n\n## 代码与Trace定位\n\n- `07/pilot.py:fixed_library`保留原ID，按原语料读取，核对预览顺序；没有按正文去重。\n- `07/tree_index.py:boundary_grouping_messages`把完整章节组交给Qwen；原响应只有title/end_position，没有单独的标题生成阶段。\n- `07/tree_index.py:boundary_groups_to_positions`按原结束位置连续展开；`TreeIndex.grouped`将位置转回请求中的稳定ID。\n- `07/tree_index.py:TreeIndex.index_text`把生成父标题用于独立BGE编码；原Candidate正文不变。\n- `07/retrieve.py:TreeRetriever.retrieve`按ID扩展去重，单独重排，最终Top20；不把BGE与重排分数相加。\n- T0 `prepared_jobs.jsonl`、`model_calls.jsonl`、`events.jsonl`、`grouped_nodes.jsonl`、`dense_index/manifest.json`与5条`retrieval_results.jsonl`逐一重放通过。`source_snapshot.tar.gz`中三份Tree源码与实际检查代码逐字一致。\n\n原25组里19组需处理或复查，不能拆成19道已确认医学错误；另6组也不是人工Gold。Chunk跨条件与重复的具体数量由T2结构恢复统计补充，不能直接归为LLM医学能力差。\n\n## 冻结\n\n仅建立Hash逻辑快照，复用旧源码归档，不复制大型模型或向量文件。原配置/模型revision/实际greedy和原始8次输出都保留；历史Git SHA和显式随机种子未记录，写NA，不用当前HEAD冒充。后续CPU阶段只向本目录追加独立产物，原T0/BioC/Baseline不变。\n'''
    (output/'root_cause_report.md').write_text(report,encoding='utf-8')
    P.verify(protected)
    print(f'Phase0/T1: 25 group mappings and 5 retrieval traces replayed; mapping_errors=0; {output.relative_to(ROOT)}')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();replay(args.output.resolve())
