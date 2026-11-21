"""T2 row retrieval and budgeted canonical-Chunk projection, independent of SetR."""
from __future__ import annotations
from collections import defaultdict
from html import escape
from importlib import import_module
import json
import math
import numpy as np
import re

C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')


def condition_relation(given,requirements):
    """Conservative comparison of human labels; overlapping ranges remain unknown."""
    unknown=False
    for field,wanted in requirements.items():
        if field not in given:unknown=True;continue
        actual=given[field]['value']
        if actual==wanted:continue
        if field in ('who_scale','who_ordinal_scale'):
            def interval(text):
                m=re.fullmatch(r'WHO (\d+)(?:[–-](\d+))?',text)
                return (int(m[1]),int(m[2] or m[1])) if m else None
            a,b=interval(actual),interval(wanted)
            if a and b and (a[1]<b[0] or b[1]<a[0]):return 'incompatible'
            unknown=True;continue
        alternatives=C.V.FIELDS.get(field,[])
        if actual in alternatives and wanted in alternatives and field!='performance_status':return 'incompatible'
        unknown=True
    return 'unknown' if unknown else 'matched'


def build(candidates,units,*,registry=None):
    by_chunk={c.candidate_id:c for c in candidates};registry=registry or C.U.SpanRegistry(candidates)
    nodes={};edges=[];groups={};mapping=[]
    for u in units:
        key=C.P.T.digest(u.get('source_key',[u['document_id']]))
        doc='document:'+key[:20]
        doc_path=by_chunk[u['parent_chunk_ids'][0]].source.section_path
        if doc not in nodes:nodes[doc]=dict(node_id=doc,kind='document',document_id=u['document_id'],source_key=u.get('source_key'),title_as_released=doc_path[0] if doc_path else None)
        if u['kind']=='table_recommendation':
            spans=C.source_context(u,registry,by_chunk)
            context=[s['text'] for s in spans.values() if s['kind'] in ('table_caption','column_header','topic_context')]
            # Exact original strings only. No model titles, annotation conditions, or answer labels.
            text='\n'.join(dict.fromkeys(context+[u['evidence_quote']]))
            table='table:'+C.P.T.digest([key,u['passage_id']])[:24]
            title=spans.get('K1',{}).get('text')
            nodes.setdefault(table,dict(node_id=table,kind='native_table',passage_id=u['passage_id'],
                title_as_released=title,title_source=spans.get('K1'),document_id=u['document_id']))
            for cid in u['parent_chunk_ids']:
                parent=by_chunk[cid]
                labels=[];origins=[]
                for label in parent.source.section_path[1:]:
                    anchors=C.P.T.heading_anchor(parent,label)
                    if anchors:labels.append(label);origins+=anchors
                if labels:
                    section='section:'+C.P.T.digest([key,labels])[:24]
                    nodes.setdefault(section,dict(node_id=section,kind='native_section',titles_as_released=labels,
                        source_origins=origins,document_id=u['document_id']))
                    edges += [(doc,section),(section,table)]
                else:edges.append((doc,table))
            parent_node=table
        else:
            # Preserve the four original caption chunks as navigation fallback, not clinical rows.
            cid=u['parent_chunk_ids'][0];text=by_chunk[cid].text;spans={}
            parent_node=doc
        node=dict(node_id=u['unit_id'],kind=u['kind'],document_id=u['document_id'],
            row_number=u.get('row_number'),parent_chunk_ids=u['parent_chunk_ids'],
            equivalence_id=u['equivalence_id'],source_map=u['source_spans'],context_map=spans)
        nodes[u['unit_id']]=node;edges.append((parent_node,u['unit_id']))
        # Reversible dedup: exact encoding text AND source identity, never fuzzy similarity.
        gid='exact:'+C.P.T.digest([key,text])[:24]
        if gid not in groups:groups[gid]=dict(group_id=gid,embedding_text=text,alias_unit_ids=[],parent_chunk_ids=[],kind=u['kind'])
        group=groups[gid];group['alias_unit_ids'].append(u['unit_id'])
        for cid in u['parent_chunk_ids']:
            if cid not in by_chunk or by_chunk[cid].source.document_id!=u['document_id']:raise ValueError('Cross-source row mapping')
            if cid not in group['parent_chunk_ids']:group['parent_chunk_ids'].append(cid)
        mapping.append(dict(unit_id=u['unit_id'],group_id=gid,document_id=u['document_id'],
            parent_chunk_ids=u['parent_chunk_ids'],source_key=u['source_key'],source_map=u['source_spans'],
            context_map=spans,source_row_ids=u['source_row_ids'],equivalence_id=u['equivalence_id'],
            source_path_as_recorded=u.get('source_path'),
            raw_source_files=[r for r in registry.reader.files.values() if r['sha256']==u['source_key'][3]],
            source_span_backlink_chunk_ids=u.get('source_span_backlink_chunk_ids',u['parent_chunk_ids']),
            row_occurrences_in_chunks=u.get('row_occurrences_in_chunks',[])))
    all_chunks={cid for g in groups.values() for cid in g['parent_chunk_ids']}
    if all_chunks!=set(by_chunk):raise ValueError('Original Chunk lost from row/fallback index')
    return dict(nodes=list(nodes.values()),edges=[dict(parent=a,child=b) for a,b in dict.fromkeys(edges)],
        groups=list(groups.values()),unit_mapping=mapping,source_fragments_checked=registry.checked_fragments)


def rank_vectors(vectors,query_vector,ids):
    matrix=np.asarray(vectors,dtype=np.float32);q=np.asarray(query_vector,dtype=np.float32)
    if matrix.ndim!=2 or matrix.shape!=(len(ids),q.size) or q.ndim!=1 or len(set(ids))!=len(ids):raise ValueError('Dense row mapping/shape mismatch')
    if not np.isfinite(matrix).all() or not np.isfinite(q).all():raise ValueError('Nonfinite vector')
    if not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4) or not np.isclose(np.linalg.norm(q),1,atol=1e-4):raise ValueError('Expected L2-normalized BGE embeddings')
    scores=matrix@q
    return [dict(id=ids[int(i)],score=float(scores[i])) for i in np.argsort(-scores,kind='stable')]


def project_groups(ranked,groups,canonical_ids):
    by_id={g['group_id']:g for g in groups};best={};reasons=defaultdict(list)
    if len(ranked)!=len(groups) or {r['id'] for r in ranked}!=set(by_id):raise ValueError('Incomplete or invented row ranks')
    for r in ranked:
        if not math.isfinite(r['score']):raise ValueError('Invalid row score')
        g=by_id[r['id']]
        for cid in g['parent_chunk_ids']:
            if cid not in canonical_ids:raise ValueError('Unknown canonical Chunk')
            best[cid]=max(best.get(cid,-math.inf),r['score'])
            reasons[cid].append(dict(group_id=g['group_id'],score=r['score'],alias_unit_ids=g['alias_unit_ids']))
    order={cid:i for i,cid in enumerate(canonical_ids)}
    return [dict(candidate_id=cid,score=best[cid],supporting_rows=reasons[cid])
        for cid in sorted(best,key=lambda cid:(-best[cid],order[cid]))]


def final_context(ranked,candidates,token_counts,*,budget,top_k=20,token_counter=None):
    if type(top_k) is not int or not 1<=top_k<=20 or type(budget) is not int or budget<=0:raise ValueError('Invalid common final budget')
    by_id={c.candidate_id:c for c in candidates}
    ids=[r['candidate_id'] for r in ranked]
    if len(ids)!=len(set(ids)) or not set(ids)<=set(by_id):raise ValueError('Duplicate/unknown original Chunk')
    if token_counter is None:
        selected=C.M.budgeted_prefix(ids[:top_k],token_counts,budget)
        selected['token_measure']='sum per-Chunk token counts; CPU fixture/preflight only'
    else:
        kept=[];used=0
        for cid in ids[:top_k]:
            count=token_counter('\n\n'.join(by_id[c].text for c in kept+[cid]))
            if count>budget:break
            kept.append(cid);used=count
        selected=dict(chunk_ids=kept,tokens=used,token_budget=budget,
            token_measure='exact Qwen tokenizer count of full original Chunk texts joined with two newlines',
            policy='ranked_prefix_stop_before_first_over_budget; no_text_truncation')
    selected['sum_individual_chunk_tokens']=sum(token_counts[cid] for cid in selected['chunk_ids'])
    kept=selected['chunk_ids'];lookup={r['candidate_id']:r for r in ranked}
    return dict(**selected,final_top_k=top_k,hits=[dict(rank=i,candidate_id=cid,text=by_id[cid].text,
        source=by_id[cid].source.__dict__,structure_refs=by_id[cid].structure_refs,
        score=lookup[cid]['score'],supporting_rows=lookup[cid].get('supporting_rows',[])) for i,cid in enumerate(kept,1)],
        scoring_policy='maximum row-group cosine per Chunk; original corpus order breaks ties; no score summation',
        duplicate_policy='each original Chunk ID once; distinct original duplicate IDs retained')


def metrics(unit_rank_groups,chunk_ids,units,annotation,k):
    if not annotation.get('human_verified') or not annotation.get('gold_complete'):
        return dict(unit_recall=None,chunk_recall=None,evidence_recall=None,condition_match_rate=None,
            condition_mismatch_rate=None,status='NA: complete human evidence/condition labels required')
    by_unit={u['unit_id']:u for u in units};groups=annotation.get('required_evidence_groups',[])
    if not groups:return dict(unit_recall=None,chunk_recall=None,evidence_recall=None,status='NA: no human evidence requirements')
    selected=None if unit_rank_groups is None else {uid for g in unit_rank_groups[:k] for uid in g['alias_unit_ids']}
    total=set();found=set()
    for g in groups:
        ids=g['alternative_unit_ids']
        if not ids or not set(ids)<=set(by_unit):raise ValueError('Unknown evidence annotation ID')
        key=tuple(sorted({by_unit[uid]['equivalence_id'] for uid in ids}));total.add(key)
        if selected is not None and set(ids)&selected:found.add(key)
    evidence=C.M.recall_at_k(chunk_ids,units,annotation,k)
    relevant=annotation.get('required_chunk_groups',[])
    chunk_recall=None
    if relevant:
        unique={tuple(sorted(set(g['alternative_chunk_ids']))) for g in relevant}
        scope={cid for u in units for cid in u.get('parent_chunk_ids',[])}
        if any(not g or (scope and not set(g)<=scope) for g in unique):raise ValueError('Invalid human Chunk annotation')
        chunk_recall=sum(bool(set(g)&set(chunk_ids[:k])) for g in unique)/len(unique)
    labels=annotation.get('unit_condition_labels',{});requirements=annotation.get('query_conditions')
    states=[]
    # Clinical-condition results require explicit human row labels, not source-derived guesses.
    if annotation.get('condition_labels_human_verified') and requirements:
        actual=selected if selected is not None else {u['unit_id'] for u in units if u.get('kind')=='table_recommendation' and C.U.is_unit_covered(u,set(chunk_ids[:k]))}
        by_eq=defaultdict(list)
        for uid in actual:
            if by_unit[uid].get('kind')=='table_recommendation':by_eq[by_unit[uid]['equivalence_id']].append(uid)
        for ids in by_eq.values():
            known_labels={json.dumps(labels[uid],sort_keys=True) for uid in ids if uid in labels}
            if len(known_labels)>1:raise ValueError('Equivalent source aliases have conflicting human condition labels')
            given=json.loads(next(iter(known_labels))) if known_labels else None
            judgments={annotation.get('unit_condition_judgments',{}).get(uid) for uid in ids}
            judgments.discard(None)
            if len(judgments)>1:raise ValueError('Equivalent aliases have conflicting human condition judgments')
            if judgments:
                judgment=next(iter(judgments))
                if judgment not in ('matched','incompatible','unknown'):raise ValueError('Invalid human condition judgment')
                states.append(judgment)
            else:states.append('unknown' if given is None else condition_relation(given,requirements))
    known=sum(x!='unknown' for x in states)
    return dict(unit_recall=len(found)/len(total) if selected is not None else None,evidence_recall=evidence['value'],chunk_recall=chunk_recall,
        condition_match_rate=states.count('matched')/known if known else None,
        condition_mismatch_rate=states.count('incompatible')/known if known else None,
        condition_known_denominator=known,condition_unknown_count=states.count('unknown'),
        condition_scope='native_row_rank' if selected is not None else 'all_complete_units_in_final_Chunk_context',
        matched_evidence_groups=len(found),required_evidence_groups=len(total),k=k,status='human_evidence')


def review_page(path,queries,notes,units,results=None):
    by_id={u['unit_id']:u for u in units};results=results or {};cards=[]
    for q,note in zip(queries,notes):
        panels=[]
        for method in ('flat_bge','t0_frozen_title_control','t2_rows'):
            r=results.get((q['query_id'],method))
            view=None if r is None else dict(tokens=r['tokens'],token_budget=r['token_budget'],
                hits=[{k:h[k] for k in ('rank','candidate_id','score','text','supporting_rows')} for h in r['hits']])
            panels.append('<div><h3>'+method+'</h3>'+('<p>尚未编码/检索；等待本分支GPU批准。</p>' if view is None else
                '<pre>'+escape(json.dumps(view,ensure_ascii=False,indent=2))+'</pre>')+'</div>')
        targets=[dict(unit_id=uid,quote=by_id[uid]['evidence_quote'],source_map=by_id[uid]['source_spans'])
            for uid in note['candidate_target_unit_ids']]
        cards.append('<section><h2>'+escape(q['query_id'])+'</h2><p>'+escape(q['query'])+'</p><p>'+escape(q['kind'])+
            '；来源候选未人工确认，Recall/条件准确率NA。</p><div class="panels">'+''.join(panels)+'</div><details><summary>待人工审核的来源提示（非Gold，不送入检索器）</summary><pre>'+
            escape(json.dumps(targets,ensure_ascii=False,indent=2))+'</pre></details></section>')
    path.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>T2-only检索候选审核</title><style>body{font:16px/1.6 sans-serif;margin:24px}section{border-top:2px solid #567;margin-top:24px}.panels{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f9;padding:10px}</style><h1>同16查询：Flat / 冻结旧标题控制 / T2行级</h1><p>12条原文PICO与4条研究者条件探针分别汇报。原文PICO也出现在索引行内，存在自匹配，不能代表独立真实用户泛化。T0控制版只复用旧标题向量，不含旧意图扩展/前级重排；旧完整T0的5题另作历史参照。正式指标须人工Gold。</p>'+''.join(cards)+'</html>')
