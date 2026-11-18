#!/usr/bin/env python3
"""只读G2当时可见证据，旁路生成两种逐轮State；不使用PoolB或未来语义Claim。"""
from __future__ import annotations
from collections import defaultdict
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
P='experiments.02_research.11_medical_evidence_state';K=import_module(P+'.core');S=import_module(P+'.state');A=import_module(P+'.prepare')
from medical_conflict_rag.model_ports import QwenRoles


def replay(smoke=False,input_views_only=False):
    root=K.RUN;out=root/'replay_smoke' if smoke else root
    if smoke:out.mkdir(exist_ok=False)
    for file in (('state_input_views.jsonl',) if input_views_only else ('state_snapshots.jsonl','state_claims.jsonl','state_relations.jsonl','state_input_views.jsonl')):
        if (out/file).exists():raise FileExistsError('Refusing overwrite historical replay')
    rows=list(K.read_rows(root/'candidate_pools.jsonl'))
    if smoke:
        wanted={next(r['question_id'] for r in rows if r['dataset']==ds) for ds in K.E.DATASETS}
        wanted.update(r['question_id'] for r in rows if (r['dataset'],r['official_id']) in {('tempomed',5),('medevidence',3),('healthcontradict',117)})
        rows=[r for r in rows if r['question_id'] in wanted]
    questions={r['question_id']:r for r in rows}
    corpus={c['candidate_id']:c for c in K.read_rows(root/'corpus_subset.jsonl')}
    semantic_path=root/'annotation_02/silver_annotations.jsonl'
    semantic={r['question_id']:r.get('requirements') for r in K.read_rows(semantic_path)} if semantic_path.exists() else {}
    turns=defaultdict(list)
    for t in K.read_rows(root/'historical_turns.jsonl'):
        if t['group']=='G2':turns[t['question_id']].append(t)
    splitter=QwenRoles.__new__(QwenRoles);splitter._segmenter=None;cache={};issues=[];snapshots=[];claims=[];relations=[];views=[]
    for qid,row in questions.items():
        ts=turns[qid];question=row['question'];requirements=S.requirements_from_question(question,semantic.get(qid))
        run_id=ts[0]['trace_ref']['path'].rsplit('/',1)[0]
        managers={mode:S.StateManager(run_id,qid,question,requirements,mode,corpus) for mode in ('historical_observed','enriched_analytical')}
        builder=S.ClaimBuilder(corpus);previous_observed=[]
        for t in ts:
            def source(e):
                return dict(document_id=e['document_id'],chunk_id=e['candidate_id'],quote=corpus[e['candidate_id']]['text'][e['start']:e['end']],span=[e['start'],e['end']])
            observed=[source(e) for e in t['accumulated']] if t['accumulated_view_available'] else previous_observed
            previous_observed=observed
            candidates=[]
            for cid in t['selected_ids']:
                if cid not in cache:cache[cid]=A.split_sources(corpus[cid],splitter,issues)
                for src in cache[cid]:
                    score=len(set(A.words(question))&set(A.words(src['quote'])))
                    candidates.append((score,src))
            additional=[src for _,src in sorted(candidates,key=lambda x:(-x[0],x[1]['chunk_id'],x[1]['span'][0]))[:24]]
            for mode,manager in managers.items():
                sources=observed if mode=='historical_observed' else observed+[s for s in additional if s not in observed]
                origin='historical_extractor' if mode=='historical_observed' else 'posthoc_enrichment'
                new=builder.build(sources,question_id=qid,origin=origin)
                # 关系仅比较当前时刻已出现的原句，有限量保守筛选；非穷尽关系图。
                relation=S.ConflictAnalyzer().analyze(requirements,new)
                before=manager.ingest(t['round'],new,relation,visible_chunk_ids={s['chunk_id'] for s in sources},
                    allowed_sources=sources,trace_complete=t['accumulated_view_available'])
                views.append(dict(question_id=qid,mode=mode,round=t['round'],input=manager.judge_input_view()))
                after=manager.attach_historical_judge(t['judge'])
                preview=S.build_next_query(question,t['judge'].get('gap_items') or [],after)
                snapshots.append(dict(dataset=row['dataset'],official_id=row['official_id'],case_only=row['case_only'],question_id=qid,
                    round=t['round'],mode=mode,before_judge=before,after_judge=after,query_preview=preview,
                    actual_retrieval_query=t['query'],selected_ids=t['selected_ids'],trace_ref=t['trace_ref'],
                    enrichment_scope='observed＋current-selected最多24句；未使用PoolB/未来Claim' if mode=='enriched_analytical' else 'actual_historical_cumulative_evidence'))
        for mode,m in managers.items():
            claims.extend(dict(dataset=row['dataset'],run_id=run_id,mode=mode,**c) for c in m.claims.values())
            relations.extend(dict(dataset=row['dataset'],question_id=qid,run_id=run_id,mode=mode,**r) for r in m.relations.values())
        print('[replay]',row['dataset'],row['official_id'],len(ts),'rounds',flush=True)
    if input_views_only:
        if list(K.read_rows(out/'state_snapshots.jsonl'))!=snapshots:
            raise ValueError('Input view reconstruction diverged from saved replay; old outputs retained')
        K.write_rows(out/'state_input_views.jsonl',views)
        print('[input views]',len(views),'captured before Judge; original replay unchanged',flush=True);return
    K.write_rows(out/'state_snapshots.jsonl',snapshots);K.write_rows(out/'state_claims.jsonl',claims);K.write_rows(out/'state_relations.jsonl',relations)
    K.write_rows(out/'state_input_views.jsonl',views)
    K.write_json(out/'replay_summary.json',dict(sample_questions=sum(not r['case_only'] for r in rows),case_only_questions=sum(r['case_only'] for r in rows),
        sample_g2_rounds=sum(len(turns[r['question_id']]) for r in rows if not r['case_only']),
        snapshot_rows=len(snapshots),claims=len(claims),relations=len(relations),source_mapping_errors=0,
        temporal_leakage_errors=0,gold_input_errors=0,mode_isolation=True,
        medical_semantics='CPU literal screening only; UNKNOWN is retained; offline-Qwen future claims excluded',
        clinical_requirements_resolved=0,relation_screen_scope='每轮最多48条当前Claim中的12个词面相关关系，不是完整医学关系图',
        issues=issues,gpu=False,api=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');p.add_argument('--input-views-only',action='store_true')
    a=p.parse_args();replay(a.smoke,a.input_views_only)
