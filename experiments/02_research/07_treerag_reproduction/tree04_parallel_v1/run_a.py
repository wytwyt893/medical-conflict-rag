#!/usr/bin/env python3
"""A: approval-gated BGE encoding; CPU-only validation is the default."""
from __future__ import annotations
from dataclasses import asdict
from importlib import import_module
import argparse,json,os,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.'
C=import_module(B+'common');R=import_module(B+'route_a')


def validate(run,approved=False):
    m,p=C.validate_branch(run,approved=approved)
    if (p['branch'],p['model'],p['revision'],p['encoding_batch_size'],p['max_length'],p['hard_limit_seconds'])!=(
        'A','bge_m3','5617a9f61b028005a4858fdac845db406aefb181',8,8192,600):raise ValueError('A budget changed')
    groups=C.P.read_rows(run/'row_index_inputs.jsonl');queries=C.P.read_rows(run/'queries.jsonl')
    if len(queries)!=16 or len(groups)!=p['row_vector_groups'] or p['new_encoding_texts']!=56+len(groups)+16:
        raise ValueError('A scope changed')
    if any(set(q)!={'query_id','query','kind'} for q in queries):raise ValueError('Unexpected query fields')
    return m,p,groups,queries


def execute(run):
    m,p,groups,queries=validate(run,True)
    output=run/'gpu_run_01';output.mkdir(exist_ok=False);encoder=None;torch=None;gpu_lock=None;started=time.monotonic()
    def status(stage,**kw):C.P.write_json(output/'status.json',dict(state=stage,elapsed_seconds=time.monotonic()-started,**kw))
    try:
        physical,gpu_lock,idle=C.reserve_idle();C.write_new_json(output/'idle_checks.json',idle)
        os.environ['CUDA_VISIBLE_DEVICES']=str(physical)
        import torch as t
        torch=t
        import numpy as np
        from medical_conflict_rag.retrieval import BgeM3Encoder,DenseIndex
        from medical_conflict_rag.data import CorpusItem
        def timeout(*_):raise TimeoutError('A hard600-second budget; no retry')
        signal.signal(signal.SIGALRM,timeout);signal.alarm(600)
        status('loading_BGE',physical_gpu=physical)
        encoder=BgeM3Encoder.from_local(C.P.model_path(p['model']),expected_revision=p['revision'],device='cuda:0',
            compute_dtype='bfloat16',batch_size=8,max_length=8192)
        torch.cuda.reset_peak_memory_stats('cuda:0')
        candidates,units,_=C.inputs();ids=[c.candidate_id for c in candidates]
        phases=[]
        def encode(phase,texts):
            tick=time.monotonic();vectors=encoder.encode(texts)
            phases.append(dict(phase=phase,text_count=len(texts),seconds=time.monotonic()-tick,
                peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0')))
            status('encoding_finished',phase=phase,text_count=len(texts));return vectors
        flat=encode('flat_original_chunks',[c.text for c in candidates]);rv=encode('T2_exact_row_groups',[g['embedding_text'] for g in groups])
        qv=encode('shared16_queries',[q['query'] for q in queries])
        DenseIndex(tuple(CorpusItem(c,c.text) for c in candidates),flat,encoder.spec).save(output/'flat_index')
        np.save(output/'row_vectors.npy',rv,allow_pickle=False);np.save(output/'query_vectors.npy',qv,allow_pickle=False)
        tree=C.P.T.TreeIndex(candidates,C.P.read_rows(C.A.T0/'grouped_nodes.jsonl'))
        cached=DenseIndex.load(C.A.T0/'dense_index',C.P.index_items(tree),encoder.spec)
        C.write_new_json(output/'row_vector_identity.json',dict(encoder=asdict(encoder.spec),
            group_ids=[g['group_id'] for g in groups],row_input_hash=C.P.record(run/'row_index_inputs.jsonl'),
            vectors=C.P.record(output/'row_vectors.npy'),T0_reused_without_new_title_generation=True))
        notes=C.P.read_rows(run/'annotation_pending.jsonl');token_counts=json.loads((run/'token_counts.json').read_text())['counts']
        from transformers import AutoTokenizer
        counter_tok=AutoTokenizer.from_pretrained(C.P.model_path('qwen3_4b_instruct_2507'),local_files_only=True,trust_remote_code=False)
        count_context=lambda text:len(counter_tok.encode(text,add_special_tokens=False))
        records=[];page_results={}
        for qi,q in enumerate(queries):
            rowrank=R.rank_vectors(rv,qv[qi],[g['group_id'] for g in groups])
            alias_rank=[next(g for g in groups if g['group_id']==x['id']) for x in rowrank]
            tick=time.monotonic()
            ranks=dict(flat_bge=[dict(candidate_id=r['id'],score=r['score']) for r in R.rank_vectors(flat,qv[qi],ids)],
                t0_frozen_title_control=[dict(candidate_id=r['id'],score=r['score']) for r in R.rank_vectors(cached._vectors,qv[qi],ids)],
                t2_rows=R.project_groups(rowrank,groups,ids))
            retrieval_seconds=time.monotonic()-tick
            for method,ranked in ranks.items():
                for budget in (4096,16384):
                    final=R.final_context(ranked,candidates,token_counts,budget=budget,top_k=20,token_counter=count_context)
                    record=dict(query_id=q['query_id'],kind=q['kind'],method=method,**final,
                        CPU_rank_seconds_shared=retrieval_seconds,query_encoding_timing='batch16 phase recorded separately',
                        covered_clinical_unit_ids=[u['unit_id'] for u in units if u['kind']=='table_recommendation' and C.U.is_unit_covered(u,set(final['chunk_ids']))],
                        row_rank_groups=rowrank if method=='t2_rows' else None,
                        metrics={str(k):R.metrics(alias_rank if method=='t2_rows' else None,final['chunk_ids'],units,notes[qi],k) for k in (5,10,20)},
                        final_context_metrics=R.metrics(None,final['chunk_ids'],units,notes[qi],20))
                    records.append(record)
                    if budget==4096:page_results[(q['query_id'],method)]=record
        C.P.write_rows(output/'retrieval_results.jsonl',records);C.P.write_rows(output/'encoding_phases.jsonl',phases)
        R.review_page(output/'candidate_comparison.html',queries,notes,units,page_results)
        summaries=[]
        for kind in ('published_PICO','authored_condition_probe'):
            for method in ranks:
                selected=[r for r in records if r['kind']==kind and r['method']==method and r['token_budget']==4096]
                summaries.append(f'| {kind} | {method} | {len(selected)} | '
                    f'{sum(r["tokens"] for r in selected)/len(selected):.1f} | '
                    f'{sum(len(r["chunk_ids"]) for r in selected)/len(selected):.1f} | NA | NA |')
        (output/'retrieval_comparison.md').write_text('''# T2-only真实检索对照（候选待人工核查）

同16查询、同56原Chunk范围，默认4096原文Token、最多20个原Chunk；16384预算的完整结果也在retrieval_results.jsonl。

| 查询来源 | 方法 | 题数 | 平均实际原文Token | 平均原Chunk数 | Gold证据Recall | 医学条件正确率 |
|---|---|---:|---:|---:|---|---|
'''+ '\n'.join(summaries)+'''

未获完整人工Gold时，候选数量/来源覆盖不能证明提高正确证据召回。原文PICO存在索引内自匹配，编写探针单独报告。T0冻结标题控制只复用旧标题向量；历史完整T0含意图扩展/前级重排且另5题，不作同协议因果对照。本轮没有调用Qwen、重排器或SetR。

编码阶段真实时间/显存在encoding_phases.jsonl，向量身份在row_vector_identity.json，逐题CPU排序时间与原文在retrieval_results.jsonl。旧T0缓存无需重复建库，不把这次缓存复用成本冒充T0历史建库成本。结构与接口可用，是否接SetR仍先核查目标证据和条件。

[逐题候选审核](candidate_comparison.html)
''')
        C.P.verify(m['files']+m['code']);C.validate_branch(run)
        status('completed',physical_gpu=physical,encoded_texts=p['new_encoding_texts'],query_count=16,
            results=len(records),metrics_status='NA until human Gold; source coverage lists are not Gold recall',
            vector_file_bytes=sum(f.stat().st_size for f in output.rglob('*.npy')),
            peak_allocated_bytes=torch.cuda.max_memory_allocated('cuda:0'),peak_reserved_bytes=torch.cuda.max_memory_reserved('cuda:0'))
    except BaseException as exc:
        status('stopped',error_type=type(exc).__name__,reason=str(exc));raise
    finally:
        signal.alarm(0)
        if encoder is not None:del encoder._model
        if torch is not None:torch.cuda.empty_cache()
        if gpu_lock is not None:gpu_lock.close()
        a=json.loads((run/'gpu_approval.json').read_text());C.P.write_json(run/'gpu_approval.json',dict(a,gpu_approved=False,closed=True))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,default=C.DEFAULT/'route_a_t2_only');ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if args.execute:execute(args.run.resolve())
    else:validate(args.run.resolve());print('A CPU manifest/scope check passed; no model or GPU started')
