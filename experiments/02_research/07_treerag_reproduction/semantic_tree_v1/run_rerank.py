"""Independent GPU1-only fixed 40-query reranking. Never runs QA or encodes chunks."""
from pathlib import Path
from importlib import import_module
import argparse,json,os,signal,sys,time
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
M=import_module('experiments.02_research.07_treerag_reproduction.semantic_tree_v1.run_cpu')
C=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.common')
from scripts.watch_gpu import read_snapshot,is_idle

def prepare(run):
    if not M.read(run/'cpu_acceptance.json')['passed'] or not M.read(run/'candidate_summary.json')['candidate_gate']['passed']:raise ValueError('CPU gate not passed')
    manifest=M.read(run/'manifest.json');M.verify(manifest['files']+manifest['frozen_inputs'])
    qs=M.rows(run/'queries.jsonl');cs=M.T.load_corpus(M.DATA/'inputs/corpus.jsonl');byid={c.candidate_id:c for c in cs}
    results=M.rows(run/'candidate_results.jsonl');directory=M.P.model_path('bge_reranker_v2_m3')
    asset=M.read(ROOT/'experiments/02_research/07_treerag_reproduction/reranker_asset.json')
    identity=import_module('scripts.download_public_models').identity
    for f in asset['files']:identity(directory/f['path'],f)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
    groups=[];total=0;token_total=0;maximum=0
    for q in qs:
        arms={r['method']:r for r in results if r['question_id']==q['question_id']}
        if set(arms)!={'A','B','C'}:raise ValueError('Missing arm')
        union=set().union(*(set(r['candidate_ids']) for r in arms.values()));ids=[c.candidate_id for c in cs if c.candidate_id in union]
        if not all(set(arms['A']['candidate_ids'])<=set(r['candidate_ids']) for r in arms.values()):raise ValueError('Seed mismatch')
        lengths=[len(x) for x in tok([(q['question'],byid[cid].text) for cid in ids],padding=False,truncation=False,add_special_tokens=True)['input_ids']]
        if max(lengths)>8192:raise ValueError('Reranker length gate failed')
        groups.append(dict(question_id=q['question_id'],candidate_ids=ids,pair_tokens=lengths));total+=len(ids);token_total+=sum(lengths);maximum=max(maximum,max(lengths))
    if total>40*256:raise ValueError('Fixed scope exceeded')
    plan=dict(questions=40,groups=groups,unique_pairs=total,logical_pairs=sum(r['count'] for r in results),input_tokens=token_total,max_pair_tokens=maximum,
        model=asset['model_id'],revision=asset['revision'],model_path=str(directory.relative_to(ROOT)),dtype='bfloat16',attention='sdpa',batch_size=1,
        max_length=8192,final_top_k=20,physical_gpu=1,hard_limit_seconds=1800,per_query_seconds=600,
        expected_seconds='300-900; actual measured',expected_peak_gib='2-6; actual measured',
        new_query_encoding=0,new_chunk_encoding=0,LLM_calls=0,QA_calls=0,API_calls=0,training=False,
        source_files=manifest['files']+manifest['frozen_inputs'],
        runtime_files=[M.record(run/p) for p in ['cpu_acceptance.json','candidate_results.jsonl','candidate_summary.json']]+[
            M.record(Path(__file__)),M.record(Path(M.P.__file__)),M.record(Path(C.__file__))]+[M.record(directory/f['path']) for f in asset['files']],
        actual_work_comparison='A scores20, B/C<=128; same cap/final20, unequal actual work; shared (query,chunk) pairs evaluated once')
    M.write(run/'rerank_plan.json',plan)
    M.write(run/'rerank_approval.json',dict(approved=True,closed=False,plan=M.record(run/'rerank_plan.json'),
        basis='2026-11-27 user task step6: after CPU candidate checks, use existing BGE reranker on confirmed idle GPU1; same40 queries, never GPU0',
        conditional_gate_satisfied=True,extra_GPU_queries=0))
    print(json.dumps({k:v for k,v in plan.items() if k not in ['groups','source_files','runtime_files']},ensure_ascii=False),flush=True)

def execute(run):
    plan=M.read(run/'rerank_plan.json');approval=M.read(run/'rerank_approval.json')
    if not approval['approved'] or approval['closed'] or approval['plan']!=M.record(run/'rerank_plan.json'):raise PermissionError('Fixed rerank scope not approved')
    M.verify(plan['source_files']+plan['runtime_files'])
    if (plan['questions'],plan['physical_gpu'],plan['batch_size'],plan['max_length'],plan['final_top_k'])!=(40,1,1,8192,20):raise ValueError('Budget changed')
    out=run/'rerank_gpu1';out.mkdir(exist_ok=False);lock=None;started=time.monotonic()
    def timed_out(*_):raise TimeoutError('Fixed rerank activity budget exceeded; no retry')
    old=signal.signal(signal.SIGALRM,timed_out)
    try:
        gpu,lock,idle=C.reserve_idle(reader=lambda _:read_snapshot((1,)))
        if gpu!=1:raise RuntimeError('GPU0 is reserved for G5')
        M.write(out/'idle_checks.json',idle)
        os.environ['CUDA_VISIBLE_DEVICES']='1'
        check=read_snapshot((1,))
        if check[1]['uuid']!=idle['second'][1]['uuid'] or not is_idle(check[1],max_memory_mib=0):raise RuntimeError('GPU1 no longer free before loading')
        activity=time.monotonic();deadline=activity+1800;signal.alarm(1800)
        import torch
        torch.set_num_threads(4)
        cs=M.T.load_corpus(M.DATA/'inputs/corpus.jsonl');byid={c.candidate_id:c for c in cs};positions={c.candidate_id:i for i,c in enumerate(cs)}
        qs={q['question_id']:q for q in M.rows(run/'queries.jsonl')};results=M.rows(run/'candidate_results.jsonl')
        proxies={r['question_id']:r['document_ids'] for r in M.rows(run/'offline_source_proxy.jsonl')}
        tick=time.monotonic();rr=M.P.LocalReranker.from_local(ROOT/plan['model_path'],device='cuda:0',max_length=8192,batch_size=1)
        loading=time.monotonic()-tick;torch.cuda.reset_peak_memory_stats('cuda:0')
        final=[];calls=[];pair_done=0
        with (out/'model_calls.jsonl').open('x') as stream:
            for idx,g in enumerate(plan['groups']):
                q=qs[g['question_id']];signal.alarm(max(1,int(min(600,deadline-time.monotonic()))))
                scored=rr(q['question'],tuple(byid[cid] for cid in g['candidate_ids']));signal.alarm(max(1,int(deadline-time.monotonic())))
                scores=dict(scored)
                if len(scores)!=len(g['candidate_ids']) or set(scores)!=set(g['candidate_ids']) or not all(M.np.isfinite(s) for s in scores.values()):raise ValueError('Score identity/finite check failed')
                call=dict(question_id=q['question_id'],**rr.records[-1],peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                if call['pair_tokens']!=g['pair_tokens']:raise ValueError('Frozen rerank tokenization differs')
                stream.write(json.dumps(call,ensure_ascii=False)+'\n');stream.flush();calls.append(call);pair_done+=len(scores)
                for arm in [r for r in results if r['question_id']==q['question_id']]:
                    order=sorted(arm['candidate_ids'],key=lambda cid:(-scores[cid],positions[cid]));ids=order[:20]
                    raw_text='\n\n'.join(byid[cid].text for cid in ids)
                    r=dict(question_id=q['question_id'],method=arm['method'],candidate_count=arm['count'],count=arm['count'],
                        final_ids=ids,scores=[scores[cid] for cid in ids],all_ranked_ids=order,all_scores=[scores[cid] for cid in order],
                        final_original_text_tokens=len(rr.tokenizer.encode(raw_text,add_special_tokens=False)),
                        final_tokenizer='bge-reranker-v2-m3; same all arms; full chunk texts, no context truncation',
                        metrics=M.source_proxy([positions[cid] for cid in ids],cs,proxies[q['question_id']]),
                        source_candidates=arm['candidate_ids'],shared_unique_scoring_query_seconds=call['seconds'],
                        added_beyond_flat_seed=[cid for cid in ids if cid not in arm['seed_ids']],
                        tie_break='original corpus row',medical_correctness=None)
                    final.append(r)
                M.atomic(out/'status.json',dict(state='running',completed_queries=idx+1,total_queries=40,pairs=pair_done,
                    physical_gpu=1,pid=os.getpid(),elapsed_seconds=time.monotonic()-activity))
                print('[rerank]',idx+1,'/40',pair_done,'/',plan['unique_pairs'],'pairs',flush=True)
        M.jsonl(run/'rerank_results.jsonl',final)
        summary={}
        for method in ('A','B','C'):
            rs=[r for r in final if r['method']==method]
            summary[method]=dict(queries=40,mean_source_proxy_document_coverage=float(M.np.mean([r['metrics']['source_proxy_document_coverage'] for r in rs])),
                full_source_proxy_coverage=sum(r['metrics']['source_proxy_document_coverage']==1 for r in rs),
                mean_final_original_text_tokens=float(M.np.mean([r['final_original_text_tokens'] for r in rs])),
                mean_unique_documents=float(M.np.mean([r['metrics']['unique_documents'] for r in rs])),
                mean_beyond_flat_seed=float(M.np.mean([len(r['added_beyond_flat_seed']) for r in rs])),
                logical_pairs=sum(r['candidate_count'] for r in rs),gold_evidence_recall=None,QA_accuracy=None)
        paired=[]
        for qid in qs:
            arms={r['method']:r for r in final if r['question_id']==qid}
            for base,other in [('A','B'),('A','C'),('B','C')]:
                a,b=arms[base],arms[other];x=set(a['final_ids']);y=set(b['final_ids'])
                paired.append(dict(question_id=qid,base=base,other=other,jaccard=len(x&y)/len(x|y),
                    source_proxy_difference=b['metrics']['source_proxy_document_coverage']-a['metrics']['source_proxy_document_coverage'],
                    lost_associated_documents=sorted(set(a['metrics']['source_proxy_documents_found'])-set(b['metrics']['source_proxy_documents_found'])),
                    gained_associated_documents=sorted(set(b['metrics']['source_proxy_documents_found'])-set(a['metrics']['source_proxy_documents_found']))))
        M.jsonl(run/'rerank_paired.jsonl',paired)
        for base,other in [('A','B'),('A','C'),('B','C')]:
            ps=[r for r in paired if (r['base'],r['other'])==(base,other)]
            summary[base+'_to_'+other]=dict(source_proxy_improved=sum(r['source_proxy_difference']>0 for r in ps),
                source_proxy_worse=sum(r['source_proxy_difference']<0 for r in ps),same=sum(r['source_proxy_difference']==0 for r in ps),
                mean_top20_jaccard=float(M.np.mean([r['jaccard'] for r in ps])))
        summary['cost']=dict(unique_pairs=pair_done,logical_pairs=plan['logical_pairs'],input_tokens=sum(sum(c['pair_tokens']) for c in calls),
            model_output='one scalar per pair; no generated tokens',loading_seconds=loading,scoring_seconds=sum(c['seconds'] for c in calls),
            activity_seconds=time.monotonic()-activity,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),physical_gpu=1,
            GPU0_used=False,LLM_calls=0,new_chunk_encodings=0)
        M.write(run/'rerank_summary.json',summary);M.verify(plan['source_files']+plan['runtime_files'])
        M.atomic(out/'status.json',dict(state='completed',queries=40,results=120,pairs=pair_done,physical_gpu=1,pid=os.getpid(),elapsed_seconds=time.monotonic()-activity))
        del rr
        torch.cuda.empty_cache();signal.alarm(0)
        # All display/summary code below is CPU, not a further model call.
        M.make_review(run,final=True);M.report(run);final_report(run,summary,paired)
    except BaseException as exc:
        M.atomic(out/'status.json',dict(state='failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-started));raise
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,old)
        if lock is not None:lock.close()
        approval.update(approved=False,closed=True);M.atomic(run/'rerank_approval.json',approval)

def final_report(run,summary,paired):
    page=run/'report.md';lines=['','## 重排后同Top20结果','',
        '| 方法 | 来源代理覆盖率 | 关联来源全覆盖题数 | 平均原文Token | 平均文档数 | 实际逻辑重排对数 |',
        '|---|---:|---:|---:|---:|---:|']
    for m in ('A','B','C'):
        r=summary[m];lines.append(f'| {m} | {r["mean_source_proxy_document_coverage"]:.2%} | {r["full_source_proxy_coverage"]}/40 | {r["mean_final_original_text_tokens"]:.0f} | {r["mean_unique_documents"]:.2f} | {r["logical_pairs"]} |')
    lines+=['','| 配对 | 来源代理改善 | 退步 | 不变 | Top20平均Jaccard |','|---|---:|---:|---:|---:|']
    for name in ('A_to_B','A_to_C','B_to_C'):
        r=summary[name];lines.append(f'| {name} | {r["source_proxy_improved"]} | {r["source_proxy_worse"]} | {r["same"]} | {r["mean_top20_jaccard"]:.3f} |')
    cost=summary['cost'];lines+=['',f'去重后实际打分{cost["unique_pairs"]}对；打分耗时{cost["scoring_seconds"]:.2f}秒，加载{cost["loading_seconds"]:.2f}秒，活动{cost["activity_seconds"]:.2f}秒。GPU1峰值allocated/reserved={cost["peak_allocated_bytes"]/2**30:.2f}/{cost["peak_reserved_bytes"]/2**30:.2f}GiB。GPU0未使用。',
        '', '## 失败信号与解释边界','',
        '扩展池中的来源增加不保证最终保留；同一文章的许多相似块也可能挤占其他文章。下表只列来源代理退步/不变，不能自动称为医学错题或关键证据丢失。',
        '', '| Question ID | 对照 | 来源代理变化 | 丢失关联文档 |', '|---|---|---:|---|']
    bad=sorted([r for r in paired if r['other']=='C'],key=lambda r:(r['source_proxy_difference'],r['question_id']))[:10]
    for r in bad:lines.append(f'| {r["question_id"].split(":")[-1]} | {r["base"]}→C | {r["source_proxy_difference"]:+.3f} | {", ".join(r["lost_associated_documents"]) or "无"} |')
    lines+=['','结论限于40题探索检索：所有指标均不能替代关键证据Recall或QA收益。只有经过人工核对的原文条件/结论才可进一步判断医学价值；本轮到此停止，不衔接完整QA或三个Benchmark全库。']
    page.write_text(page.read_text()+'\n'.join(lines)+'\n')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,default=M.DEFAULT);a.add_argument('--prepare',action='store_true');a.add_argument('--execute',action='store_true');n=a.parse_args()
    if n.prepare:prepare(n.run.resolve())
    elif n.execute:execute(n.run.resolve())
    else:a.error('Choose --prepare or --execute; no implicit GPU')
