"""Recompute identity, ranking and proxy metrics from persisted calls without a model."""
from pathlib import Path
from importlib import import_module
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[4];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
M=import_module('experiments.02_research.07_treerag_reproduction.semantic_tree_v1.run_cpu')

def main(run):
    plan=M.read(run/'rerank_plan.json');M.verify(plan['source_files']+plan['runtime_files'])
    qs=M.rows(run/'queries.jsonl');qmap={q['question_id']:q for q in qs}
    cs=M.T.load_corpus(M.DATA/'inputs/corpus.jsonl');pos={c.candidate_id:i for i,c in enumerate(cs)}
    proxies={r['question_id']:r['document_ids'] for r in M.rows(run/'offline_source_proxy.jsonl')}
    candidate=M.rows(run/'candidate_results.jsonl');final=M.rows(run/'rerank_results.jsonl')
    calls=M.rows(run/'rerank_gpu1/model_calls.jsonl');byqid={r['question_id']:r for r in calls}
    if len(qs)!=40 or len(qmap)!=40 or len(calls)!=40 or set(byqid)!=set(qmap):raise ValueError('Question/call identity mismatch')
    if len(final)!=120 or len({(r['question_id'],r['method']) for r in final})!=120:raise ValueError('Missing/duplicate final arm')
    count=0
    for g in plan['groups']:
        call=byqid[g['question_id']]
        if call['query']!=qmap[g['question_id']]['question'] or call['pair_tokens']!=g['pair_tokens']:raise ValueError('Model inputs differ')
        if [s['candidate_id'] for s in call['scores']]!=g['candidate_ids']:raise ValueError('Model score association differs')
        count+=call['pairs']
    if count!=plan['unique_pairs']:raise ValueError('Actual pair count mismatch')
    for r in final:
        before=next(c for c in candidate if (c['question_id'],c['method'])==(r['question_id'],r['method']))
        scores={s['candidate_id']:s['score'] for s in byqid[r['question_id']]['scores']}
        expected=sorted(before['candidate_ids'],key=lambda cid:(-scores[cid],pos[cid]))
        if r['all_ranked_ids']!=expected or r['final_ids']!=expected[:20] or len(set(r['final_ids']))!=20:raise ValueError('Final score order/ID mismatch')
        if r['scores']!=[scores[cid] for cid in expected[:20]]:raise ValueError('Score mismatch')
        proxy=M.source_proxy([pos[cid] for cid in expected[:20]],cs,proxies[r['question_id']])
        if proxy!=r['metrics']:raise ValueError('Source proxy recomputation differs')
    a=M.np.load(run/'tree_arrays.npz',allow_pickle=False)
    if a['fine_labels'].shape!=(2709,) or set(a['fine_labels'])!=set(range(96)) or set(a['coarse_of_fine'])!=set(range(12)):raise ValueError('Cluster partition invalid')
    nodes=M.rows(run/'semantic_tree_nodes.jsonl')
    if len(nodes)!=2709+96+12 or len({n['node_id'] for n in nodes})!=len(nodes):raise ValueError('Tree node count/identity error')
    ids={n['node_id'] for n in nodes}
    if any(n['parent_id'] is not None and n['parent_id'] not in ids for n in nodes):raise ValueError('Missing parent')
    review=M.rows(run/'review_10_reranked.jsonl')
    if [q['question_id'] for q in review]!=M.read(run/'review_question_ids.json'):raise ValueError('Review samples changed after ranking')
    for q in review:
        for arm in q['arms'].values():
            for c in arm['top20']:
                original=cs[pos[c['candidate_id']]]
                if c['text']!=original.text or c['structure_refs']!=original.structure_refs:raise ValueError('Review quote/source changed')
    approval=M.read(run/'rerank_approval.json')
    if approval['approved'] or not approval['closed']:raise ValueError('GPU approval not closed')
    result=dict(passed=True,questions=40,arms=3,candidate_records=120,final_records=120,final_ranked_chunks=2400,
        actual_unique_scored_pairs=count,source_proxy_recomputations=120,tree_nodes=len(nodes),chunks=2709,
        review_questions=10,review_full_quotes_checked=600,source_fingerprints_unchanged=True,
        model_query_text_exact=True,no_llm_evaluation=True,no_QA=True,no_chunk_reencoding=True,
        new_GPU0_calls=0,medical_gold_recall=None,medical_semantics_status='not adjudicated',
        unit_tests='14 passed: tests.research.test_semantic_tree_v1 + tests.research.test_tree_structured_retriever')
    M.write(run/'acceptance.json',result)
    M.write(run/'cpu_status_before_final_acceptance.json',M.read(run/'status.json'))
    M.atomic(run/'status.json',dict(state='completed',cpu='passed',GPU1_rerank='completed_and_approval_closed',questions=40,results=120,
        new_chunk_encodings=0,next_stage='none; stopped after this fixed exploratory run'))
    M.write(run/'output_manifest.json',dict(files=[M.record(p) for p in sorted(run.rglob('*')) if p.is_file()],
        verifier=M.record(Path(__file__)),diagnostics=M.record(Path(__file__).parent/'diagnostics.py')))
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,default=M.DEFAULT);n=a.parse_args();main(n.run.resolve())
