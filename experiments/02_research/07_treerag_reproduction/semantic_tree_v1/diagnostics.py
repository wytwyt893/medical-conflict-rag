"""Post-hoc CPU diagnostics only. Never tunes clusters or selects favorable queries."""
from importlib import import_module
from pathlib import Path
from collections import Counter
import argparse,csv,json,sys,time
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
M=import_module('experiments.02_research.07_treerag_reproduction.semantic_tree_v1.run_cpu')

def analyze(run):
    start=time.monotonic();manifest=M.read(run/'manifest.json');M.verify(manifest['files']+manifest['frozen_inputs'])
    qs=M.rows(run/'queries.jsonl');cs=M.rows(run/'chunk_registry.jsonl');pos={c['candidate_id']:i for i,c in enumerate(cs)}
    x=M.np.load(M.INDEX/'vectors.npy',allow_pickle=False);qv=M.np.load(run/'query_vectors.npy',allow_pickle=False)
    tree=M.np.load(run/'tree_arrays.npz',allow_pickle=False);fine=tree['fine_labels']
    pairs=M.rows(run/'candidate_overlap.jsonl');candidates=M.rows(run/'candidate_results.jsonl')
    out=[]
    for j,q in enumerate(qs):
        # A diagnostic of candidate membership, not an extra reranked arm.
        flat128=set(M.rank(x@qv[j])[:128])
        for r in [r for r in candidates if r['question_id']==q['question_id']]:
            indices=r['indices'];docs=Counter(cs[i]['document_id'] for i in indices)
            out.append(dict(question_id=q['question_id'],method=r['method'],candidate_count=len(indices),
                overlap_with_unreranked_flat128=len(set(indices)&flat128),
                jaccard_with_unreranked_flat128=len(set(indices)&flat128)/len(set(indices)|flat128),
                same_document_as_seed_added=r['added_same_document_as_seed'],
                novel_document_added=len(r['added_ids'])-r['added_same_document_as_seed'],
                max_single_document_candidate_share=max(docs.values())/len(indices),
                added_from_related_fine_clusters=sum(int(fine[i]) in r.get('paths',{}).get('C_related_fine_clusters',[]) for i in indices[20:]) if r['method']=='C' else None))
    summary={}
    for method in ('A','B','C'):
        rs=[r for r in out if r['method']==method]
        summary[method]={key:float(M.np.mean([r[key] for r in rs])) for key in (
            'overlap_with_unreranked_flat128','jaccard_with_unreranked_flat128','same_document_as_seed_added','novel_document_added','max_single_document_candidate_share')}
    summary['pairs']={a+'_'+b:dict(mean_jaccard=float(M.np.mean([r['jaccard'] for r in pairs if r['left']==a and r['right']==b]))) for a,b in [('A','B'),('A','C'),('B','C')]}
    summary['interpretation_limits']=['Unreranked Flat128 membership only; not a fourth model run','No medical correctness assigned','Single fixed setting; no tuning from these proxy scores']
    M.jsonl(run/'candidate_diagnostics.jsonl',out)
    with (run/'candidate_diagnostics.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    if (run/'rerank_results.jsonl').exists():
        rows=M.rows(run/'rerank_results.jsonl');joined=[]
        for q in qs:
            z=dict(question_id=q['question_id'],question=q['question'])
            for r in [r for r in rows if r['question_id']==q['question_id']]:
                key=r['method'];z[key+'_candidates']=r['candidate_count'];z[key+'_source_proxy_coverage']=r['metrics']['source_proxy_document_coverage']
                z[key+'_top20_documents']=r['metrics']['unique_documents'];z[key+'_top20_tokens']=r['final_original_text_tokens'];z[key+'_added_beyond_seed']=len(r['added_beyond_flat_seed'])
                z[key+'_top20_ids']=json.dumps(r['final_ids'])
            joined.append(z)
        with (run/'per_question_comparison.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(joined[0]));w.writeheader();w.writerows(joined)
    summary['seconds']=time.monotonic()-start;summary['new_model_calls']=0;M.write(run/'diagnostic_summary.json',summary)
    lines=['# 候选来源与预算诊断','',
        '仅复用保存的向量和候选；没有新模型调用，没有根据结果改变聚类参数或题单。Flat128只用于集合相似性检查，未成为第四个重排实验。',
        '', '| 方案 | 平均与Flat128交集 | 平均集合Jaccard | 新增块中来自种子已有文档 | 新增块中来自其他文档 | 单一文档最大占比 |', '|---|---:|---:|---:|---:|---:|']
    for m in ('A','B','C'):
        d=summary[m];lines.append(f'| {m} | {d["overlap_with_unreranked_flat128"]:.2f} | {d["jaccard_with_unreranked_flat128"]:.3f} | {d["same_document_as_seed_added"]:.2f} | {d["novel_document_added"]:.2f} | {d["max_single_document_candidate_share"]:.2%} |')
    lines+=['','如果C与Flat128大量重合，当前收益可能部分来自扩大候选预算；若要证明“树本身”有效，仍需同候选/实际打分预算的独立Flat128对照。本轮不自动追加。',
        '相同文档新增块可能补上下文，也可能重复；这里只统计来源身份，不将其自动判为医学噪声。不同文档或不同簇也不自动代表不同立场。',
        '', '候选集合平均Jaccard：'+json.dumps(summary['pairs'],ensure_ascii=False)]
    (run/'diagnostic_notes.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',type=Path,default=M.DEFAULT);n=a.parse_args();analyze(n.run.resolve())
