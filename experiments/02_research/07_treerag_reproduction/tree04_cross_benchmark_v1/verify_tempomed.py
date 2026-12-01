"""Read-only verification of the already completed TempoMed G4 build."""
from importlib import import_module
from collections import Counter
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B=import_module('experiments.02_research.07_treerag_reproduction.tree04_cross_benchmark_v1.build')
R=import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.retriever')

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=B.DEFAULT/'tempomed_existing_audit.json');a=p.parse_args()
    if a.output.exists():raise FileExistsError('Keep prior audit receipt unchanged')
    start=time.monotonic()
    directory=ROOT/'artifacts/runs/02_research/07_treerag_reproduction'
    readiness=directory/'tree_a_full_readiness_20261124_03/readiness.json'
    old=B.read(readiness);records=list(old['exact_source_files'].values())+[old[k] for k in ('original_corpus','native_tree_manifest','index_manifest')]
    verified=[]
    for r in records:
        if B.fingerprint(ROOT/r['path'])!={k:r[k] for k in ('bytes','sha256')}:raise B.IdentityError('Existing TempoMed source changed:'+r['path'])
        verified.append(r)
    tree=B.T.TreeIndex.load(directory/'native_structure_20261120_01')
    index=ROOT/old['index_manifest']['path'];index=index.parent
    spec=B.EncoderSpec(**B.read(index/'manifest.json')['encoding'])
    dense=B.DenseIndex.load(index,tuple(B.CorpusItem(c,c.text) for c in tree.candidates.values()),spec)
    # Constructor-only compatibility check. No Query, model, encoder or reranker call.
    class EncoderIdentity:
        def __init__(self,spec):self.spec=spec
        def encode(self,*args):raise AssertionError('No new encoding authorized by this CPU audit')
    def no_rerank(*args):raise AssertionError('No new reranking in CPU audit')
    R.StructuredRetriever(tree,dense,EncoderIdentity(spec),no_rerank)
    if len(tree.candidates)!=35906 or len({c.source.document_id for c in tree.candidates.values()})!=557:raise B.IdentityError('TempoMed scope changed')
    B.write(a.output,dict(state='verified_existing_build',checked_at=B.stamp(),documents=557,chunks=35906,
        nodes=len(tree.nodes),node_kinds=dict(Counter(n['kind'] for n in tree.nodes.values())),
        vector_rows=len(dense.candidate_ids),dimension=spec.dimension,
        native_tree=B.local(directory/'native_structure_20261120_01'),index=B.local(index),
        checked_sources=verified,nodes_file=B.fingerprint(directory/'native_structure_20261120_01/nodes.jsonl'),
        vector_file=B.fingerprint(index/'vectors.npy'),readiness_record=B.fingerprint(readiness),
        raw_source_files_verified=len(old['exact_source_files']),new_gpu_calls=0,new_model_calls=0,
        new_encodings=0,retrieval_or_QA_executed=False,elapsed_seconds=time.monotonic()-start,
        scope='Existing native tree and exact BGE index verified; no new semantic grouping or benchmark run'))
    print(json.dumps(dict(state='verified',documents=557,chunks=35906,nodes=len(tree.nodes),seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__':main()
