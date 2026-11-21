"""图节点/描述到原Chunk的独立映射；不导入官方run.py、不连接数据库或LLM。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
T = import_module('experiments.02_research.07_treerag_reproduction.tree_index')
S = import_module('experiments.02_research.06_conflict_provenance.structure_contract')
from medical_conflict_rag.contracts import IdentityError, RetrievalHit
from medical_conflict_rag.data import fingerprint


class GraphSourceLedger:
    def __init__(self, candidates, units, *, revision):
        self.candidates = {c.candidate_id: c for c in candidates}
        if len(self.candidates) != len(candidates): raise IdentityError('Duplicate graph corpus ID')
        bound = []
        for unit in units:
            if set(unit) != {'unit_id', 'kind', 'text', 'supports'} or not unit['supports']:
                raise IdentityError('Graph unit needs explicit source supports')
            ids = []
            for support in unit['supports']:
                if set(support) != {'chunk_id', 'start', 'end', 'quote'}:
                    raise IdentityError('Invalid graph source anchor fields')
                c = self.candidates.get(support['chunk_id']); a, b = support['start'], support['end']
                if (c is None or type(a) is not int or type(b) is not int or
                    not 0 <= a < b <= len(c.text) or c.text[a:b] != support['quote']):
                    raise IdentityError('Graph unit quote/span is not original corpus text')
                if c.candidate_id not in ids: ids.append(c.candidate_id)
            bound.append(S.BackendUnit(unit['unit_id'], unit['kind'], unit['text'], tuple(ids)))
        self.adapter = S.ProvenanceAdapter('medgraphrag_fixed_benchmark_adaptation', revision, candidates, bound)

    def recover(self, hits, *, max_expanded):
        if type(max_expanded) is not int or max_expanded < 1:
            raise ValueError('Explicit graph expansion budget required')
        recovered, trace = self.adapter.recover(hits)
        if len(recovered) > max_expanded:
            raise IdentityError('Graph source expansion exceeds explicit budget; no silent truncation')
        trace['source_support_level'] = 'anchored_association_not_medical_relation_gold'
        return recovered, trace


class GraphRetriever:
    def __init__(self, ledger, backend, reranker, *, max_expanded, final_top_k=20):
        if type(final_top_k) is not int or not 1 <= final_top_k <= 20:
            raise ValueError('SetR TopK must be <=20')
        self.ledger, self.backend, self.reranker = ledger, backend, reranker
        self.max_expanded, self.final_top_k = max_expanded, final_top_k
        self.last_trace = None

    def retrieve(self, query, turn):
        raw = self.backend.retrieve(query, turn) # 必须是已登记的图单元ID，不按返回字符串猜Chunk。
        recovered, trace = self.ledger.recover(raw, max_expanded=self.max_expanded)
        candidates = tuple(h.candidate for h in recovered)
        scores = self.reranker(query, candidates)
        order = {c.candidate_id: i for i, c in enumerate(candidates)}
        if (len(scores) != len(candidates) or len({cid for cid, _ in scores}) != len(scores)
                or {cid for cid, _ in scores} != set(order)):
            raise IdentityError('Graph reranker dropped, repeated or invented source chunks')
        if any(type(score) not in {int, float} or not isfinite(score) for _, score in scores):
            raise IdentityError('Invalid graph rerank score')
        ranked = sorted(scores, key=lambda row: (-row[1], order[row[0]])); by_id = {c.candidate_id: c for c in candidates}
        final = tuple(RetrievalHit(by_id[cid], i, float(score))
                      for i, (cid, score) in enumerate(ranked[:self.final_top_k], 1))
        self.last_trace = dict(query=query, turn=turn, graph_sources=trace,
            rerank_scores=[dict(candidate_id=cid, score=s) for cid, s in ranked],
            final_ids=[h.candidate.candidate_id for h in final], final_score_kind='reranker_only')
        return final


def prepare(path, output):
    path = path.resolve(); output = output.resolve()
    if not path.is_relative_to(ROOT/'artifacts/data') or not output.is_relative_to(ROOT/'artifacts/runs') or output.exists():
        raise ValueError('Use original project corpus and a new run directory')
    before = fingerprint(path); candidates = T.load_corpus(path)
    output.mkdir(parents=True)
    with (output/'chunk_sources.jsonl').open('x') as f:
        for i, c in enumerate(candidates):
            row = dict(chunk_id=c.candidate_id, corpus_order=i, document_id=c.source.document_id,
                source=asdict(c.source), text_sha256=T.digest(c.text), candidate_sha256=T.digest(asdict(c)),
                length=len(c.text), source_sha256=c.structure_refs.get('source_sha256'),
                source_map=c.structure_refs.get('source_map'), graph_unit_ids=[], graph_status='not_built')
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    if before != fingerprint(path): raise IdentityError('Original corpus changed')
    summary = dict(mode='graph_source_catalog_only_not_clinical_graph', chunks=len(candidates),
        documents=len({c.source.document_id for c in candidates}), graph_nodes=0, clinical_edges=0,
        source=dict(path=str(path.relative_to(ROOT)), **before), catalog=fingerprint(output/'chunk_sources.jsonl'),
        scope='same_benchmark_corpus_no_MedC_K_or_UMLS', labels_read=False,
        gpu=False, api=False, database_connected=False, upstream_run_imported=False)
    (output/'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); prepare(args.corpus, args.output)
