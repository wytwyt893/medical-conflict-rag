"""独立树Retriever端口：外部提供编码/意图/重排后端，不选择真实模型。"""
from math import isfinite
import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from medical_conflict_rag.contracts import IdentityError, RetrievalHit


class TreeRetriever:
    def __init__(self, tree, seed_retriever, intent_backend, reranker, *, max_expanded, final_top_k=20):
        if type(max_expanded) is not int or max_expanded < 1 or type(final_top_k) is not int or not 1 <= final_top_k <= 20:
            raise ValueError('Explicit expansion budget and final TopK<=20 required')
        self.tree, self.seeds, self.intent, self.reranker = tree, seed_retriever, intent_backend, reranker
        self.max_expanded, self.final_top_k = max_expanded, final_top_k
        self.last_trace = None

    def retrieve(self, query, turn):
        seeds = self.seeds.retrieve(query, turn)
        if [h.rank for h in seeds] != list(range(1, len(seeds)+1)):
            raise IdentityError('Seed ranks are not continuous')
        for h in seeds:
            if h.candidate != self.tree.candidates.get(h.candidate.candidate_id):
                raise IdentityError('Seed candidate differs from original tree corpus')
        intent = self.intent(query) # 显式后端；不把S2G verdict当意图。
        ids, trace = self.tree.expand([h.candidate.candidate_id for h in seeds], intent=intent, max_expanded=self.max_expanded)
        candidates = tuple(copy.deepcopy(self.tree.candidates[cid]) for cid in ids)
        # 重排是单独的依赖；不擅自以向量排名/SetR代替。
        scored = self.reranker(query, candidates)
        if any(c != self.tree.candidates[c.candidate_id] for c in candidates):
            raise IdentityError('Reranker changed canonical candidate metadata')
        if len(scored) != len(ids) or len({cid for cid, _ in scored}) != len(ids) or {cid for cid, _ in scored} != set(ids):
            raise IdentityError('Reranker dropped, repeated or invented candidates')
        if any(type(score) not in {int, float} or not isfinite(score) for _, score in scored):
            raise IdentityError('Invalid rerank score')
        order = {cid: i for i, cid in enumerate(ids)}
        ranked = sorted(scored, key=lambda x: (-x[1], order[x[0]]))
        final = ranked[:self.final_top_k]
        self.last_trace = dict(query=query, turn=turn, seeds=[dict(candidate_id=h.candidate.candidate_id,
            rank=h.rank, score=h.score) for h in seeds], tree_expansion=trace,
            rerank_scores=[dict(candidate_id=cid, score=s) for cid, s in ranked], final_ids=[cid for cid, _ in final],
            final_score_kind='reranker_only', final_top_k=self.final_top_k)
        return tuple(RetrievalHit(copy.deepcopy(self.tree.candidates[cid]), i, float(score)) for i, (cid, score) in enumerate(final, 1))
