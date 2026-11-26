"""Route A: BGE seeds, original structural/optional topic neighbors, joint rerank.

Original Chunk IDs/text/sources are the final SetR candidates. Optional labels
never filter a Chunk or turn different patient conditions into a joint claim.
The bounded-pool policy is explicit and records every omitted structural neighbor.
"""
from collections import defaultdict
from copy import deepcopy
from math import isfinite
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'src'))
from medical_conflict_rag.contracts import IdentityError, RetrievalHit
from medical_conflict_rag.retrieval import _vectors


class StructuredRetriever:
    def __init__(self, tree, index, encoder, reranker, *, rows=(), labels=(), max_pool=128, final_top_k=20):
        if index.spec != encoder.spec:
            raise IdentityError('Tree query encoder differs from the frozen BGE index')
        if type(max_pool) is not int or max_pool < 20 or type(final_top_k) is not int or not 1 <= final_top_k <= 20:
            raise ValueError('Explicit structural pool and final <=20 required')
        self.tree, self.index, self.encoder, self.reranker = tree, index, encoder, reranker
        self.max_pool, self.final_top_k = max_pool, final_top_k
        self.ids = index.candidate_ids; self.position = {cid: i for i, cid in enumerate(self.ids)}
        if set(self.ids) != set(tree.candidates):
            raise IdentityError('Tree and dense index canonical scope differ')
        if any(item.candidate != tree.candidates[item.candidate.candidate_id] for item in index._items):
            raise IdentityError('Tree/index original Chunk text or metadata changed')
        self.rows = {r['unit_id']: r for r in rows}
        self.topic_members = defaultdict(set); self.topics_by_chunk = defaultdict(set)
        for label in labels:
            if label.get('source_checks_passed') is not True:
                continue
            if label.get('hard_filter_allowed') is not False:
                raise IdentityError('Medical labels must be navigation-only')
            row = self.rows.get(label['unit_id'])
            if row is None or row['document_id'] != label['document_id'] or row['source_key'][3] != label['source_file_hash']:
                raise IdentityError('Label cannot be mapped to the current original row/source')
            for cid in row['parent_chunk_ids']:
                c = tree.candidates.get(cid)
                if (c is None or c.source.document_id != row['document_id']
                        or c.source.version != row['source_key'][1] or c.source.dataset != row['source_key'][2]
                        or c.structure_refs['source_sha256'] != row['source_key'][3]):
                    raise IdentityError('Cross-source original row mapping')
                for topic in label['topics']:
                    key = tuple(row['source_key']), topic['value']
                    self.topics_by_chunk[cid].add(key); self.topic_members[key].add(cid)
        self.last_trace = None

    def retrieve(self, query, turn):
        if not isinstance(query, str) or not query.strip() or type(turn) is not int or turn < 1:
            raise ValueError('Exact nonempty retrieval query and positive turn required')
        vector = _vectors(self.encoder.encode([query]), 1, self.index.spec.dimension)[0]
        if self.encoder.spec != self.index.spec:
            raise IdentityError('Query encoder identity changed')
        scores = self.index._vectors @ vector
        order = np.argsort(-scores, kind='stable')
        seeds = [self.ids[int(i)] for i in order[:20]]
        expanded = set(seeds); paths = []
        for cid in seeds:
            parent = self.tree.nodes[self.tree.leaf_by_chunk[cid]]['parent_id']
            siblings = self.tree.leaf_descendants(parent)
            expanded.update(siblings)
            topic_ids = set()
            for key in self.topics_by_chunk.get(cid, ()):
                topic_ids.update(self.topic_members[key])
            expanded.update(topic_ids)
            paths.append(dict(seed_id=cid, original_parent=parent, structural_neighbors=siblings,
                              optional_topic_neighbors=sorted(topic_ids, key=self.position.get)))
        # Keep seed20. Within structural neighbors use the SAME BGE vector scores
        # only to bound the pool; the final score is the independent reranker's.
        extras = [self.ids[int(i)] for i in order if self.ids[int(i)] in expanded and self.ids[int(i)] not in seeds]
        pool = seeds + extras[:max(0, self.max_pool - len(seeds))]
        omitted = extras[max(0, self.max_pool - len(seeds)):]
        canonical = tuple(deepcopy(self.tree.candidates[cid]) for cid in pool)
        scored = list(self.reranker(query, canonical))
        if any(c != self.tree.candidates[c.candidate_id] for c in canonical):
            raise IdentityError('Reranker changed original Chunk text/source')
        if (len(scored) != len(pool) or len({cid for cid, _ in scored}) != len(pool)
                or {cid for cid, _ in scored} != set(pool)
                or any(type(s) not in (int, float) or not isfinite(s) for _, s in scored)):
            raise IdentityError('Reranker lost/repeated/invented IDs or scores')
        position = {cid: i for i, cid in enumerate(pool)}
        ranked = sorted(scored, key=lambda x: (-x[1], position[x[0]]))
        final = ranked[:self.final_top_k]
        self.last_trace = dict(method='tree_route_a_original_structure', query=query, turn=turn,
            seed_ids=seeds, seed_scores=[dict(candidate_id=cid, score=float(scores[self.position[cid]])) for cid in seeds],
            structural_paths=paths, expanded_candidate_count=len(expanded),
            pool_ids=pool, max_pool=self.max_pool, omitted_neighbor_ids=omitted,
            pool_bge_scores=[dict(candidate_id=cid, score=float(scores[self.position[cid]])) for cid in pool],
            bounding_policy='keep_seed20_then_BGE_relevance_within_structural_neighbors',
            final_score_kind='independent_joint_reranker', rerank_scores=[dict(candidate_id=k, score=v) for k, v in ranked],
            final_ids=[k for k, _ in final], label_hard_filter_used=False,
            qwen_query_intent_used=False, generated_text_used_as_evidence=False)
        return tuple(RetrievalHit(deepcopy(self.tree.candidates[cid]), i, float(score))
                     for i, (cid, score) in enumerate(final, 1))
