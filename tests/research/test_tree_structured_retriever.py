"""Synthetic CPU arrays test source preservation and bounded candidate expansion."""
from importlib import import_module
import unittest
from types import SimpleNamespace
import numpy as np

M = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.retriever')
T = import_module('experiments.02_research.07_treerag_reproduction.tree_index')
from medical_conflict_rag.contracts import Candidate, SourceRef, IdentityError
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.retrieval import DenseIndex, EncoderSpec


def fixture(reranker=None, *, rows=(), labels=()):
    cs = tuple(Candidate(f'synthetic:{i}', f'Synthetic original {i}',
        SourceRef('synthetic:doc', section_path=('Synthetic title', 'Synthetic section')),
        dict(source_sha256='a'*64, source_map=[])) for i in range(30))
    spec = EncoderSpec('synthetic_test', 'synthetic_revision', 'b'*64, 2, 8192, 'float32', True)
    vectors = np.array([[1., 0.]] * 30, dtype=np.float32)
    index = DenseIndex(tuple(CorpusItem(c, c.text) for c in cs), vectors, spec)
    calls = []
    encoder = SimpleNamespace(spec=spec, encode=lambda texts: calls.extend(texts) or np.array([[1., 0.]], dtype=np.float32))
    tree = T.TreeIndex.native(cs)
    reranker = reranker or (lambda q, candidates: [(c.candidate_id, float(i)) for i, c in enumerate(candidates)])
    r = M.StructuredRetriever(tree, index, encoder, reranker, rows=rows, labels=labels, max_pool=24)
    return r, encoder, calls


class StructuredRetrieverTests(unittest.TestCase):
    def test_bounded_pool_keeps_seed20_and_records_omitted_neighbors(self):
        r, _, _ = fixture(); hits = r.retrieve('Synthetic query', 1)
        self.assertEqual(len(hits), 20)
        self.assertEqual(len(r.last_trace['pool_ids']), 24)
        self.assertEqual(len(r.last_trace['omitted_neighbor_ids']), 6)
        self.assertTrue(set(r.last_trace['seed_ids']).issubset(r.last_trace['pool_ids']))
        self.assertEqual(hits[0].candidate.candidate_id, 'synthetic:23')
        self.assertTrue(all(h.candidate == r.tree.candidates[h.candidate.candidate_id] for h in hits))

    def test_encoder_is_the_actual_seed_encoder_and_full_gap_query_is_unchanged(self):
        r, encoder, calls = fixture()
        query = 'Synthetic original question\nGap 1:\nRequirement: full synthetic requirement'
        r.retrieve(query, 2)
        self.assertIs(r.encoder, encoder)
        self.assertIs(r.encoder.spec.simulation, True)
        self.assertEqual(calls, [query])
        self.assertEqual(r.last_trace['query'], query)
        self.assertIs(r.last_trace['label_hard_filter_used'], False)

    def test_reranker_cannot_drop_repeat_or_invent_sources(self):
        for bad in [lambda q, cs: [], lambda q, cs: [(c.candidate_id, float('nan')) for c in cs],
                    lambda q, cs: [('invented', 1.) for c in cs]]:
            r, _, _ = fixture(bad)
            with self.assertRaises(IdentityError): r.retrieve('Synthetic query', 1)

    def test_cross_source_navigation_label_is_rejected(self):
        row = dict(unit_id='synthetic_unit', document_id='other_doc', source_key=['other_doc', None, 'synthetic', 'a'*64], parent_chunk_ids=['synthetic:0'])
        label = dict(unit_id='synthetic_unit', source_checks_passed=True, hard_filter_allowed=False,
                     document_id='other_doc', source_file_hash='a'*64, topics=[])
        with self.assertRaises(IdentityError): fixture(rows=[row], labels=[label])

    def test_same_text_hash_does_not_allow_cross_version_navigation(self):
        row=dict(unit_id='synthetic_unit',document_id='synthetic:doc',source_key=['synthetic:doc','other_version',None,'a'*64],parent_chunk_ids=['synthetic:0'])
        label=dict(unit_id='synthetic_unit',source_checks_passed=True,hard_filter_allowed=False,
                   document_id='synthetic:doc',source_file_hash='a'*64,topics=[])
        with self.assertRaises(IdentityError):fixture(rows=[row],labels=[label])


if __name__ == '__main__': unittest.main()
