"""Meaningful provenance boundaries for future structured backend integration."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ENTRY = ROOT / "experiments/02_research/06_conflict_provenance/structure_contract.py"
SPEC = importlib.util.spec_from_file_location("structure_contract", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
from medical_conflict_rag.contracts import Candidate, IdentityError, LoopConfig, SourceRef
from medical_conflict_rag.pipeline import CandidateHistory, LoopState, make_pool


class StructureContractTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [Candidate("v1:p", "same original text", SourceRef("guideline", "v1")),
                           Candidate("v2:p", "same original text", SourceRef("guideline", "v2"))]

    def adapter(self):
        return MODULE.ProvenanceAdapter("fixture", "index1", self.candidates, [
            MODULE.BackendUnit("n1", "generated_summary", "derived text", ("v1:p", "v2:p")),
            MODULE.BackendUnit("n2", "graph_description", "other derived text", ("v1:p",))])

    def test_same_text_different_versions_are_distinct(self):
        hits, _ = self.adapter().recover([MODULE.UnitHit("n1", 1)])
        self.assertEqual([hit.candidate.source.version for hit in hits], ["v1", "v2"])

    def test_generated_text_does_not_replace_original_evidence(self):
        hits, trace = self.adapter().recover([MODULE.UnitHit("n1", 1)])
        self.assertTrue(all(hit.candidate.text == "same original text" for hit in hits))
        self.assertEqual(trace["raw_units"][0]["text"], "derived text")
        self.assertFalse(trace["clinical_support_verified"])

    def test_different_traversal_keeps_stable_candidate_identity(self):
        adapter = self.adapter()
        first, _ = adapter.recover([MODULE.UnitHit("n1", 1)])
        second, _ = adapter.recover([MODULE.UnitHit("n2", 1)])
        history = CandidateHistory()
        history.ingest(first, 1, "q1")
        history.ingest(second, 2, "q2")
        self.assertEqual(len(history.ids), 2)
        self.assertEqual(first[0].candidate, second[0].candidate)

    def test_unanchored_or_unknown_source_unit_is_rejected(self):
        for ids in [(), ("missing",)]:
            with self.assertRaises(IdentityError):
                MODULE.ProvenanceAdapter("fixture", "index", self.candidates,
                    [MODULE.BackendUnit("n", "graph_description", "derived", ids)])

    def test_changed_text_cannot_be_marked_original(self):
        with self.assertRaises(IdentityError):
            MODULE.ProvenanceAdapter("fixture", "index", self.candidates,
                [MODULE.BackendUnit("n", "original_passage", "rewritten", ("v1:p",))])

    def test_unknown_hit_fails_instead_of_guessing_source(self):
        with self.assertRaises(IdentityError):
            self.adapter().recover([MODULE.UnitHit("missing", 1)])

    def test_duplicate_backend_hits_are_not_silently_dropped(self):
        with self.assertRaises(IdentityError):
            self.adapter().recover([MODULE.UnitHit("n1", 1), MODULE.UnitHit("n1", 2)])

    def test_duplicate_sources_across_units_keep_expansion_trace(self):
        hits, trace = self.adapter().recover([MODULE.UnitHit("n1", 1), MODULE.UnitHit("n2", 2)])
        self.assertEqual(len(hits), 2)
        self.assertEqual(len(trace["source_expansion_occurrences"]), 3)

    def test_all_expanded_sources_in_history_but_only_20_in_pool(self):
        candidates = [Candidate(str(i), "original " + str(i), SourceRef("d", str(i))) for i in range(30)]
        adapter = MODULE.ProvenanceAdapter("fixture", "index", candidates,
            [MODULE.BackendUnit("n", "generated_summary", "derived", tuple(row.candidate_id for row in candidates))])
        hits, _ = adapter.recover([MODULE.UnitHit("n", 1)])
        state = LoopState("q1", "q")
        state.history.ingest(hits, 1, "q")
        pool = make_pool(state, hits, LoopConfig("B", 20, 6, 4, "old_first", "retrieval_batch"), 1, set())
        self.assertEqual((len(state.history.ids), len(pool)), (30, 20))

    def test_caller_mutation_does_not_change_catalog(self):
        adapter = self.adapter()
        first, _ = adapter.recover([MODULE.UnitHit("n1", 1)])
        first[0].candidate.structure_refs.clear()
        second, _ = adapter.recover([MODULE.UnitHit("n1", 1)])
        self.assertIn("backend_catalog", second[0].candidate.structure_refs)


if __name__ == "__main__":
    unittest.main()
