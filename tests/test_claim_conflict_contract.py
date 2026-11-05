"""A potential relation is an external annotation, not a detected medical conflict."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "experiments/02_research/06_conflict_provenance/claim_conflict_contract.py"
SPEC = importlib.util.spec_from_file_location("claim_contract", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from medical_conflict_rag.contracts import Candidate, IdentityError, SourceRef


class ClaimContractTests(unittest.TestCase):
    def setUp(self):
        self.c = Candidate("c", "First claim. Second claim.", SourceRef("d", "v1"))
        self.left = MODULE.anchored_claim(self.c, 0, 12)
        self.right = MODULE.anchored_claim(self.c, 13, len(self.c.text))
        self.registry = MODULE.ClaimRegistryDraft()

    def record(self, parties):
        self.registry.record_potential("relation", parties, {"c": self.c}, reporter="fixture", note="external", turn=1)

    def test_distinct_claims_in_one_paragraph_are_expressible(self):
        self.record([self.left, self.right])
        self.assertEqual(len(self.registry.records["relation"]["candidate_ids"]), 1)
        self.assertFalse(self.registry.records["relation"]["clinical_truth_verified"])

    def test_duplicate_claim_not_two_parties(self):
        with self.assertRaises(IdentityError):self.record([self.left, self.left])

    def test_other_version_cannot_reuse_source_identity(self):
        other = Candidate("c", self.c.text, SourceRef("d", "v2"))
        with self.assertRaises(IdentityError):self.record([MODULE.anchored_claim(other, 0, 12), self.right])

    def test_exit_changes_visibility_without_deleting_claims(self):
        self.record([self.left, self.right])
        view = self.registry.view([], [])
        self.assertEqual(len(view["records"]), 1)
        self.assertFalse(view["records"][0]["visibility"][0]["in_working_set"])

    def test_larger_original_quote_can_cover_claim(self):
        self.record([self.left, self.right])
        whole = MODULE.anchored_claim(self.c, 0, len(self.c.text))
        view = self.registry.view(["c"], [whole])
        self.assertEqual(view["records"][0]["visibility"][1]["evidence_ids_covering_whole_claim"], [whole.evidence_id])

    def test_visible_other_version_is_an_identity_error(self):
        self.record([self.left, self.right])
        other = Candidate("c", self.c.text, SourceRef("d", "v2"))
        with self.assertRaises(IdentityError):
            self.registry.view(["c"], [MODULE.anchored_claim(other, 0, 12)])

    def test_returned_view_cannot_rewrite_registry_history(self):
        self.record([self.left, self.right])
        snapshot = self.registry.view(["c"], [self.left])
        snapshot["records"][0]["parties"].clear()
        snapshot["history"].clear()
        self.assertEqual(len(self.registry.view([], [])["records"][0]["parties"]), 2)
        self.assertEqual(len(self.registry.changes), 1)


if __name__ == "__main__":
    unittest.main()
