"""Supplied-index control flow, not TreeRAG clinical or model performance."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[2] / "experiments/02_research/05_treerag_interface/tree_traversal_contract.py"
SPEC = importlib.util.spec_from_file_location("tree_contract", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from medical_conflict_rag.contracts import IdentityError


class TreeTraversalContractTests(unittest.TestCase):
    def setUp(self):
        self.tree = MODULE.SuppliedTreeIndex({"group1": ["a", "b"], "group2": ["c", "d"]})

    def test_non_summary_branch_keeps_initial_nodes(self):
        result, _ = self.tree.traverse(["a", "c"], summarization_intent=False)
        self.assertEqual(result, ("a", "c"))

    def test_group_to_leaves(self):
        result, _ = self.tree.traverse(["group1"], summarization_intent=True)
        self.assertEqual(result, ("a", "b"))

    def test_leaf_to_group_to_leaves(self):
        result, _ = self.tree.traverse(["b"], summarization_intent=True)
        self.assertEqual(result, ("a", "b"))

    def test_same_group_not_counted_twice(self):
        result, trace = self.tree.traverse(["a", "b"], summarization_intent=True)
        self.assertEqual(result, ("a", "b"))
        self.assertEqual(len(trace["expansions"]), 2)

    def test_no_silent_20_source_truncation(self):
        tree = MODULE.SuppliedTreeIndex({"group": [str(i) for i in range(30)]})
        result, _ = tree.traverse(["0"], summarization_intent=True)
        self.assertEqual(len(result), 30)

    def test_unknown_nodes_and_ambiguous_groups_rejected(self):
        with self.assertRaises(IdentityError):
            self.tree.traverse(["missing"], summarization_intent=True)
        with self.assertRaises(IdentityError):
            MODULE.SuppliedTreeIndex({"g1": ["a"], "g2": ["a"]})


if __name__ == "__main__":
    unittest.main()
