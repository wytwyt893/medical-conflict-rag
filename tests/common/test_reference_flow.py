"""Span retention uses original offsets and cannot borrow another source's text."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[2] / "experiments/01_baseline/04_pipeline_qa/cpgqa_reference_flow.py"
SPEC = importlib.util.spec_from_file_location("reference_flow", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ReferenceFlowTests(unittest.TestCase):
    reference = {"chunk_id": "v1:doc", "char_start": 0, "char_end": 7}

    def test_whole_reference_with_exact_offsets(self):
        self.assertTrue(MODULE.span_covered(self.reference, [{"candidate_id": "v1:doc", "start": 0, "end": 7}], "one two"))

    def test_source_identity_cannot_be_replaced_by_same_text(self):
        self.assertFalse(MODULE.span_covered(self.reference, [{"candidate_id": "v2:doc", "start": 0, "end": 7}], "one two"))

    def test_two_spans_may_omit_only_whitespace(self):
        self.assertTrue(MODULE.span_covered(self.reference, [{"candidate_id": "v1:doc", "start": 0, "end": 3},
            {"candidate_id": "v1:doc", "start": 4, "end": 7}], "one two"))

    def test_missing_word_is_not_full_span_coverage(self):
        self.assertFalse(MODULE.span_covered(self.reference, [{"candidate_id": "v1:doc", "start": 0, "end": 3}], "one two"))

    def test_invalid_reference_offset_is_not_silently_clipped(self):
        with self.assertRaises(ValueError):
            MODULE.span_covered(self.reference, [], "short")


if __name__ == "__main__":
    unittest.main()
