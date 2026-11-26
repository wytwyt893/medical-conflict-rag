"""A topic wording fix must not launder an unsupported clinical condition."""
from copy import deepcopy
from importlib import import_module
from unittest.mock import patch
import unittest

M = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.labels')


class NavigationLabelTests(unittest.TestCase):
    def test_topic_variant_preserves_label_ref_and_original_error_record(self):
        payload = dict(topics=[dict(value='rapid_antigen_testing', ref='C2')])
        source = dict(spans=dict(C2=dict(text='rapid antigen tests')))
        original = dict(schema_valid=True, errors=[dict(code='unsupported_label', field='rapid_antigen_testing', ref='C2')])
        before = deepcopy(original)
        with patch.object(M.V, 'anchored_quote', return_value=dict(quote='rapid antigen tests')):
            result = M.validate_variant(payload, source, original, object())
        self.assertTrue(result['source_checks_passed'])
        self.assertEqual(original, before)
        self.assertIs(result['hard_filter_allowed'], False)
        self.assertIs(result['human_verified'], False)

    def test_topic_variant_never_removes_a_clinical_evidence_error(self):
        payload = dict(topics=[dict(value='rapid_antigen_testing', ref='C2')])
        source = dict(spans=dict(C2=dict(text='rapid antigen tests')))
        wrong = dict(code='unsupported_label', field='infection_status', ref='C2')
        original = dict(schema_valid=True, errors=[dict(code='unsupported_label', field='rapid_antigen_testing', ref='C2'), wrong])
        with patch.object(M.V, 'anchored_quote', return_value=dict(quote='rapid antigen tests')):
            result = M.validate_variant(payload, source, original, object())
        self.assertFalse(result['source_checks_passed'])
        self.assertEqual(result['remaining_errors'], [wrong])


if __name__ == '__main__': unittest.main()
