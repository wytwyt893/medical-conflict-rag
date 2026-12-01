"""CPU guards: a repair must not change successful rows or improve the denominator."""
from copy import deepcopy
from importlib import import_module
import unittest

audit = import_module('experiments.03_benchmark.common.experiment_table_audit')


class TableAuditTests(unittest.TestCase):
    def setUp(self):
        self.original = [
            {'question_id': 'kept', 'stop_reason': 'sufficient', 'answer': {'answer': 'A'}},
            {'question_id': 'retry', 'stop_reason': 'invalid_setr_output', 'answer': None},
        ]
        # Repair may remain invalid; never discard it from the full denominator.
        self.repair = [{'question_id': 'retry', 'stop_reason': 'invalid_extractor_output', 'answer': None}]
        self.merged = [self.original[0], self.repair[0]]

    def test_exact_replacement_preserves_still_invalid_result(self):
        result = audit.checked_merge(self.original, self.repair, self.merged)
        self.assertEqual((result['repaired'], result['untouched']), (1, 1))

    def test_no_modification_to_original_success(self):
        changed = deepcopy(self.merged)
        changed[0]['answer']['answer'] = 'B'
        with self.assertRaises(ValueError):
            audit.checked_merge(self.original, self.repair, changed)

    def test_missing_extra_or_duplicate_repair_rejected(self):
        for repair in [[], self.repair * 2, self.repair + [self.original[0]]]:
            with self.subTest(repair=repair), self.assertRaises(ValueError):
                audit.checked_merge(self.original, repair, self.merged)

    def test_missing_duplicate_or_unapplied_merged_prediction_rejected(self):
        for merged in [self.merged[:1], self.merged + self.merged[:1], self.original]:
            with self.subTest(merged=merged), self.assertRaises(ValueError):
                audit.checked_merge(self.original, self.repair, merged)

    def test_full_denominator_and_macro_f1_for_classification(self):
        labels = [{'question_id': 'yes', 'answer_as_released': 'yes'},
                  {'question_id': 'no', 'answer_as_released': 'no'}]
        predictions = [{'question_id': 'yes', 'raw_output': '{"answer":"yes"}', 'answer': {'answer': 'yes'}},
                       {'question_id': 'no', 'raw_output': 'broken', 'answer': None}]
        metrics, _ = audit.medical_score('healthcontradict', labels, predictions)
        self.assertEqual(metrics['accuracy'], .5)
        self.assertEqual(metrics['macro_f1'], .5)
        self.assertEqual(metrics['valid_output_rate'], .5)
        self.assertEqual(metrics['valid_only_accuracy'], 1)
        with self.assertRaises(ValueError):
            audit.medical_score('healthcontradict', labels, predictions[:1])

    def test_stale_raw_answer_cannot_be_silently_scored(self):
        with self.assertRaises(ValueError):
            audit.medical_score('healthcontradict', [{'question_id': 'q', 'answer_as_released': 'yes'}],
                [{'question_id': 'q', 'raw_output': '{"answer":"yes"}', 'answer': {'answer': 'no'}}])


if __name__ == '__main__':
    unittest.main()
