"""选项映射、标签隔离与分母：不调用模型，也不使用真实医学标签。"""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/tempomed/benchmark.py'
SPEC = importlib.util.spec_from_file_location('tempomed_benchmark', ENTRY)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class TempoMedBenchmarkTests(unittest.TestCase):
    def labels(self, n):
        return [{'question_id': f'q:{i}', 'variant': 'shuffle_1', 'correct_display_option': 'B'} for i in range(n)]

    def test_permutations_reproducible_distinct_and_e_fixed(self):
        for qid in ['q:1', 'q:20', 'q:3']:
            first = M.permutations_for(qid)
            self.assertEqual(first, M.permutations_for(qid))
            self.assertEqual(len({tuple(m.items()) for m in first}), 3)
            self.assertEqual(first[0], dict(zip('ABCDE', 'ABCDE')))
            for mapping in first:
                self.assertEqual(set(mapping), set('ABCDE'))
                self.assertEqual(set(mapping.values()), set('ABCDE'))
                self.assertEqual(mapping['E'], 'E')

    def test_inputs_keep_content_and_do_not_include_hidden_gold(self):
        row = {'Question': 'Fixture question?', 'PMID_current': 'HIDDEN-PMID',
               'Answer': {**{'Choice_' + k: 'content-' + k for k in 'ABCDE'},
                          'Correct': 'A', 'Explanation': 'HIDDEN-EXPLANATION'}}
        mapping = dict(zip('ABCDE', 'CADBE'))
        q = M.question_view(row, 'q:1', 'shuffle_1', mapping)
        self.assertEqual(set(q), {'question_id', 'question', 'language'})
        self.assertIn('B. content-A', q['question'])
        self.assertNotIn('HIDDEN', q['question'])

    def test_score_keeps_unknown_invalid_and_missing_in_denominator(self):
        labels = self.labels(6)
        preds = [{'question_id': f'q:{i}', 'answer': {'answer': value, 'citation_ids': []}}
                 for i, value in enumerate(['B', 'A', 'E', 'The answer is B', None])]
        result = M.score_rows(labels, preds)
        self.assertEqual(result['denominator'], 6)
        self.assertEqual(result['accuracy'], 1/6)
        self.assertEqual(result['counts'], {'correct': 1, 'incorrect': 1, 'unknown': 1, 'invalid': 2, 'missing': 1})

    def test_empty_prediction_file_is_not_dropped_from_score(self):
        result = M.score_rows(self.labels(2), [])
        self.assertEqual(result['counts'], {'missing': 2})
        self.assertEqual(result['accuracy'], 0)

    def test_unknown_or_duplicate_prediction_identity_stops_scoring(self):
        p = {'question_id': 'q:0', 'answer': 'B'}
        for preds in [[p, p], [{'question_id': 'other', 'answer': 'B'}]]:
            with self.assertRaises(M.IdentityError): M.score_rows(self.labels(1), preds)

    def test_simulation_cannot_be_reported_as_real_accuracy(self):
        preds = [{'question_id': 'q:0', 'answer': 'B', 'mode': 'cpu_simulation'}]
        with self.assertRaises(ValueError): M.score_rows(self.labels(1), preds)
        result = M.score_rows(self.labels(1), preds, simulation=True)
        self.assertIsNone(result['accuracy'])
        self.assertEqual(result['simulation_check_accuracy'], 1)

    def test_mcq_role_keeps_existing_citation_and_document_order_contract(self):
        budget = M.GenerationConfig(16384, 20480, 1024)
        role = M.McqRoles(M.FixtureBackend(), {k: budget for k in ['extractor', 'judge', 'reasoner']},
                          citation_id_mode='call_local', document_order_mode='per_turn')
        self.assertIn('displayed uppercase letter', role.answer_system_prompt)
        self.assertEqual(role.document_order_mode, 'per_turn')
        self.assertEqual(role.citation_id_mode, 'call_local')


if __name__ == '__main__': unittest.main()
