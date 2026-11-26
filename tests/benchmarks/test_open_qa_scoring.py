"""Hand-computable EM/F1, strict question joins and full-denominator scoring."""
import importlib.util
import csv
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('open_qa_score', ROOT / 'experiments/03_benchmark/common/score_open_qa.py')
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


class OpenQaScoreTests(unittest.TestCase):
    def test_official_normalization_and_partial_word_f1(self):
        metrics, rows = score.evaluate(['one', 'two'],
            {'one': ['The Eiffel Tower'], 'two': ['New York City']},
            [{'question_id': 'one', 'status': 'ok', 'answer': 'eiffel tower.'},
             {'question_id': 'two', 'status': 'ok', 'answer': 'New York'}])
        self.assertEqual(rows[0]['EM'], 1)
        self.assertEqual(rows[1]['EM'], 0)
        self.assertAlmostEqual(rows[1]['F1'], .8)
        self.assertEqual(metrics['EM_percent'], 50)
        self.assertAlmostEqual(metrics['F1_percent'], 90)

    def test_missing_invalid_error_abstain_and_empty_stay_in_denominator(self):
        refs = {qid: ['Paris'] for qid in ['good', 'missing', 'bad', 'error', 'abstain', 'empty']}
        predictions = [{'question_id': 'good', 'status': 'ok', 'answer': 'Paris'},
                       {'question_id': 'bad', 'status': 'invalid', 'answer': 'Paris'},
                       {'question_id': 'error', 'status': 'error'},
                       {'question_id': 'abstain', 'status': 'abstain', 'answer': 'Paris'},
                       {'question_id': 'empty', 'status': 'ok', 'answer': ' '}]
        metrics, rows = score.evaluate(list(refs), refs, predictions)
        self.assertEqual(metrics['questions'], 6)
        self.assertAlmostEqual(metrics['EM_percent'], 100/6)
        self.assertEqual(sum(row['F1'] for row in rows), 1)
        self.assertEqual(metrics['status_counts']['missing'], 1)
        self.assertEqual(metrics['status_counts']['empty_answer'], 1)

    def test_unknown_and_duplicate_prediction_ids_cannot_be_guessed_or_silently_dropped(self):
        for predictions in [[{'question_id': 'other', 'status': 'error'}],
                            [{'question_id': 'one', 'status': 'error'}] * 2]:
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                score.evaluate(['one'], {'one': ['A']}, predictions)

    def test_no_scoring_of_unlabelled_questions_or_duplicated_expected_ids(self):
        with self.assertRaises(ValueError):
            score.evaluate(['one'], {'one': []}, [])
        with self.assertRaises(ValueError):
            score.evaluate(['one', 'one'], {'one': ['A']}, [])

    def test_invalid_status_or_nontext_answer_is_explicitly_rejected(self):
        for row in [{'question_id': 'one', 'status': 'ok', 'answer': {'answer': 'A'}},
                    {'question_id': 'one', 'status': 'ok'},
                    {'question_id': 'one', 'status': 'maybe'}]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                score.evaluate(['one'], {'one': ['A']}, [row])

    def source(self, path):
        (path / 'offline').mkdir()
        rows = [{'question_id': 'q1', 'answers': ['New York City', 'NYC']}]
        (path / 'offline/validation_labels.jsonl').write_text(json.dumps(rows[0]) + '\n')
        with (path / 'offline/validation_official.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['ID', 'Answer'])
            writer.writeheader()
            writer.writerow({'ID': 'q1', 'Answer': 'New York City'})
        manifest = {'dataset': 'triviaqa', 'official_s2g_commit': 'pinned', 'files': {
            name: score.fingerprint(path / name) for name in
            ['offline/validation_labels.jsonl', 'offline/validation_official.csv']}}
        (path / 'manifest.json').write_text(json.dumps(manifest))

    def test_alias_and_s2g_csv_policies_remain_distinct_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.source(path)
            a, _ = score.load_references(path, 's2g_csv')
            b, _ = score.load_references(path, 'benchmark_aliases')
            prediction = [{'question_id': 'q1', 'status': 'ok', 'answer': 'NYC'}]
            self.assertEqual(score.evaluate(['q1'], a, prediction)[0]['EM_percent'], 0)
            self.assertEqual(score.evaluate(['q1'], b, prediction)[0]['EM_percent'], 100)
            (path / 'offline/validation_labels.jsonl').write_text('changed')
            with self.assertRaises(ValueError):
                score.load_references(path, 'benchmark_aliases')

    def test_no_implicit_alias_policy_or_answer_text_rewriting(self):
        with self.assertRaises(ValueError):
            score.load_references(Path('unused'), 'automatic')
        text = 'I think it is Paris because of the source.'
        _, rows = score.evaluate(['q1'], {'q1': ['Paris']},
            [{'question_id': 'q1', 'status': 'ok', 'answer': text}])
        self.assertEqual(rows[0]['answer'], text)
        self.assertEqual(rows[0]['EM'], 0)

    def test_official_csv_large_document_field_is_read_but_not_used_as_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.source(path)
            csv_path = path / 'offline/validation_official.csv'
            with csv_path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['ID', 'Answer', 'Documents'])
                writer.writeheader()
                writer.writerow({'ID': 'q1', 'Answer': 'New York City', 'Documents': 'unused source ' * 15000})
            manifest = json.loads((path / 'manifest.json').read_text())
            manifest['files']['offline/validation_official.csv'] = score.fingerprint(csv_path)
            (path / 'manifest.json').write_text(json.dumps(manifest))
            before = csv.field_size_limit()
            refs, _ = score.load_references(path, 's2g_csv')
            self.assertEqual(refs, {'q1': ['New York City']})
            self.assertEqual(csv.field_size_limit(), before)


if __name__ == '__main__':
    unittest.main()
