"""固定分类接口的CPU检查：隔离标签、保留分母，不加载模型。"""
import importlib.util
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/common/classification_qa.py'
SPEC = importlib.util.spec_from_file_location('classification_qa_fixture', ENTRY)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class ClassificationQATests(unittest.TestCase):
    def test_publisher_annotations_are_rejected_without_removing_natural_text(self):
        M.reject_annotations({'text': 'Some authors say yes. Others say no.', 'source_map': []})
        for value in [{'stance': 'yes'}, {'nested': [{'oracle_document_ids_as_released': ['a']}]},
                      {'answer_as_released': 'no'}, {'provided_document_ids': ['a']}]:
            with self.assertRaises(ValueError): M.reject_annotations(value)

    def test_runtime_input_loading_does_not_open_evaluation_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'inputs').mkdir(); (root/'evaluation').mkdir()
            q = {'question_id':'q', 'question':'Original question?', 'language':'en'}
            c = {'candidate_id':'d:chunk:1', 'text':'Original evidence.', 'embedding_text':'Original evidence.',
                 'source':{'document_id':'d', 'version':None, 'date':None, 'dataset':'fixture', 'section_path':[]},
                 'structure_refs':{'source_map':[]}}
            M._write_rows(root/'inputs/questions.jsonl',[q]); M._write_rows(root/'inputs/corpus.jsonl',[c])
            (root/'evaluation/labels.jsonl').write_text('Must not be opened')
            M._write_json(root/'manifest.json',{'schema':'text_evidence_retrieved_v1','protocol':'retrieved',
                'counts':{'questions':1,'documents':1,'chunks':1},'outputs':{
                    rel:M.fingerprint(root/rel) for rel in ['inputs/questions.jsonl','inputs/corpus.jsonl']}})
            original_open = Path.open
            def guard(path,*args,**kwargs):
                if path.parent.name == 'evaluation': raise AssertionError('Inference opened labels')
                return original_open(path,*args,**kwargs)
            with patch.object(Path,'open',guard):
                corpus,questions=M.runtime_inputs(root)
            self.assertEqual(len(corpus),1); self.assertEqual(questions[0].question_id,'q')

    def test_health_original_topics_are_not_counted_again_for_each_document_pair(self):
        qs = [{'question_id': 'health:x:instance:' + str(i), 'question': 'Question?', 'language': 'en'}
              for i in range(2)]
        labels = [{'question_id': q['question_id'], 'original_topic_id': 7,
            'answer_as_released': 'no', 'official_instance_id': i,
            'oracle_document_ids_as_released': ['yes:' + str(i), 'no:' + str(i)],
            'document_stances_as_released': ['yes', 'no']} for i, q in enumerate(qs)]
        inputs, evaluation = M.task_view('healthcontradict', qs, labels)
        self.assertEqual(len(inputs), 1)
        self.assertEqual(set(inputs[0]), {'question_id', 'question', 'language'})
        self.assertEqual(evaluation[0]['source_instance_ids'], [0, 1])
        oracle, _ = M.task_view('healthcontradict', qs, labels, 'oracle')
        self.assertEqual(len(oracle), 2)
        self.assertEqual(oracle[0]['provided_document_ids'], ['yes:0', 'no:0'])
        self.assertNotIn('document_stances_as_released', oracle[0])
        labels[1]['answer_as_released'] = 'yes'
        with self.assertRaises(ValueError):
            M.task_view('healthcontradict', qs, labels)

    def test_original_med_ids_are_preserved_and_insufficient_is_a_real_answer(self):
        qs = [{'question_id': str(i), 'question': 'Same question?', 'language': 'en'} for i in range(2)]
        labels = [{'question_id': q['question_id'], 'answer_as_released': 'insufficient data',
                   'relevant_document_ids': ['pubmed:1']} for q in qs]
        inputs, _ = M.task_view('medevidence', qs, labels)
        self.assertEqual(len(inputs), 2)
        self.assertTrue(all(set(q) == {'question_id', 'question', 'language'} for q in inputs))
        score = M.score_answers('medevidence', labels,
            [{'question_id': q['question_id'], 'raw_output': '{"answer":"Insufficient Data"}'} for q in qs])
        self.assertEqual(score['accuracy_all'], 1)
        self.assertEqual(score['invalid_or_missing'], 0)

    def test_ambiguous_prose_and_duplicate_answer_fields_are_not_guessed(self):
        for raw in ['yes, but no', '{"answer":"yes","answer":"no"}',
                    '{"explanation":"yes"}', '{"answer":["yes"]}', 'YES', 'null']:
            self.assertIsNone(M.parse_answer('healthcontradict', raw))
        self.assertEqual(M.parse_answer('healthcontradict', '{"answer":" YES "}'), 'yes')
        self.assertIsNone(M.parse_answer('medevidence', '{"answer":"uncertain"}'))
        self.assertEqual(M.parse_answer('medevidence', '{"answer":"uncertain effect"}'), 'uncertain effect')

    def test_repeated_med_source_association_is_explicit_without_altering_raw_label(self):
        questions = [{'question_id': 'q77', 'question': 'Question?', 'language': 'en'}]
        labels = [{'question_id': 'q77', 'answer_as_released': 'lower',
                   'relevant_document_ids': ['pubmed:1', 'pubmed:2', 'pubmed:1']}]
        inputs, evaluation = M.task_view('medevidence', questions, labels, 'oracle')
        self.assertEqual(inputs[0]['provided_document_ids'], ['pubmed:1', 'pubmed:2'])
        self.assertEqual(labels[0]['relevant_document_ids'], ['pubmed:1', 'pubmed:2', 'pubmed:1'])
        self.assertEqual(evaluation[0]['oracle_repeated_source_ids_as_released'], {'pubmed:1': 2})

    def test_invalid_and_missing_do_not_inflate_accuracy_by_shrinking_denominator(self):
        labels = [{'question_id': str(i), 'answer_as_released': g}
                  for i, g in enumerate(['yes', 'no', 'yes', 'no'])]
        predictions = [{'question_id': str(i), 'raw_output': json.dumps({'answer': p})}
                       for i, p in enumerate(['yes', 'yes', 'abstain'])]
        score = M.score_answers('healthcontradict', labels, predictions)
        self.assertEqual(score['total'], 4)
        self.assertEqual(score['missing'], 1)
        self.assertEqual(score['invalid_or_missing'], 2)
        self.assertEqual(score['accuracy_all'], .25)
        self.assertEqual(score['official_valid_subset']['accuracy'], .5)
        self.assertEqual(score['macro_f1_all'], .25)

    def test_official_valid_f1_uses_observed_labels_instead_of_adding_absent_class(self):
        labels = [{'question_id': 'q', 'answer_as_released': 'yes'}]
        score = M.score_answers('healthcontradict', labels,
            [{'question_id': 'q', 'raw_output': '{"answer":"yes"}'}])
        self.assertEqual(score['official_valid_subset']['macro_f1'], 1)

    def test_duplicate_extra_or_mismatched_ids_stop_instead_of_dropping_rows(self):
        labels = [{'question_id': 'q', 'answer_as_released': 'no'}]
        with self.assertRaises(ValueError):
            M.score_answers('healthcontradict', labels, [{'question_id': 'extra', 'raw_output': '{}'}])
        with self.assertRaises(ValueError):
            M.score_answers('healthcontradict', labels, [{'question_id': 'q'}] * 2)
        with self.assertRaises(ValueError):
            M.task_view('medevidence', [{'question_id': 'q', 'question': '?', 'language': 'en', 'answer': 'no'}], labels)


if __name__ == '__main__':
    unittest.main()
