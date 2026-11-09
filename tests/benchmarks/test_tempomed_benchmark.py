"""选项映射、标签隔离与分母：不调用模型，也不使用真实医学标签。"""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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

    def test_posthoc_article_presence_does_not_claim_answer_support_or_causal_failure(self):
        entry=ENTRY.with_name('diagnose_smoke.py')
        spec=importlib.util.spec_from_file_location('posthoc_diagnosis',entry)
        d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
        cases,labels=[],[]
        for i,answer in enumerate(['A','B']):
            qid=f'q{i}';e={'evidence_id':'ev','source':{'document_id':'pubmed:2'},'text':'Unrelated passage from the construction article.'}
            prediction={'question_id':qid,'answer':{'answer':answer},'stop_reason':'sufficient','final_evidence':[e]}
            trace={'turn':1,'retrieval_query':'Q','retrieval_hits':[{'rank':1,'candidate':{
                'candidate_id':'c','source':{'document_id':'pubmed:2'}}}], 'setr_selected_ids':['c'],
                'judge_evidence_view':[e],'extracted_evidence':[e],'gap_items':[],'sufficiency':True}
            cases.append({'prediction':prediction,'turns':[{'trace':trace,'calls':{
                'judge':{'elapsed_seconds':1,'input_tokens':2,'output_tokens':3}}}]})
            labels.append({'question_id':qid,'official_idx':i,'correct_display_option':'A',
                'display_to_original':{'A':'A','B':'B'},'current_source_pmid':'2','prior_source_pmid':'1'})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'artifacts/runs/fixture';run.mkdir(parents=True)
            data=root/'data/evaluation';data.mkdir(parents=True)
            (run/'manifest.json').write_text(json.dumps({'config':{'prepared_data':'data'}}))
            (data/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in labels))
            fake=SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _:None))
            viewer=SimpleNamespace(build_view=lambda _: {'cases':cases,'verification':{}})
            with patch.object(d,'ROOT',root),patch.object(d.importlib.util,'spec_from_file_location',return_value=fake),patch.object(d.importlib.util,'module_from_spec',return_value=viewer):
                result=d.inspect_sharded(run)
            self.assertEqual(result['counts'],{'correct':1,'incorrect':1})
            self.assertEqual(result['accuracy_unchanged'],0.5)
            for status in ['correct','incorrect']:
                self.assertEqual(result['paired_source_paths_by_status'][status]['paired_current_in_final_memory'],1)
            self.assertFalse(result['causal_improvement_verified'])
            self.assertFalse(result['clinical_judgments_generated'])
            self.assertFalse(result['gold_passage_mapping_available'])


if __name__ == '__main__': unittest.main()
