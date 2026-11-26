"""CPU-only guards for the single-GPU MedEvidence B full run."""
from copy import deepcopy
from importlib import import_module
from unittest import TestCase
from unittest.mock import patch

M=import_module('experiments.03_benchmark.medevidence.run_document_wise_full')


class MedDocumentWiseTests(TestCase):
    def trace(self):
        return dict(extractor_mode='document_wise',extractor_raw=None,
            retrieval_hits=[dict(candidate=dict(candidate_id='c1',source=dict(document_id='d1'))),
                            dict(candidate=dict(candidate_id='c2',source=dict(document_id='d2')))],
            sentence_map=[dict(local_id=1,candidate_id='c1'),dict(local_id=2,candidate_id='c2')],
            extractor_document_wise_calls=[dict(document_id='d1',candidate_ids=['c1'],allowed_global_ids=[1],
                selected_global_ids=[1],status='validated'),dict(document_id='d2',candidate_ids=['c2'],
                allowed_global_ids=[2],selected_global_ids=[],status='validated')],extracted_evidence=[])

    def test_both_card_configs_keep_health_b_budgets(self):
        health,_,hf=M.QA.load_config('experiments/03_benchmark/healthcontradict/full_document_wise_parallel_20261126_02.toml')
        for gpu,path in enumerate(M.CONFIGS):
            cfg,_,frozen=M.QA.load_config(str(path.relative_to(M.ROOT)))
            self.assertEqual(cfg['physical_gpu'],gpu)
            self.assertNotIn('physical_gpus',cfg)
            self.assertEqual(cfg['question_count'],284)
            self.assertEqual(M.QA.role_budgets(cfg,frozen),M.QA.role_budgets(health,hf))

    def test_cannot_accidentally_request_joint(self):
        cfg,ev,f=M.QA.load_config(str(M.CFG.relative_to(M.ROOT)))
        with patch.object(M.QA,'load_config',return_value=(cfg,ev,f)),patch.object(M.QA.baseline,'probe_gpu') as gpu:
            with self.assertRaises(ValueError):M.QA.run(str(M.CFG),str(M.RUN),extractor_mode='joint')
            gpu.assert_not_called()

    def test_two_documents_keep_global_ids(self):
        self.assertEqual(M.transition_check(self.trace()),dict(calls=2,validated=2,documents=2))

    def test_joint_and_wrong_document_rejected(self):
        for key in ['joint','wrong_doc','cross_sentence']:
            t=self.trace()
            if key=='joint':t['extractor_raw']={'text':'{}'}
            elif key=='wrong_doc':t['extractor_document_wise_calls'][0]['document_id']='d2'
            else:t['extractor_document_wise_calls'][0]['selected_global_ids']=[2]
            with self.subTest(key=key),self.assertRaises(M.IdentityError):M.transition_check(t)

    def test_empty_setr_does_not_count_as_joint_or_extractor(self):
        self.assertEqual(M.transition_check({}),dict(calls=0,validated=0,documents=0))

    def test_successful_turn_cannot_lose_sentences(self):
        t=self.trace();t['extractor_document_wise_calls'].pop()
        with self.assertRaises(M.IdentityError):M.transition_check(t)

    def test_historical_b_traces_replay(self):
        p=M.ROOT/'artifacts/runs/03_benchmark/healthcontradict/full_document_wise_parallel_20261126_02/traces.jsonl'
        import json
        count=0
        with p.open() as stream:
            for line in stream:
                M.transition_check(json.loads(line));count+=1
        self.assertGreater(count,81)
