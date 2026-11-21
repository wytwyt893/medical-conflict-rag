"""V2范围、泄漏边界和四次独立验收；不加载权重、不使用GPU。"""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

R = import_module('experiments.02_research.14_claim_v2_smoke.run')


class ClaimV2ScopeTests(unittest.TestCase):
    def setUp(self):
        self.data = R.fixed_input()
        self.jobs = R.prepare_jobs(self.data)

    def test_windows_and_span_ids_identical_to_old(self):
        old = json.loads((R.D.RUN/'qid3_fixed_input.json').read_text())
        self.assertEqual(self.data['windows'],old['windows'])
        self.assertEqual(self.data['span_registry'],old['span_registry'])
        for job in self.jobs:
            spans = json.loads(job['messages'][1]['content'])['source_spans']
            self.assertEqual(spans,R.S.selected_sources(old,job['window']['sentence_ids']))

    def test_only_question_and_supplied_spans_in_model_payload(self):
        for job in self.jobs:
            payload = json.loads(job['messages'][1]['content'])
            self.assertEqual(set(payload),{'ORIGINAL QUESTION','source_spans'})
            self.assertEqual(payload['ORIGINAL QUESTION'],self.data['question'])
            R.D.clean(payload)
        self.assertFalse(set(self.data)&{'historical_judge_output','original_module_calls','historical_extracted_evidence'})

    def test_shared_schema_example_and_general_measurement_rules(self):
        for job in self.jobs:
            system = job['messages'][0]['content']
            spec,rest = system.split('\nOUTPUT_SCHEMA\n')[1].split('\nFORMAT_EXAMPLE\n')
            example = json.loads(rest.split('\nTASK_RULES\n')[0])
            self.assertFalse(R.I.schema_errors(example,json.loads(spec)))
            self.assertIn('clinician-reported',system)
            self.assertNotIn('sentence 9',system)
            self.assertNotIn('expected_claim',system)

    def fake(self,fail=None):
        class Backend:
            def __init__(self): self.roles=[]
            def generate(self,messages,*,role,config):
                self.roles.append(role)
                if len(self.roles)==1 and fail: raise fail('test failure')
                return R.I.RawOutput('{"claims":[]}','stop')
        return Backend()

    def test_four_builder_calls_and_no_judge_or_selector(self):
        backend=self.fake(); saved=[]
        rows=R.generate_four(self.data,self.jobs,backend,None,saved.append)
        self.assertEqual(len(saved),4);self.assertEqual(len(rows),4)
        self.assertEqual(backend.roles,[f'X2_V2_window_{i}' for i in range(1,5)])

    def test_real_jsonl_reader_generator_is_materialized(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'inputs.jsonl'
            R.K.write_rows(path,self.jobs)
            backend=self.fake();saved=[]
            rows=R.generate_four(self.data,R.K.read_rows(path),backend,None,saved.append)
            self.assertEqual(len(rows),4);self.assertEqual(len(backend.roles),4)

    def test_cpu_postprocess_accepts_real_validation_jsonl(self):
        A=import_module('experiments.02_research.14_claim_v2_smoke.check_results')
        with TemporaryDirectory() as directory:
            path=Path(directory)/'validation.jsonl'
            saved=[];R.generate_four(self.data,self.jobs,self.fake(),None,saved.append)
            R.K.write_rows(path,saved)
            self.assertEqual(A.unique_claims(R.K.read_rows(path)),([],{}))

    def test_measurement_mentions_are_separate_and_unknown_is_not_inferred(self):
        A=import_module('experiments.02_research.14_claim_v2_smoke.check_results')
        self.assertEqual(A.measurement_mentions('patient-reported memory improvement'),['patient_reported'])
        self.assertEqual(A.measurement_mentions('clinician impression of memory change'),['clinician_reported'])
        self.assertEqual(A.measurement_mentions('Selective Reminding Test (SRT)'),['srt_objective'])
        self.assertEqual(A.measurement_mentions('memory did not improve'),[])
        self.assertEqual(len(A.measurement_mentions('patient-reported memory and SRT performance')),2)

    def test_ordinary_format_failure_continues_without_retry(self):
        backend=self.fake(R.I.OutputFormatError);saved=[]
        R.generate_four(self.data,self.jobs,backend,None,saved.append)
        self.assertEqual(len(backend.roles),4)
        self.assertEqual(saved[0]['validation']['status'],'generation_format_error')

    def test_critical_error_stops_no_retry(self):
        backend=self.fake(RuntimeError);saved=[]
        with self.assertRaises(RuntimeError):R.generate_four(self.data,self.jobs,backend,None,saved.append)
        self.assertEqual(len(backend.roles),1);self.assertFalse(saved)

    def test_changed_inputs_rejected_before_model_call(self):
        for jobs in [self.jobs[:3],self.jobs+[self.jobs[0]],list(reversed(self.jobs))]:
            backend=self.fake()
            with self.assertRaises(R.I.IdentityError):R.generate_four(self.data,jobs,backend,None,lambda _:None)
            self.assertFalse(backend.roles)

    def test_invalid_claim_does_not_discard_valid_peer(self):
        source=json.loads(self.jobs[0]['messages'][1]['content'])['source_spans'][0]
        raw=dict(atomic_proposition=source['quote'],source_span_ids=[source['span_id']],fields={k:dict(value='unknown' if k in {'direction','statistical_status'} else None,anchors=[]) for k in R.D.FIELDS},study_scope=dict(study_id=None,comparison_id=None,subgroup_id=None))
        bad=deepcopy(raw);bad['fields']['direction']='higher'
        corpus={c['candidate_id']:c for c in self.data['selected_chunks']}
        result=R.I.receive(json.dumps(dict(claims=[bad,raw])),[source],corpus)
        self.assertEqual(len(result['accepted_claims']),1)
        self.assertEqual(result['schema_pass'],1)


if __name__=='__main__':unittest.main()
