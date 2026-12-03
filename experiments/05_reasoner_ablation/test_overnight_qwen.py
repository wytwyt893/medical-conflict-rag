"""CPU regression checks for frozen parser, durable output and queue scope."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import run_overnight_qwen as W

MESSAGES=[{'role':'system','content':'fixture'},
          {'role':'user','content':json.dumps({'EVIDENCE':[{'evidence_id':'E1','text':'fixture'}]})}]

class ParserTests(unittest.TestCase):
    def check(self, text, finish='stop'):
        return W.validate({'text':text,'finish_reason':finish},MESSAGES)
    def test_valid(self):
        self.assertEqual(self.check('{"answer":"B","citation_ids":["E1"]}')['answer'],'B')
    def test_abstain(self):
        self.assertTrue(self.check('{"answer":"E","citation_ids":[]}')['valid'])
    def test_unknown_citation(self):
        self.assertFalse(self.check('{"answer":"B","citation_ids":["E2"]}')['valid'])
    def test_duplicate_citation(self):
        self.assertFalse(self.check('{"answer":"B","citation_ids":["E1","E1"]}')['valid'])
    def test_missing_citations(self):
        self.assertFalse(self.check('{"answer":"B"}')['valid'])
    def test_bad_letter(self):
        self.assertFalse(self.check('{"answer":"F","citation_ids":[]}')['valid'])
    def test_truncated_json_is_not_repaired(self):
        self.assertFalse(self.check('{"answer":"B","citation_ids":[')['valid'])
    def test_length_even_if_parseable(self):
        self.assertFalse(self.check('{"answer":"B","citation_ids":[]}', 'length')['valid'])
    def test_frozen_source(self):
        manifest=W.load(W.OLD.G/'manifest.json')
        self.assertEqual(W.sha(W.RUN/'frozen_g1/adapters.py'),manifest['source_sha256']['src/medical_conflict_rag/adapters.py'])

class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.out=Path(self.tmp.name)
        (self.out/'per_question').mkdir()
        self.q='fixture-qid'; self.path=self.out/'per_question'/f'{hashlib.sha256(self.q.encode()).hexdigest()}.json'
        self.rows={self.q:{'messages_sha256':'input-hash'}}
        self.record=dict(question_id=self.q,messages_sha256='input-hash',run_identity='config-hash',raw={'text':'fixture'})
    def tearDown(self): self.tmp.cleanup()
    def put(self,record=None):
        record=self.record if record is None else record
        W.save(self.path,dict(record,record_sha256=W.fingerprint(record)))
    def test_empty(self): self.assertEqual(W.completed_rows(self.out,self.rows,'config-hash'),{})
    def test_completed_reused(self):
        self.put(); self.assertEqual(list(W.completed_rows(self.out,self.rows,'config-hash')),[self.q])
    def test_changed_input_refused(self):
        self.put()
        with self.assertRaises(AssertionError): W.completed_rows(self.out,{self.q:{'messages_sha256':'changed'}},'config-hash')
    def test_changed_config_refused(self):
        self.put()
        with self.assertRaises(AssertionError): W.completed_rows(self.out,self.rows,'changed')
    def test_tampered_result_refused(self):
        self.put();r=W.load(self.path);r['raw']['text']='tampered';W.save(self.path,r)
        with self.assertRaises(AssertionError): W.completed_rows(self.out,self.rows,'config-hash')
    def test_extra_question_refused(self):
        self.put()
        with self.assertRaises(AssertionError): W.completed_rows(self.out,{},'config-hash')
    def test_wrong_filename_refused(self):
        self.put(); self.path.rename(self.path.with_name('wrong.json'))
        with self.assertRaises(AssertionError): W.completed_rows(self.out,self.rows,'config-hash')
    def test_partial_commit_not_success(self):
        self.path.with_suffix('.tmp').write_text('{broken')
        self.assertEqual(W.completed_rows(self.out,self.rows,'config-hash'),{})
        self.assertTrue(self.path.with_suffix('.tmp').exists())
    def test_broken_final_commit_refused(self):
        self.path.write_text('{broken')
        with self.assertRaises(json.JSONDecodeError): W.completed_rows(self.out,self.rows,'config-hash')

class ScopeTests(unittest.TestCase):
    def test_only_gpu0(self):
        self.assertEqual(W.GEN['physical_gpu'],0)
        self.assertEqual(W.GEN['max_new_tokens'],1024)
        self.assertFalse(W.GEN['automatic_retry'])
    def test_wrong_visible_gpu_refused_before_loading(self):
        with patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'1'}):
            with self.assertRaises(AssertionError): W.worker('qwen8')
    def test_baseline_identity_and_fair_subset(self):
        a=W.load(W.RUN/'baseline_audit.json')
        self.assertEqual(a['baseline_correct'],546)
        self.assertEqual(a['strict_input_eligible'],700)
        self.assertEqual(a['exclusion_counts'],{'original_input_over_budget':5,'original_raw_missing':5})

if __name__=='__main__': unittest.main(verbosity=2)
