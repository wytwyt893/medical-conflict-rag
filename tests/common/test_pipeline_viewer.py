"""Saved-run viewer checks: attribution, skipped stages and inert HTML data."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/01_baseline/07_acceptance_and_replay/view_pipeline_run.py'
SPEC = importlib.util.spec_from_file_location('pipeline_viewer', ENTRY)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class PipelineViewerTests(unittest.TestCase):
    def fixture(self):
        raw = {'text':'{"sufficient": false}', 'finish_reason':'stop'}
        trace = {'question_id':'q1','judge_raw':raw,'judge_evidence_view':[]}
        call = {'question_id':'q1','role':'judge','raw':raw,
                'messages':[{'role':'system','content':'judge'},{'role':'user','content':json.dumps({'ORIGINAL QUESTION':'Q','CONTEXT':[]})}]}
        return trace,call

    def test_missing_reasoner_is_not_invented(self):
        t,c = self.fixture()
        result = M.link_calls([t],[c])
        self.assertEqual(set(result[0]), {'judge'})

    def test_matching_raw_output_does_not_allow_a_different_role(self):
        t,c = self.fixture()
        c['role'] = 'extractor'
        with self.assertRaises(ValueError): M.link_calls([t],[c])

    def test_matching_raw_output_does_not_allow_other_question(self):
        t,c = self.fixture()
        c['question_id'] = 'q2'
        with self.assertRaises(ValueError): M.link_calls([t],[c])

    def test_judge_context_key_is_verified_not_only_output(self):
        t,c = self.fixture()
        body = json.loads(c['messages'][1]['content']);body['CONTEXT']=[{'text':'unrecorded'}]
        c['messages'][1]['content'] = json.dumps(body)
        with self.assertRaises(ValueError): M.link_calls([t],[c])

    def test_extra_call_cannot_disappear_from_view(self):
        t,c = self.fixture()
        with self.assertRaises(ValueError): M.link_calls([t],[c,copy.deepcopy(c)])

    def test_actual_source_file_line_is_preserved(self):
        t,c = self.fixture();c['_source_line']=42
        self.assertEqual(M.link_calls([t],[c])[0]['judge']['call_file_line'],42)

    def test_input_budget_failure_is_linked_instead_of_hidden_as_a_skipped_stage(self):
        t,c = self.fixture()
        t.update(judge_raw=None, format_error='Input exceeds budget', stop_reason='invalid_judge_output')
        c.update(raw=None, error_type='OutputFormatError')
        self.assertEqual(M.link_calls([t],[c])[0]['judge']['error_type'], 'OutputFormatError')
        del c['error_type']
        with self.assertRaises(ValueError): M.link_calls([t],[c])

    def test_evidence_text_source_and_selection_must_match(self):
        candidate = {'candidate_id':'c', 'text':'Original sentence.', 'source':{'document_id':'d'}}
        trace = {'retrieval_hits':[{'candidate':candidate}], 'setr_selected_ids':['c'],
                 'extracted_evidence':[{'candidate_id':'c', 'start':0, 'end':18,
                     'text':'Original sentence.', 'source':{'document_id':'d'}}]}
        self.assertEqual(M.check_evidence_spans([trace]), 1)
        for key, value in [('text','Changed sentence.'), ('source',{'document_id':'other'}), ('end',17)]:
            changed = copy.deepcopy(trace);changed['extracted_evidence'][0][key] = value
            with self.assertRaises(ValueError): M.check_evidence_spans([changed])
        trace['setr_selected_ids'] = []
        with self.assertRaises(ValueError): M.check_evidence_spans([trace])

    def test_sharded_view_keeps_reused_questions_and_excludes_old_partial_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'artifacts/runs/new';old=root/'artifacts/runs/old'
            for folder in [run,old]: (folder/'gpu0').mkdir(parents=True)
            def write(path, rows): path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            t,c=self.fixture();t.update(turn=1,stop_reason='sufficient')
            p={'question_id':'q1','question':'Q','turns':1,'stop_reason':'sufficient'}
            t2,c2=copy.deepcopy(t),copy.deepcopy(c)
            t2.update(question_id='q2',judge_raw=None,format_error='Input exceeds budget',stop_reason='invalid_judge_output')
            c2.update(question_id='q2',raw=None,error_type='OutputFormatError')
            p2=dict(p,question_id='q2',stop_reason='invalid_judge_output')
            write(old/'gpu0/predictions.jsonl',[p])
            write(old/'gpu0/traces.jsonl',[t,dict(t2,question_id='not_contributing')])
            write(old/'gpu0/model_calls.jsonl',[c,dict(c2,question_id='not_contributing')])
            write(run/'gpu0/predictions.jsonl',[p2]);write(run/'gpu0/traces.jsonl',[t2]);write(run/'gpu0/model_calls.jsonl',[c2])
            write(run/'predictions.jsonl',[p,p2]);(run/'status.json').write_text('{"state":"completed"}')
            manifest={'question_ids':['q1','q2'],'reused_question_ids':['q1'],'config':{'physical_gpus':[0]},
                'resume':{'source_run':str(old.relative_to(root)), 'files':{
                    str(path.relative_to(root)):M.fingerprint(path) for path in (old/'gpu0').iterdir()}}}
            (run/'manifest.json').write_text(json.dumps(manifest))
            with patch.object(M,'ROOT',root),patch.object(M,'index_assets',return_value={}):
                view=M.build_sharded_view(run,manifest,['q1','q2'])
                self.assertEqual(view['verification']['model_calls_matched'],2)
                self.assertFalse(view['verification']['reference_labels_read'])
                self.assertEqual([case['prediction']['question_id'] for case in view['cases']],['q1','q2'])
                self.assertIn('judge',view['cases'][1]['turns'][0]['calls'])
                with self.assertRaises(ValueError):M.build_sharded_view(run,manifest,['absent'])

    def test_raw_medical_text_is_inert_embedded_json(self):
        view={'text':'</script><script>alert(1)</script> & <b>medical text</b>'}
        html=M.render_html(view)
        encoded=html.split('<script id="payload" type="application/json">',1)[1].split('</script>',1)[0]
        self.assertNotIn('<',encoded)
        self.assertEqual(json.loads(encoded),view)


if __name__ == '__main__':
    unittest.main()
