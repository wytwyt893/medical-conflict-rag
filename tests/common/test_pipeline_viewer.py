"""Saved-run viewer checks: attribution, skipped stages and inert HTML data."""
import copy
import importlib.util
import json
from pathlib import Path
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

    def test_raw_medical_text_is_inert_embedded_json(self):
        view={'text':'</script><script>alert(1)</script> & <b>medical text</b>'}
        html=M.render_html(view)
        encoded=html.split('<script id="payload" type="application/json">',1)[1].split('</script>',1)[0]
        self.assertNotIn('<',encoded)
        self.assertEqual(json.loads(encoded),view)


if __name__ == '__main__':
    unittest.main()
