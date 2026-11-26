"""CPU fixtures pass through real source/Gap wrappers and answer parsers, no model load."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('public_qa_test_runner',
    ROOT / 'experiments/02_research/19_llama_downstream_ablation/run_public_qa.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
from benchmarks import test_s2g_partner_service as fixtures
from medical_conflict_rag.contracts import OutputFormatError
from medical_conflict_rag.model_ports import SUFF_SYSTEM_PROMPT
import score_open_qa


class ScriptedBackend:
    model_weights_loaded = False
    variant = 'base'

    def __init__(self, allowed):
        self.allowed, self.records, self.invalid, self.critical = allowed, [], None, None

    def generate(self, messages, *, role, config):
        if role not in self.allowed: raise AssertionError('Wrong model role routing')
        self.records.append({'role': role, 'messages': messages, 'config': config})
        if self.critical: raise self.critical
        if self.invalid: raise OutputFormatError(self.invalid)
        content = json.loads(messages[1]['content']) if role != 'setr' else None
        if role == 'setr': text = '### Final Selection: [1]'
        elif role == 'extractor': text = json.dumps({'evidence_global_ids': [content['SENTENCES'][0]['id']]})
        elif role == 'judge':
            sufficient = len(self.records) % 2 == 0
            text = json.dumps({'sufficient': sufficient, 'gap_items': [] if sufficient else [{
                'category': 'attribute', 'target': 'bridge entity', 'slot': 'identity',
                'description': 'Complete fixture gap description preserved across all downstream inputs'}]})
        else: text = json.dumps({'answer': 'Unrestricted CPU fixture answer',
                                'citation_ids': [content['EVIDENCE'][0]['evidence_id']]})
        return runner.RawOutput(text)


class PublicQARunnerTests(unittest.TestCase):
    def setup_case(self, tmp):
        session, transport = fixtures.PartnerServiceTests().setup_session(tmp)
        session.import_next(); session.import_next()
        output = Path(tmp) / 'qa'; output.mkdir()
        retriever = runner.S2gRetriever(session, output / 'retrieval', query_ids=['q0', 'q1'], max_requests=8)
        setr, llama, judge = ScriptedBackend({'setr'}), ScriptedBackend({'extractor', 'reasoner'}), ScriptedBackend({'judge'})
        ports = runner.assemble(retriever, setr, llama, judge, output, fixture=True)
        return output, retriever, ports, setr, llama, judge, transport

    def test_two_turn_free_text_qa_and_full_gap_keep_gold_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, retriever, ports, setr, llama, judge, transport = self.setup_case(tmp)
            try:
                records = runner.run_questions([{'query_id': 'q0', 'Question': 'Question 0?'}],
                    retriever, ports, output, fixture=True)
                self.assertEqual(records[0]['status'], 'ok')
                self.assertEqual(records[0]['answer'], 'Unrestricted CPU fixture answer')
                self.assertEqual(records[0]['turns'], 2)
                traces = list(runner.read_jsonl(output / 'traces.jsonl'))
                self.assertEqual([t['turn'] for t in traces], [1, 2])
                self.assertTrue(all(t['mode'] == 'cpu_simulation' and not t['gpu_used'] for t in traces))
                gap = 'Complete fixture gap description'
                self.assertIn(gap, transport.calls[-1][2]['payload']['queries'][0])
                self.assertIn('Question 0?', transport.calls[-1][2]['payload']['queries'][0])
                self.assertIn(gap, str(setr.records[1]['messages']))
                self.assertIn(gap, str([r for r in llama.records if r['role'] == 'extractor'][1]['messages']))
                self.assertEqual(judge.records[0]['messages'][0]['content'], SUFF_SYSTEM_PROMPT)
                documents = json.loads(judge.records[0]['messages'][1]['content'])['SOURCE_METADATA']['documents']
                self.assertEqual([d['document_id'] for d in documents], ['p3'])
                self.assertTrue(all(d['publication_year_as_released'] is None for d in documents))
                self.assertNotIn('SECRET GOLD', str(setr.records + llama.records + judge.records))
                metrics, _ = score_open_qa.evaluate(['q0'], {'q0': ['Unrestricted CPU fixture answer']}, records)
                self.assertEqual(metrics['EM_percent'], 100.0)
            finally: retriever.close()

    def test_ordinary_length_failure_keeps_question_and_next_question_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, retriever, ports, setr, llama, judge, _ = self.setup_case(tmp)
            llama.invalid = 'Input exceeds 7168; no truncation'
            try:
                records = runner.run_questions([{'query_id': q, 'Question': f'Question {i}?'}
                    for i, q in enumerate(['q0', 'q1'])], retriever, ports, output, fixture=True)
                self.assertEqual([r['status'] for r in records], ['invalid', 'invalid'])
                self.assertTrue(all(r['stop_reason'] == 'invalid_extractor_output' for r in records))
                self.assertFalse(judge.records)
                metrics, _ = score_open_qa.evaluate(['q0', 'q1'], {'q0': ['A'], 'q1': ['B']}, records)
                self.assertEqual(metrics['questions'], 2)
                self.assertEqual(metrics['EM_percent'], 0)
            finally: retriever.close()

    def test_critical_failure_stops_without_retrieval_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, retriever, ports, setr, llama, judge, _ = self.setup_case(tmp)
            setr.critical = RuntimeError('device failure fixture')
            try:
                with self.assertRaises(RuntimeError):
                    runner.run_questions([{'query_id': 'q0', 'Question': 'Question 0?'},
                        {'query_id': 'q1', 'Question': 'Question 1?'}], retriever, ports, output, fixture=True)
                self.assertEqual(retriever.calls, 1)
                self.assertTrue((output / 'critical_failure.jsonl').exists())
            finally: retriever.close()

    def test_false_gpu_approval_refuses_before_network_or_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            runner.write_json(directory / 'plan.json', {'schema': 'test'})
            runner.write_json(directory / 'gpu.json', {'approved': False})
            with patch.object(runner, 'Session', side_effect=AssertionError('no network')):
                with patch.object(runner.TransformersChatBackend, 'from_local', side_effect=AssertionError('no weights')):
                    with self.assertRaises(ValueError):
                        runner.execute(directory, directory / 'gpu.json', directory / 'absent-api.json',
                            directory / 'absent-session', 'http://offline.invalid', 'test')


if __name__ == '__main__': unittest.main()
