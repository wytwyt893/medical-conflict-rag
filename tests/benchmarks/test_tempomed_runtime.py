"""真实入口的名单、授权与失败轮留存；CPU检查不加载权重、不访问GPU。"""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

ENTRY = Path(__file__).resolve().parents[2] / 'experiments/03_benchmark/tempomed/run_smoke.py'
SPEC = importlib.util.spec_from_file_location('tempomed_runtime', ENTRY)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class TempoMedRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.questions = [M.task.Question(f'q:{i}:view:{v}', 'fixture', 'en')
                          for i in range(12) for v in M.task.VARIANTS]
        self.ids = [f'q:{i}:view:shuffle_1' for i in range(10)]
        self.smoke = {'smoke_ids': self.ids, 'pilot_ids': self.ids[:1], 'variant': 'shuffle_1'}

    def test_only_predeclared_first_ten_shuffled_questions(self):
        self.assertEqual([q.question_id for q in M.select_questions(self.questions, self.smoke, 10)], self.ids)
        for count in [1, 11, True]:
            with self.assertRaises(ValueError): M.select_questions(self.questions, self.smoke, count)

    def test_changing_question_order_or_variant_stops(self):
        for changed in [dict(self.smoke, smoke_ids=self.ids[::-1], pilot_ids=self.ids[-1:]),
                        dict(self.smoke, variant='original'),
                        dict(self.smoke, smoke_ids=self.ids[:9] + self.ids[:1])]:
            with self.assertRaises(M.IdentityError): M.select_questions(self.questions, changed, 10)

    def test_unapproved_run_stops_before_files_or_gpu(self):
        with patch.object(M, 'probe_gpu') as probe:
            with self.assertRaises(ValueError):
                M.run('experiments/03_benchmark/tempomed/smoke.toml', 'artifacts/runs/unapproved')
            probe.assert_not_called()

    def test_device_binding_error_precedes_driver_access(self):
        with patch.dict(M.os.environ, {'CUDA_VISIBLE_DEVICES': '1'}), patch.object(M.subprocess, 'run') as driver:
            with self.assertRaises(M.IdentityError): M.probe_gpu(0)
            driver.assert_not_called()

    def test_early_failure_trace_without_extracted_evidence_is_retained(self):
        trace = {'extracted_evidence': None, 'stop_reason': 'invalid_setr_output'}
        self.assertIs(M.attach_sources(trace, {}, {}), trace)
        self.assertEqual(trace['evidence_source_fragments'], [])
        self.assertEqual(trace['stop_reason'], 'invalid_setr_output')

    def test_mapping_failure_saves_raw_trace_and_still_stops(self):
        trace = {'extracted_evidence': [{'candidate_id': 'c:1', 'evidence_id': 'e:1'}],
                 'judge_raw': {'text': 'original output'}, 'turn': 3}
        stream = io.StringIO()
        with patch.object(M.task, 'evidence_sources', side_effect=KeyError('passage_id')):
            with self.assertRaises(KeyError):
                M.save_trace(trace, {'c:1': SimpleNamespace(candidate=None)}, {}, stream)
        saved = json.loads(stream.getvalue())
        self.assertEqual(saved['judge_raw'], trace['judge_raw'])
        self.assertEqual(saved['extracted_evidence'], trace['extracted_evidence'])
        self.assertEqual(saved['source_mapping_error']['type'], 'KeyError')

    def test_runtime_bioc_lookup_resolves_table_text_and_tail_spans(self):
        # 走真实运行使用的简化BioC读取接口；以前只测过准备阶段的完整block。
        with tempfile.TemporaryDirectory(dir=M.ROOT / 'artifacts/cache') as directory:
            path = Path(directory) / 'bioc.json'
            path.write_text(json.dumps([{'documents': [{'passages': [{'text': 'A5mg daily',
                'infons': {'xml': '<table><tr><td>A</td><td>5 <i>mg</i> daily</td></tr></table>'}}]}]}]))
            digest = M.fingerprint(path)['sha256']; passage = f'pubmed:1:sha:{digest}:p:0'
            origins = [('A', [0, 0], 'text'), ('5 ', [0, 1], 'text'),
                       ('mg', [0, 1, 0], 'text'), (' daily', [0, 1, 0], 'tail')]
            maps, cursor = [], 0
            for text, node, slot in origins:
                maps.append({'render_start': cursor, 'render_end': cursor + len(text), 'role': 'body',
                    'origin': {'kind': 'xml_text', 'passage_id': passage, 'node_path': node,
                               'slot': slot, 'char_start': 0, 'char_end': len(text)}})
                cursor += len(text)
            candidate = M.task.Candidate('c:1', 'A5 mg daily', M.task.SourceRef('pubmed:1'),
                {'source_path': str(path.relative_to(M.ROOT)), 'source_sha256': digest, 'source_map': maps})
            cache = {}
            result = M.task.evidence_sources(candidate, {'start': 0, 'end': cursor}, cache)
            self.assertEqual(''.join(f['text'] for f in result['source_fragments']), candidate.text)
            self.assertTrue(result['multi_span'])
            tail = M.task.evidence_sources(candidate, {'start': 5, 'end': cursor}, cache)
            self.assertEqual(tail['source_fragments'][0]['text'], ' daily')


if __name__ == '__main__': unittest.main()
