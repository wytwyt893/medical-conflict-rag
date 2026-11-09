"""来源字段对照：检查原文身份、未知版本、标签隔离和输入不变性；不加载模型。"""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('source_context_fixture',
    ROOT / 'experiments/03_benchmark/tempomed/source_context.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


class SourceContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); (self.root / 'artifacts/data/raw').mkdir(parents=True)
        self.documents = []
        for pmid, title, year in [('100', 'Practice guideline 2022', '2023'),
                                  ('200', 'Earlier practice recommendations', '2019')]:
            path = self.root / f'artifacts/data/raw/{pmid}.json'
            path.write_text(json.dumps([{'documents': [{'passages': [{'text': title,
                'infons': {'year': year, 'article-id_pmid': pmid}}]}]}]))
            self.documents.append({'document_id': 'pubmed:' + pmid, 'title': title,
                'publication_year_as_released': year,
                'guideline_year_title_candidates': ['2022'] if pmid == '100' else [],
                'source_path': str(path.relative_to(self.root)), 'source_sha256': M.fingerprint(path)['sha256'],
                'correct_answer': 'DO_NOT_FORWARD', 'version_relationship': 'UNVERIFIED_NEWER'})
        self.catalog = M.SourceCatalog(self.documents, root=self.root)
        self.candidates = {f'c{n}': M.Candidate(f'c{n}', 'Same original sentence.',
            M.SourceRef('pubmed:' + pmid, section_path=('Chapter',)))
            for n, pmid in [(1, '100'), (2, '200')]}

    def messages(self, role, ids=('c1',)):
        values = [{'candidate_id': cid, 'text': self.candidates[cid].text,
                   **({'id': i} if role == 'extractor' else {'evidence_id': f'E{i}',
                     'document_id': self.candidates[cid].source.document_id, 'date': None, 'version': None})}
                  for i, cid in enumerate(ids, 1)]
        user = {'ORIGINAL QUESTION': 'Original case and options.', M.FIELDS[role]: values,
                'MISSING INFORMATION': {'description': 'Unchanged full feedback'},
                'document_selection_history': [{'turn': 1, 'selected_candidate_ids': list(ids)}]}
        return [{'role': 'system', 'content': 'Original role prompt.'},
                {'role': 'user', 'content': json.dumps(user, ensure_ascii=False)}]

    def test_only_source_field_is_added_without_changing_question_sentences_gap_or_order(self):
        for role in M.FIELDS:
            original = self.messages(role, ('c2', 'c1')); frozen = copy.deepcopy(original)
            updated = M.add_source_context(original, role, self.candidates, self.catalog)
            self.assertEqual(original, frozen); self.assertEqual(updated[0], original[0])
            payload = json.loads(updated[1]['content']); metadata = payload.pop('SOURCE_METADATA')
            self.assertEqual(payload, json.loads(original[1]['content']))
            self.assertEqual([r['candidate_id'] for r in metadata['candidate_sources']], ['c2', 'c1'])
            self.assertEqual([r['document_id'] for r in metadata['documents']], ['pubmed:200', 'pubmed:100'])
            self.assertTrue(all(c.source.date is None and c.source.version is None for c in self.candidates.values()))

    def test_publication_year_and_title_year_are_separate_and_unknown_versions_are_not_inferred(self):
        metadata = self.catalog.metadata('pubmed:100')
        self.assertEqual(metadata['publication_year_as_released'], '2023')
        self.assertEqual(metadata['year_mentions_in_title'], ['2022'])
        for key in ('confirmed_guideline_version', 'effective_date', 'version_relationship'):
            self.assertIsNone(metadata[key])
        self.assertNotIn('DO_NOT_FORWARD', json.dumps(metadata))
        self.assertNotIn('UNVERIFIED_NEWER', json.dumps(metadata))
        metadata['title'] = 'Changed caller copy'
        self.assertEqual(self.catalog.metadata('pubmed:100')['title'], 'Practice guideline 2022')

    def test_only_current_input_sources_are_shown_and_same_text_sources_remain_distinct(self):
        single = M.add_source_context(self.messages('reasoner'), 'reasoner', self.candidates, self.catalog)
        self.assertEqual(len(json.loads(single[1]['content'])['SOURCE_METADATA']['documents']), 1)
        both = M.add_source_context(self.messages('reasoner', ('c1', 'c2')), 'reasoner', self.candidates, self.catalog)
        payload = json.loads(both[1]['content'])
        self.assertEqual(len(payload['SOURCE_METADATA']['documents']), 2)
        self.assertEqual([r['evidence_id'] for r in payload['EVIDENCE']], ['E1', 'E2'])

    def test_missing_candidate_wrong_source_and_changed_text_are_rejected(self):
        with self.assertRaises(M.IdentityError):
            M.add_source_context(self.messages('judge'), 'judge', {}, self.catalog)
        for field, value in [('text', 'Invented medical conclusion'), ('document_id', 'pubmed:200')]:
            messages = self.messages('judge'); user = json.loads(messages[1]['content'])
            user['CONTEXT'][0][field] = value; messages[1]['content'] = json.dumps(user)
            with self.assertRaises(M.IdentityError):
                M.add_source_context(messages, 'judge', self.candidates, self.catalog)
        messages = M.add_source_context(self.messages('judge'), 'judge', self.candidates, self.catalog)
        with self.assertRaises(M.IdentityError):
            M.add_source_context(messages, 'judge', self.candidates, self.catalog)

    def test_live_wrapper_forwards_actual_messages_and_keeps_budget_and_original_facts(self):
        recorded = []
        backend = SimpleNamespace(model_weights_loaded=True,
            generate=lambda messages, **kwargs: recorded.append((messages, kwargs)) or 'raw fixture')
        wrapped = M.SourceContextBackend(backend, self.candidates, self.catalog)
        budget = object()
        for role in M.FIELDS:
            original = self.messages(role)
            self.assertEqual(wrapped.generate(original, role=role, config=budget), 'raw fixture')
            actual, kwargs = recorded[-1]
            self.assertIs(kwargs['config'], budget)
            self.assertEqual(kwargs['role'], role)
            self.assertEqual(wrapped.last_messages[role], actual)
            payload = json.loads(actual[1]['content']); payload.pop('SOURCE_METADATA')
            self.assertEqual(payload, json.loads(original[1]['content']))
        self.assertTrue(wrapped.model_weights_loaded)
        with self.assertRaises(M.IdentityError):
            wrapped.generate(self.messages('reasoner'), role='setr', config=budget)

    def test_changed_raw_source_or_mismatched_registry_cannot_silently_enter_input(self):
        self.documents[0]['publication_year_as_released'] = '2022'
        with self.assertRaises(M.IdentityError): self.catalog.metadata('pubmed:100')
        self.documents[0]['publication_year_as_released'] = '2023'
        path = self.root / self.documents[0]['source_path']; path.write_text('Changed source')
        with self.assertRaises(M.IdentityError): self.catalog.metadata('pubmed:100')

    def test_cached_source_is_rechecked_and_duplicate_document_ids_are_rejected(self):
        self.catalog.metadata('pubmed:100'); self.catalog.verify()
        (self.root / self.documents[0]['source_path']).write_text('Changed after caching')
        with self.assertRaises(M.IdentityError): self.catalog.verify()
        with self.assertRaises(M.IdentityError):
            M.SourceCatalog(self.documents + [self.documents[0]], root=self.root)

    def test_gpu_execution_requires_explicit_approval_before_preparing_or_loading(self):
        config = M.DEFAULT_CONFIG
        self.assertFalse(tomllib.loads((ROOT / config).read_text())['runtime']['gpu_execution_approved'])
        with patch.object(M, 'prepare') as prepare, patch.object(M.SHARED.smoke, 'probe_gpu') as probe:
            with self.assertRaises(ValueError): M.run(config, 'artifacts/runs/unapproved')
            prepare.assert_not_called(); probe.assert_not_called()

    def replay_fixture(self, first_error=None, stream=None):
        request = {'question_id': 'fixture', 'role': 'reasoner', 'arm': 'source_context',
                   'source_log': 'fixture', 'call': 1, 'source_turn': 4,
                   'messages': self.messages('reasoner')}
        model = SimpleNamespace(calls=0)
        def generate(messages, **kwargs):
            model.calls += 1
            if model.calls == 1 and first_error and not isinstance(first_error, M.OutputFormatError):
                raise first_error
            row = {'raw': {'text': '{"answer":"E","citation_ids":[]}', 'finish_reason': 'stop'},
                   'output_token_ids': [1]}
            if model.calls == 1 and first_error: row = {'raw': None, 'error_type': 'OutputFormatError'}
            model.call_sink(row)
            if model.calls == 1 and first_error: raise first_error
        model.generate = generate
        cuda = SimpleNamespace(max_memory_reserved=lambda _: 0, reset_peak_memory_stats=lambda: None)
        result = M.replay_requests([request, request], model, {'reasoner': object()},
            stream if stream is not None else io.StringIO(), cuda, lambda *args: None)
        return model, result

    def test_ordinary_length_error_is_saved_and_next_request_continues(self):
        stream = io.StringIO()
        model, reviews = self.replay_fixture(M.OutputFormatError('fixture length'), stream)
        self.assertEqual(model.calls, 2); self.assertEqual(reviews, 1)
        rows = [json.loads(s) for s in stream.getvalue().splitlines()]
        self.assertEqual(len(rows), 2); self.assertIsNone(rows[0]['raw'])
        self.assertFalse(rows[0]['view']['valid']); self.assertTrue(rows[1]['view']['valid'])

    def test_device_and_io_errors_stop_without_retrying(self):
        class FailedDisk(io.StringIO):
            def write(self, value): raise OSError('fixture disk full')
        with self.assertRaisesRegex(RuntimeError, 'device'):
            self.replay_fixture(RuntimeError('fixture device failure'))
        with self.assertRaisesRegex(OSError, 'disk full'): self.replay_fixture(stream=FailedDisk())


if __name__ == '__main__': unittest.main()
