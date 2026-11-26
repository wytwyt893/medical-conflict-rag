"""Streaming public-corpus export, exact response mapping and label isolation."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('s2g_partner_preparation',
    ROOT / 'experiments/03_benchmark/common/prepare_s2g_partner.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class S2gPartnerTests(unittest.TestCase):
    def source(self, root, rows=None):
        source = root / 'derived'
        (source / 'queries').mkdir(parents=True)
        rows = rows or [{'_id': 'p1', 'title': 'Original title', 'text': 'Original body with é and 中文.'},
                        {'_id': 'p2', 'title': 'Title only', 'text': ''},
                        {'_id': 'p3', 'title': '', 'text': 'Third original body.'}]
        queries = [{'question_id': f'q{i}', 'question': f'Question {i}?',
                    'dataset': 'hotpotqa', 'split': 'validation'} for i in range(5)]
        (source / 'corpus.jsonl').write_text(''.join(prep.dumps(x) + '\n' for x in rows))
        (source / 'queries/validation.jsonl').write_text(''.join(prep.dumps(x) + '\n' for x in queries))
        prep.write_json(source / 'eval_first1000_ids.json', [q['question_id'] for q in queries])
        manifest = {'dataset': 'hotpotqa', 'corpus': {'documents': len(rows)},
                    'qa': {'splits': {'validation': {'unique_questions': 5}}},
                    'official_s2g_commit': 'pinned', 'files': {name: prep.fingerprint(source / name)
                    for name in ['corpus.jsonl', 'queries/validation.jsonl', 'eval_first1000_ids.json']}}
        prep.write_json(source / 'manifest.json', manifest)
        # Export must work without any offline files; malformed trap file is never opened.
        (source / 'offline').mkdir()
        (source / 'offline/validation_labels.jsonl').write_text('SECRET GOLD, NOT JSON')
        return source

    def export(self, tmp, rows=None):
        root = Path(tmp)
        source = self.source(root, rows)
        output = root / 'export'
        prep.export_dataset('hotpotqa', output, derived=source, shard_rows=2)
        return source, output / 'full'

    def test_streaming_full_export_round_trip_preserves_original_body_and_unicode_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, bundle = self.export(tmp)
            check = prep.check_bundle(bundle)
            self.assertEqual((check['chunk_count'], check['query_count'], check['shards']), (3, 5, 2))
            catalog = prep.DiskCatalog(bundle)
            try:
                original = [json.loads(x) for x in (source / 'corpus.jsonl').read_text().splitlines()]
                for item in original:
                    index = catalog.record(item['_id'])
                    chunk = catalog[item['_id']]
                    self.assertEqual(chunk['content'][index['body_start']:], item['text'])
                    with (source / 'corpus.jsonl').open('rb') as stream:
                        stream.seek(index['source_offset'])
                        self.assertEqual(json.loads(stream.read(index['source_length'])), item)
                self.assertEqual(list(catalog), ['p1', 'p2', 'p3'])
            finally:
                catalog.close()

    def test_empty_body_retained_as_title_only_but_not_claimed_body_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, bundle = self.export(tmp)
            catalog = prep.DiskCatalog(bundle)
            try:
                self.assertEqual(catalog['p2']['content'], 'Title only\n')
                candidate = catalog.candidate('p2')
                self.assertTrue(candidate.structure_refs['body_empty'])
                self.assertEqual(candidate.structure_refs['body_length'], 0)
                self.assertEqual(catalog.manifest['empty_body_count'], 1)
                self.assertFalse(catalog.manifest['external_gates']['title_only_policy_confirmed'])
            finally:
                catalog.close()

    def test_answers_and_source_whitelists_cannot_enter_query_conversion(self):
        for key in ['answers', 'explanation', 'supporting_facts', 'context', 'source_hints']:
            row = {'question_id': 'q1', 'question': 'Q?', 'dataset': 'hotpotqa', 'split': 'validation', key: 'GOLD'}
            with self.subTest(key=key), self.assertRaises(ValueError):
                prep.partner_query(row, 'hotpotqa')

    def test_original_corpus_with_hidden_label_fields_is_not_allowlisted(self):
        with self.assertRaises(ValueError):
            prep.render_chunk({'_id': 'p1', 'title': 'T', 'text': 'Body', 'answer': 'GOLD'})

    def test_unicode_line_separator_in_question_is_not_a_jsonl_record_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.source(root)
            path = source / 'queries/validation.jsonl'
            rows = list(prep.read_jsonl(path))
            rows[0]['question'] = 'Question with\u2028a separator\u0085inside?'
            path.write_text(''.join(prep.dumps(row) + '\n' for row in rows))
            manifest = json.loads((source / 'manifest.json').read_text())
            manifest['files']['queries/validation.jsonl'] = prep.fingerprint(path)
            (source / 'manifest.json').write_text(json.dumps(manifest))
            prep.export_dataset('hotpotqa', root / 'export', derived=source, shard_rows=2)
            bundle = root / 'export/full'
            self.assertEqual(prep.check_bundle(bundle)['query_count'], 5)
            self.assertEqual(next(prep.read_jsonl(bundle / 'queries.jsonl'))['Question'], rows[0]['question'])

    def test_duplicate_ids_cannot_be_silently_overwritten_in_catalog(self):
        rows = [{'_id': 'p1', 'title': 'T', 'text': 'Original'},
                {'_id': 'p1', 'title': 'T', 'text': 'Conflicting'}]
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(sqlite3.IntegrityError):
            self.export(tmp, rows)
        # No successful manifest was emitted, so partial export cannot pass check.

    def test_same_text_with_different_source_ids_is_not_deduplicated(self):
        rows = [{'_id': key, 'title': 'Same', 'text': 'Same'} for key in ['a', 'b']]
        with tempfile.TemporaryDirectory() as tmp:
            _, bundle = self.export(tmp, rows)
            self.assertEqual(prep.check_bundle(bundle)['chunk_count'], 2)

    def response(self, bundle):
        catalog = prep.DiskCatalog(bundle)
        try:
            contents = {key: catalog[key]['content'] for key in ['p1', 'p3']}
        finally:
            catalog.close()
        return {'queries': ['Question 0?'],
                'debug': [{'mode': 'dense', 'reranked': False,
                           'candidates': [{'chunk_id': 'p1'}, {'chunk_id': 'p3'}]}],
                'result': [[{'document': {'id': key, 'contents': contents[key]}, 'score': score}
                            for key, score in [('p3', .8), ('p1', .7)]]]}

    def test_response_uses_ids_and_exact_text_not_debug_array_order_and_builds_setr_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, bundle = self.export(tmp)
            response = self.response(bundle)
            query = {'query_id': 'q0', 'Question': 'Question 0?', 'time_constraint': None}
            normalized, candidates = prep.normalize_response(response, query, bundle)
            self.assertEqual([x['chunk_id'] for x in normalized['candidates']], ['p3', 'p1'])
            self.assertEqual([x.candidate_id for x in candidates], ['p3', 'p1'])
            from medical_conflict_rag.adapters import build_setr_messages
            messages = build_setr_messages(query['Question'], candidates)
            self.assertIn('Original body with é and 中文.', str(messages))
            self.assertNotIn('SECRET GOLD', str(messages))

    def test_unknown_or_changed_returned_content_stops_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, bundle = self.export(tmp)
            response = self.response(bundle)
            response['result'][0][0]['document']['contents'] = 'Wrong original text'
            with self.assertRaises(ValueError):
                prep.normalize_response(response, {'query_id': 'q0', 'Question': 'Question 0?'}, bundle)

    def test_shard_or_original_source_tamper_is_rejected_without_replacing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, bundle = self.export(tmp)
            path = bundle / 'chunks/part-00000.jsonl'
            path.write_bytes(path.read_bytes().replace(b'Original body', b'Changed body!'))
            with self.assertRaises(ValueError):
                prep.check_bundle(bundle)
            (source / 'corpus.jsonl').write_text('changed')
            with self.assertRaises(ValueError):
                prep.export_dataset('hotpotqa', Path(tmp) / 'other', derived=source)

    def test_request_toggles_budget_and_no_network_execution_are_explicit(self):
        request = prep.retrieval_payload('Question?', 'new_independent_test', 6)
        self.assertEqual(request['queries'], ['Question?'])
        self.assertEqual(request['topk'], 6)
        self.assertTrue(request['debug'])
        for key in ['enable_bm25', 'enable_rerank', 'enable_query_fusion', 'enable_sub_question']:
            self.assertIs(request[key], False)
        self.assertEqual(request['window_radius'], 0)
        with self.assertRaises(ValueError):
            prep.retrieval_payload('Question?', 'collection', 21)


if __name__ == '__main__':
    unittest.main()
