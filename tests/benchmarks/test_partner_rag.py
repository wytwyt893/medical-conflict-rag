"""合作方数据接口：使用虚构文段/假HTTP响应，不加载模型或访问网络。"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/03_benchmark/tempomed/partner_rag'


def load(name):
    spec = importlib.util.spec_from_file_location('partner_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C, E, L = load('windows_client'), load('export'), load('organize_data')
from medical_conflict_rag.paths import resolve_data_path


class PartnerRagTests(unittest.TestCase):
    def setUp(self):
        self.query = {'query_id': 'q:1', 'Question': 'Fixture question?', 'time_constraint': None}
        self.lookup = {'pubmed:1:c1': {'chunk_id': 'pubmed:1:c1', 'content': 'Older recommendation.'},
                       'pubmed:2:c2': {'chunk_id': 'pubmed:2:c2', 'content': 'Newer recommendation.'}}
        for key, row in self.lookup.items():
            row.update({'document_id': key.rsplit(':', 1)[0], 'section_path': 'Fixture > Section',
                        'char_ranges': [], 'embedding_text': row['content']})

    def response(self):
        return {'queries': [self.query['Question']], 'result': [[
            {'document': {'id': 'pubmed:2:c2', 'contents': 'Newer recommendation.', 'metadata': {}}, 'score': 0.9},
            {'document': {'id': 'pubmed:1:c1', 'contents': 'Older recommendation.', 'metadata': {}}, 'score': 0.8}]],
            'debug': [{'mode': 'dense', 'candidate_pool_size': 2, 'reranked': False,
                       'planned_queries': [self.query['Question']], 'candidates': [
                {'chunk_id': 'pubmed:1:c1'}, {'chunk_id': 'pubmed:2:c2'}]}]}

    def package(self, directory):
        E.write_rows(directory / 'chunks.jsonl', self.lookup.values())
        E.write_rows(directory / 'queries.jsonl', [self.query])
        manifest = {'schema': 'tempomed_partner_export_v2', 'file_count': 3,
                    'package': 'smoke', 'live_upload_allowed': True, 'uncertain_license_documents': 0,
                    'chunk_count': 2, 'query_count': 1,
                    'files': {n: C.fingerprint(directory / n) for n in ['chunks.jsonl', 'queries.jsonl']}}
        (directory / 'manifest.json').write_text(json.dumps(manifest))
        return manifest

    def test_final_order_is_not_debug_array_order(self):
        result = C.normalize(self.response(), self.query, self.lookup)
        self.assertEqual([x['chunk_id'] for x in result['candidates']], ['pubmed:2:c2', 'pubmed:1:c1'])

    def test_debug_extra_candidates_do_not_become_final_hits(self):
        response = self.response()
        response['result'][0].pop()
        self.assertEqual(len(C.normalize(response, self.query, self.lookup)['candidates']), 1)

    def test_ambiguous_equal_text_is_not_guessed_from_position(self):
        self.lookup['pubmed:1:c1']['content'] = 'Newer recommendation.'
        response = self.response()
        response['result'][0][0]['document']['id'] = 'opaque-service-id'
        with self.assertRaises(ValueError):
            C.normalize(response, self.query, self.lookup)

    def test_explicit_id_resolves_equal_text_different_sources(self):
        self.lookup['pubmed:1:c1']['content'] = 'Newer recommendation.'
        response = self.response()
        response['result'][0] = [{'document': {'id': 'pubmed:2:c2', 'contents': 'Newer recommendation.'}}]
        self.assertEqual(C.normalize(response, self.query, self.lookup)['candidates'][0]['chunk_id'], 'pubmed:2:c2')

    def test_wrong_explicit_id_or_text_is_rejected(self):
        response = self.response()
        response['result'][0][0]['document']['id'] = 'pubmed:1:c1'
        with self.assertRaises(ValueError):
            C.normalize(response, self.query, self.lookup)

    def test_unknown_debug_id_is_rejected(self):
        response = self.response()
        response['debug'][0]['candidates'][0]['chunk_id'] = 'unknown'
        with self.assertRaises(ValueError):
            C.normalize(response, self.query, self.lookup)

    def test_wrong_query_or_actual_rerank_is_rejected(self):
        for edit in ['query', 'rerank', 'window']:
            response = self.response()
            if edit == 'query': response['queries'] = ['Different question']
            if edit == 'rerank': response['debug'][0]['reranked'] = True
            if edit == 'window': response['debug'][0]['candidates'][0]['window_source'] = 'neighbor'
            with self.assertRaises(ValueError): C.normalize(response, self.query, self.lookup)

    def test_request_has_explicit_controls_and_no_gold_filter(self):
        request = C.retrieve_payload(self.query, 'smk_fixture_test')
        for name in ['enable_bm25', 'enable_rerank', 'enable_query_fusion', 'enable_sub_question']:
            self.assertIs(request[name], False)
        self.assertEqual(request['window_radius'], 0)
        self.assertEqual(request['source_name'], [])
        self.assertTrue(request['debug'])
        self.assertEqual(request['queries'], ['Fixture question?'])
        with self.assertRaises(ValueError): C.retrieve_payload(self.query, 'x', 21)

    def test_package_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.package(root)
            C.check_package(root)
            (root / 'chunks.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError): C.check_package(root)

    def test_hidden_fields_cannot_be_added_even_with_new_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.query['Explanation'] = 'Hidden evaluation text'
            self.package(root)
            with self.assertRaises(ValueError): C.check_package(root)

    def test_import_checks_task_and_counts(self):
        class Fake:
            def __init__(self, total): self.total, self.calls = total, []
            def request(self, method, path, **kwargs):
                self.calls.append((method, path))
                if path == '/retrieve':
                    assert kwargs['expected_status'] == 404
                    return {'detail': 'collection not found'}
                return {'task_id': 'task'} if method == 'POST' else {
                    'task_id': 'task', 'collection': 'smk_tempomed_fixture_test', 'status': 'succeeded',
                    'total': self.total, 'inserted': self.total, 'skipped': 0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.package(root)
            good = Fake(2)
            C.import_collection(good, root, 'smk_tempomed_fixture_test', 'embedding-fixture')
            self.assertEqual([c[0] for c in good.calls], ['POST', 'POST', 'GET'])
            with self.assertRaises(ValueError): C.import_collection(Fake(1), root, 'smk_tempomed_fixture_test', 'x')

    def test_mapping_failure_is_saved_without_inventing_hits(self):
        class Fake:
            def request(_, *args, **kwargs):
                result = self.response()
                result['result'][0][0]['document']['contents'] = 'Changed source'
                return result
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.package(root)
            with self.assertRaises(ValueError): C.retrieve(Fake(), root, 'smk_tempomed_fixture_test', root)
            result = C.rows(root / 'retrieval_results.jsonl')[0]
            self.assertEqual(result['status'], 'mapping_error')
            self.assertEqual(result['candidates'], [])

    def test_credentials_not_written_to_raw_log(self):
        class Response:
            status = 200
            def read(self): return b'{"ready":true}'
        class Connection:
            def __init__(self, *args, **kwargs): pass
            def request(self, *args, **kwargs):
                self.headers = kwargs['headers']
                assert self.headers['Authorization'] == 'Bearer PRIVATE-FIXTURE'
            def getresponse(self): return Response()
            def close(self): pass
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'FIXTURE_KEY': 'PRIVATE-FIXTURE'}):
            path = Path(tmp) / 'raw.jsonl'
            with patch.object(C.http.client, 'HTTPConnection', Connection):
                transport = C.Transport('http://fixture.invalid', path, api_key_env='FIXTURE_KEY')
                self.assertEqual(transport.request('GET', '/healthz'), {'ready': True})
            self.assertNotIn('PRIVATE-FIXTURE', path.read_text())

    def test_check_command_never_constructs_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.package(root)
            with patch('sys.argv', ['client', 'check', '--data', str(root)]), patch.object(C, 'Transport') as transport:
                C.main()
            transport.assert_not_called()

    def test_network_command_without_execute_stays_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.package(root)
            with patch('sys.argv', ['client', 'import', '--data', str(root)]), patch.object(C, 'Transport') as transport:
                C.main()
            transport.assert_not_called()

    def test_full_and_production_collection_are_blocked_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = self.package(root)
            for edit in ['full', 'collection']:
                manifest.update({'package': 'smoke', 'live_upload_allowed': True})
                if edit == 'full':
                    manifest.update({'package': 'full', 'live_upload_allowed': False})
                (root / 'manifest.json').write_text(json.dumps(manifest))
                with patch('sys.argv', ['client', 'import', '--data', str(root), '--execute',
                        '--base-url', 'http://fixture.invalid', '--collection',
                        'smk_tempomed_fixture_test' if edit == 'full' else 'production_collection']), patch.object(C, 'Transport') as t:
                    with self.assertRaises(ValueError): C.main()
                t.assert_not_called()

    def test_existing_collection_stops_before_import(self):
        class Existing:
            def __init__(self): self.calls = []
            def request(self, method, path, **kwargs):
                self.calls.append(path)
                raise RuntimeError('Expected404ButGot200')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.package(root); fake = Existing()
            with self.assertRaises(RuntimeError):
                C.import_collection(fake, root, 'smk_tempomed_fixture_test', 'x')
            self.assertEqual(fake.calls, ['/retrieve'])

    def restore_fixture(self, root):
        bundle = root / 'bundle'
        remote, private = bundle / 'windows/smoke', bundle / 'linux_only'
        remote.mkdir(parents=True); private.mkdir()
        manifest = self.package(remote)
        sources = []
        for cid, row in self.lookup.items():
            original = {'candidate_id': cid, 'text': row['content'], 'embedding_text': row['content'],
                'source': {'document_id': row['document_id'], 'version': None, 'date': None,
                           'dataset': 'fixture', 'section_path': ['Section']},
                'structure_refs': {'coordinate_scope': 'xml_node', 'source_map': [{
                    'render_start': 0, 'render_end': len(row['content']), 'role': 'body',
                    'origin': {'kind': 'xml_text', 'node_path': [0, 2], 'slot': 'tail',
                               'char_start': 37, 'char_end': 37 + len(row['content'])}}]}}
            sources.append(E.local_source(original))
        file = private / 'chunk_sources.jsonl'
        E.write_rows(file, sources)
        manifest['linux_source_map'] = {'relative_to_bundle': 'linux_only/chunk_sources.jsonl', **E.fingerprint(file)}
        (remote / 'manifest.json').write_text(json.dumps(manifest))
        result = C.normalize(self.response(), self.query, self.lookup)
        result.update({'package_chunks_sha256': manifest['files']['chunks.jsonl']['sha256'],
                       'package_queries_sha256': manifest['files']['queries.jsonl']['sha256']})
        return bundle, sources, result

    def test_restore_preserves_final_order_and_exact_xml_node_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, sources, result = self.restore_fixture(root)
            incoming, output = root / 'retrieval.jsonl', root / 'artifacts/setr_inputs.jsonl'
            E.write_rows(incoming, [result])
            with patch.object(E, 'ROOT', root): E.restore(bundle, incoming, output)
            restored = C.rows(output)[0]
            self.assertEqual([h['candidate']['candidate_id'] for h in restored['retrieval_hits']],
                             ['pubmed:2:c2', 'pubmed:1:c1'])
            self.assertEqual(restored['retrieval_hits'][0]['candidate']['structure_refs'], sources[1]['structure_refs'])
            self.assertFalse(restored['models_loaded'])

    def test_restore_keeps_missing_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            incoming, output = root / 'retrieval.jsonl', root / 'artifacts/setr_inputs.jsonl'
            E.write_rows(incoming, [])
            with patch.object(E, 'ROOT', root): E.restore(bundle, incoming, output)
            restored = C.rows(output)
            self.assertEqual(len(restored), 1)
            self.assertEqual(restored[0]['status'], 'missing')
            self.assertEqual(restored[0]['retrieval_hits'], [])

    def test_restore_rejects_changed_text_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, result = self.restore_fixture(root)
            result['candidates'][0]['content'] = 'Not the original source'
            incoming, output = root / 'retrieval.jsonl', root / 'artifacts/setr_inputs.jsonl'
            E.write_rows(incoming, [result])
            with patch.object(E, 'ROOT', root), self.assertRaises(ValueError): E.restore(bundle, incoming, output)
            self.assertFalse(output.exists())

    def test_empty_ranges_do_not_invent_or_mutate_local_xml_positions(self):
        row = {'candidate_id': 'pubmed:2:c2', 'text': 'Original text', 'embedding_text': 'Original text',
               'source': {'document_id': 'pubmed:2', 'section_path': ['Title', 'Recommendations']},
               'structure_refs': {'source_map': [{'origin': {'kind': 'xml_text', 'node_path': [1, 3],
                   'slot': 'tail', 'char_start': 37, 'char_end': 50}}]}}
        before = json.dumps(row, sort_keys=True)
        remote, local = E.partner_chunk(row), E.local_source(row)
        self.assertEqual(remote['char_ranges'], [])
        self.assertEqual(remote['chunk_id'], row['candidate_id'])
        self.assertEqual(remote['content'], row['text'])
        self.assertEqual(local['structure_refs'], row['structure_refs'])
        self.assertEqual(json.dumps(row, sort_keys=True), before)

    def test_nonempty_or_invented_offsets_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.lookup['pubmed:1:c1']['char_ranges'] = [{'char_start': 0, 'char_end': 3}]
            self.package(root)
            with self.assertRaises(ValueError): C.check_package(root)
        response = self.response()
        response['result'][0][0]['document']['metadata']['char_ranges'] = [{'char_start': 0, 'char_end': 3}]
        with self.assertRaises(ValueError): C.normalize(response, self.query, self.lookup)

    def test_window_empty_string_is_allowed_at_radius_zero(self):
        response = self.response()
        response['debug'][0]['candidates'][0]['window_source'] = ''
        self.assertEqual(C.normalize(response, self.query, self.lookup)['status'], 'ok')

    def test_serialized_empty_ranges_do_not_turn_into_fake_offsets(self):
        response = self.response()
        response['result'][0][0]['document']['metadata']['char_ranges'] = '[]'
        result = C.normalize(response, self.query, self.lookup)
        self.assertEqual(result['candidates'][0]['char_ranges'], [])
        response['result'][0][0]['document']['metadata']['char_ranges'] = '[{"char_start":0,"char_end":3}]'
        with self.assertRaises(ValueError): C.normalize(response, self.query, self.lookup)

    def test_request_and_response_match_supplied_openapi(self):
        reference = ROOT / 'references/partner_rag/partner_rag_openapi.json'
        if not reference.is_file(): self.skipTest('合作方参考资料只在本地保存')
        schemas = json.loads(reference.read_text())['components']['schemas']
        request = C.retrieve_payload(self.query, 'smk_tempomed_fixture_test')
        schema = schemas['RetrieveRequest']
        self.assertTrue(set(schema['required']) <= set(request))
        self.assertTrue(set(request) <= set(schema['properties']))
        self.assertIsInstance(request['source_name'], list)
        for key in ['topk', 'retrieve_top_k', 'rerank_top_k']:
            limits = schema['properties'][key]
            if 'anyOf' in limits: limits = limits['anyOf'][0]
            self.assertGreaterEqual(request[key], limits['minimum'])
            self.assertLessEqual(request[key], limits['maximum'])
        response = self.response()
        self.assertTrue(set(schemas['RetrieveResponse']['required']) <= set(response))
        document = response['result'][0][0]['document']
        self.assertTrue(set(schemas['LegacyDocument']['required']) <= set(document))
        for key in ['id', 'contents']: self.assertIsInstance(document[key], str)

    def test_spread_is_deterministic_and_includes_endpoints(self):
        self.assertEqual(E.spread(list(range(21)), 5), [0, 5, 10, 15, 20])

    def test_directory_move_preserves_bytes_and_legacy_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'artifacts/data/raw/a'
            old.mkdir(parents=True)
            (old / 'source').write_bytes(b'original bytes\n')
            with patch.object(L, 'MOVES', {'raw/a': 'raw/current/a'}):
                result = L.organize(root, apply=True)
                self.assertEqual(result['files_checked'], 1)
                self.assertTrue(old.is_symlink())
                self.assertEqual((old / 'source').read_bytes(), b'original bytes\n')
                self.assertEqual(L.organize(root, apply=True), result)

    def test_unused_data_is_retained_without_top_level_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'artifacts/data/raw/a'
            old.mkdir(parents=True)
            (old / 'source').write_bytes(b'retained')
            with patch.object(L, 'MOVES', {'raw/a': 'raw/暂时不用/a'}):
                L.organize(root, apply=True)
            self.assertFalse(old.exists())
            self.assertEqual((root / 'artifacts/data/raw/暂时不用/a/source').read_bytes(), b'retained')

    def test_relative_corpus_links_survive_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = [root / ('artifacts/data/derived/' + name) for name in ['old_a', 'old_b']]
            for path in [a, b]: (path / 'inputs').mkdir(parents=True)
            (b / 'inputs/corpus.jsonl').write_bytes(b'fixed corpus\n')
            (a / 'inputs/corpus.jsonl').symlink_to('../../old_b/inputs/corpus.jsonl')
            mapping = {'derived/old_a': 'derived/group/a', 'derived/old_b': 'derived/group/b'}
            with patch.object(L, 'MOVES', mapping):
                result = L.organize(root, apply=True)
            self.assertEqual((a / 'inputs/corpus.jsonl').read_bytes(), b'fixed corpus\n')
            self.assertEqual(result['link_changes'][0]['after'], '../../b/inputs/corpus.jsonl')

    def test_legacy_source_path_works_without_directory_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            new = root / 'artifacts/data/raw/tempomed/guideline_bioc/source.json'
            new.parent.mkdir(parents=True)
            new.write_bytes(b'original source')
            old = 'artifacts/data/raw/tempomed_guideline_bioc/source.json'
            (root / 'artifacts/data/layout.json').write_text(json.dumps({'file_moves': {
                'artifacts/data/raw/tempomed_guideline_bioc': 'artifacts/data/raw/tempomed/guideline_bioc'}}))
            self.assertFalse((root / old).exists())
            self.assertEqual(resolve_data_path(old, root).read_bytes(), b'original source')
            adjacent = 'artifacts/data/raw/tempomed_guideline_bioc_other/source.json'
            self.assertEqual(resolve_data_path(adjacent, root), root / adjacent)

    def test_layout_cannot_redirect_outside_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'artifacts/data').mkdir(parents=True)
            (root / 'artifacts/data/layout.json').write_text(json.dumps({'file_moves': {
                'artifacts/data/raw/old': '../../outside'}}))
            with self.assertRaises(ValueError): resolve_data_path('artifacts/data/raw/old/file', root)

    def test_cleanup_does_not_treat_running_batch_as_finished(self):
        cleanup = load('cleanup_links')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'status.json').write_text(json.dumps({'state': 'running'}))
            self.assertFalse(cleanup.run_is_finished(root))
            (root / 'status.json').write_text(json.dumps({'state': 'completed', 'pid': 123}))
            with patch.object(cleanup.os, 'kill', side_effect=ProcessLookupError):
                self.assertTrue(cleanup.run_is_finished(root))


if __name__ == '__main__': unittest.main()
