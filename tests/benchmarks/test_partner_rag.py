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
O = load('online_retriever')
P = load('run_online_pipeline')
from medical_conflict_rag.paths import resolve_data_path, verify_recorded_input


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

    def text_package(self, directory, two_queries=False):
        manifest=self.package(directory)
        queries=[self.query]
        if two_queries:
            queries.append(dict(self.query,query_id='q:2',Question='Another fixture question?'))
            (directory/'queries.jsonl').unlink()
            E.write_rows(directory/'queries.jsonl',queries)
        manifest.update(schema='text_evidence_partner_export_v1',dataset='healthcontradict',
                        package='full',document_count=2,query_count=len(queries))
        manifest['files']['queries.jsonl']=C.fingerprint(directory/'queries.jsonl')
        (directory/'manifest.json').write_text(json.dumps(manifest))
        approval={'schema':'text_evidence_partner_execution_approval_v1','dataset':'healthcontradict',
            'approved':True,'data_transfer_approved':True,'approved_by':'fixture','decision_reference':'fixture',
            'collection':'smk_healthcontradict_full_fixture_test','base_url':'http://fixture.invalid',
            'embedding_model':'fixture','approved_operations':['import','retrieve'],
            'chunks_sha256':manifest['files']['chunks.jsonl']['sha256'],
            'queries_sha256':manifest['files']['queries.jsonl']['sha256'],
            'approved_query_ids':[queries[-1]['query_id']],'max_retrieve_requests':1}
        return manifest,approval

    def test_text_scope_needs_its_own_dataset_collection_and_transfer_approval(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(C.TEXT_DATASETS,healthcontradict=(2,2,1)):
            root=Path(tmp);manifest,approval=self.text_package(root)
            C.require_operation(manifest,approval['collection'],approval['base_url'],'fixture','import',approval)
            for field,value in [('approved',False),('data_transfer_approved',False),
                                ('dataset','medevidence'),('collection','smk_tempomed_full_fixture_test')]:
                changed=dict(approval,**{field:value})
                with self.subTest(field=field),self.assertRaises(ValueError):
                    C.require_scope(manifest,changed['collection'],changed)

    def test_text_retrieval_runs_only_explicitly_selected_queries(self):
        class Fake:
            def __init__(self,response):self.response=response;self.calls=[]
            def request(self,method,path,payload):
                self.calls.append(payload)
                return {**self.response,'queries':payload['queries'],
                        'debug':[{**self.response['debug'][0],'planned_queries':payload['queries']}]}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(C.TEXT_DATASETS,healthcontradict=(2,2,2)):
            root=Path(tmp);data=root/'data';data.mkdir();out=root/'out';out.mkdir()
            _,approval=self.text_package(data,two_queries=True);fake=Fake(self.response())
            C.retrieve(fake,data,approval['collection'],out,approval=approval)
            self.assertEqual(len(fake.calls),1)
            self.assertEqual(fake.calls[0]['queries'],['Another fixture question?'])
            self.assertEqual(C.rows(out/'retrieval_results.jsonl')[0]['query_id'],'q:2')

    def test_text_export_reuses_chunks_and_questions_without_reading_labels(self):
        entry=ROOT/'experiments/03_benchmark/common/prepare_partner.py'
        spec=importlib.util.spec_from_file_location('text_partner_prepare_test',entry)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(module.client.TEXT_DATASETS,healthcontradict=(2,2,1)):
            root=Path(tmp);source=root/'artifacts/data/derived/healthcontradict/retrieved_v1'
            (source/'inputs').mkdir(parents=True)
            corpus=[{'candidate_id':cid,'text':c['content'],'embedding_text':c['content'],
                     'source':{'document_id':c['document_id'],'section_path':[]},'structure_refs':{}}
                    for cid,c in self.lookup.items()]
            E.write_rows(source/'inputs/corpus.jsonl',corpus)
            E.write_rows(source/'inputs/questions.jsonl',[{'question_id':'q:1','question':'Fixture question?','language':'en'}])
            (source/'manifest.json').write_text(json.dumps({'revision':'fixture',
                'outputs':{name:C.fingerprint(source/name) for name in ('inputs/corpus.jsonl','inputs/questions.jsonl')}}))
            config=root/'experiments/03_benchmark/healthcontradict/evaluation.toml';config.parent.mkdir(parents=True)
            config.write_text('protocol="retrieved"\nhide_publisher_annotations=true\nruntime_data="artifacts/data/derived/healthcontradict/retrieved_v1"\n')
            # 不创建任何evaluation/labels文件；若导出器读取答案，测试会失败。
            output='artifacts/data/exports/partner_rag/healthcontradict/v1'
            package=module.prepare('healthcontradict',output,root)
            _,lookup,queries=module.client.check_package(package/'windows/full')
            self.assertEqual([c['content'] for c in lookup.values()],[c['text'] for c in corpus])
            self.assertEqual(queries,[self.query])
            self.assertFalse(json.loads((package/'approval.json').read_text())['approved'])
            with self.assertRaises(FileExistsError):module.prepare('healthcontradict',output,root)

    def test_final_order_is_not_debug_array_order(self):
        result = C.normalize(self.response(), self.query, self.lookup)
        self.assertEqual([x['chunk_id'] for x in result['candidates']], ['pubmed:2:c2', 'pubmed:1:c1'])

    def test_online_query_and_full_gap_reach_api_without_rewriting(self):
        from medical_conflict_rag.contracts import GapItem
        from medical_conflict_rag.adapters import build_query, build_setr_messages
        class Fake:
            def __init__(self, response): self.response, self.requests = response, []
            def request(self, method, path, payload):
                self.requests.append((method, path, payload))
                return {**self.response, 'queries': payload['queries'],
                        'debug': [{**self.response['debug'][0], 'planned_queries': payload['queries']}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, sources, _ = self.restore_fixture(root)
            fake = Fake(self.response())
            r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=fake, max_requests=2)
            first = r.retrieve(self.query['Question'], 1)
            detail = 'Find the numerical threshold and preserve the exception for a different population.'
            query = build_query(self.query['Question'], [GapItem('attribute', 'threshold', 'value', detail)], mode='full_gap_v1')
            second = r.retrieve(query, 2)
            self.assertIn(detail, fake.requests[1][2]['queries'][0])
            self.assertEqual(fake.requests[1][2], C.retrieve_payload({'Question': query}, r.collection))
            self.assertEqual([(m, p) for m, p, _ in fake.requests], [('POST', '/retrieve')] * 2)
            self.assertEqual(first, second)  # 同ID不会因Query变化而改变来源或XML位置。
            self.assertEqual(second[0].candidate.structure_refs, sources[1]['structure_refs'])
            self.assertEqual([h.candidate.candidate_id for h in second], ['pubmed:2:c2', 'pubmed:1:c1'])
            self.assertEqual(len(build_setr_messages(self.query['Question'], [h.candidate for h in second])), 2)
            with self.assertRaises(RuntimeError): r.retrieve(query, 3)
            self.assertEqual(len(fake.requests), 2)

    def test_online_mapping_failure_preserves_error_without_fallback(self):
        class Fake:
            def request(self, method, path, payload): return {'queries': payload['queries']}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=Fake())
            with self.assertRaises(O.IdentityError): r.retrieve(self.query['Question'], 1)
            saved = C.rows(root / 'out/retrieval_results.jsonl')
            self.assertEqual(saved[0]['status'], 'mapping_error')
            self.assertEqual(saved[0]['retrieval_hits'], [])
            self.assertEqual(r.calls, 1)

    def test_online_network_failure_is_not_retried(self):
        class Fake:
            calls = 0
            def request(self, *args, **kwargs):
                self.calls += 1
                raise ConnectionRefusedError('fixture')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root); fake = Fake()
            r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=fake)
            with self.assertRaises(ConnectionRefusedError): r.retrieve(self.query['Question'], 1)
            self.assertEqual(fake.calls, 1)
            self.assertEqual(C.rows(root / 'out/retrieval_results.jsonl')[0]['status'], 'request_error')

    def test_online_question_identity_and_turns_are_bound_without_sending_ids(self):
        class Fake:
            def __init__(self, response): self.response, self.calls = response, 0
            def request(self, method, path, payload):
                self.calls += 1
                return {**self.response, 'queries': payload['queries'],
                        'debug': [{**self.response['debug'][0], 'planned_queries': payload['queries']}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root); fake = Fake(self.response())
            r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=fake)
            r.begin_question('original:q1', self.query['Question'])
            with self.assertRaises(O.IdentityError): r.retrieve('Another original question?', 1)
            with self.assertRaises(O.IdentityError): r.retrieve(self.query['Question'], 2)
            self.assertEqual(fake.calls, 0)
            r.retrieve(self.query['Question'], 1)
            r.retrieve('The original question plus a detailed Gap', 2)
            saved = C.rows(root / 'out/retrieval_results.jsonl')
            self.assertEqual([x['question_id'] for x in saved], ['original:q1'] * 2)
            self.assertEqual(saved[1]['original_question'], self.query['Question'])
            self.assertNotIn('question_id', saved[1]['request'])
            self.assertEqual(saved[1]['runtime_scope'], 'retriever_only')

    def test_online_pipeline_configuration_preserves_frozen_downstream(self):
        import copy, tomllib
        cfg = tomllib.loads((HERE / 'online_pipeline_smoke.toml').read_text())
        P.check_config(cfg)
        for change in ('context', 'loop', 'training', 'collection', 'request_count', 'output_mode'):
            bad = copy.deepcopy(cfg)
            if change == 'context': bad['generation']['role_limits']['judge']['input_limit'] = 49152
            if change == 'loop': bad['loop']['strategy'] = 'B'
            if change == 'training': bad['runtime']['training'] = True
            if change == 'collection': bad['retriever']['expected_collection'] = 'production'
            if change == 'request_count': bad['retriever']['max_requests'] = 721
            if change == 'output_mode': bad['setr_output_mode'] = 'silently_fix_letters'
            with self.subTest(change=change), self.assertRaises(ValueError): P.check_config(bad)

    def test_output_instruction_preserves_original_input_and_does_not_repair_selection(self):
        from medical_conflict_rag.contracts import RawOutput, OutputFormatError
        from medical_conflict_rag.adapters import parse_selection
        messages = [{'role': 'system', 'content': 'Original system'},
                    {'role': 'user', 'content': 'Question with options A-E.\n[1] Original passage.\n[2] Other passage.'}]
        unchanged = json.loads(json.dumps(messages))
        self.assertEqual(P.output_messages(messages, 2, 'original'), unchanged)
        proposed = P.output_messages(messages, 2, 'numeric_concise_v1')
        self.assertEqual(messages, unchanged)
        self.assertEqual(proposed[0], messages[0])
        self.assertTrue(proposed[1]['content'].startswith(messages[1]['content'] + '\n\n'))
        self.assertIn('[1] through [2]', proposed[1]['content'])
        self.assertIn('### Final Selection: [2] [1]', proposed[1]['content'])
        self.assertIn('### Final Selection: [1].', P.output_messages(messages, 1, 'numeric_concise_v1')[1]['content'])
        self.assertIn('within 300 words', proposed[1]['content'])
        with self.assertRaises(OutputFormatError): parse_selection(RawOutput('### Final Selection: [C]'), 2)
        with self.assertRaises(OutputFormatError): parse_selection(RawOutput('### Final Selection: [1]', 'length'), 2)
        for count in (0, 21, True):
            with self.assertRaises(ValueError): P.output_messages(messages, count, 'numeric_concise_v1')

    def test_output_configuration_changes_only_prompt_and_keeps_gpu_locked(self):
        import tomllib
        old = tomllib.loads((HERE / 'online_pipeline_smoke.toml').read_text())
        new = tomllib.loads((HERE / 'online_pipeline_output_smoke.toml').read_text())
        P.check_config(new)
        for key in ('retriever', 'loop', 'generation', 'question_indices', 'source_catalog',
                    'source_metadata_mode', 'setr_gap_mode', 'extractor_gap_mode'):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new['setr_output_mode'], 'numeric_concise_v1')
        self.assertIs(new['runtime']['gpu_execution_approved'], False)

    def test_explicit_empty_header_review_requires_natural_stop_and_explicit_final_statement(self):
        from medical_conflict_rag.contracts import RawOutput
        from medical_conflict_rag.adapters import parse_selection
        text = 'No relevant passage was found. I will output an empty selection.\n\n### Final Selection:'
        raw = RawOutput(text)
        strict, audit = P.review_selection(raw, 2)
        self.assertEqual(strict, raw)
        self.assertFalse(audit['applied'])
        normalized, audit = P.review_selection(raw, 2, 'explicit_empty_v1')
        self.assertEqual(raw.text, text)
        self.assertEqual(normalized.text, text + ' []')
        self.assertTrue(audit['applied'])
        self.assertEqual(parse_selection(normalized, 2)[0], ())
        self.assertEqual(audit['original_errors'], ['malformed_final_selection'])
        ambiguous = [RawOutput(text, 'length'), RawOutput('### Final Selection:'),
            RawOutput('I will not output an empty selection.\n### Final Selection:'),
            RawOutput('If there are no results, I will output an empty selection.\n### Final Selection:'),
            RawOutput('> No results. I will output an empty selection.\n### Final Selection:'),
            RawOutput('I will output an empty selection.\n### Final Selection: [C]'),
            RawOutput('I will output an empty selection.\n### Final Selection: [3]'),
            RawOutput('### Final Selection: [1]\nI will output an empty selection.\n### Final Selection:'),
            RawOutput('I will output an empty selection.\n### Final Selection:\nMore text.')]
        for value in ambiguous:
            with self.subTest(raw=value):
                result, audit = P.review_selection(value, 2, 'explicit_empty_v1')
                self.assertEqual(result, value)
                self.assertFalse(audit['applied'])
        valid = RawOutput('### Final Selection: []')
        self.assertEqual(P.review_selection(valid, 2, 'explicit_empty_v1')[0], valid)

    def test_full_configs_match_each_other_and_keep_execution_locked(self):
        import copy, tomllib
        for name in ('partner_single_full', 'bge_single_full'):
            cfg = tomllib.loads((HERE / (name + '.toml')).read_text())
            P.check_config(cfg)
            self.assertEqual(cfg['question_count'], 721)
            self.assertEqual(cfg['loop']['max_turns'], 1)
            self.assertEqual(cfg['empty_selection_policy'], 'explicit_empty_v1')
            self.assertFalse(cfg['runtime']['gpu_execution_approved'])
            bad = copy.deepcopy(cfg); bad['loop']['max_turns'] = 4
            with self.assertRaises(ValueError): P.check_config(bad)
            bad = copy.deepcopy(cfg); bad['empty_selection_policy'] = 'force_all_errors_to_empty'
            with self.assertRaises(ValueError): P.check_config(bad)

    def test_unapproved_pipeline_stops_before_api_and_model_loading(self):
        with patch.object(P, 'prepare', side_effect=AssertionError('must check approval first')), \
                patch.object(P.online, 'PartnerRetriever', side_effect=AssertionError('no API')), \
                patch.object(P.TransformersChatBackend, 'from_local', side_effect=AssertionError('no model')):
            for name in ('online_pipeline_smoke', 'partner_single_full', 'bge_single_full'):
                with self.subTest(config=name), self.assertRaises(ValueError):
                    P.run(str((HERE / (name + '.toml')).relative_to(ROOT)),
                          'artifacts/runs/03_benchmark/tempomed/unapproved_fixture')

    def test_full_five_question_smoke_keeps_full_corpus_and_single_round_budget(self):
        import copy, tomllib
        cfg = tomllib.loads((HERE / 'full_pipeline_smoke.toml').read_text())
        P.check_config(cfg)
        self.assertEqual(cfg['scope'], 'full')
        self.assertEqual(cfg['question_source'], 'existing_smoke_queries')
        self.assertEqual(cfg['retriever']['max_requests'], 5)
        self.assertEqual(cfg['loop']['max_turns'], 1)
        for change in ('count', 'indices', 'source', 'requests', 'turns', 'purpose'):
            bad = copy.deepcopy(cfg)
            if change == 'count': bad['question_count'] = 721
            if change == 'indices': bad['question_indices'] = [0, 1, 2]
            if change == 'source': bad['question_source'] = 'full_first_five'
            if change == 'requests': bad['retriever']['max_requests'] = 721
            if change == 'turns': bad['loop']['max_turns'] = 4
            if change == 'purpose': bad['purpose'] = 'retriever_single_round_benchmark_preparation'
            with self.subTest(change=change), self.assertRaises(ValueError): P.check_config(bad)

    def test_full_smoke_subset_preserves_ids_options_and_original_order(self):
        cfg = {'scope': 'full', 'run_kind': 'smoke', 'question_indices': list(range(5))}
        small = [{'query_id': f'fixture:{i}', 'Question': f'Question {i}? A. One B. Two', 'time_constraint': None}
                 for i in (0, 2, 4, 6, 8)]
        full = [small[0], {'query_id': 'not-selected', 'Question': 'Other'}, *small[1:]]
        self.assertEqual(P.select_query_rows(cfg, full, small), small)
        for changed in (small[:-1], [small[0]] * 5,
                        [{**small[0], 'Question': 'Changed options'}, *small[1:]],
                        [{**small[0], 'query_id': 'unknown'}, *small[1:]]):
            with self.assertRaises(P.IdentityError): P.select_query_rows(cfg, full, changed)
        with self.assertRaises(P.IdentityError): P.select_query_rows(cfg, full)

    def test_full_smoke_unapproved_runtime_cannot_prepare_or_call_api(self):
        import tomllib
        cfg = tomllib.loads((HERE / 'full_pipeline_smoke.toml').read_text())
        cfg['runtime'].update(gpu_execution_approved=False, approved_run='', approved_config='')
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/cache') as tmp:
            config = Path(tmp)/'unapproved.toml'
            # run在prepare之前只读runtime；其余真实配置由单独检查覆盖。
            config.write_text('[runtime]\ngpu_execution_approved=false\n')
            with patch.object(P, 'prepare', side_effect=AssertionError('no CPU run before approval')), \
                    patch.object(P.online, 'PartnerRetriever', side_effect=AssertionError('no API')), \
                    patch.object(P.TransformersChatBackend, 'from_local', side_effect=AssertionError('no model')):
                with self.assertRaises(ValueError):
                    P.run(str(config.relative_to(ROOT)), cfg['runtime']['planned_run'])

    def test_single_round_cpu_pipeline_still_calls_judge_and_reasoner_after_insufficient(self):
        self._check_online_pipeline_cpu_two_turns('numeric_concise_v1', single_round=True)

    def test_online_pipeline_cpu_two_turns_preserve_gap_sources_and_citations(self):
        self._check_online_pipeline_cpu_two_turns('original')

    def test_output_pipeline_cpu_two_turns_trace_actual_messages_and_preserve_other_roles(self):
        old = self._check_online_pipeline_cpu_two_turns('original')
        new = self._check_online_pipeline_cpu_two_turns('numeric_concise_v1')
        self.assertEqual([(r, m) for r, m in old if r != 'setr'],
                         [(r, m) for r, m in new if r != 'setr'])

    def test_reviewed_empty_selection_preserves_raw_skips_extractor_and_continues_gap_loop(self):
        self._check_online_pipeline_cpu_two_turns('numeric_concise_v1', empty_first=True)

    def _check_online_pipeline_cpu_two_turns(self, output_mode, empty_first=False, single_round=False):
        from medical_conflict_rag.contracts import RawOutput, LoopConfig
        from medical_conflict_rag.data import CorpusItem
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.generation import GenerationConfig
        from medical_conflict_rag.model_ports import ModelPorts, SetRSelector
        class FakeTransport:
            def __init__(self, response): self.response, self.calls = response, []
            def request(self, method, path, payload):
                self.calls.append((method, path, payload))
                return {**self.response, 'queries': payload['queries'],
                        'debug': [{**self.response['debug'][0], 'planned_queries': payload['queries']}]}
        class ScriptedBackend:
            model_weights_loaded = False
            def __init__(self): self.calls, self.judgements, self.selections = [], 0, 0
            def generate(self, messages, *, role, config):
                self.calls.append((role, messages))
                value = json.loads(messages[-1]['content']) if role != 'setr' else None
                if role == 'setr':
                    self.selections += 1
                    result = ('I will output an empty selection.\n### Final Selection:'
                              if empty_first and self.selections == 1 else '### Final Selection: [1]')
                elif role == 'extractor': result = json.dumps({'evidence_global_ids': [value['SENTENCES'][0]['id']]})
                elif role == 'judge':
                    self.judgements += 1
                    result = json.dumps({'sufficient': self.judgements > 1, 'gap_items': [] if self.judgements > 1 else [
                        {'category': 'attribute', 'target': 'threshold', 'slot': 'value',
                         'description': 'Keep this complete numerical requirement and population exception.'}]})
                else: result = json.dumps({'answer': 'E', 'citation_ids': [value['EVIDENCE'][0]['evidence_id']]})
                return RawOutput(result)
        class FakeCatalog:
            def metadata(self, document_id):
                return {'document_id': document_id, 'article_title': 'CPU fixture', 'confirmed_guideline_version': None}
        class SimulationPorts(ModelPorts):
            simulation = True
            def __init__(self, retriever, selector, roles):
                self.retriever, self.selector, self.roles = retriever, selector, roles
                self.runtime = {'model_weights_loaded': False, 'gpu_used': False}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            transport, backend = FakeTransport(self.response()), ScriptedBackend()
            r = P.online.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=transport)
            budget = GenerationConfig(16384, 20480, 1024)
            roles = P.BASE.task.McqRoles(backend, {k: budget for k in ('extractor', 'judge', 'reasoner')},
                                        citation_id_mode='call_local', document_order_mode='per_turn')
            corpus = {cid: CorpusItem(c, c.text) for cid, c in r.catalog.items()}
            ports = P.wrap_ports(SimulationPorts(r, SetRSelector(backend, budget), roles), corpus, FakeCatalog(),
                                 setr_output_mode=output_mode,
                                 empty_policy='explicit_empty_v1' if empty_first else 'strict')
            question = self.query['Question']
            r.begin_question('fixture:q1', question); ports.reset('fixture:q1', question)
            traces = []
            def sink(trace): ports.accept_trace(trace); traces.append(trace)
            state = run_simulation('fixture:q1', question,
                LoopConfig(strategy='A', max_turns=1 if single_round else 4, old_max=0, candidate_limit=20, new_min=4,
                           pool_order='old_first', novelty='retrieval_batch', query_mode='full_gap_v1'),
                ports, trace_sink=sink)
            turns = 1 if single_round else 2
            self.assertEqual(state.stop_reason, 'max_turns' if single_round else 'sufficient')
            self.assertEqual(len(traces), turns)
            self.assertEqual(len(transport.calls), turns)
            if not single_round:
                self.assertIn('Keep this complete numerical requirement', transport.calls[1][2]['queries'][0])
            self.assertEqual([t['retrieval_hits'][0]['candidate']['candidate_id'] for t in traces], ['pubmed:2:c2'] * turns)
            self.assertTrue(state.final_answer['citation_ids'])
            if empty_first:
                self.assertEqual(traces[0]['setr_selected_ids'], [])
                self.assertTrue(traces[0]['setr_raw']['text'].endswith('### Final Selection:'))
                self.assertTrue(traces[0]['setr_parser_raw']['text'].endswith('### Final Selection: []'))
                self.assertTrue(traces[0]['setr_output_review']['applied'])
                self.assertIn('extractor_skipped', traces[0])
                self.assertEqual(len([c for c in backend.calls if c[0] == 'extractor']), 1)
            setr_messages = [m for role, m in backend.calls if role == 'setr']
            self.assertEqual([t['setr_messages'] for t in traces], setr_messages)
            for trace, messages in zip(traces, setr_messages):
                self.assertEqual('PASSAGE SELECTION OUTPUT RULES:' in messages[-1]['content'],
                                 output_mode != 'original')
                if output_mode != 'original': self.assertEqual(trace['setr_output_mode'], output_mode)
            roles_seen = [role for role, _ in backend.calls]
            for role in ('setr', 'extractor', 'judge', 'reasoner'): self.assertIn(role, roles_seen)
            for role, messages in backend.calls:
                if role != 'setr': self.assertIn('SOURCE_METADATA', json.loads(messages[1]['content']))
            second_extractor = [m for role, m in backend.calls if role == 'extractor'][-1]
            if not single_round:
                self.assertEqual(json.loads(second_extractor[1]['content'])['MISSING INFORMATION']['source_turn'], 1)
            self.assertFalse(traces[0]['gpu_used'])
            return backend.calls

    def test_online_requires_environment_url_and_does_not_connect_on_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            with patch.dict(os.environ, {'PARTNER_RAG_BASE_URL': 'http://127.0.0.1:18191'}), \
                    patch.object(O.client.Transport, 'request', side_effect=AssertionError('no network on init')):
                r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out')
                self.assertEqual(r.base_url, 'http://127.0.0.1:18191')
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'missing_env')
            with self.assertRaises(O.IdentityError):
                source_file = bundle / 'linux_only/chunk_sources.jsonl'
                source_file.write_text(source_file.read_text() + '\n')
                O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'changed')

    def test_online_rejects_existing_output_and_unloaded_gpu_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            fake = object()
            r = O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=fake)
            with self.assertRaises(FileExistsError):
                O.PartnerRetriever(bundle, 'smk_tempomed_fixture_test', root / 'out', transport=fake)
            class Backend: model_weights_loaded = False
            class Role: backend = Backend()
            with self.assertRaises(ValueError): O.OnlinePartnerPorts(r, Role(), Role())

    def test_online_without_execute_is_offline_and_nonloopback_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            cfg = root / 'smoke.toml'
            cfg.write_text('bundle = ' + json.dumps(str(bundle)) + '\n' +
                'base_url_env = "PARTNER_RAG_BASE_URL"\ncollection_env = "PARTNER_RAG_COLLECTION"\n' +
                'expected_base_url = "http://127.0.0.1:18191"\nmax_requests = 3\n' +
                'question = "Fixture?"\ngap_description = "Detailed missing criterion"\nother_question = "Other?"\n')
            with patch('sys.argv', ['online', '--config', str(cfg)]), \
                    patch.object(O, 'PartnerRetriever', side_effect=AssertionError('offline must not create transport')):
                O.main()
            with patch.dict(os.environ, {'PARTNER_RAG_BASE_URL': 'http://fixture.invalid',
                                         'PARTNER_RAG_COLLECTION': 'smk_tempomed_fixture_test'}), \
                    patch('sys.argv', ['online', '--config', str(cfg), '--execute', '--output', str(root / 'out')]), \
                    patch.object(O, 'PartnerRetriever', side_effect=AssertionError('wrong host must not connect')):
                with self.assertRaises(ValueError): O.main()

    def test_changed_returned_section_is_rejected(self):
        response = self.response()
        response['result'][0][0]['document']['metadata']['section_path'] = 'Wrong section'
        with self.assertRaises(ValueError): C.normalize(response, self.query, self.lookup)

    def test_optional_service_config_permission_does_not_skip_retrieval_or_hide_other_faults(self):
        class Fake:
            def __init__(self, log, code): self.log, self.code, self.calls = log, code, []
            def request(self, method, path):
                self.calls.append((method, path))
                if path == '/healthz': return {'ready': True}
                C.append(self.log, {'method': method, 'path': path, 'http_status': self.code})
                raise RuntimeError('fixture status')
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'raw.jsonl'
            f = Fake(log, 401)
            self.assertIsNone(O.service_checks(f, log))
            self.assertEqual(f.calls, [('GET', '/healthz'), ('GET', '/v1/medical-retrieval/config')])
            self.assertEqual(C.rows(log)[-1]['event'], 'service_fingerprint_unavailable')
            with self.assertRaises(RuntimeError): O.service_checks(Fake(log, 500), log)

    def test_windows_client_base_url_environment_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.package(root)
            with patch.dict(os.environ, {'PARTNER_RAG_BASE_URL': 'http://127.0.0.1:18191'}), \
                    patch('sys.argv', ['client', 'status', '--data', str(root), '--execute',
                                      '--collection', 'smk_tempomed_fixture_test', '--task-id', 'fixture',
                                      '--output', str(root.parent / (root.name + '_output'))]), \
                    patch.object(C, 'Transport') as transport, patch.object(C, 'wait_for_import'):
                C.main()
                self.assertEqual(transport.call_args.args[0], 'http://127.0.0.1:18191')
            import shutil
            shutil.rmtree(root.parent / (root.name + '_output'))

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

    def full_scope_fixture(self, manifest):
        full = {**manifest, 'package': 'full', 'live_upload_allowed': False,
                'document_count': 557, 'chunk_count': 35906, 'query_count': 721}
        approval = {'schema': 'tempomed_partner_full_approval_v1', 'approved': True,
            'corpus_use_confirmed': True, 'partner_processing_confirmed': True,
            'retention_deletion_confirmed': True, 'capacity_model_confirmed': True,
            'approved_by': 'fixture-only', 'decision_reference': 'synthetic test only',
            'collection': 'smk_tempomed_full_fixture_test', 'base_url': 'http://fixture.invalid',
            'embedding_model': 'embedding-fixture', 'approved_operations': ['import', 'status', 'retrieve'],
            'chunks_sha256': manifest['files']['chunks.jsonl']['sha256'],
            'queries_sha256': manifest['files']['queries.jsonl']['sha256']}
        return full, approval

    def test_full_requires_explicit_confirmation_bound_to_package_and_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            full, approved = self.full_scope_fixture(self.package(Path(tmp)))
            with self.assertRaises(ValueError): C.require_scope(full, approved['collection'])
            for key in ['approved', 'corpus_use_confirmed', 'partner_processing_confirmed',
                        'retention_deletion_confirmed', 'capacity_model_confirmed']:
                for wrong in [False, 'true', 1]:
                    with self.assertRaises(ValueError):
                        C.require_scope(full, approved['collection'], {**approved, key: wrong})
            for key in ['chunks_sha256', 'queries_sha256', 'collection']:
                with self.assertRaises(ValueError):
                    C.require_scope(full, approved['collection'], {**approved, key: 'different'})
            C.require_scope(full, approved['collection'], approved)
            self.assertIs(full['live_upload_allowed'], False)  # 不篡改旧包来解锁。

    def test_execution_approval_records_deferred_review_without_claiming_licenses_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            full, old = self.full_scope_fixture(self.package(Path(tmp)))
            approval = {k: v for k, v in old.items() if k not in {
                'corpus_use_confirmed', 'partner_processing_confirmed', 'retention_deletion_confirmed',
                'capacity_model_confirmed'}}
            approval.update(schema='tempomed_partner_execution_approval_v2', approved=False,
                            license_review_status='deferred_by_user')
            with self.assertRaises(ValueError): C.require_scope(full, approval['collection'], approval)
            approval['approved'] = True
            C.require_operation(full, approval['collection'], approval['base_url'],
                                approval['embedding_model'], 'retrieve', approval)
            self.assertNotIn('corpus_use_confirmed', approval)
            self.assertIs(full['live_upload_allowed'], False)
            with self.assertRaises(ValueError):
                C.require_operation(full, approval['collection'], 'http://different.invalid',
                                    approval['embedding_model'], 'retrieve', approval)

    def test_full_online_retriever_requires_receipt_bound_to_service_model_and_collection(self):
        class Fake:
            def __init__(self, response): self.response, self.calls = response, 0
            def request(self, method, path, payload):
                self.calls += 1
                return {**self.response, 'queries': payload['queries'],
                        'debug': [{**self.response['debug'][0], 'planned_queries': payload['queries']}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, _ = self.restore_fixture(root)
            source_manifest, _, catalog = O.load_catalog(bundle, 'smk_tempomed_fixture_test')
            data = root / 'full_fixture'; data.mkdir()
            full, approval = self.full_scope_fixture(self.package(data))
            full['linux_source_map'] = source_manifest['linux_source_map']
            permit = root / 'approval.json'; permit.write_text(json.dumps(approval))
            log = root / 'import.jsonl'; fake = Fake(self.response())
            header = {'event': 'client_run', 'command': 'import', 'collection': approval['collection'],
                      'base_url': approval['base_url'], 'embedding_model_requested': approval['embedding_model'],
                      'package_files': full['files']}
            C.append(log, header)
            with patch.object(O, 'load_catalog', return_value=(full, self.lookup, catalog)), \
                    patch.dict(os.environ, {'PARTNER_RAG_BASE_URL': approval['base_url']}):
                kwargs = dict(scope='full', approval_file=permit, import_log=log,
                              embedding_model=approval['embedding_model'], transport=fake, max_requests=1)
                with self.assertRaises(ValueError):
                    O.PartnerRetriever(bundle, approval['collection'], root / 'missing_receipt', **kwargs)
                self.assertEqual(fake.calls, 0)
                self.assertFalse((root / 'missing_receipt').exists())
                C.append(log, {'method': 'POST', 'path': '/v1/medical-retrieval/import-chunks',
                    'http_status': 200, 'response_text': json.dumps({'task_id': 'task'})})
                C.append(log, {'method': 'GET', 'path': '/v1/medical-retrieval/import-chunks/task',
                    'http_status': 200, 'response_text': json.dumps({'task_id': 'task',
                    'collection': approval['collection'], 'status': 'succeeded',
                    'total': 35906, 'inserted': 35906, 'skipped': 0})})
                retriever = O.PartnerRetriever(bundle, approval['collection'], root / 'ok', **kwargs)
                hits = retriever.retrieve(self.query['Question'], 1)
                self.assertEqual(len(hits), 2)
                self.assertEqual(fake.calls, 1)
                with self.assertRaises(RuntimeError): retriever.retrieve(self.query['Question'], 2)

    def test_full_import_receipt_cannot_borrow_success_from_other_service_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); full, a = self.full_scope_fixture(self.package(root)); log = root/'raw.jsonl'
            header = {'event': 'client_run', 'command': 'import', 'collection': a['collection'],
                      'base_url': a['base_url'], 'embedding_model_requested': a['embedding_model'],
                      'package_files': full['files']}
            C.append(log, header)
            C.append(log, {**header, 'base_url': 'http://other.invalid'})
            C.append(log, {'method': 'POST', 'path': '/v1/medical-retrieval/import-chunks',
                          'http_status': 200, 'response_text': json.dumps({'task_id': 't'})})
            C.append(log, {'method': 'GET', 'path': '/v1/medical-retrieval/import-chunks/t',
                          'http_status': 200, 'response_text': json.dumps({'task_id': 't',
                          'collection': a['collection'], 'status': 'succeeded',
                          'total': 35906, 'inserted': 35906, 'skipped': 0})})
            with self.assertRaises(ValueError):
                C.require_completed_import(log, full, a['collection'], a['base_url'], a['embedding_model'])

    def test_full_wrong_service_model_or_operation_stops_before_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); full, approval = self.full_scope_fixture(self.package(root))
            for edit in [{'base_url': 'http://other.invalid'}, {'embedding_model': 'other'},
                         {'approved_operations': ['status']}]:
                permit = root / 'approval.json'; permit.write_text(json.dumps({**approval, **edit}))
                with patch.object(C, 'check_package', return_value=(full, self.lookup, [self.query])), \
                        patch('sys.argv', ['client', 'import', '--data', str(root), '--execute',
                            '--base-url', approval['base_url'], '--collection', approval['collection'],
                            '--embedding-model', approval['embedding_model'], '--approval-file', str(permit)]), \
                        patch.object(C, 'Transport') as transport:
                    with self.assertRaises(ValueError): C.main()
                    transport.assert_not_called()

    def test_status_resumes_polling_without_post_or_import(self):
        class Fake:
            def __init__(self): self.methods = []
            def request(self, method, path):
                self.methods.append(method)
                return {'task_id': 'existing-task', 'collection': 'fixture', 'status': 'succeeded',
                        'total': 35906, 'inserted': 35906, 'skipped': 0}
        fake = Fake()
        C.wait_for_import(fake, {'chunk_count': 35906}, 'fixture', 'existing-task')
        self.assertEqual(fake.methods, ['GET'])
        with self.assertRaises(ValueError):
            C.wait_for_import(fake, {'chunk_count': 35905}, 'fixture', 'existing-task')

    def test_approved_full_cli_uses_only_new_collection_probe_import_and_poll(self):
        class Fake:
            def __init__(self): self.calls = []
            def request(self, method, path, **kwargs):
                self.calls.append((method, path))
                if path == '/retrieve':
                    self.assert_probe = kwargs['expected_status'] == 404
                    return {'detail': 'collection not found'}
                if method == 'POST': return {'task_id': 'fixture-task'}
                return {'task_id': 'fixture-task', 'collection': 'smk_tempomed_full_fixture_test',
                        'status': 'succeeded', 'total': 35906, 'inserted': 35906, 'skipped': 0}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); full, approval = self.full_scope_fixture(self.package(root))
            permit = root/'approval.json'; permit.write_text(json.dumps(approval)); fake = Fake()
            data = root/'data'; data.mkdir()
            with patch.object(C, 'check_package', return_value=(full, self.lookup, [self.query])), \
                    patch('sys.argv', ['client', 'import', '--data', str(data), '--execute',
                        '--base-url', approval['base_url'], '--collection', approval['collection'],
                        '--embedding-model', approval['embedding_model'], '--approval-file', str(permit),
                        '--output', str(root/'results')]), \
                    patch.object(C, 'Transport', return_value=fake):
                C.main()
            self.assertTrue(fake.assert_probe)
            self.assertEqual(fake.calls, [('POST', '/retrieve'),
                ('POST', '/v1/medical-retrieval/import-chunks'),
                ('GET', '/v1/medical-retrieval/import-chunks/fixture-task')])
            self.assertIs(full['live_upload_allowed'], False)

    def test_full_retrieval_requires_complete_matching_import_not_partial_or_other_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); full, a = self.full_scope_fixture(self.package(root)); log = root/'raw.jsonl'
            header = {'event': 'client_run', 'command': 'import', 'collection': a['collection'],
                'base_url': a['base_url'], 'embedding_model_requested': a['embedding_model'], 'package_files': full['files']}
            submit = {'method': 'POST', 'path': '/v1/medical-retrieval/import-chunks',
                      'http_status': 200, 'response_text': json.dumps({'task_id': 't'})}
            state = {'task_id': 't', 'collection': a['collection'], 'status': 'succeeded',
                     'total': 35906, 'inserted': 35906, 'skipped': 0}
            for edit in [{'inserted': 20}, {'status': 'running'}, {'collection': 'other'}, {}]:
                response = {'method': 'GET', 'path': '/v1/medical-retrieval/import-chunks/t',
                            'http_status': 200, 'response_text': json.dumps({**state, **edit})}
                log.write_text('\n'.join(json.dumps(r) for r in [header, submit, response]))
                if edit:
                    with self.assertRaises(ValueError):
                        C.require_completed_import(log, full, a['collection'], a['base_url'], a['embedding_model'])
                else:
                    C.require_completed_import(log, full, a['collection'], a['base_url'], a['embedding_model'])
            with self.assertRaises(ValueError):
                C.require_completed_import(log, full, a['collection'], a['base_url'], 'different-model')

    def test_full_check_and_no_execute_never_read_approval_or_connect(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); full, _ = self.full_scope_fixture(self.package(root))
            with patch.object(C, 'check_package', return_value=(full, self.lookup, [self.query])), \
                    patch('sys.argv', ['client', 'import', '--data', str(root),
                                      '--approval-file', str(root/'does-not-exist.json')]), \
                    patch.object(C, 'Transport') as transport:
                C.main()
                transport.assert_not_called()

    def restore_fixture(self, root):
        bundle = root / 'bundle'
        remote, private = bundle / 'windows/smoke', bundle / 'linux_only'
        remote.mkdir(parents=True); private.mkdir()
        manifest = self.package(remote)
        sources = []
        for cid, row in self.lookup.items():
            original = {'candidate_id': cid, 'text': row['content'], 'embedding_text': row['content'],
                'source': {'document_id': row['document_id'], 'version': None, 'date': None,
                           'dataset': 'fixture', 'section_path': row['section_path'].split(' > ')},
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

    def test_offline_candidates_drive_existing_single_round_cpu_loop(self):
        from medical_conflict_rag.contracts import LoopConfig, IdentityError
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.simulation import ScriptedPorts, verdict
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bundle, _, result = self.restore_fixture(root)
            incoming, output = root/'retrieval.jsonl', root/'artifacts/setr_inputs.jsonl'
            E.write_rows(incoming, [result])
            with patch.object(E, 'ROOT', root): E.restore(bundle, incoming, output)
            row = C.rows(output)[0]
            retriever = E.OfflineSingleRoundRetriever(row)
            ids = [h.candidate.candidate_id for h in retriever.hits]
            ports = ScriptedPorts([], [[ids[0]]], [verdict(False)])
            ports.retrieve = retriever.retrieve  # 明确CPU模拟，其他角色仍是虚构返回。
            state = run_simulation(row['question_id'], row['question'],
                LoopConfig(strategy='A', candidate_limit=20, old_max=0, new_min=4,
                           pool_order='old_first', novelty='retrieval_batch',
                           max_turns=1, query_mode='full_gap_v1'), ports)
            self.assertEqual(state.traces[0]['setr_selected_ids'], [ids[0]])
            self.assertEqual(len(state.traces), 1)
            self.assertIsNotNone(state.final_answer)
            with self.assertRaises(IdentityError): retriever.retrieve(row['question'], 2)
            with self.assertRaises(IdentityError): E.OfflineSingleRoundRetriever(row).retrieve('Other question', 1)
            with self.assertRaises(ValueError): E.OfflineSingleRoundRetriever({**row, 'status': 'missing'})

    def test_offline_live_ports_reject_unloaded_models(self):
        from types import SimpleNamespace
        backend = SimpleNamespace(model_weights_loaded=False)
        with self.assertRaises(ValueError):
            E.OfflineSingleRoundPorts({}, SimpleNamespace(backend=backend), SimpleNamespace(backend=backend))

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

    def test_remove_directory_alias_keeps_shared_corpus_and_old_record_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'artifacts/data/derived/old'
            (old / 'inputs').mkdir(parents=True)
            (old / 'inputs/corpus.jsonl').write_bytes(b'fixed corpus\n')
            (old / 'inputs/shared.jsonl').symlink_to('corpus.jsonl')
            with patch.object(L, 'MOVES', {'derived/old': 'derived/group/new'}):
                L.organize(root, apply=True)
            self.assertEqual(len(L.remove_aliases(root)), 1)
            self.assertTrue(old.is_symlink())  # 只检查，不删除。
            L.remove_aliases(root, apply=True)
            self.assertFalse(old.exists())
            corpus = resolve_data_path(old / 'inputs/shared.jsonl', root)
            self.assertEqual(corpus.read_bytes(), b'fixed corpus\n')
            self.assertTrue((root / 'artifacts/data/derived/group/new/inputs/shared.jsonl').is_symlink())
            self.assertEqual(L.remove_aliases(root, apply=True), [])

    def test_registered_recipe_path_updates_never_allow_data_changes(self):
        from medical_conflict_rag.contracts import IdentityError
        from medical_conflict_rag.data import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); recipe = root / 'experiments/recipe.py'
            recipe.parent.mkdir(); recipe.write_text('old path')
            expected = fingerprint(recipe); recipe.write_text('new path')
            row = {'before_sha256': expected['sha256'], 'after_sha256': fingerprint(recipe)['sha256']}
            data = root / 'artifacts/data/raw/source'; data.parent.mkdir(parents=True)
            data.write_text('changed data')
            ledger = root / 'artifacts/data/layout.json'
            ledger.write_text(json.dumps({'file_moves': {}, 'directory_alias_cleanup': {'path_reader_changes': {
                'experiments/recipe.py': row, 'artifacts/data/raw/source': row}}}))
            self.assertEqual(verify_recorded_input(recipe, expected, root), 'recorded_path_update')
            with self.assertRaises(IdentityError): verify_recorded_input(data, expected, root)
            recipe.write_text('unregistered change')
            with self.assertRaises(IdentityError): verify_recorded_input(recipe, expected, root)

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
