"""新Benchmark回答/来源接口和未批准用卡的边界，不加载模型。"""
from dataclasses import asdict
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('classification_runtime',
    ROOT / 'experiments/03_benchmark/common/run_classification.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
DUAL_SPEC = importlib.util.spec_from_file_location('classification_dual_runtime',
    ROOT / 'experiments/03_benchmark/common/run_dual_classification.py')
D = importlib.util.module_from_spec(DUAL_SPEC); DUAL_SPEC.loader.exec_module(D)
from medical_conflict_rag.contracts import Candidate, Evidence, SourceRef
from medical_conflict_rag.data import CorpusItem, Question


class ClassificationRuntimeTests(unittest.TestCase):
    def test_med_partner_full_retains284_ids_and_original_budgets(self):
        cfg,_,frozen=M.load_config('experiments/03_benchmark/medevidence/partner_full.toml')
        previous,_,old=M.load_config('experiments/03_benchmark/medevidence/full.toml')
        self.assertEqual((cfg['question_count'],cfg['physical_gpus'],cfg['generation_batch_size']),(284,[0,1],1))
        self.assertEqual(M.role_budgets(cfg,frozen),M.role_budgets(previous,old))
        self.assertEqual(cfg['runtime']['authorization_scope'], 'per_run_explicit_approval_required')
        self.assertNotIn('resume_from',cfg)

    def test_pending_med_api_template_cpu_check_cannot_grant_execution(self):
        cfg,ev,_=M.load_config('experiments/03_benchmark/medevidence/partner_full.toml')
        import online_retriever as online
        corpus=self.corpus();questions=(Question('q1','one','en'),Question('q2','two','en'))
        manifest={'dataset':'medevidence','files':{
            'chunks.jsonl':{'sha256':'chunks'},'queries.jsonl':{'sha256':'queries'}}}
        pending={'approved':False,'data_transfer_approved':True,
            'schema':'text_evidence_partner_execution_approval_v1','dataset':'medevidence',
            'collection':cfg['partner']['collection'],'base_url':'http://127.0.0.1:18191',
            'embedding_model':'qwen3-embedding-0.6B','approved_operations':['retrieve'],
            'approved_query_ids':['q1','q2'],'max_retrieve_requests':8,
            'chunks_sha256':'chunks','queries_sha256':'queries'}
        with patch.object(M,'local',side_effect=lambda v,*a:ROOT/v), \
             patch.object(online,'load_catalog',return_value=(manifest,None,{k:r.candidate for k,r in corpus.items()})), \
             patch.object(M.task,'runtime_inputs',return_value=(corpus,questions)), \
             patch.object(Path,'read_text',return_value=json.dumps(pending)), \
             patch.object(Path,'write_text') as write, \
             patch.object(online.client,'check_full_package_scope') as package, \
             patch.object(online.client,'require_operation',side_effect=ValueError('not approved')) as operation, \
             patch.object(online.client,'require_completed_import') as receipt, \
             patch.object(M,'fingerprint',return_value={'bytes':1,'sha256':'fixture'}):
            files=M.partner_full_files(cfg,ev,questions,allow_pending_approval=True)
            self.assertIn(cfg['partner']['approval_file'],files)
            package.assert_called_once();receipt.assert_called_once();operation.assert_not_called()
            self.assertFalse(pending['approved']);write.assert_not_called()
            with self.assertRaises(ValueError):M.partner_full_files(cfg,ev,questions)
            operation.assert_called_once()

    def test_partner_full_is_health81_with_unchanged_role_budgets(self):
        cfg,_,frozen=M.load_config('experiments/03_benchmark/healthcontradict/partner_full.toml')
        smoke,_,old=M.load_config('experiments/03_benchmark/healthcontradict/smoke_48k.toml')
        self.assertEqual((cfg['dataset'],cfg['question_count'],cfg['physical_gpus'],cfg['generation_batch_size']),
                         ('healthcontradict',81,[0,1],1))
        self.assertEqual(M.role_budgets(cfg,frozen),M.role_budgets(smoke,old))
        self.assertEqual(cfg['retrieval_backend'],'partner')
        self.assertNotIn('execution_question_ids',cfg)
        self.assertNotIn('resume_from',cfg)

    def test_partner_full_rejects_wrong_query_scope_before_any_api(self):
        cfg,ev,_=M.load_config('experiments/03_benchmark/healthcontradict/partner_full.toml')
        import online_retriever as online
        corpus=self.corpus();questions=(Question('q1','one','en'),Question('q2','two','en'))
        good={'approved_query_ids':['q1','q2'],'max_retrieve_requests':8}
        cases=[good,{'approved_query_ids':['q1'],'max_retrieve_requests':8},
               {'approved_query_ids':['q2','q1'],'max_retrieve_requests':8},
               {'approved_query_ids':['q1','q2'],'max_retrieve_requests':324}]
        for case in cases:
            with self.subTest(case=case), \
                patch.object(M,'local',side_effect=lambda v,*a:ROOT/v), \
                patch.object(online,'load_catalog',return_value=({'dataset':'healthcontradict'},None,
                    {k:r.candidate for k,r in corpus.items()})), \
                patch.object(M.task,'runtime_inputs',return_value=(corpus,questions)), \
                patch.object(Path,'read_text',return_value=json.dumps(case)), \
                patch.object(online.client,'require_operation') as operation, \
                patch.object(online.client,'require_completed_import') as receipt, \
                patch.object(M,'fingerprint',return_value={'bytes':1,'sha256':'fixture'}):
                if case==good:
                    files=M.partner_full_files(cfg,ev,questions)
                    self.assertIn(cfg['partner']['approval_file'],files)
                    operation.assert_called_once();receipt.assert_called_once()
                else:
                    with self.assertRaises(M.IdentityError):M.partner_full_files(cfg,ev,questions)
                    operation.assert_not_called();receipt.assert_not_called()

    def test_unapproved_partner_full_cannot_start_or_load_models(self):
        for dataset in ('healthcontradict', 'medevidence'):
            config=f'experiments/03_benchmark/{dataset}/partner_full.toml'
            cfg,ev,frozen=M.load_config(config)
            cfg=deepcopy(cfg);cfg['runtime']['gpu_execution_approved']=False
            with self.subTest(dataset=dataset), \
                 patch.object(D.worker,'load_config',return_value=(cfg,ev,frozen)), \
                 patch.object(D,'prepare') as prepare,patch.object(D.subprocess,'Popen') as start:
                with self.assertRaises(ValueError):D.run(config,cfg['runtime']['planned_run'])
                prepare.assert_not_called();start.assert_not_called()

    def corpus(self):
        candidate = Candidate('chunk1', 'Heading\nOriginal sentence.',
            SourceRef('doc1', section_path=('Heading',)),
            {'source_locator': {'format': 'jsonl', 'row_index': 7}, 'source_map': [
                {'render_start': 0, 'render_end': 7,
                 'origin': {'field': 'title', 'char_start': 0, 'char_end': 7}},
                {'render_start': 7, 'render_end': 8, 'origin': None},
                {'render_start': 8, 'render_end': 26,
                 'origin': {'field': 'content', 'char_start': 101, 'char_end': 119}}]})
        return {'chunk1': CorpusItem(candidate, candidate.text)}

    def test_sampling_keeps_input_order_endpoints_without_labels(self):
        questions = tuple(Question(str(i), 'Question ' + str(i), 'en') for i in range(81))
        selected = M.select_questions(questions, 10)
        self.assertEqual([q.question_id for q in selected], ['0','8','17','26','35','44','53','62','71','80'])
        self.assertEqual(len(set(q.question_id for q in selected)), 10)
        with self.assertRaises(ValueError): M.select_questions(questions, 82)

    def test_unknown_time_is_not_inferred_from_title(self):
        corpus = self.corpus(); row = corpus['chunk1']
        corpus['chunk1'] = CorpusItem(Candidate('chunk1', row.candidate.text,
            SourceRef('doc1', section_path=('Old 2025 guideline versus new 2026 report',)),
            row.candidate.structure_refs), row.embedding_text)
        metadata = M.TextCatalog(corpus).metadata('doc1')
        self.assertIsNone(metadata['publication_year_as_released'])
        self.assertIsNone(metadata['confirmed_guideline_version'])
        self.assertIsNone(metadata['effective_date'])

    def test_span_projects_to_original_body_not_heading_or_separator(self):
        corpus = self.corpus()
        evidence = asdict(Evidence('E1', 'chunk1', 8, 26, 'Original sentence.', SourceRef('doc1')))
        fragments = M.evidence_locations(evidence, corpus)
        self.assertEqual([(r['field'], r['char_start'], r['char_end']) for r in fragments],
                         [('content', 101, 119)])
        with self.assertRaises(M.IdentityError):
            M.evidence_locations({**evidence, 'text': 'Rewritten sentence'}, corpus)

    def test_same_doc_with_changed_metadata_fails(self):
        corpus = self.corpus()
        corpus['chunk2'] = CorpusItem(Candidate('chunk2', 'Text.',
            SourceRef('doc1', date='2026-01-01', section_path=('Heading',))), 'Text.')
        with self.assertRaises(M.IdentityError): M.TextCatalog(corpus)

    def test_task_changes_only_answer_prompt_keeps_citations_and_document_order(self):
        backend = M.FixtureBackend('healthcontradict')
        budgets = M.generation_configs(M.load_config('experiments/03_benchmark/healthcontradict/smoke.toml')[2]['generation'])
        roles = M.ClassificationRoles('healthcontradict', backend,
            {k: v for k, v in budgets.items() if k != 'setr'},
            citation_id_mode='call_local', document_order_mode='per_turn')
        corpus = self.corpus(); candidate = corpus['chunk1'].candidate
        e = Evidence('ev:stable', 'chunk1', 8, 26, 'Original sentence.', candidate.source)
        roles.answer('Question?', [e], document_selection_history=[{'turn': 1, 'selected_candidate_ids': ['chunk1']}])
        message = backend.calls[-1]['messages']
        self.assertIn('["yes", "no"]', message[0]['content'])
        self.assertNotIn('displayed uppercase letter', message[0]['content'])
        payload = json.loads(message[1]['content'])
        self.assertEqual(payload['EVIDENCE'][0]['evidence_id'], 'E1')
        self.assertEqual(payload['document_selection_history'][0]['selected_candidate_ids'], ['chunk1'])

    def test_unapproved_gpu_run_cannot_probe_load_or_create_results(self):
        for name in M.task.CLASSES:
            config = f'experiments/03_benchmark/{name}/smoke.toml'
            cfg, evaluation, frozen = M.load_config(config)
            cfg['runtime'] = {**cfg['runtime'], 'gpu_execution_approved': False}
            with patch.object(M, 'load_config', return_value=(cfg, evaluation, frozen)), \
                    patch.object(M.Path, 'mkdir') as mkdir, patch.object(M.baseline, 'probe_gpu') as probe, \
                    patch.object(M.TransformersChatBackend, 'from_local') as load, \
                    patch.object(M.BgeM3Encoder, 'from_local') as encode:
                with self.assertRaises(ValueError): M.run(config, cfg['runtime']['planned_run'])
                probe.assert_not_called(); load.assert_not_called(); encode.assert_not_called(); mkdir.assert_not_called()

    def test_failed_extraction_keeps_original_stop_and_raw_trace(self):
        from medical_conflict_rag.simulation import demo_fixture
        ports, _ = demo_fixture('A', 0)
        ports.extraction_raw[1] = M.RawOutput('{"evidence_global_ids":[1,1]}')
        stream = io.StringIO()
        state = M.run_simulation('fixture', 'CPU question',
            M.LoopConfig('A', 20, 0, 4, 'old_first', 'retrieval_batch', 4), ports,
            trace_sink=lambda t: M.save_trace(t, {}, stream))
        self.assertEqual(state.stop_reason, 'invalid_extractor_output')
        row = json.loads(stream.getvalue())
        self.assertIsNone(row['extracted_evidence'])
        self.assertEqual(row['extractor_raw']['text'], '{"evidence_global_ids":[1,1]}')
        self.assertEqual(row['extracted_evidence_locations'], {})
        self.assertNotIn('source_mapping_error', row)

    def test_invalid_span_is_saved_then_stops_without_repair(self):
        stream = io.StringIO()
        evidence = asdict(Evidence('E1', 'chunk1', 8, 26, 'Wrong source text.', SourceRef('doc1')))
        trace = {'extracted_evidence': [evidence]}
        with self.assertRaises(M.IdentityError): M.save_trace(trace, self.corpus(), stream)
        row = json.loads(stream.getvalue())
        self.assertEqual(row['extracted_evidence'], json.loads(json.dumps([evidence])))
        self.assertEqual(row['source_mapping_error']['type'], 'IdentityError')

    def test_health_length_profile_keeps_setr_and_output_limits(self):
        cfg, _, frozen = M.load_config('experiments/03_benchmark/healthcontradict/smoke_48k.toml')
        original = M.generation_configs(frozen['generation']); actual = M.role_budgets(cfg, frozen)
        self.assertEqual(actual['setr'], original['setr'])
        self.assertEqual(actual['reasoner'].input_limit, 32768)
        for role in ['extractor', 'judge']:
            self.assertEqual(actual[role].input_limit, 49152)
        for role in original:
            self.assertEqual(actual[role].max_new_tokens, original[role].max_new_tokens)
        with self.assertRaises(ValueError): M.role_budgets({**cfg, 'dataset':'medevidence'}, frozen)
        with self.assertRaises(ValueError): M.role_budgets({**cfg, 'length_profile':'frozen_v2'}, frozen)

    def test_length_retest_rejects_a_changed_question_list(self):
        cfg, _, frozen = M.load_config('experiments/03_benchmark/healthcontradict/smoke_48k.toml')
        from medical_conflict_rag.data import Question
        with self.assertRaises(M.IdentityError):
            M.check_reference(cfg, [Question('different', 'CPU fixture', 'en')], M.role_budgets(cfg, frozen))

    def test_two_shards_cover_ten_questions_once_and_merge_original_order(self):
        questions = tuple(Question(str(i), 'CPU question', 'en') for i in range(10))
        parts = [[{'question_id': q.question_id} for q in M.question_shard(questions, i)] for i in [0,1]]
        self.assertEqual([len(p) for p in parts], [5,5])
        merged = D.merge_predictions(questions, list(reversed(parts)))
        self.assertEqual([r['question_id'] for r in merged], [str(i) for i in range(10)])
        with self.assertRaises(ValueError): M.question_shard(questions, True)
        with self.assertRaises(ValueError): M.question_shard(questions[:9], 0)

    def test_pending_twenty_nine_shards_cover_once_and_merge_saved_invalid_answers(self):
        questions = tuple(Question(str(i), 'CPU question', 'en') for i in range(81))
        saved = [{'question_id':str(i), 'classification_valid':False} for i in range(52)]
        pending = questions[52:]
        parts = [[{'question_id':q.question_id} for q in M.question_shard(pending,i,29)] for i in [0,1]]
        self.assertEqual([len(p) for p in parts], [15,14])
        merged = D.merge_predictions(questions, [saved,*parts])
        self.assertEqual([r['question_id'] for r in merged], [str(i) for i in range(81)])
        self.assertFalse(merged[0]['classification_valid'])

    def test_source_patch_accepts_only_the_recorded_file_and_both_exact_hashes(self):
        fix=M.SOURCE_PATCH
        cfg={'source_patch':fix['name']}
        before={'bytes':1,'sha256':fix['before']}; after={'bytes':2,'sha256':fix['after']}
        with patch.object(M,'fingerprint',return_value=after):
            M.check_source_file(cfg,fix['path'],before)
            for c,rel,expected in [({},fix['path'],before), (cfg,'src/medical_conflict_rag/pipeline.py',before),
                                   (cfg,fix['path'],{'bytes':1,'sha256':'0'*64})]:
                with self.assertRaises(M.IdentityError):M.check_source_file(c,rel,expected)

    def test_resume_preserves_completed_invalid_rows_and_rejects_identity_changes(self):
        cfg,evaluation,frozen=M.load_config('experiments/03_benchmark/healthcontradict/resume.toml')
        with tempfile.TemporaryDirectory(prefix='cpu_resume_',dir=ROOT/'artifacts/runs/03_benchmark/healthcontradict') as temp:
            folder=Path(temp);cfg={**cfg,'resume_from':str(folder.relative_to(ROOT))}
            old_cfg={k:v for k,v in cfg.items() if k not in ('resume_from','source_patch')}
            questions=tuple(Question(str(i),'CPU question '+str(i),'en') for i in range(3))
            def write(p,value):p.write_text(json.dumps(value))
            write(folder/'status.json',{'state':'failed'})
            write(folder/'manifest.json',{'config':old_cfg,'question_ids':['0','1','2'],'watched_files':{}})
            models=tomllib.loads((ROOT/'configs/local.toml').read_text())['models']
            for gpu,qid,ids in [(0,'0',['0','2']),(1,'1',['1'])]:
                out=folder/f'gpu{gpu}';out.mkdir()
                write(out/'manifest.json',{'config':{'dataset':'healthcontradict'},
                    'effective_generation':{r:asdict(b) for r,b in M.role_budgets(cfg,frozen).items()},
                    'models':{'bge_m3':models['bge_m3']},'input_files':{},'index_files':{},'question_ids':ids})
                write(out/'status.json',{'state':'running' if gpu else 'failed','questions_completed':1})
                row={'question_id':qid,'question':questions[int(qid)].question,
                     'raw_output':'{"answer":"yes"}' if gpu==0 else None,'classification_valid':gpu==0}
                (out/'predictions.jsonl').write_text(json.dumps(row)+'\n')
                for name in ['source_snapshot.tar.gz','traces.jsonl','model_calls.jsonl','run.log']:
                    (out/name).write_text('CPU fixture only')
            with patch.object(M.task,'score_answers',side_effect=AssertionError('续跑准备不能读标签评分')):
                rows,provenance=M.resume_predictions(cfg,evaluation,questions)
            self.assertEqual([r['question_id'] for r in rows],['0','1'])
            self.assertIsNone(rows[1]['raw_output']);self.assertFalse(rows[1]['classification_valid'])
            self.assertEqual(provenance['reused_count'],2)
            self.assertEqual(len(provenance['files']),16)
            p=folder/'gpu0/predictions.jsonl';row=json.loads(p.read_text());row['question']='changed'
            p.write_text(json.dumps(row)+'\n')
            with self.assertRaises(M.IdentityError):M.resume_predictions(cfg,evaluation,questions)

    def test_unapproved_resume_cannot_prepare_or_start_new_workers(self):
        config='experiments/03_benchmark/healthcontradict/resume.toml'
        cfg,evaluation,frozen=M.load_config(config)
        cfg['runtime']={**cfg['runtime'],'gpu_execution_approved':False}
        with patch.object(D.worker,'load_config',return_value=(cfg,evaluation,frozen)), \
                patch.object(D,'prepare') as prepare, patch.object(D.subprocess,'Popen') as start:
            with self.assertRaises(ValueError):D.run(config,cfg['runtime']['planned_run'])
            prepare.assert_not_called();start.assert_not_called()

    def test_full_runs_keep_all_ids_split_once_and_reject_data_changes(self):
        for dataset, count in M.FULL_COUNTS.items():
            cfg, _, _ = M.load_config(f'experiments/03_benchmark/{dataset}/full.toml')
            questions = tuple(Question(str(i), 'Same text allowed', 'en') for i in range(count))
            self.assertEqual(M.run_questions(questions, cfg), questions)
            shards = [M.question_shard(questions, i, count) for i in [0, 1]]
            self.assertEqual([len(s) for s in shards], [(count + 1)//2, count//2])
            rows = [[{'question_id': q.question_id} for q in s] for s in shards]
            self.assertEqual(len(D.merge_predictions(questions, rows)), count)
            for invalid in [questions[:-1], questions + (questions[0],),
                            questions[:-1] + (questions[0],)]:
                with self.assertRaises(M.IdentityError): M.run_questions(invalid, cfg)
            original_ids = [q.question_id for q in M.select_questions(questions, 10)]
            self.assertTrue(M.reference_questions_match(cfg, questions, original_ids))
            self.assertFalse(M.reference_questions_match(cfg, questions, list(reversed(original_ids))))

    def test_full_budgets_match_smoke_and_without_approval_no_models_or_workers(self):
        for dataset in M.FULL_COUNTS:
            config = f'experiments/03_benchmark/{dataset}/full.toml'
            cfg, evaluation, frozen = M.load_config(config)
            smoke, _, smoke_frozen = M.load_config(f'experiments/03_benchmark/{dataset}/dual_smoke.toml')
            self.assertEqual(M.role_budgets(cfg, frozen), M.role_budgets(smoke, smoke_frozen))
            cfg['runtime'] = {**cfg['runtime'], 'gpu_execution_approved': False}
            with patch.object(D.worker, 'load_config', return_value=(cfg, evaluation, frozen)), \
                    patch.object(M, 'load_config', return_value=(cfg, evaluation, frozen)), \
                    patch.object(D, 'prepare') as prepare, patch.object(D.subprocess, 'Popen') as start, \
                    patch.object(M.Path, 'mkdir') as mkdir, \
                    patch.object(M.TransformersChatBackend, 'from_local') as load:
                with self.assertRaises(ValueError): D.run(config, cfg['runtime']['planned_run'])
                with self.assertRaises(ValueError): M.run(config, cfg['runtime']['planned_run'], shard=0)
                prepare.assert_not_called(); start.assert_not_called(); mkdir.assert_not_called(); load.assert_not_called()

    def test_dual_merge_rejects_missing_duplicate_and_extra_questions(self):
        qs = tuple(Question(str(i), 'CPU question', 'en') for i in range(10))
        rows = [{'question_id': q.question_id} for q in qs]
        for invalid in [rows[:-1], rows+[rows[0]], rows+[{'question_id':'extra'}]]:
            with self.assertRaises(M.IdentityError): D.merge_predictions(qs, [invalid])

    def test_unapproved_dual_parent_cannot_probe_or_start_workers(self):
        for dataset in M.task.CLASSES:
            config=f'experiments/03_benchmark/{dataset}/dual_smoke.toml'
            cfg, evaluation, frozen=D.worker.load_config(config)
            cfg['runtime']={**cfg['runtime'],'gpu_execution_approved':False}
            with patch.object(D.worker,'load_config',return_value=(cfg,evaluation,frozen)), \
                    patch.object(D,'prepare') as prepare, patch.object(D.subprocess,'Popen') as start, \
                    patch.object(D.worker.baseline,'probe_gpu') as probe:
                with self.assertRaises(ValueError): D.run(config,cfg['runtime']['planned_run'])
                prepare.assert_not_called(); start.assert_not_called(); probe.assert_not_called()

    def test_unapproved_dual_child_cannot_create_or_load_models(self):
        config='experiments/03_benchmark/healthcontradict/dual_smoke.toml'
        cfg,evaluation,frozen=M.load_config(config)
        cfg['runtime']={**cfg['runtime'],'gpu_execution_approved':False}
        with patch.object(M,'load_config',return_value=(cfg,evaluation,frozen)), \
                patch.object(M.Path,'mkdir') as mkdir, patch.object(M.TransformersChatBackend,'from_local') as load:
            with self.assertRaises(ValueError): M.run(config,cfg['runtime']['planned_run'],shard=1)
            mkdir.assert_not_called(); load.assert_not_called()


if __name__ == '__main__': unittest.main()
