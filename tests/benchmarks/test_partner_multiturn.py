"""四轮对照、分卡、固定调用和批准边界；全为CPU假输入。"""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import tomllib
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'experiments/03_benchmark/tempomed/partner_rag'
SPEC = importlib.util.spec_from_file_location('partner_multiturn_tests', HERE/'run_multiturn.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
P = M.pipeline


class PartnerMultiturnTests(unittest.TestCase):
    def config(self, backend='partner'):
        return tomllib.loads((HERE/f'{backend}_multiturn_full.toml').read_text())

    def test_four_round_configs_keep_frozen_prompts_budgets_and_execution_locked(self):
        original = tomllib.loads((ROOT/'experiments/03_benchmark/tempomed/frozen_shuffle.toml').read_text())
        for backend in ('partner', 'bge'):
            cfg = self.config(backend); P.check_config(cfg)
            for key in ('generation', 'loop', 'setr_gap_mode', 'extractor_gap_mode', 'source_metadata_mode'):
                self.assertEqual(cfg[key], original[key])
            self.assertEqual((cfg['setr_output_mode'], cfg['empty_selection_policy']), ('original', 'strict'))
            self.assertFalse(cfg['runtime']['gpu_execution_approved'])
        self.assertEqual(self.config()['retriever']['max_requests'], 2884)

    def test_changes_to_baseline_or_output_policy_are_rejected(self):
        for key in ('turns', 'budget', 'prompt', 'empty', 'batch', 'count', 'protocol'):
            cfg = self.config()
            if key == 'turns': cfg['loop']['max_turns'] = 1
            if key == 'budget': cfg['generation']['role_limits']['judge']['input_limit'] = 49152
            if key == 'prompt': cfg['setr_output_mode'] = 'numeric_concise_v1'
            if key == 'empty': cfg['empty_selection_policy'] = 'explicit_empty_v1'
            if key == 'batch': cfg['generation_batch_size'] = 2
            if key == 'count': cfg['question_count'] = 8
            if key == 'protocol': cfg['evaluation_protocol'] = 'made_up'
            with self.subTest(key=key), self.assertRaises(ValueError): P.check_config(cfg)

    def test_shards_keep_full_corpus_but_limit_api_calls_to_actual_questions(self):
        cfg = self.config(); cfg['execution_question_ids'] = ['q:2', 'q:1']
        cfg['retriever']['max_requests'] = 8; P.check_config(cfg)
        queries = [{'query_id': 'q:1', 'Question': 'one'}, {'query_id': 'q:2', 'Question': 'two'}]
        self.assertEqual(P.select_query_rows(cfg, queries), list(reversed(queries)))
        cfg['retriever']['max_requests'] = 2884
        with self.assertRaises(ValueError): P.check_config(cfg)

    def test_unknown_duplicate_or_empty_execution_ids_fail(self):
        for ids in ([], ['q:1', 'q:1'], ['unknown']):
            with self.subTest(ids=ids), self.assertRaises(P.IdentityError):
                P.select_query_rows({'evaluation_protocol': P.MULTITURN_PROTOCOL, 'execution_question_ids': ids},
                                    [{'query_id': 'q:1'}])

    def test_single_and_dual_timing_use_same_question_list(self):
        questions = [SimpleNamespace(question_id=f'q:{i}') for i in range(721)]
        ids = M.timing_ids(questions)
        self.assertEqual(len(ids), 8); self.assertEqual(len(set(ids)), 8)
        parts = M.split_ids(ids, 2)
        self.assertEqual([len(p) for p in parts], [4, 4])
        rows = M.merge_predictions(ids, [[{'question_id': q} for q in p] for p in parts])
        self.assertEqual([r['question_id'] for r in rows], ids)
        self.assertEqual([len(p) for p in M.split_ids(list(range(721)), 2)], [361, 360])

    def test_merge_preserves_error_rows_and_rejects_missing_duplicate_extra(self):
        error = {'question_id': 'q:1', 'answer': None, 'stop_reason': 'sample_processing_error'}
        self.assertEqual(M.merge_predictions(['q:1'], [[error]]), [error])
        for parts in ([], [[error, error]], [[{'question_id': 'extra'}]]):
            with self.assertRaises(P.IdentityError): M.merge_predictions(['q:1'], parts)

    def test_toml_worker_config_roundtrip_including_replay_refs(self):
        cfg = self.config(); cfg['replay_requests'] = [{'source_log': 'path with space', 'call': 2, 'asset_id': 'qwen'}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'config.toml'; M.write_toml(path, cfg)
            self.assertEqual(tomllib.loads(path.read_text()), cfg)
            with self.assertRaises(FileExistsError): M.write_toml(path, cfg)

    def test_batch_summary_reports_changed_outputs_and_length_failures(self):
        def row(size, tokens, finish='stop'):
            return {'phase':'measured','batch_target':size,'role':'setr','elapsed_seconds':1.0,
                    'request_ids':['q:1:call:1'],'peak_allocated_bytes':2**30,
                    'outputs':[{'request_id':'q:1:call:1','output_token_ids':tokens,
                                'raw':{'finish_reason':finish},'view':{'valid':finish=='stop'}}]}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'batches.jsonl'
            path.write_text('\n'.join(json.dumps(x) for x in [dict(row(1,[1]),phase='warmup'),
                                                           row(1,[1]),row(2,[2],'length')])+'\n')
            a,b=M.batch_summary(path)
            self.assertEqual(a['changed_vs_batch1'],0)
            self.assertEqual((b['changed_vs_batch1'],b['invalid'],b['length_outputs']),(1,1,1))

    def test_unapproved_suite_stops_before_prepare_wait_api_or_model(self):
        config = str((HERE/'multiturn_smoke.toml').relative_to(ROOT))
        with patch.object(M, 'prepare', side_effect=AssertionError('no prepare')), \
                patch.object(M.watch_gpu, 'wait_for_idle', side_effect=AssertionError('no wait')), \
                patch.object(P.online.client.Transport, 'request', side_effect=AssertionError('no API')), \
                patch.object(P.TransformersChatBackend, 'from_local', side_effect=AssertionError('no model')):
            with self.assertRaises(ValueError): M.run(config, 'artifacts/runs/03_benchmark/tempomed/unapproved', 'suite', True)

    def test_saved_selection_uses_input_length_without_answers(self):
        budgets = P.generation_configs(self.config()['generation'])
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/cache') as tmp:
            source = Path(tmp); questions = [SimpleNamespace(question_id=f'q:{i}') for i in range(8)]
            (source/'status.json').write_text(json.dumps({'state': 'completed'}))
            (source/'manifest.json').write_text(json.dumps({'question_ids': [q.question_id for q in questions]}))
            for gpu in (0, 1):
                directory = source/f'gpu{gpu}'; directory.mkdir()
                with (directory/'model_calls.jsonl').open('w') as f:
                    for i in range(gpu, 8, 2):
                        for n, role in enumerate(M.ROLES):
                            budget = budgets[role]
                            row = {'question_id': f'q:{i}', 'role': role, 'asset_id': 'setr' if role == 'setr' else 'qwen',
                                'call': i*4+n, 'input_tokens': 100+i, 'raw': {'finish_reason': 'stop'},
                                'config': {'input_limit': budget.input_limit, 'context_limit': budget.context_limit,
                                           'max_new_tokens': budget.max_new_tokens}}
                            f.write(json.dumps(row)+'\n')
            refs, longest, files = M.saved_requests(source, questions, budgets)
            self.assertEqual(len(refs), 32); self.assertEqual(len(longest), 8)
            self.assertEqual([r['input_tokens'] for r in longest], [107,106]*4)
            self.assertEqual(len(files), 4)

    def test_suite_api_approval_must_cover_exact_questions_and_64_requests(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/cache') as tmp:
            base=Path(tmp); full=base/'windows/full'; full.mkdir(parents=True)
            package={'package':'full','document_count':557,'chunk_count':35906,'query_count':721,
                     'files':{'chunks.jsonl':{'sha256':'chunks'},'queries.jsonl':{'sha256':'queries'}}}
            (full/'manifest.json').write_text(json.dumps(package))
            questions=[SimpleNamespace(question_id=f'q:{i}') for i in range(721)]
            r={'approval_file':str((base/'approval.json').relative_to(ROOT)),
               'expected_collection':'smk_tempomed_full_fixture_test','expected_base_url':'http://fixture.invalid',
               'embedding_model':'fixture_embedding'}
            pcfg={'backend':'partner','bundle':str(base.relative_to(ROOT)),'retriever':r}
            approval={'schema':'tempomed_partner_execution_approval_v2','approved':True,
                      'license_review_status':'deferred_by_user','approved_by':'fixture_user','decision_reference':'fixture',
                      'collection':r['expected_collection'],'base_url':r['expected_base_url'],
                      'embedding_model':r['embedding_model'],'approved_operations':['retrieve'],
                      'chunks_sha256':'chunks','queries_sha256':'queries',
                      'approved_query_ids':M.timing_ids(questions),'max_retrieve_requests':64}
            (base/'approval.json').write_text(json.dumps(approval)); M.check_api_scope(pcfg,questions,'suite')
            for field,value in [('max_retrieve_requests',5),('approved_query_ids',['q:0']),('approved',False)]:
                (base/'approval.json').write_text(json.dumps(dict(approval,**{field:value})))
                with self.subTest(field=field), self.assertRaises(ValueError): M.check_api_scope(pcfg,questions,'suite')
            (base/'approval.json').write_text(json.dumps(dict(approval,max_retrieve_requests=32)))
            M.check_api_scope(pcfg,questions,'suite',groups=('dual','long','batch_single'))
            with self.assertRaises(ValueError): M.check_api_scope(pcfg,questions,'suite')
            remaining = [q.question_id for q in questions[45:]]
            (base/'approval.json').write_text(json.dumps(dict(approval,
                approved_query_ids=remaining,max_retrieve_requests=2704)))
            M.check_api_scope(pcfg,questions,'full',execution_ids=remaining)
            with self.assertRaises(ValueError): M.check_api_scope(pcfg,questions,'full')
            with self.assertRaises(ValueError): M.check_api_scope(pcfg,questions,'suite',execution_ids=remaining)

    def resume_fixture(self, base):
        source=base/'old'; source.mkdir()
        pcfg=self.config()
        questions=[SimpleNamespace(question_id=f'q:{i}',question=f'question {i}') for i in range(4)]
        manifest={'question_ids':[q.question_id for q in questions], 'pipeline_config':deepcopy(pcfg),
                  'execution_groups':['full'],'files':{},'worker_configs':{}}
        for gpu in (0,1):
            out=source/'full'/f'gpu{gpu}';out.mkdir(parents=True)
            config=out/'config.toml'
            M.write_toml(config,{'execution_question_ids':[f'q:{i}' for i in range(gpu,4,2)]})
            manifest['worker_configs'][str(config.relative_to(ROOT))]=M.fingerprint(config)
            row={'question_id':f'q:{gpu}','question':f'question {gpu}',
                 'answer':None if gpu==0 else {'answer':'A'},'elapsed_seconds':1,
                 'stop_reason':'invalid_setr_output' if gpu==0 else 'sufficient'}
            (out/'predictions.jsonl').write_text(json.dumps(row)+'\n')
        (source/'manifest.json').write_text(json.dumps(manifest))
        (source/'status.json').write_text(json.dumps({'state':'failed'}))
        return {'resume_runs':[str(source.relative_to(ROOT))]},pcfg,questions,manifest

    def test_resume_keeps_invalid_completed_rows_and_only_missing_questions_are_pending(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
            cfg,pcfg,questions,_=self.resume_fixture(Path(tmp));files={}
            rows,origins=M.resume_records(cfg,pcfg,questions,files)
            self.assertEqual([r['question_id'] for r in rows],['q:0','q:1'])
            self.assertIsNone(rows[0]['answer'])
            self.assertEqual([q.question_id for q in questions if q.question_id not in origins],['q:2','q:3'])
            combined=M.merge_predictions([q.question_id for q in questions],
                [rows,[{'question_id':'q:3'},{'question_id':'q:2'}]])
            self.assertEqual(combined[0],rows[0]);self.assertEqual(len(combined),4)
            self.assertTrue(any(p.endswith('predictions.jsonl') for p in files))

    def test_resume_rejects_active_source_changed_question_and_changed_generation(self):
        for change in ('active','question','generation','duplicate_source','input'):
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
                cfg,pcfg,questions,manifest=self.resume_fixture(Path(tmp))
                source=ROOT/cfg['resume_runs'][0];files={}
                if change=='active': (source/'status.json').write_text(json.dumps({'state':'running'}))
                if change=='question': questions[0].question='changed'
                if change=='generation':pcfg['generation']['setr_max_new_tokens']=8192
                if change=='duplicate_source':cfg['resume_runs']*=2
                if change=='input':
                    manifest['files']['shared.py']={'sha256':'old'};files['shared.py']={'sha256':'new'}
                    (source/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises((P.IdentityError,ValueError)):
                    M.resume_records(cfg,pcfg,questions,files)

    def test_resume_full_executes_only_missing_ids_and_scores_all_records(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
            base=Path(tmp);resume,pcfg,questions,_=self.resume_fixture(base)
            path=base/'run';run_rel=str(path.relative_to(ROOT))
            config_path=base/'config.toml';config_rel=str(config_path.relative_to(ROOT))
            cfg=tomllib.loads((HERE/'multiturn_smoke.toml').read_text());cfg.update(resume)
            cfg['runtime'].update(gpu_execution_approved=True,approved_run=run_rel,approved_config=config_rel,
                planned_run=run_rel,approved_mode='full',approved_physical_gpus=[0,1],idle_wait_hours=0)
            M.write_toml(config_path,cfg)
            executed=[]
            def popen(command,**kwargs):
                child=tomllib.loads((ROOT/command[command.index('--config')+1]).read_text())
                ids=child['execution_question_ids'];executed.extend(ids)
                self.assertEqual(child['retriever']['max_requests'],4)
                out=ROOT/command[-1]
                (out/'status.json').write_text(json.dumps({'state':'completed'}))
                (out/'predictions.jsonl').write_text(json.dumps({'question_id':ids[0],
                    'question':'new','answer':{'answer':'E'},'elapsed_seconds':1})+'\n')
                return SimpleNamespace(pid=123,returncode=0,poll=lambda:0)
            with patch.object(M,'prepare',return_value=(cfg,pcfg,questions,[],[],{})), \
                    patch.object(M,'check_api_scope') as api, \
                    patch.object(M.watch_gpu,'wait_for_idle',return_value=0), \
                    patch.object(M.subprocess,'Popen',side_effect=popen), \
                    patch.object(M,'read_rows',side_effect=lambda p: [] if p==ROOT/pcfg['evaluation_labels'] else P.read_rows(p)), \
                    patch.object(P.BASE.task,'score_rows',return_value={'counts':{'fixture':4},'accuracy':0.0}) as score:
                M.run(config_rel,run_rel,'full',True)
                self.assertEqual(api.call_args.kwargs['execution_ids'],['q:2','q:3'])
                self.assertEqual(len(score.call_args.args[1]),4)
            self.assertEqual(executed,['q:2','q:3'])
            self.assertIsNone(M.read_rows(path/'full/predictions.jsonl')[0]['answer'])
            manifest=json.loads((path/'manifest.json').read_text())
            self.assertEqual(manifest['groups']['full']['reused_predictions'],2)

    def test_remaining_groups_are_only_an_ordered_subset_of_approved_suite(self):
        self.assertEqual(M.execution_groups('suite', {}), M.SUITE)
        self.assertEqual(M.execution_groups('suite', {'execution_groups':['dual','long','batch_single']}),
                         ('dual','long','batch_single'))
        self.assertEqual(M.execution_groups('suite', {'execution_groups':['dual','batch_single']}),
                         ('dual','batch_single'))
        for mode,groups in [('suite',[]),('suite',['long','dual']),('suite',['full']),
                            ('suite',['dual','dual']),('single',['single'])]:
            with self.subTest(mode=mode,groups=groups), self.assertRaises(ValueError):
                M.execution_groups(mode, {'execution_groups':groups})

    def test_explicit_zero_wait_has_no_deadline_and_other_runs_keep_defaults(self):
        self.assertIsNone(M.idle_wait_timeout({'idle_wait_hours':0}))
        self.assertEqual(M.idle_wait_timeout({}),12)
        self.assertEqual(M.idle_wait_timeout({'idle_wait_hours':24}),24)
        for value in (-1, True, '0', float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                M.idle_wait_timeout({'idle_wait_hours':value})

    def test_one_ready_gpu_runs_single_card_work_without_waiting_for_dual(self):
        pending=['dual','long','batch_single']
        self.assertEqual(M.choose_ready_group(pending,(1,),[0,1]),('long',[1]))
        self.assertEqual(M.choose_ready_group(pending,(0,1),[0,1]),('dual',[0,1]))
        self.assertEqual(M.choose_ready_group(['dual','batch_single'],(1,),[0,1]),('batch_single',[1]))
        self.assertIsNone(M.choose_ready_group(['dual'],(1,),[0,1]))
        with self.assertRaises(P.IdentityError): M.choose_ready_group(pending,(2,),[0,1])

    def test_residual_allowance_is_bounded_and_still_waits_for_other_processes(self):
        self.assertEqual(M.idle_memory_limit({}),0)
        for limit in (-1,17,True,6.0):
            with self.subTest(limit=limit),self.assertRaises(ValueError):
                M.idle_memory_limit({'max_idle_memory_mib':limit})
        busy={'used':6,'util':0,'pids':[123]};idle={'used':6,'util':0,'pids':[]}
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1'}), \
                patch.object(M.watch_gpu,'read_snapshot',side_effect=[{1:busy},{1:idle}]), \
                patch.object(M.time,'sleep') as sleep:
            self.assertEqual(M.wait_before_models(1,max_idle_memory_mib=16),idle)
            sleep.assert_called_once_with(30)

    def test_allowance_does_not_relax_device_identity(self):
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}), \
                patch.object(M.watch_gpu,'read_snapshot',side_effect=AssertionError('no query')):
            with self.assertRaises(P.IdentityError): M.wait_before_models(1,max_idle_memory_mib=16)

    def test_available_cards_queue_finishes_two_single_groups_before_dual_without_duplicates(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
            base=Path(tmp);path=base/'run';run_rel=str(path.relative_to(ROOT))
            cfg_path=base/'master.toml';config_rel=str(cfg_path.relative_to(ROOT))
            cfg=tomllib.loads((HERE/'multiturn_smoke.toml').read_text())
            cfg['runtime'].update(gpu_execution_approved=True,approved_run=run_rel,approved_config=config_rel,
                planned_run=run_rel,approved_mode='suite',approved_physical_gpus=[0,1],idle_wait_hours=0,
                max_idle_memory_mib=16,queue_policy='available_cards_first',
                execution_groups=['dual','long','batch_single'])
            M.write_toml(cfg_path,cfg)
            labels=base/'labels.jsonl';labels.write_text('')
            pcfg=self.config();pcfg['evaluation_labels']=str(labels.relative_to(ROOT))
            executed=[]
            def popen(command,**kwargs):
                out=ROOT/command[-1];child=tomllib.loads((ROOT/command[command.index('--config')+1]).read_text())
                executed.append((out.parent.name,child['physical_gpu']))
                self.assertEqual(child['runtime']['max_idle_memory_mib'],16)
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],str(child['physical_gpu']))
                (out/'status.json').write_text(json.dumps({'state':'completed'}))
                if 'replay_requests' in child:
                    (out/'batches.jsonl').write_text('')
                else:
                    with (out/'predictions.jsonl').open('w') as f:
                        for qid in child['execution_question_ids']:
                            f.write(json.dumps({'question_id':qid,'answer':{'answer':'E'},'elapsed_seconds':1.0})+'\n')
                return SimpleNamespace(pid=123,returncode=0,poll=lambda:0)
            questions=[SimpleNamespace(question_id=f'q:{i}') for i in range(721)]
            with patch.object(M,'prepare',return_value=(cfg,pcfg,questions,[],[],{})), \
                    patch.object(M,'check_api_scope'), \
                    patch.object(M.watch_gpu,'wait_for_idle',side_effect=[(1,),(1,),(0,1)]) as wait, \
                    patch.object(M.subprocess,'Popen',side_effect=popen), \
                    patch.object(P.BASE.task,'score_rows',return_value={'counts':{'fixture':8},'accuracy':0.0}):
                M.run(config_rel,run_rel,'suite',True)
            self.assertEqual(executed,[('long',1),('batch_single',1),('dual',0),('dual',1)])
            self.assertEqual([c.kwargs['require_all'] for c in wait.call_args_list],[False,False,True])
            state=json.loads((path/'status.json').read_text())
            self.assertEqual(state['completed_groups'],['long','batch_single','dual'])
            self.assertEqual(state['pending_groups'],[])

    def test_busy_gpu_waits_without_restarting_a_model(self):
        with patch.object(P.BASE,'probe_gpu',side_effect=[P.BASE.GpuBusyError('busy'),'idle']) as probe, \
                patch.object(M.time,'sleep') as sleep:
            self.assertEqual(M.wait_before_models(1), 'idle')
            self.assertEqual(probe.call_count,2); probe.assert_called_with(1)
            sleep.assert_called_once_with(30)

    def test_pre_model_wait_does_not_retry_identity_memory_or_engine_errors(self):
        for error in (P.IdentityError('identity'),MemoryError('RAM'),RuntimeError('CUDA out of memory')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(P.BASE,'probe_gpu',side_effect=error) as probe, \
                    patch.object(M.time,'sleep') as sleep:
                with self.assertRaises(type(error)): M.wait_before_models(0)
                probe.assert_called_once_with(0); sleep.assert_not_called()

    def test_pre_model_wait_honors_stop_without_probing_or_sleeping(self):
        with tempfile.TemporaryDirectory() as tmp:
            stop=Path(tmp)/'STOP'; stop.touch()
            with patch.object(P.BASE,'probe_gpu') as probe, patch.object(M.time,'sleep') as sleep:
                with self.assertRaises(RuntimeError): M.wait_before_models(0,stop_paths=(stop,))
                probe.assert_not_called(); sleep.assert_not_called()

    def test_critical_worker_error_stops_other_owned_worker(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
            base = Path(tmp); path = base/'run'; run_rel = str(path.relative_to(ROOT))
            cfg_path = base/'master.toml'; config_rel = str(cfg_path.relative_to(ROOT))
            cfg = tomllib.loads((HERE/'multiturn_smoke.toml').read_text())
            cfg['runtime'].update(gpu_execution_approved=True, approved_run=run_rel, approved_config=config_rel,
                planned_run=run_rel, approved_mode='dual', approved_physical_gpus=[0,1])
            M.write_toml(cfg_path, cfg)
            class Child:
                def __init__(self, failed): self.pid=123; self.returncode=1 if failed else None; self.stopped=False
                def poll(self): return self.returncode
                def terminate(self): self.stopped=True; self.returncode=-15
                def wait(self, timeout=None): return self.returncode
            first, second = Child(True), Child(False)
            questions = [SimpleNamespace(question_id=f'q:{i}') for i in range(721)]
            with patch.object(M, 'prepare', return_value=(cfg,self.config(),questions,[],[],{})), \
                    patch.object(M, 'check_api_scope'), \
                    patch.object(M.watch_gpu, 'wait_for_idle', return_value=0), \
                    patch.object(M.subprocess, 'Popen', side_effect=[first,second]):
                with self.assertRaises(RuntimeError): M.run(config_rel, run_rel, 'dual', True)
            self.assertTrue(second.stopped); self.assertTrue((path/'STOP').exists())
            self.assertEqual(json.loads((path/'status.json').read_text())['state'], 'failed')

    def test_dual_success_writes_valid_child_configs_and_merges_same_eight_questions(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/runs/03_benchmark/tempomed') as tmp:
            base=Path(tmp); path=base/'run'; run_rel=str(path.relative_to(ROOT))
            cfg_path=base/'master.toml'; config_rel=str(cfg_path.relative_to(ROOT))
            cfg=tomllib.loads((HERE/'multiturn_smoke.toml').read_text())
            cfg['runtime'].update(gpu_execution_approved=True, approved_run=run_rel, approved_config=config_rel,
                planned_run=run_rel, approved_mode='dual', approved_physical_gpus=[0,1], idle_wait_hours=0)
            M.write_toml(cfg_path,cfg)
            labels=base/'labels.jsonl'; labels.write_text('')
            pcfg=self.config(); pcfg['evaluation_labels']=str(labels.relative_to(ROOT))
            # 对照文件中的标签路径仍应相同；Fake worker只检查分卡、预算与批准字段。
            def popen(command, **kwargs):
                config=tomllib.loads((ROOT/command[command.index('--config')+1]).read_text())
                self.assertEqual(len(config['execution_question_ids']),4)
                self.assertEqual(config['retriever']['max_requests'],16)
                self.assertTrue(config['defer_scoring_to_parent'])
                self.assertEqual(config['runtime']['max_idle_memory_mib'],0)
                P.BASE.shared.require_gpu_approval(config['runtime'],command[-1],command[command.index('--config')+1])
                out=ROOT/command[-1]
                (out/'status.json').write_text(json.dumps({'state':'completed'}))
                with (out/'predictions.jsonl').open('w') as f:
                    for qid in config['execution_question_ids']:
                        f.write(json.dumps({'question_id':qid,'answer':{'answer':'E'},'elapsed_seconds':1.0})+'\n')
                return SimpleNamespace(pid=123,returncode=0,poll=lambda:0)
            questions=[SimpleNamespace(question_id=f'q:{i}') for i in range(721)]
            with patch.object(M,'prepare',return_value=(cfg,pcfg,questions,[],[],{})), \
                    patch.object(M,'check_api_scope'), patch.object(M.watch_gpu,'wait_for_idle',return_value=0) as idle, \
                    patch.object(M.subprocess,'Popen',side_effect=popen), \
                    patch.object(P.BASE.task,'score_rows',return_value={'counts':{'fixture':8},'accuracy':0.0}):
                M.run(config_rel,run_rel,'dual',True)
                self.assertIsNone(idle.call_args.kwargs['max_wait_hours'])
                self.assertEqual(idle.call_args.kwargs['max_idle_memory_mib'],0)
            predictions=M.read_rows(path/'dual/predictions.jsonl')
            self.assertEqual([r['question_id'] for r in predictions],M.timing_ids(questions))
            self.assertEqual(json.loads((path/'status.json').read_text())['state'],'completed')


if __name__ == '__main__': unittest.main()
