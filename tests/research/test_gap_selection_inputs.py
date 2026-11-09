"""本轮需求的题目/轮次/候选身份检查；不判断医学真值或模拟选择效果。"""
from dataclasses import asdict
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('gap_selection_preview',
    ROOT / 'experiments/02_research/07_gap_selection/preview_inputs.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)


class GapSelectionTests(unittest.TestCase):
    def setUp(self):
        self.question = M.Question('q1', 'Original case and options.', 'en')
        self.candidates = (M.Candidate('d1', 'Original direct text.', M.SourceRef('source1', 'v1')),
                           M.Candidate('d2', 'Original supporting text.', M.SourceRef('source2', 'v2')))
        self.gap = {'category': 'attribute', 'target': 'life expectancy', 'slot': 'definition',
                    'description': 'Find applicable criteria; a numerical threshold may not exist.'}
        self.previous = {'question_id': 'q1', 'turn': 1, 'sufficiency': False,
            'gap_items': [self.gap], 'judge_evidence_view': [], 'judge_raw': {
                'text': json.dumps({'sufficient': False, 'gap_items': [self.gap]}), 'finish_reason': 'stop'}}

    def test_original_and_empty_gap_are_exactly_legacy_messages(self):
        baseline = M.build_setr_messages(self.question.question, self.candidates)
        self.assertEqual(M.build_selection_preview(self.question, self.candidates), baseline)
        previous = {**self.previous, 'gap_items': [], 'judge_raw': {
            'text': '{"sufficient":false,"gap_items":[]}', 'finish_reason': 'stop'}}
        self.assertEqual(M.build_selection_preview(self.question, self.candidates,
            M.goals_from_previous_trace(previous, 'q1', 2)), baseline)

    def test_full_goal_preserves_question_candidates_sources_and_legacy_output_format(self):
        before = [asdict(c) for c in self.candidates]
        goals = M.goals_from_previous_trace(self.previous, 'q1', 2)
        preview = M.build_selection_preview(self.question, self.candidates, goals)
        baseline = M.build_setr_messages(self.question.question, self.candidates)
        self.assertEqual(preview[0], baseline[0])
        self.assertIn(self.question.question, preview[1]['content'])
        self.assertIn(self.gap['description'], preview[1]['content'])
        for marker in ['[1] Original direct text.', '[2] Original supporting text.']:
            self.assertIn(marker, preview[1]['content'])
        self.assertEqual([asdict(c) for c in self.candidates], before)
        self.assertIn('not verified medical facts', preview[1]['content'])

    def test_other_question_stale_turn_and_inconsistent_judge_are_rejected(self):
        for qid, turn in [('other', 2), ('q1', 3), ('q1', 1), ('q1', True)]:
            with self.assertRaises(M.IdentityError): M.goals_from_previous_trace(self.previous, qid, turn)
        with self.assertRaises(M.IdentityError):
            M.goals_from_previous_trace({**self.previous, 'gap_items': []}, 'q1', 2)
        with self.assertRaises(M.IdentityError):
            M.goals_from_previous_trace({**self.previous, 'sufficiency': True}, 'q1', 2)

    def test_extra_label_fields_and_cross_question_goal_cannot_enter_prompt(self):
        goals = M.goals_from_previous_trace(self.previous, 'q1', 2)
        for invalid in [{**goals, 'correct_answer': 'A'}, {**goals, 'question_id': 'other'},
                {**goals, 'gap_items': [{**self.gap, 'gold_pmid': 'hidden'}]}]:
            with self.assertRaises(M.IdentityError):
                M.build_selection_preview(self.question, self.candidates, invalid)

    def test_candidate_budget_still_rejects_twenty_one_passages(self):
        candidates = tuple(M.Candidate(str(i), f'Original text {i}.', M.SourceRef(str(i))) for i in range(21))
        with self.assertRaises(ValueError):
            M.build_selection_preview(self.question, candidates,
                M.goals_from_previous_trace(self.previous, 'q1', 2))

    def run_fixture(self, backend=None, ports=None, qid='q1'):
        from medical_conflict_rag.simulation import demo_fixture
        from medical_conflict_rag.contracts import LoopConfig
        from medical_conflict_rag.pipeline import run_simulation
        base = ports or demo_fixture('A', 0)[0]
        backend = backend or SimpleNamespace(generate=Mock(return_value=M.RawOutput('### Final Selection: [1]')))
        base.selector = SimpleNamespace(backend=backend, config=object())
        wrapped = M.GapAwarePorts(base)
        cfg = LoopConfig('A', 20, 0, 4, 'old_first', 'retrieval_batch', 4, query_mode='full_gap_v1')
        captured = []
        with patch.object(M, 'run_pipeline', side_effect=run_simulation):
            state = M.run_gap_pipeline(qid, self.question.question, cfg, wrapped, trace_sink=captured.append)
        return state, base, backend, wrapped, captured

    def test_actual_two_turn_calls_and_saved_traces_contain_gap_only_in_setr(self):
        state, base, backend, wrapped, traces = self.run_fixture()
        messages = [call.args[0] for call in backend.generate.call_args_list]
        self.assertEqual(len(messages), 2)
        self.assertNotIn(M.GOAL_NOTE.strip(), messages[0][1]['content'])
        self.assertIn(M.GOAL_NOTE.strip(), messages[1][1]['content'])
        self.assertIn(traces[0]['gap_items'][0]['description'], messages[1][1]['content'])
        self.assertIn(traces[0]['gap_items'][0]['description'], base.queries[1])
        self.assertEqual(traces[1]['setr_gap_context']['source_turn'], 1)
        self.assertEqual(traces[1]['setr_gap_context']['target_turn'], 2)
        self.assertTrue(all(t['setr_messages'] == msg for t, msg in zip(traces, messages)))
        self.assertTrue(all(t['setr_messages'] == msg for t, msg in zip(state.traces, messages)))
        self.assertTrue(all(row['question'] == self.question.question for row in base.extractor_inputs))
        self.assertEqual(state.stop_reason, 'sufficient')
        self.assertEqual(state.traces[0]['mode'], 'cpu_simulation')
        wrapped.reset('other_question', 'Another original question.')
        self.assertIsNone(wrapped.previous); self.assertIsNone(wrapped.context)
        self.assertEqual(wrapped.traces, [])

    def test_setr_length_failure_keeps_actual_gap_prompt_without_retry_or_fallback(self):
        from medical_conflict_rag.contracts import OutputFormatError
        backend = SimpleNamespace(generate=Mock(side_effect=[M.RawOutput('### Final Selection: [1]'),
                                                             OutputFormatError('fixture input over budget')]))
        state, base, backend, wrapped, traces = self.run_fixture(backend)
        self.assertEqual(state.stop_reason, 'invalid_setr_output')
        self.assertEqual(backend.generate.call_count, 2)
        self.assertIn(M.GOAL_NOTE.strip(), traces[-1]['setr_messages'][1]['content'])
        self.assertIsNone(state.final_answer)
        self.assertEqual(len(base.extractor_inputs), 1)

    def test_empty_candidate_round_does_not_reuse_previous_selection_messages(self):
        from medical_conflict_rag.simulation import demo_fixture
        base = demo_fixture('A', 0)[0]; base.retrievals[0] = []
        state, base, backend, wrapped, traces = self.run_fixture(ports=base)
        self.assertEqual(backend.generate.call_count, 1)
        self.assertNotIn('setr_messages', traces[0])
        self.assertEqual(traces[0]['setr_skipped'], 'empty_candidate_pool')
        self.assertIn(M.GOAL_NOTE.strip(), traces[1]['setr_messages'][1]['content'])

    def test_third_group_requires_gpu1_original_budgets_and_its_own_approval(self):
        import tomllib
        entry = ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py'
        spec = importlib.util.spec_from_file_location('gap_selection_runner_fixture', entry)
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        cfg = tomllib.loads((ROOT / runner.DEFAULT_CONFIG).read_text())
        runner.check_config(cfg)
        with self.assertRaises(ValueError): runner.check_config({**cfg, 'physical_gpu': 0})
        with self.assertRaises(ValueError):
            runner.check_config({**cfg, 'generation': {**cfg['generation'], 'setr_max_new_tokens': 8192}})
        with patch.object(runner.BASE, 'probe_gpu') as probe:
            for config in (runner.DEFAULT_CONFIG, 'experiments/03_benchmark/tempomed/gap_selection_32k.toml'):
                with self.assertRaises(ValueError): runner.run(config, 'artifacts/runs/unapproved')
            probe.assert_not_called()

    def test_32k_profile_changes_only_extractor_judge_inputs_and_preserves_actual_settings(self):
        import copy
        import tomllib
        spec = importlib.util.spec_from_file_location('gap_selection_32k_fixture',
            ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py')
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        cfg = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/gap_selection_32k.toml').read_text())
        before = copy.deepcopy(cfg)
        runner.check_config(cfg)
        self.assertEqual(cfg, before)
        budgets = runner.BASE.generation_configs(cfg['generation'])
        for role in ('extractor', 'judge'):
            self.assertEqual((budgets[role].input_limit, budgets[role].context_limit,
                              budgets[role].max_new_tokens), (32768, 36864, 1024))
        self.assertEqual((budgets['setr'].input_limit, budgets['setr'].max_new_tokens), (16384, 4096))
        self.assertEqual((budgets['reasoner'].input_limit, budgets['reasoner'].max_new_tokens), (16384, 1024))
        stress = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/length_stress.toml').read_text())
        self.assertEqual(cfg['generation']['role_limits'], stress['generation']['role_limits'])
        for role, field, value in [('extractor', 'input_limit', 65536), ('judge', 'context_limit', 65536)]:
            bad = copy.deepcopy(cfg); bad['generation']['role_limits'][role][field] = value
            with self.assertRaises(ValueError): runner.check_config(bad)
        bad = copy.deepcopy(cfg); bad['generation']['reasoner_max_new_tokens'] = 2048
        with self.assertRaises(ValueError): runner.check_config(bad)
        bad = copy.deepcopy(cfg); bad['generation']['role_limits']['setr'] = runner.PRESSURE_LIMITS['judge']
        with self.assertRaises(ValueError): runner.check_config(bad)
        bad = copy.deepcopy(cfg); bad['input_budget_profile'] = 'original_16k'
        with self.assertRaises(ValueError): runner.check_config(bad)

    def test_reference_authorization_can_be_cleared_but_core_and_scientific_changes_still_stop(self):
        import tomllib
        spec = importlib.util.spec_from_file_location('gap_reference_fixture',
            ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py')
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory(dir=ROOT / 'artifacts/runs/03_benchmark/tempomed') as directory:
            folder = Path(directory); config_path = folder / 'reference.toml'; core_path = folder / 'core.py'
            config_rel = str(config_path.relative_to(ROOT)); core_rel = str(core_path.relative_to(ROOT))
            old_text = ('purpose="fixture"\nquestion_count=10\n[runtime]\n'
                        'gpu_execution_approved=true\napproved_config="' + config_rel + '"\n'
                        'training=false\nautomatic_retry=false\n')
            cleared = old_text.replace('gpu_execution_approved=true', 'gpu_execution_approved=false')
            config_path.write_text(cleared); core_path.write_text('original CPU fixture')
            runner_rel = str(Path(runner.__file__).relative_to(ROOT))
            archive_bytes = {config_rel: old_text.encode(), core_rel: core_path.read_bytes(),
                             runner_rel: b'previous archived runner'}
            reference = {'config': tomllib.loads(old_text), 'source_sha256': {
                rel: runner.hashlib.sha256(data).hexdigest() for rel, data in archive_bytes.items()}}
            with runner.tarfile.open(folder / 'source_snapshot.tar.gz', 'w:gz') as archive:
                for rel, data in archive_bytes.items():
                    info = runner.tarfile.TarInfo(rel); info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            runner.check_reference_sources(folder, reference)
            config_path.write_text(cleared.replace('question_count=10', 'question_count=9'))
            with self.assertRaises(runner.BASE.IdentityError): runner.check_reference_sources(folder, reference)
            config_path.write_text(cleared)
            core_path.write_text('changed CPU fixture')
            with self.assertRaises(runner.BASE.IdentityError): runner.check_reference_sources(folder, reference)

    def extractor_fixture(self, *, fail_second=False, empty_gaps=False, invalid_second=False):
        from medical_conflict_rag.simulation import demo_fixture
        from medical_conflict_rag.contracts import LoopConfig, OutputFormatError
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.model_ports import QwenRoles
        spec = importlib.util.spec_from_file_location('gap_extractor_fixture',
            ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py')
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        base = demo_fixture('A', 0)[0]
        if empty_gaps: base.verdicts[0] = M.RawOutput('{"sufficient":false,"gap_items":[]}')
        base.selector = SimpleNamespace(backend=SimpleNamespace(generate=Mock(
            return_value=M.RawOutput('### Final Selection: [1]'))), config=object())
        backend = SimpleNamespace(generate=Mock(side_effect=[M.RawOutput('{"evidence_global_ids":[1]}'),
            OutputFormatError('fixture input over budget') if fail_second else
            M.RawOutput('{"evidence_global_ids":[999]}' if invalid_second else '{"evidence_global_ids":[1]}')]))
        base.roles = QwenRoles(backend, {role: object() for role in ('extractor', 'judge', 'reasoner')})
        ports = runner.ExtractorGapPorts(base)
        cfg = LoopConfig('A', 20, 0, 4, 'old_first', 'retrieval_batch', 4, query_mode='full_gap_v1')
        saved = []
        with patch.object(runner.ADAPTER, 'run_pipeline', side_effect=run_simulation):
            state = runner.ADAPTER.run_gap_pipeline('q1', self.question.question, cfg, ports, trace_sink=saved.append)
        return runner, state, ports, backend, saved

    def test_extractor_gap_preserves_first_round_and_full_sentence_ids_and_saves_actual_messages(self):
        from medical_conflict_rag.model_ports import EXTRACTOR_SYSTEM_PROMPT, _messages
        runner, state, ports, backend, traces = self.extractor_fixture()
        messages = [call.args[0] for call in backend.generate.call_args_list]
        self.assertEqual(len(messages), 2)
        for index, trace in enumerate(traces):
            payload = [{'id': s['local_id'], 'candidate_id': s['candidate_id'], 'text': s['text']}
                       for s in trace['sentence_map']]
            user = json.loads(messages[index][1]['content'])
            self.assertEqual(user['ORIGINAL QUESTION'], self.question.question)
            self.assertEqual(user['SENTENCES'], payload)
            self.assertEqual(messages[index][0]['content'], EXTRACTOR_SYSTEM_PROMPT)
            self.assertEqual(trace['extractor_messages'], messages[index])
            self.assertEqual(state.traces[index]['extractor_messages'], messages[index])
            self.assertEqual(backend.generate.call_args_list[index].kwargs['role'], 'extractor')
        first_payload = json.loads(messages[0][1]['content'])['SENTENCES']
        self.assertEqual(messages[0], _messages(EXTRACTOR_SYSTEM_PROMPT, self.question.question,
                                               'SENTENCES', first_payload))
        needs = json.loads(messages[1][1]['content'])['MISSING INFORMATION']
        self.assertEqual(needs['gap_items'], traces[0]['gap_items'])
        self.assertEqual((needs['question_id'], needs['source_turn'], needs['target_turn']), ('q1', 1, 2))
        self.assertIn('not verified medical facts', runner.EXTRACTOR_GAP_NOTE)
        self.assertEqual(state.stop_reason, 'sufficient')
        ports.reset('other', 'Another question')
        self.assertIsNone(ports.extractor_messages); self.assertIsNone(ports.context)
        self.assertEqual(ports.traces, [])

    def test_empty_gap_keeps_original_extractor_prompt_and_cross_question_is_rejected(self):
        runner, state, ports, backend, traces = self.extractor_fixture(empty_gaps=True)
        for call in backend.generate.call_args_list:
            self.assertEqual(set(json.loads(call.args[0][1]['content'])), {'ORIGINAL QUESTION', 'SENTENCES'})
        with self.assertRaises(runner.BASE.IdentityError): ports.extract('another question', ())
        ports.extractor_messages = None
        ports.context = {**ports.context, 'question_id': 'another_question'}
        with self.assertRaises(runner.BASE.IdentityError): ports.extract(self.question.question, ())

    def test_extractor_failure_keeps_actual_gap_message_without_retry_or_replacing_ids(self):
        for kwargs in ({'fail_second': True}, {'invalid_second': True}):
            runner, state, ports, backend, traces = self.extractor_fixture(**kwargs)
            self.assertEqual(backend.generate.call_count, 2)
            self.assertEqual(state.stop_reason, 'invalid_extractor_output')
            self.assertIsNone(state.final_answer)
            self.assertEqual(traces[-1]['extractor_messages'], backend.generate.call_args.args[0])
            self.assertIn('MISSING INFORMATION', json.loads(traces[-1]['extractor_messages'][1]['content']))

    def test_fourth_group_requires_32k_reference_and_equal_generation_budgets(self):
        import copy
        import tomllib
        spec = importlib.util.spec_from_file_location('gap_extractor_config_fixture',
            ROOT / 'experiments/03_benchmark/tempomed/run_gap_selection.py')
        runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
        cfg = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/gap_extraction_32k.toml').read_text())
        runner.check_config(cfg)
        previous = copy.deepcopy(cfg); previous.pop('extractor_gap_mode')
        reference = {'mode': 'gap_setr_comparison', 'question_ids': ['q1'], 'config': previous,
                     'data_manifest': {'sha256': 'fixture'}, 'index_files': {}}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'status.json').write_text('{"state":"completed","questions_completed":10}')
            def save_reference(): (folder / 'manifest.json').write_text(json.dumps(reference))
            save_reference()
            with patch.object(runner.BASE.task, 'local', return_value=folder), \
                    patch.object(runner.BASE, 'fingerprint', return_value={'sha256': 'fixture'}), \
                    patch.object(runner, 'check_reference_sources'):
                runner.check_reference(cfg, [SimpleNamespace(question_id='q1')])
                previous['input_budget_profile'] = 'original_16k'
                previous['generation'].pop('role_limits'); save_reference()
                with self.assertRaises(runner.BASE.IdentityError):
                    runner.check_reference(cfg, [SimpleNamespace(question_id='q1')])
                previous['input_budget_profile'] = cfg['input_budget_profile']
                previous['generation'] = copy.deepcopy(cfg['generation'])
                previous['generation']['extractor_max_new_tokens'] = 2048; save_reference()
                with self.assertRaises(runner.BASE.IdentityError):
                    runner.check_reference(cfg, [SimpleNamespace(question_id='q1')])
        for mode in ('unknown', 'legacy_keywords'):
            with self.assertRaises(ValueError): runner.check_config({**cfg, 'extractor_gap_mode': mode})
        with self.assertRaises(ValueError):
            runner.check_config({**cfg, 'input_budget_profile': 'original_16k'})


if __name__ == '__main__': unittest.main()
