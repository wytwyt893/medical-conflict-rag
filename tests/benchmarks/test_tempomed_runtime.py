"""真实入口的名单、授权与失败轮留存；CPU检查不加载权重、不访问GPU。"""
import importlib.util
import copy
import io
import json
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import tomllib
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

    def test_unapproved_full_run_also_stops_before_parent_or_gpu(self):
        with patch.object(M, 'baseline_parent') as parent, patch.object(M, 'probe_gpu') as probe:
            with self.assertRaises(ValueError):
                M.run('experiments/03_benchmark/tempomed/original.toml', 'artifacts/runs/unapproved')
            parent.assert_not_called(); probe.assert_not_called()

    def test_frozen_profile_keeps_approved_gap_budgets_and_one_complete_shuffle(self):
        cfg = tomllib.loads((M.ROOT / 'experiments/03_benchmark/tempomed/frozen_shuffle.toml').read_text())
        cfg['source_metadata_mode'] = 'none'
        M.check_baseline_config(cfg)
        for key, value in [('baseline_version', 'unknown'), ('variants', ['original']),
                ('question_count', 10), ('source_metadata_mode', 'pending_user_choice'),
                ('setr_gap_mode', 'none'), ('extractor_gap_mode', 'none'),
                ('resume_from', 'old_predictions')]:
            with self.assertRaises(ValueError): M.check_baseline_config({**cfg, key: value})
        for section, key, value in [('loop', 'query_mode', 'legacy_keywords'),
                ('loop', 'max_turns', 5), ('generation', 'input_limit', 32768),
                ('runtime', 'training', True)]:
            changed = copy.deepcopy(cfg); changed[section][key] = value
            with self.assertRaises(ValueError): M.check_baseline_config(changed)
        changed = copy.deepcopy(cfg)
        changed['generation']['role_limits']['judge']['input_limit'] = 16384
        with self.assertRaises(ValueError): M.check_baseline_config(changed)

    def test_unapproved_frozen_batch_stops_before_preparing_or_using_gpu(self):
        with patch.object(M, 'baseline_parent') as parent, patch.object(M, 'probe_gpu') as probe:
            with self.assertRaises(ValueError):
                M.run('experiments/03_benchmark/tempomed/frozen_shuffle.toml', 'artifacts/runs/unapproved')
            parent.assert_not_called(); probe.assert_not_called()

    def test_frozen_assembly_runs_two_turns_with_full_gap_and_source_messages_without_models(self):
        from medical_conflict_rag.contracts import LoopConfig, RawOutput
        from medical_conflict_rag.pipeline import run_simulation
        from medical_conflict_rag.simulation import demo_fixture, verdict
        import run_gap_selection as gap
        cfg = tomllib.loads((M.ROOT / 'experiments/03_benchmark/tempomed/frozen_shuffle.toml').read_text())
        cfg['source_metadata_mode'] = 'source_metadata_v1'
        captured, calls = [], []
        class Backend:
            def generate(self, messages, *, role, config):
                calls.append((role, messages))
                if role == 'extractor': return RawOutput('{"evidence_global_ids":[1]}')
                if role == 'judge':
                    return verdict(sum(r == 'judge' for r, _ in calls) % 2 == 0)
                return RawOutput('{"answer":"A","citation_ids":["E1"]}')
        catalog = SimpleNamespace(metadata=lambda doc: {'document_id': doc, 'title': 'CPU source',
            'publication_year_as_released': None, 'confirmed_guideline_version': None})
        base = demo_fixture('A', 0)[0]
        corpus = {c.candidate_id: SimpleNamespace(candidate=c) for part in base.retrievals for c in part}
        base.selector = SimpleNamespace(backend=SimpleNamespace(generate=lambda *a, **kw:
            RawOutput('### Final Selection: [1]')), config=object())
        base.roles = M.task.McqRoles(Backend(), {r: object() for r in ('extractor', 'judge', 'reasoner')},
            citation_id_mode='call_local', document_order_mode='per_turn')
        base.judge, base.answer = base.roles.judge, base.roles.answer
        base.answer_citation_id_map = base.roles.answer_citation_id_map
        base.document_order_mode = 'per_turn'
        ports, pipeline = M.assemble_pipeline(cfg, base, corpus, catalog)
        with patch.object(gap.ADAPTER, 'run_pipeline', side_effect=run_simulation):
            for qid in ('fixture:q1', 'fixture:q2'):
                state = pipeline(qid, 'CPU case and options.', LoopConfig(**cfg['loop']), ports,
                    trace_sink=captured.append)
                self.assertEqual(state.stop_reason, 'sufficient')
                self.assertEqual(len(state.traces), 2)
                for t in state.traces:
                    self.assertEqual(t['question_id'], qid)
                    self.assertIn('SOURCE_METADATA', json.loads(t['extractor_messages'][1]['content']))
        self.assertEqual(len(calls), 10)  # 每题两轮提取/判断＋一次回答；SetR单独记录。
        for offset in (0, 5):
            for role, messages in calls[offset:offset + 5]:
                self.assertIn('SOURCE_METADATA', json.loads(messages[1]['content']))
            first = json.loads(calls[offset][1][1]['content'])
            second = json.loads(calls[offset + 2][1][1]['content'])
            self.assertNotIn('MISSING INFORMATION', first)
            self.assertIn('CPU fixture missing information', json.dumps(second['MISSING INFORMATION']))

    def test_gap_comparison_requires_its_own_approval_before_parent_or_gpu(self):
        with patch.object(M, 'gap_comparison_parent') as parent, patch.object(M, 'probe_gpu') as probe:
            with self.assertRaises(ValueError):
                M.run('experiments/03_benchmark/tempomed/gap_query.toml', 'artifacts/runs/unapproved')
            parent.assert_not_called(); probe.assert_not_called()

    def test_gap_comparison_keeps_same_first_ten_originals_and_only_changes_query_mode(self):
        cfg = tomllib.loads((M.ROOT / 'experiments/03_benchmark/tempomed/gap_query.toml').read_text())
        M.check_gap_comparison_config(cfg)
        picked = M.gap_comparison_questions(self.questions)
        self.assertEqual([q.question_id for q in picked], [f'q:{i}:view:original' for i in range(10)])
        for section, key, value in [('loop', 'query_mode', 'full_gap_v1'), ('loop', 'max_turns', 2),
                ('generation', 'role_limits', {'judge': {'input_limit': 32768, 'context_limit': 36864}}),
                ('runtime', 'training', True), ('runtime', 'automatic_retry', True)]:
            changed = {**cfg, section: {**cfg[section], key: value}}
            with self.assertRaises(ValueError): M.check_gap_comparison_config(changed)
        with self.assertRaises(ValueError):
            M.check_gap_comparison_config({**cfg, 'query_modes': ['full_gap_v1']})
        with self.assertRaises(M.IdentityError): M.gap_comparison_questions(self.questions[:9])

    def test_gap_trace_summary_counts_repeated_extractions_once_and_keeps_questions_separate(self):
        def trace(qid, turn, hit, evidence):
            return {'question_id': qid, 'turn': turn, 'retrieval_query': 'query',
                'retrieval_hits': [{'candidate': {'candidate_id': hit}}], 'setr_selected_ids': [hit],
                'judge_evidence_view': [{'evidence_id': e} for e in evidence], 'gap_items': []}
        summary = M.summarize_gap_traces([trace('q1', 1, 'd1', ['e1']), trace('q1', 2, 'd1', ['e1']),
            trace('q1', 3, 'd2', ['e1', 'e2']), trace('q2', 1, 'd2', ['e2'])])
        self.assertEqual(summary['additional_turns'], 2)
        self.assertEqual(summary['new_evidence'], 1)
        self.assertEqual(summary['new_candidates'], 1)
        self.assertEqual(summary['no_new_evidence_turns'], 1)
        self.assertEqual(summary['repeated_turns'], 1)

    def mock_gap_parent(self, fail_first=False, resume=False):
        config = 'experiments/03_benchmark/tempomed/gap_query.toml'
        cfg = tomllib.loads((M.ROOT / config).read_text())
        cfg.pop('resume_from', None)
        questions = M.gap_comparison_questions(self.questions)
        launched, label_reads = [], []
        with tempfile.TemporaryDirectory(dir=M.ROOT / 'artifacts/runs/03_benchmark/tempomed') as directory:
            root = Path(directory)
            def write_arm(output):
                M.write_json(output / 'status.json', {'state': 'completed'})
                M.task._write_rows(output / 'predictions.jsonl', [
                    {'question_id': q.question_id, 'elapsed_seconds': 1.,
                     'answer': None if i == 0 else {'answer': 'A', 'citation_ids': []}}
                    for i, q in enumerate(questions)])
                M.task._write_rows(output / 'traces.jsonl', [
                    {'question_id': q.question_id, 'turn': 1, 'retrieval_query': q.question}
                    for q in questions])
                (output / 'model_calls.jsonl').write_text('')
            reused = None
            if resume:
                control = root / 'readonly_control'; control.mkdir()
                write_arm(control)
                reused = {'path': str(control.relative_to(M.ROOT)), 'files': {}}
                cfg['resume_from'] = 'CPU fixture'
            class Child:
                def __init__(self, args, **kwargs):
                    self.arm = args[args.index('--comparison-arm') + 1]
                    launched.append(self.arm); self.pid = 1000 + len(launched)
                    self.returncode = None
                def wait(self):
                    self.returncode = 1 if fail_first else 0
                    if self.returncode: return self.returncode
                    output = root / self.arm
                    write_arm(output)
                    return 0
                def poll(self): return self.returncode
                def terminate(self): self.returncode = -15
            original_read = M.read_rows
            def read(path):
                if str(path).endswith('evaluation/labels.jsonl'):
                    label_reads.append(len(launched))
                    return [{'question_id': q.question_id, 'correct_display_option': 'A', 'variant': 'original'}
                            for q in questions]
                return original_read(path)
            with ExitStack() as stack:
                stack.enter_context(patch.object(M, 'read_gap_comparison_questions', return_value=questions))
                stack.enter_context(patch.object(M.task, 'verify_files', return_value={}))
                stack.enter_context(patch.object(M, 'source_paths', return_value=[]))
                stack.enter_context(patch.object(M, 'resume_gap_control', return_value=reused))
                stack.enter_context(patch.object(M, 'wait_for_gpu_release', return_value='CPU fixture'))
                stack.enter_context(patch.object(M, 'fingerprint', return_value={'bytes': 1, 'sha256': '0' * 64}))
                stack.enter_context(patch.object(M.subprocess, 'Popen', side_effect=Child))
                stack.enter_context(patch.object(M, 'read_rows', side_effect=read))
                stack.enter_context(patch('sys.stdout', new_callable=io.StringIO))
                if fail_first:
                    with self.assertRaises(RuntimeError):
                        M.gap_comparison_parent(cfg, M.ROOT / config, config, str(root.relative_to(M.ROOT)))
                else:
                    M.gap_comparison_parent(cfg, M.ROOT / config, config, str(root.relative_to(M.ROOT)))
            status = json.loads((root / 'status.json').read_text())
            self.assertFalse((root / 'result.json').exists())
            self.assertFalse((root / 'metrics.json').exists())
            return status, launched, label_reads, (root / 'STOP').exists()

    def test_gap_parent_runs_both_arms_and_only_then_reads_labels_without_dropping_bad_answers(self):
        status, launched, reads, stopped = self.mock_gap_parent()
        self.assertEqual(status['state'], 'completed'); self.assertEqual(status['questions_completed'], 20)
        self.assertEqual(launched, list(M.GAP_QUERY_MODES)); self.assertEqual(reads, [2])
        self.assertFalse(stopped)

    def test_gap_parent_stops_after_critical_first_arm_failure_without_starting_second_or_scoring(self):
        status, launched, reads, stopped = self.mock_gap_parent(fail_first=True)
        self.assertEqual(status['state'], 'failed'); self.assertEqual(launched, ['legacy_keywords'])
        self.assertEqual(reads, []); self.assertTrue(stopped)

    def test_gap_continuation_runs_only_new_arm_then_scores_both_frozen_groups(self):
        status, launched, reads, stopped = self.mock_gap_parent(resume=True)
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(status['questions_completed'], 20)
        self.assertEqual(status['reused_questions'], 10)
        self.assertEqual(status['new_questions_total'], 10)
        self.assertEqual(launched, ['full_gap_v1']); self.assertEqual(reads, [1])
        self.assertFalse(stopped)

    def test_gap_resume_checks_old_inputs_state_and_core_source_and_keeps_invalid_predictions(self):
        config = 'experiments/03_benchmark/tempomed/gap_query.toml'
        cfg = tomllib.loads((M.ROOT / config).read_text()); cfg.pop('resume_from', None)
        questions = M.gap_comparison_questions(self.questions)
        with tempfile.TemporaryDirectory(dir=M.ROOT / 'artifacts/runs/03_benchmark/tempomed') as directory:
            root = Path(directory); control = root / 'legacy_keywords'; control.mkdir()
            (root / 'full_gap_v1').mkdir()
            cfg['resume_from'] = str(root.relative_to(M.ROOT))
            old_cfg = {k: v for k, v in cfg.items() if k != 'resume_from'}
            old_cfg['runtime'] = {**old_cfg['runtime'], 'approved_config': config}
            core = 'src/medical_conflict_rag/model_ports.py'
            runner = str(ENTRY.relative_to(M.ROOT))
            old = {'mode': 'gap_query_comparison', 'config': old_cfg,
                'question_ids': [q.question_id for q in questions], 'index_files': {},
                'data_manifest': M.fingerprint(M.ROOT / cfg['prepared_data'] / 'manifest.json'),
                'source_sha256': {rel: M.fingerprint(M.ROOT / rel)['sha256'] for rel in (core, runner)}}
            M.write_json(root / 'manifest.json', old)
            M.write_json(root / 'status.json', {'state': 'failed', 'stage': 'full_gap_v1'})
            M.write_json(control / 'status.json', {'state': 'completed', 'questions_completed': 10})
            M.write_json(root / 'full_gap_v1/status.json', {'state': 'failed', 'questions_completed': 0, 'gpu_used': False})
            local = tomllib.loads((M.ROOT / 'configs/local.toml').read_text())
            M.write_json(control / 'manifest.json', {'models': {k: local['models'][k] for k in
                ('bge_m3', 'setr_round3_epoch1', 'qwen3_4b_instruct_2507')}})
            with M.tarfile.open(root / 'source_snapshot.tar.gz', 'w:gz') as archive:
                for rel in (core, runner): archive.add(M.ROOT / rel, arcname=rel)
            predictions = [{'question_id': q.question_id, 'question': q.question, 'answer': None,
                            'stop_reason': 'invalid_judge_output'} for q in questions]
            states = [{'question_id': q.question_id, 'question': q.question, 'final_answer': None,
                       'stop_reason': 'invalid_judge_output'} for q in questions]
            M.task._write_rows(control / 'predictions.jsonl', predictions)
            M.task._write_rows(control / 'states.jsonl', states)
            for name in ('traces.jsonl', 'model_calls.jsonl'): (control / name).write_text('')
            before = M.fingerprint(control / 'predictions.jsonl')
            reused = M.resume_gap_control(cfg, questions)
            self.assertEqual(reused['question_ids'], old['question_ids'])
            self.assertEqual(len(reused['files']), 9)
            self.assertEqual(M.fingerprint(control / 'predictions.jsonl'), before)
            changed = {**cfg, 'generation': {**cfg['generation'], 'judge_max_new_tokens': 2048}}
            with self.assertRaises(M.IdentityError): M.resume_gap_control(changed, questions)
            states[0]['final_answer'] = {'answer': 'A'}
            (control / 'states.jsonl').write_text(''.join(json.dumps(s) + '\n' for s in states))
            with self.assertRaises(M.IdentityError): M.resume_gap_control(cfg, questions)
            (control / 'states.jsonl').write_text(''.join(json.dumps({**s, 'final_answer': None}) + '\n' for s in states))
            old['source_sha256'][core] = '0' * 64
            M.write_json(root / 'manifest.json', old)
            with self.assertRaises(M.IdentityError): M.resume_gap_control(cfg, questions)

    def test_gpu_busy_message_keeps_actual_reading_and_idle_probe_does_not_load_models(self):
        reading = '0, NVIDIA A100, 81920 MiB, 0 MiB, 90 %'
        with patch.dict(M.os.environ, CUDA_VISIBLE_DEVICES='0'), patch.object(M.subprocess, 'run',
                return_value=SimpleNamespace(stdout=reading)):
            with self.assertRaisesRegex(M.GpuBusyError, '90 %'): M.probe_gpu(0)

    def test_handoff_waits_only_for_idle_reading_and_stops_if_any_compute_process_exists(self):
        with patch.object(M, 'probe_gpu', side_effect=[M.GpuBusyError('0 MiB, 90 %'), 'idle']), \
                patch.object(M.subprocess, 'run', return_value=SimpleNamespace(stdout='')), \
                patch.object(M.time, 'sleep') as sleep, patch('sys.stdout', new_callable=io.StringIO):
            self.assertEqual(M.wait_for_gpu_release(0), 'idle'); sleep.assert_called_once()
        with patch.object(M, 'probe_gpu', side_effect=M.GpuBusyError('busy')), \
                patch.object(M.subprocess, 'run', return_value=SimpleNamespace(stdout='12345')), \
                patch.object(M.time, 'sleep') as sleep:
            with self.assertRaisesRegex(M.GpuBusyError, '12345'): M.wait_for_gpu_release(0)
            sleep.assert_not_called()
        with patch.object(M, 'probe_gpu', side_effect=M.GpuBusyError('busy')), \
                patch.object(M.subprocess, 'run', return_value=SimpleNamespace(stdout='')), \
                patch.object(M.time, 'sleep') as sleep:
            with self.assertRaises(M.GpuBusyError): M.wait_for_gpu_release(0, timeout=0)
            sleep.assert_not_called()

    def test_full_variants_keep_all_question_ids_and_partition_without_overlap(self):
        # 已发布题号可能不连续；分卡按文件位置，不重写官方ID。
        questions = tuple(M.task.Question(f'fixture:idx:{i + i // 72}:view:{v}', 'fixture text', 'en')
                          for i in range(721) for v in M.task.VARIANTS)
        for variants in [['original'], ['original', 'shuffle_1']]:
            expected = M.baseline_questions(questions, variants, 721 * len(variants))
            shards = [M.question_shard(expected, i, 2) for i in range(2)]
            sets = [{q.question_id for q in shard} for shard in shards]
            self.assertFalse(sets[0] & sets[1])
            self.assertEqual(sets[0] | sets[1], {q.question_id for q in expected})
            self.assertEqual(len(expected), 721 * len(variants))
            if variants == ['original']:
                self.assertEqual([len(s) for s in shards], [361, 360])
        with self.assertRaises(M.IdentityError):
            M.baseline_questions(questions[3:], ['original'], 721)
        with self.assertRaises(M.IdentityError):
            M.baseline_questions(tuple(reversed(questions)), ['original'], 721)

    def test_full_run_keeps_smoke_scientific_parameters(self):
        cfg = tomllib.loads((M.ROOT / 'experiments/03_benchmark/tempomed/original.toml').read_text())
        M.check_baseline_config(cfg)
        for section, key, value in [('loop', 'max_turns', 2), ('loop', 'query_mode', 'full_gap_v1'),
                                    ('generation', 'setr_max_new_tokens', 2048),
                                    ('generation', 'role_limits', {'judge': {'input_limit': 32768, 'context_limit': 36864}}),
                                    ('retrieval', 'top_k', 10), ('runtime', 'training', True)]:
            changed = {**cfg, section: {**cfg[section], key: value}}
            with self.assertRaises(ValueError): M.check_baseline_config(changed)

    def test_combining_gpu_outputs_keeps_order_and_does_not_drop_bad_answers(self):
        expected = self.questions[:4]
        rows = [{'question_id': q.question_id, 'answer': None} for q in expected]
        self.assertEqual(M.merge_predictions(expected, [rows[::2], rows[1::2]]), rows)
        for parts in [[rows[:2]], [rows, rows[:1]], [rows, [{'question_id': 'extra'}]]]:
            with self.assertRaises(M.IdentityError): M.merge_predictions(expected, parts)

    def mock_worker(self, fail_on_second=False, source_warning=False, sample_error_on_second=False,
                    comparison=False):
        """执行真实worker控制流，但加载器、模型和CUDA全部替换为CPU假对象。"""
        questions = tuple(M.task.Question(f'fixture:idx:{i}:view:{v}', 'fixture text', 'en')
                          for i in range(721) for v in M.task.VARIANTS)
        selected = M.gap_comparison_questions(questions) if comparison else M.baseline_questions(questions, ['original'], 721)
        corpus = {str(i): SimpleNamespace(candidate=SimpleNamespace(source=SimpleNamespace(
            document_id=str(i % 557)))) for i in range(35906)}
        from medical_conflict_rag.retrieval import EncoderSpec
        spec = EncoderSpec('bge_m3', 'fixture', '0' * 64, 1024, 8192, 'bfloat16', False)
        cfg = 'experiments/03_benchmark/tempomed/' + ('gap_query.toml' if comparison else 'original.toml')
        with tempfile.TemporaryDirectory(dir=M.ROOT / 'artifacts/runs/03_benchmark/tempomed') as directory:
            root = Path(directory)
            M.write_json(root / 'manifest.json', {'source_sha256': {}, 'index_files': {},
                'question_ids': [q.question_id for q in selected],
                'shards': {'0': [q.question_id for q in M.question_shard(selected, 0, 2)]}})
            visited = []
            def pipeline(qid, text, *args, **kwargs):
                if comparison: self.assertEqual(args[0].query_mode, 'full_gap_v1')
                visited.append(qid)
                if fail_on_second and len(visited) == 2:
                    raise RuntimeError('critical CPU fixture')
                if sample_error_on_second and len(visited) == 2:
                    raise KeyError('ordinary sample CPU fixture')
                invalid = source_warning and len(visited) == 1
                if invalid:
                    kwargs['trace_sink']({'extracted_evidence': None, 'stop_reason': 'invalid_judge_output',
                        'source_mapping_warnings': [{'type': 'formatting_only_not_source_evidence'}]})
                return SimpleNamespace(stop_reason='invalid_judge_output' if invalid else 'sufficient',
                    final_answer=None if invalid else {'answer': 'A', 'citation_ids': []},
                    memory=SimpleNamespace(view=lambda: []), history=SimpleNamespace(ids=[]), traces=[],
                    working=SimpleNamespace(candidate_ids=[]), snapshot=lambda: {'question_id': qid})
            with ExitStack() as stack:
                stack.enter_context(patch.object(M.shared, 'require_gpu_approval'))
                stack.enter_context(patch.object(M, 'probe_gpu', return_value='CPU fixture'))
                stack.enter_context(patch.object(M.task, 'verify_files', return_value={'schema': 'tempomed_mcq_v1', 'outputs': {}}))
                stack.enter_context(patch.object(M, 'load_inputs', return_value=(corpus, questions)))
                stack.enter_context(patch.object(M, 'verify_assets', return_value=(M.ROOT, M.ROOT,
                    {'distribution_metadata_differences': []}, [])))
                stack.enter_context(patch.object(M.BgeM3Encoder, 'from_local', return_value=SimpleNamespace(spec=spec)))
                stack.enter_context(patch.object(M.DenseIndex, 'load', return_value=object()))
                stack.enter_context(patch.object(M, 'DenseRetriever'))
                stack.enter_context(patch.object(M.TransformersChatBackend, 'from_local'))
                stack.enter_context(patch.object(M.task, 'McqRoles', return_value=SimpleNamespace(answer_system_prompt='fixture')))
                stack.enter_context(patch.object(M, 'ModelPorts'))
                stack.enter_context(patch.object(M, 'run_pipeline', side_effect=pipeline))
                scorer = stack.enter_context(patch.object(M.task, 'score_rows', side_effect=AssertionError('worker must not score')))
                stack.enter_context(patch.dict(sys.modules, {
                    'torch': SimpleNamespace(__version__='CPU fixture', version=SimpleNamespace(cuda=None),
                        cuda=SimpleNamespace(get_device_name=lambda _: 'CPU fixture')),
                    'transformers': SimpleNamespace(__version__='CPU fixture')}))
                with stack.enter_context(patch('sys.stdout', new_callable=io.StringIO)):
                    def run_worker():
                        return M.run(cfg, str(root.relative_to(M.ROOT)),
                            None if comparison else 0, 'full_gap_v1' if comparison else None)
                    if fail_on_second:
                        with self.assertRaisesRegex(RuntimeError, 'critical CPU fixture'):
                            run_worker()
                    else:
                        run_worker()
                scorer.assert_not_called()
            output = root / ('full_gap_v1' if comparison else 'gpu0')
            status = json.loads((output / 'status.json').read_text())
            states = [json.loads(s) for s in (output / 'states.jsonl').read_text().splitlines()]
            predictions = M.read_rows(output / 'predictions.jsonl')
            self.assertFalse(list(output.glob('*_state.json')))
            self.assertFalse((output / 'result.json').exists())
            self.assertFalse((output / 'metrics.json').exists())
            self.assertEqual([s['question_id'] for s in states], [p['question_id'] for p in predictions])
            if source_warning:
                self.assertIsNone(predictions[0]['answer'])
                self.assertIn('formatting_only_extracted_span', predictions[0]['needs_review'])
                self.assertEqual(predictions[0]['stop_reason'], 'invalid_judge_output')
                self.assertTrue(predictions[0]['source_mapping_warnings'])
                self.assertTrue(all('source_mapping_warnings' not in row for row in predictions[1:]))
            if sample_error_on_second:
                self.assertEqual(predictions[1]['stop_reason'], 'sample_processing_error')
                self.assertIsNone(predictions[1]['answer'])
                self.assertIsNone(predictions[1]['final_evidence'])
                self.assertEqual(predictions[1]['sample_error']['type'], 'KeyError')
                self.assertEqual(predictions[2]['answer']['answer'], 'A')
            return status, visited, len(states), (root / 'STOP').exists()

    def test_gap_worker_uses_explicit_mode_keeps_ordinary_failures_and_never_scores(self):
        status, visited, count, stopped = self.mock_worker(sample_error_on_second=True, comparison=True)
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(count, 10); self.assertEqual(len(visited), 10)
        self.assertFalse(stopped)

    def test_real_worker_control_flow_keeps_states_together_and_never_scores(self):
        status, visited, count, stopped = self.mock_worker()
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(count, 361)
        self.assertEqual(len(set(visited)), 361)
        self.assertFalse(stopped)

    def test_critical_worker_error_stops_without_retry_and_keeps_completed_rows(self):
        status, visited, count, stopped = self.mock_worker(fail_on_second=True)
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(len(visited), 2)
        self.assertEqual(count, 1)
        self.assertTrue(stopped)

    def test_formatting_warning_and_bad_judge_keep_question_and_continue_without_repair(self):
        status, visited, count, stopped = self.mock_worker(source_warning=True)
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(count, 361)
        self.assertFalse(stopped)

    def test_ordinary_sample_failure_is_recorded_then_worker_processes_remaining_questions(self):
        status, visited, count, stopped = self.mock_worker(sample_error_on_second=True)
        self.assertEqual(status['state'], 'completed')
        self.assertEqual(count, 361)
        self.assertFalse(stopped)

    def test_resume_keeps_bad_answers_and_checks_states_and_core_source_identity(self):
        cfg = tomllib.loads((M.ROOT / 'experiments/03_benchmark/tempomed/original.toml').read_text())
        questions = self.questions[:2]
        with tempfile.TemporaryDirectory(dir=M.ROOT / 'artifacts/runs/03_benchmark/tempomed') as directory:
            root = Path(directory)
            cfg = {**cfg, 'resume_from': str(root.relative_to(M.ROOT))}
            core = 'src/medical_conflict_rag/model_ports.py'
            local = tomllib.loads((M.ROOT / 'configs/local.toml').read_text())
            manifest = {'config': cfg, 'question_ids': [q.question_id for q in questions],
                'models': {k: local['models'][k] for k in ['bge_m3','setr_round3_epoch1','qwen3_4b_instruct_2507']},
                'index_files': {},
                'source_sha256': {core: M.fingerprint(M.ROOT / core)['sha256']},
                'data_manifest': M.fingerprint(M.ROOT / cfg['prepared_data'] / 'manifest.json')}
            M.write_json(root / 'status.json', {'state': 'failed'})
            M.write_json(root / 'manifest.json', manifest)
            for gpu, question in enumerate(questions):
                out = root / f'gpu{gpu}'; out.mkdir()
                row = {'question_id': question.question_id, 'question': question.question,
                    'answer': None if gpu else {'answer': 'A', 'citation_ids': []},
                    'stop_reason': 'invalid_judge_output' if gpu else 'sufficient',
                    'mode': 'real_model_benchmark_baseline'}
                state = {'question_id': row['question_id'], 'question': row['question'],
                         'final_answer': row['answer'], 'stop_reason': row['stop_reason']}
                M.task._write_rows(out / 'predictions.jsonl', [row])
                M.task._write_rows(out / 'states.jsonl', [state])
                (out / 'traces.jsonl').write_text('')
                (out / 'model_calls.jsonl').write_text('')
            rows, provenance = M.resume_predictions(cfg, questions)
            self.assertEqual(len(rows), 2)
            self.assertIsNone(rows[1]['answer'])
            self.assertEqual(len(provenance['files']), 9)
            changed = {**cfg, 'loop': {**cfg['loop'], 'max_turns': 2}}
            with self.assertRaises(M.IdentityError): M.resume_predictions(changed, questions)
            manifest['source_sha256'][core] = '0' * 64
            M.write_json(root / 'manifest.json', manifest)
            with self.assertRaises(M.IdentityError): M.resume_predictions(cfg, questions)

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
        trace = {'extracted_evidence': [{'candidate_id': 'c:1', 'evidence_id': 'e:1',
                    'start': 0, 'end': 4, 'text': 'Fact'}],
                 'judge_raw': {'text': 'original output'}, 'turn': 3}
        stream = io.StringIO()
        with patch.object(M.task, 'evidence_sources', side_effect=KeyError('passage_id')):
            with self.assertRaises(KeyError):
                M.save_trace(trace, {'c:1': SimpleNamespace(candidate=SimpleNamespace(text='Fact'))}, {}, stream)
        saved = json.loads(stream.getvalue())
        self.assertEqual(saved['judge_raw'], trace['judge_raw'])
        self.assertEqual(saved['extracted_evidence'], trace['extracted_evidence'])
        self.assertEqual(saved['source_mapping_error']['type'], 'KeyError')

    def test_formatting_only_trace_has_no_invented_source_and_keeps_bad_judge_status(self):
        text = '| C3:  | C4:  | C5: \n\n'
        evidence = {'candidate_id': 'c', 'evidence_id': 'e', 'text': text, 'start': 0, 'end': len(text)}
        trace = {'extracted_evidence': [evidence], 'stop_reason': 'invalid_judge_output',
                 'judge_raw': {'text': 'original unsupported category'}}
        corpus = {'c': SimpleNamespace(candidate=SimpleNamespace(text=text))}
        stream = io.StringIO()
        formatting = [{'start': 0, 'end': len(text), 'text': text}]
        with patch.object(M.task, 'evidence_sources', side_effect=M.FormattingOnlyEvidence(formatting)):
            M.save_trace(trace, corpus, {}, stream)
        saved = json.loads(stream.getvalue())
        self.assertEqual(saved['stop_reason'], 'invalid_judge_output')
        self.assertEqual(saved['extracted_evidence'], [evidence])
        mapped = saved['evidence_source_fragments'][0]
        self.assertEqual(mapped['source_mapping_status'], 'formatting_only_not_source_evidence')
        self.assertEqual(mapped['source_fragments'], [])
        self.assertEqual(mapped['formatting_fragments'], formatting)
        self.assertNotIn('source_mapping_error', saved)
        self.assertFalse(mapped['clinical_support_verified'])
        # 真实身份或来源损坏仍停止，不能把所有IdentityError当成格式提示吞掉。
        with patch.object(M.task, 'evidence_sources', side_effect=M.IdentityError('source changed')):
            with self.assertRaises(M.IdentityError): M.save_trace(trace, corpus, {}, io.StringIO())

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
