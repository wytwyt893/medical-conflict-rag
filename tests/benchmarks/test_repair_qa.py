"""完整补跑的题单、批准边界及三类任务两轮衔接；不联网或加载权重。"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('repair_qa_tests',
    ROOT / 'experiments/03_benchmark/common/repair_qa.py')
M = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(M)
from medical_conflict_rag.contracts import Candidate, IdentityError, RawOutput, RetrievalHit, SourceRef
from medical_conflict_rag.data import CorpusItem
from medical_conflict_rag.model_ports import ModelPorts
from medical_conflict_rag.pipeline import run_simulation


class RepairQaTests(unittest.TestCase):
    def rows(self):
        return [{'dataset': d, 'question_id': f'{d}:{i}', 'role': 'setr'}
                for d, n in M.COUNTS.items() for i in range(n)] + [
                    {'dataset': 'tempomed', 'question_id': f'answer:{i}', 'role': 'reasoner'}
                    for i in range(8)]

    def test_only32_pre_answer_failures_in_original_order(self):
        rows = self.rows(); frozen = deepcopy(rows)
        self.assertEqual(M.selected_requests(rows), rows[:32])
        self.assertEqual(rows, frozen)
        for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
            with self.assertRaises(IdentityError): M.selected_requests(bad)
        changed = deepcopy(rows); changed[0]['role'] = 'reasoner'
        with self.assertRaises(IdentityError): M.selected_requests(changed)

    def test_execution_requires_this_new_batch_before_wait_model_or_api(self):
        cfg, _ = M.load_config(ROOT / M.DEFAULT_CONFIG)
        self.assertEqual(cfg['max_retrieve_requests'], 32 * 4)
        pending = deepcopy(cfg)
        pending['runtime'].update(gpu_execution_approved=False, api_execution_approved=False)
        _, profile = M.load_config(ROOT / M.DEFAULT_CONFIG)
        with patch.object(M, 'load_config', return_value=(pending, profile)), \
             patch.object(M.repair, 'wait_empty') as wait, \
             patch.object(M.online, 'PartnerRetriever') as api, \
             patch.object(M.qa.baseline, 'verify_assets') as models:
            with self.assertRaisesRegex(ValueError, 'Explicit user approval'):
                M.execute(ROOT / M.DEFAULT_CONFIG, 0)
            wait.assert_not_called(); api.assert_not_called(); models.assert_not_called()

    def test_previous_permissions_are_reference_not_new_execution_approval(self):
        cfg, _ = M.load_config(ROOT / M.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / f'{i}.json' for i in range(2)]
            for i, path in enumerate(files):
                path.write_text(json.dumps({'approved': True, 'approved_query_ids': [f'q{i}'],
                    'license_review_status': 'deferred_by_user'}))
            setting = {'prior_approval_queries': {str(p): [f'q{i}'] for i, p in enumerate(files)},
                       'collection': 'fixture', 'import_log': 'fixture.jsonl'}
            questions = [SimpleNamespace(question_id=f'q{i}') for i in range(2)]
            with patch.object(M.repair, 'local', side_effect=Path), \
                 patch.object(M.online.client, 'require_operation') as operation, \
                 patch.object(M.online.client, 'require_completed_import'):
                approval = M.approval_template(cfg, setting, {}, questions)
                self.assertEqual(operation.call_count, 2)
                self.assertFalse(approval['approved'])
                self.assertEqual(approval['approved_query_ids'], ['q0', 'q1'])
                self.assertEqual(approval['max_retrieve_requests'], 8)
                self.assertEqual(approval['approved_operations'], ['retrieve'])
                self.assertEqual(approval['license_review_status'], 'deferred_by_user')
                setting['prior_approval_queries'][str(files[1])] = ['q2']
                with self.assertRaises(IdentityError): M.approval_template(cfg, setting, {}, questions)

    def test_generation_cap_prevents_an_extra_model_call(self):
        backend = M.BoundedRepairBackend()
        backend.before_generate = Mock(side_effect=IdentityError('cap'))
        with patch.object(M.repair.RepairChatBackend, 'generate') as generate:
            with self.assertRaises(IdentityError): backend.generate([], role='setr', config=None)
            generate.assert_not_called()

    def test_any_gpu_needs_two_strict_empty_checks(self):
        cfg, _ = M.load_config(ROOT / M.DEFAULT_CONFIG)
        def device(i, used):
            return {'uuid': f'gpu{i}', 'used': used, 'util': 0, 'pids': []}
        snapshots = [{0: device(0, 6), 1: device(1, 1)},
                     {0: device(0, 6), 1: device(1, 0)},
                     {0: device(0, 6), 1: device(1, 0)}]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(M.shared.shared.watch_gpu, 'read_snapshot', side_effect=snapshots) as read, \
             patch.object(M.time, 'sleep') as sleep:
            self.assertEqual(M.choose_gpu(cfg, Path(tmp)), 1)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(sleep.call_args_list, [unittest.mock.call(30), unittest.mock.call(30)])

    def run_fixture(self, dataset, error=None):
        frozen = tomllib.loads((ROOT / 'experiments/03_benchmark/tempomed/frozen_shuffle.toml').read_text())
        cfg, profile = M.load_config(ROOT / M.DEFAULT_CONFIG)
        candidates = [Candidate(f'c{i}', f'Original medical evidence {i}.',
            SourceRef(f'doc{i}', section_path=(f'Title {i}',))) for i in (1, 2)]
        corpus = {c.candidate_id: CorpusItem(c, c.text) for c in candidates}
        calls, queries = [], []
        def generate(messages, *, role, config):
            actual = M.repair.guarded_messages(messages, role)
            calls.append({'role': role, 'messages': actual, 'config': config})
            turn = sum(r['role'] == 'setr' for r in calls)
            if role == 'setr':
                if error is not None: raise error
                value = '### Final Selection: [1]'
            elif role == 'extractor': value = '{"evidence_global_ids":[1]}'
            elif role == 'judge':
                value = json.dumps({'sufficient': turn == 2, 'gap_items': [] if turn == 2 else [
                    {'category': 'attribute', 'target': 'treatment', 'slot': 'clinical_condition',
                     'description': 'Preserve the complete numeric threshold and patient condition.'}]})
            else:
                answer = {'tempomed': 'A', 'healthcontradict': 'yes', 'medevidence': 'higher'}[dataset]
                value = json.dumps({'answer': answer, 'explanation': 'Fixture only.', 'citation_ids': ['E1']})
            return RawOutput(value)
        backend = SimpleNamespace(generate=generate, model_weights_loaded=False, gpu_used=False)
        def retrieve(query, turn):
            queries.append(query)
            return (RetrievalHit(candidates[turn - 1], 1, .9),)
        retriever = SimpleNamespace(retrieve=retrieve)
        class CpuPorts(ModelPorts):
            simulation = True
            runtime = {'model_weights_loaded': False, 'gpu_used': False}
            def __init__(self, selector, roles):
                self.retriever, self.selector, self.roles = retriever, selector, roles
        ports, pipeline = M.assemble(dataset, frozen, retriever, backend, backend,
            {r: M.repair.budget_for(profile, dataset, r) for r in M.repair.ROLES},
            corpus, M.qa.TextCatalog(corpus), base_ports=CpuPorts)
        import run_gap_selection
        with patch.object(run_gap_selection.ADAPTER, 'run_pipeline', run_simulation):
            state = pipeline('fixture', 'Original medical question and options.',
                M.qa.LoopConfig(**frozen['loop']), ports)
        return state, calls, queries

    def test_three_answer_contracts_keep_full_gap_sources_and_citations(self):
        for dataset in M.repair.DATASETS:
            with self.subTest(dataset=dataset):
                state, calls, queries = self.run_fixture(dataset)
                self.assertEqual(state.stop_reason, 'sufficient')
                self.assertEqual(len(state.traces), 2)
                self.assertEqual([c['role'] for c in calls],
                    ['setr', 'extractor', 'judge', 'setr', 'extractor', 'judge', 'reasoner'])
                gap = 'Preserve the complete numeric threshold and patient condition.'
                self.assertIn(gap, queries[1])
                self.assertIn(gap, calls[3]['messages'][1]['content'])
                self.assertIn(gap, calls[4]['messages'][1]['content'])
                payload = json.loads(calls[6]['messages'][1]['content'])
                self.assertIn('SOURCE_METADATA', payload)
                self.assertEqual([e['candidate_id'] for e in payload['EVIDENCE']], ['c1', 'c2'])
                self.assertEqual([e['evidence_id'] for e in payload['EVIDENCE']], ['E1', 'E2'])
                self.assertEqual([e['selected_candidate_ids'] for e in payload['document_selection_history']],
                    [['c1'], ['c2']])
                self.assertEqual(state.final_answer['answer'],
                    {'tempomed': 'A', 'healthcontradict': 'yes', 'medevidence': 'higher'}[dataset])
                self.assertNotIn('torch', sys.modules)

    def test_format_failure_stays_invalid_but_critical_error_propagates(self):
        state, calls, queries = self.run_fixture('tempomed', M.repair.OutputFormatError('budget'))
        self.assertEqual(state.stop_reason, 'invalid_setr_output')
        self.assertIsNone(state.final_answer)
        self.assertEqual(len(calls), 1); self.assertEqual(len(queries), 1)
        for error in (IdentityError('changed ID'), OSError('connection reset'), RuntimeError('OOM')):
            with self.assertRaises(type(error)): self.run_fixture('tempomed', error)


if __name__ == '__main__': unittest.main()
