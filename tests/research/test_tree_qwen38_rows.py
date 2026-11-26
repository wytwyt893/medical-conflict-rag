"""CPU guards for preserving all T2 positions and reusing only completed results."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/02_research/07_treerag_reproduction/qwen38_local'
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('tree27_remaining_rows_test', HERE / 'run_rows.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def plan():
    ids = [f'synthetic_unit_{i:03}' for i in range(106)]
    return dict(schema='tree_qwen38_remaining_rows_v1', total_rows=106, calls=102,
        reused_rows=4, units_per_call=1, batch_size=1, thinking=False, lora=None,
        dtype='bfloat16', attention='sdpa', decoding='greedy', input_limit=8192,
        context_limit=10240, max_new_tokens=512, total_output_tokens=52224,
        hard_limit_seconds=3600, per_call_seconds=180, api_calls=0, embedding_calls=0,
        qa_pipeline=False, model_repo='Qwen/Qwen3.8-27B', model_revision='synthetic',
        all_unit_ids=ids, unit_ids=ids[4:], reused_unit_ids=ids[:4])


class RemainingRowsTests(unittest.TestCase):
    def test_other_experiment_run_smoke_module_cannot_replace_the_tree_runner(self):
        code = ('import sys,types,importlib.util; from pathlib import Path; '
            "sys.modules['run_smoke']=types.ModuleType('run_smoke'); "
            f"spec=importlib.util.spec_from_file_location('synthetic_import_test', {str(HERE / 'run_rows.py')!r}); "
            'm=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); '
            f'assert Path(m.S.__file__).resolve()==Path({str(HERE / "run_smoke.py")!r})')
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_source_positions_preserved_without_semantic_deduplication(self):
        p = plan()
        units = [dict(unit_id=uid, kind='table_recommendation', extraction_status='supported',
                      equivalence_id='same_synthetic_text_at_different_positions') for uid in p['all_unit_ids']]
        remaining = M.split_units(units, p['reused_unit_ids'])
        self.assertEqual([u['unit_id'] for u in remaining], p['unit_ids'])
        self.assertEqual(len(remaining), 102)

    def test_missing_duplicate_or_foreign_reused_identity_is_not_silently_fixed(self):
        p = plan()
        units = [dict(unit_id=uid, kind='table_recommendation', extraction_status='supported') for uid in p['all_unit_ids']]
        bad = copy.deepcopy(units); bad[-1]['unit_id'] = bad[0]['unit_id']
        for rows, ids in [(units[:-1], p['reused_unit_ids']), (bad, p['reused_unit_ids']),
                          (units, ['foreign'] + p['reused_unit_ids'][1:])]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                M.split_units(rows, ids)

    def test_scope_rejects_expansion_changed_budget_or_reused_calls(self):
        p = plan(); M.validate_plan(p)
        for key, value in [('calls', 106), ('max_new_tokens', 1024), ('thinking', True),
                           ('qa_pipeline', True), ('hard_limit_seconds', 7200), ('batch_size', 2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                M.validate_plan(dict(p, **{key: value}))
        bad = copy.deepcopy(p); bad['unit_ids'][0] = bad['reused_unit_ids'][0]
        with self.assertRaises(ValueError): M.validate_plan(bad)

    def test_unapproved_execution_does_not_probe_gpu_or_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); receipt = run / 'receipt.json'
            receipt.write_text(json.dumps(dict(status='full_cpu_verified', repo='Qwen/Qwen3.8-27B', revision='synthetic')))
            p = dict(plan(), asset_receipt=str(receipt)); (run / 'manifest.json').write_text(json.dumps(p))
            (run / 'gpu_approval.json').write_text(json.dumps(dict(approved=False)))
            with patch.object(M.C, 'reserve_idle') as reserve, patch.object(M.S.TreeQwen38Backend, 'from_approved') as load:
                with self.assertRaises(ValueError): M.execute(run)
                reserve.assert_not_called(); load.assert_not_called()
                self.assertFalse((run / 'gpu_run_01').exists())

    def test_four_call_approval_cannot_authorize_102_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp); receipt = run / 'receipt.json'
            receipt.write_text(json.dumps(dict(status='full_cpu_verified', repo='Qwen/Qwen3.8-27B', revision='synthetic')))
            (run / 'manifest.json').write_text(json.dumps(dict(plan(), asset_receipt=str(receipt))))
            old = dict(schema='tree_qwen38_gpu_smoke_v1', approved=True, closed=False,
                manifest=M.S.identity(run / 'manifest.json'), model_repo='Qwen/Qwen3.8-27B',
                model_revision='synthetic', thinking=False, lora=None, call_limit=4,
                whole_batch_seconds=1200, per_call_seconds=180)
            (run / 'gpu_approval.json').write_text(json.dumps(old))
            with patch.object(M.C, 'reserve_idle') as reserve, patch.object(M.S.TreeQwen38Backend, 'from_approved') as load:
                with self.assertRaisesRegex(ValueError, '102-call'): M.execute(run)
                reserve.assert_not_called(); load.assert_not_called()

    def test_unsupported_medical_label_is_preserved_as_rejected(self):
        payload = dict(observed_conditions=[dict(field='clinical_severity', value='severe_or_critical', ref='C1')])
        validation = dict(accepted_by_source_gate=False, errors=[dict(category='evidence', code='unsupported_label')])
        with patch.object(M.R, 'parse', return_value=(payload, validation)):
            r = M.classify(SimpleNamespace(finish_reason='stop'), dict(unit_id='synthetic', unit={}, spans={}))
        self.assertEqual(r['payload'], payload)
        self.assertEqual(r['validation'], validation)
        self.assertFalse(r['accepted_by_source_gate'])
        self.assertEqual(r['status'], 'rejected')
        self.assertIsNone(r['medical_accuracy'])
        self.assertIs(r['human_verified'], False)

    def test_truncation_cannot_be_accepted_even_if_json_looks_complete(self):
        with patch.object(M.R, 'parse', return_value=({}, dict(accepted_by_source_gate=True, errors=[]))):
            r = M.classify(SimpleNamespace(finish_reason='length'), dict(unit_id='synthetic', unit={}, spans={}))
        self.assertEqual(r['status'], 'truncated')
        self.assertFalse(r['accepted_by_source_gate'])

    def test_invalid_json_keeps_the_unit_and_failure_reason(self):
        with patch.object(M.R, 'parse', side_effect=ValueError('synthetic broken JSON')):
            r = M.classify(SimpleNamespace(finish_reason='stop'), dict(unit_id='synthetic', unit={}, spans={}))
        self.assertEqual(r['unit_id'], 'synthetic')
        self.assertIsNone(r['payload'])
        self.assertEqual(r['validation']['errors'][0]['detail'], 'synthetic broken JSON')

    def test_failure_ledger_keeps_pending_reused_and_rejected_rows_separate(self):
        p = plan(); reused = [dict(unit_id=uid, human_verified=False) for uid in p['reused_unit_ids']]
        new = [dict(unit_id=p['unit_ids'][0], status='rejected', accepted_by_source_gate=False)]
        result = M.ledger(p, new, reused)
        self.assertEqual([r['unit_id'] for r in result], p['all_unit_ids'])
        self.assertEqual(sum(r['status'] == 'not_executed' for r in result), 101)
        self.assertEqual(sum(r['status'] == 'reused_source_gate_passed' for r in result), 4)
        self.assertEqual(sum(r['status'] == 'rejected' for r in result), 1)
        self.assertTrue(all(r.get('human_verified') is not True for r in result))

    def test_duplicate_or_foreign_generated_id_cannot_be_merged(self):
        p = plan(); reused = [dict(unit_id=uid) for uid in p['reused_unit_ids']]
        for new in [[dict(unit_id=p['unit_ids'][0])] * 2, [dict(unit_id='foreign')]]:
            with self.assertRaises(ValueError): M.ledger(p, new, reused)

    def run_synthetic_batch(self, run, *, timeout_at=None):
        """Exercise the loop and ledger with no tensors, GPU probe, or real generation."""
        p = plan(); p['asset_receipt'] = str(run / 'unused_synthetic_receipt.json')
        (run / 'manifest.json').write_text(json.dumps(p))
        approval = dict(approved=True, closed=False)
        jobs = [dict(job_id=uid, unit_id=uid, messages=[]) for uid in p['unit_ids']]
        sources = {uid: dict(unit_id=uid, unit={}, spans={}) for uid in p['unit_ids']}
        reused_path = run / 'synthetic_reuse'
        (reused_path / 'gpu_run_01').mkdir(parents=True)
        M.write_rows(reused_path / 'gpu_run_01/per_unit_results.jsonl',
                     [dict(unit_id=uid, human_verified=False) for uid in p['reused_unit_ids']])
        attempted = []

        def load(*args, sink, **kwargs):
            def generate(*args, **kwargs):
                attempted.append(len(attempted) + 1)
                if len(attempted) == timeout_at:
                    sink(dict(raw=None, error_type='TimeoutError', elapsed_seconds=0.001))
                    raise TimeoutError('synthetic timeout, not a GPU experiment')
                finish = 'length' if len(attempted) == 1 else 'stop'
                sink(dict(raw=dict(text='synthetic only', finish_reason=finish),
                          output_tokens=1, elapsed_seconds=0.001))
                return SimpleNamespace(text='synthetic only', finish_reason=finish)
            return SimpleNamespace(model=object(), generate=generate)

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=Mock(), empty_cache=Mock()))
        lock = Mock()
        with patch.object(M, 'validate', return_value=(p, approval, jobs, sources)), \
             patch.object(M, 'REUSE', reused_path), \
             patch.object(M.C, 'reserve_idle', return_value=(0, lock, {'synthetic': True})), \
             patch.object(M.S.TreeQwen38Backend, 'from_approved', side_effect=load), \
             patch.object(M.R, 'parse', return_value=({}, dict(accepted_by_source_gate=True, errors=[]))), \
             patch.dict(sys.modules, {'torch': fake_torch}), \
             patch.dict(M.os.environ), patch.object(M.signal, 'alarm'), \
             patch.object(M.signal, 'signal'), redirect_stdout(io.StringIO()):
            if timeout_at:
                with self.assertRaises(TimeoutError): M.execute(run)
            else:
                M.execute(run)
        lock.close.assert_called_once()
        self.assertIs(approval['approved'], False)
        self.assertIs(approval['closed'], True)
        return attempted, M.S.rows(run / 'gpu_run_01/final_ledger_106.jsonl')

    def test_loop_runs_only_102_and_preserves_a_truncation_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempted, result = self.run_synthetic_batch(Path(tmp))
        self.assertEqual(len(attempted), 102)
        self.assertEqual(len(result), 106)
        self.assertEqual(sum(r['status'] == 'truncated' for r in result), 1)
        self.assertEqual(sum(r['status'] == 'source_gate_passed' for r in result), 101)
        self.assertEqual(sum(r['status'] == 'reused_source_gate_passed' for r in result), 4)

    def test_timeout_retains_attempted_failure_and_does_not_start_remaining_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempted, result = self.run_synthetic_batch(Path(tmp), timeout_at=3)
        self.assertEqual(len(attempted), 3)
        self.assertEqual(len(result), 106)
        self.assertEqual(sum(r['status'] == 'critical_error' for r in result), 1)
        self.assertEqual(sum(r['status'] == 'not_executed' for r in result), 99)
        self.assertEqual(sum(r['status'] == 'reused_source_gate_passed' for r in result), 4)


if __name__ == '__main__':
    unittest.main()
