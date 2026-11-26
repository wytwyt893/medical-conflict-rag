"""CPU-only resource guards and complete deterministic dual-run accounting."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import os
import subprocess
import tempfile
import unittest

D = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_dual_v1.run_full')


def fixture():
    ids = ['synthetic_question_' + str(i) for i in range(721)]
    return dict(schema='tree_route_a_dual_full_v1', scope='full', question_count=721,
        question_ids=ids, shards=D.shards(ids), physical_gpus=[0, 1], gpu_count=2,
        qa_batch_size=1, seed_top_k=20, max_pool=128, final_top_k=20, max_turns=4,
        judge_lora=None, label_hard_filter=False, smoke_predictions_reused=False,
        new_corpus_embeddings=0, api_calls=0, training=False, automatic_retry=False,
        automatic_next_stage=False, hard_limit_seconds=129600, per_operation_seconds=300,
        worker_budgets={g:D.budget(len(q)) for g,q in D.shards(ids).items()}, **D.budget(721))


class TreeDualFullTests(unittest.TestCase):
    def test_strided_shards_cover_721_once_in_original_order(self):
        ids = fixture()['question_ids']; parts = D.shards(ids)
        self.assertEqual([len(parts[str(g)]) for g in [0, 1]], [361, 360])
        merged = D.merge_rows(ids, [[dict(question_id=q, answer=None) for q in parts[str(g)]] for g in [0, 1]])
        self.assertEqual([x['question_id'] for x in merged], ids)
        self.assertTrue(all(x['answer'] is None for x in merged))  # Invalid rows are retained.

    def test_merge_rejects_missing_duplicate_foreign_or_repeated_expected_id(self):
        cases = [(['a','b'],[[dict(question_id='a')]]),
                 (['a'],[[dict(question_id='a')],[dict(question_id='a')]]),
                 (['a'],[[dict(question_id='foreign')]]),
                 (['a','a'],[[dict(question_id='a')]])]
        for ids, parts in cases:
            with self.subTest(ids=ids, parts=parts), self.assertRaises(ValueError):
                D.merge_rows(ids, parts)

    def test_shards_reject_partial_scope_or_duplicate_ids(self):
        for ids in [['a'] * 721, [str(i) for i in range(720)]]:
            with self.assertRaises(ValueError): D.shards(ids)

    def test_per_worker_budgets_sum_to_the_exact_whole_batch(self):
        one, two = D.budget(361), D.budget(360)
        self.assertEqual(D.budget(721), {k:one[k]+two[k] for k in one})
        self.assertEqual(D.budget(721), dict(maximum_retrieval_calls=2884,
            maximum_generation_calls=9373, maximum_rerank_pairs=369152))

    def test_budget_rejects_before_the_next_backend_invocation(self):
        counter = D.CallBudget(dict(generation=2, pairs=4)); backend = Mock()
        for _ in range(2): counter.take('generation'); backend()
        with self.assertRaises(RuntimeError): counter.take('generation'); backend()
        self.assertEqual(backend.call_count, 2)
        counter.take('pairs', 3)
        with self.assertRaises(RuntimeError): counter.take('pairs', 2)
        self.assertEqual(counter.used['pairs'], 3)
        for kind, n in [('unknown',1),('pairs',0),('pairs',True)]:
            with self.assertRaises(RuntimeError): counter.take(kind,n)

    def test_unapproved_full_stops_before_gpu_probe_spawn_or_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'manifest.json').write_text(json.dumps(fixture()))
            (root/'gpu_approval.json').write_text(json.dumps(dict(approved=False, closed=False)))
            with patch('scripts.watch_gpu.wait_for_idle') as probe, patch.object(D.subprocess,'Popen') as spawn:
                with self.assertRaises(PermissionError): D.execute(root)
                probe.assert_not_called(); spawn.assert_not_called()
            self.assertFalse((root/'gpu_run_01').exists())

    def test_unapproved_worker_stops_before_context_probe_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'manifest.json').write_text(json.dumps(fixture()))
            (root/'gpu_approval.json').write_text(json.dumps(dict(approved=False,closed=False)))
            with patch.object(D,'worker_context') as ctx:
                with self.assertRaises(PermissionError): D.worker(root,0)
                ctx.assert_not_called()
            self.assertFalse((root/'gpu_run_01').exists())

    def test_method_data_budget_and_shard_tampering_fail_closed(self):
        changes = [dict(qa_batch_size=2), dict(judge_lora='synthetic_lora'), dict(label_hard_filter=True),
                   dict(smoke_predictions_reused=True), dict(max_pool=129), dict(physical_gpus=[1,0]),
                   dict(hard_limit_seconds=129601), dict(maximum_generation_calls=9374),
                   dict(shards={'0':fixture()['question_ids'], '1':[]}), dict(api_calls=1)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'gpu_approval.json').write_text('{}')
            for change in changes:
                with self.subTest(change=change):
                    (root/'manifest.json').write_text(json.dumps(dict(fixture(),**change)))
                    with self.assertRaises(ValueError): D.validate(root)

    def test_worker_direct_launch_cannot_borrow_parent_or_physical_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'gpu_run_01';out.mkdir();(root/'manifest.json').write_text('{}')
            launch=dict(parent_pid=os.getppid()+1000000,manifest=D.M.S.identity(root/'manifest.json'))
            (out/'launch.json').write_text(json.dumps(launch))
            with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='0'):
                with self.assertRaises(PermissionError): D.worker_context(root,{},0)
                with self.assertRaises(PermissionError): D.worker_context(root,{},1)

    def test_critical_child_failure_does_not_wait_for_other_worker_to_finish(self):
        children=[SimpleNamespace(poll=lambda:2),SimpleNamespace(poll=lambda:None)]
        progress=Mock(); sleeper=Mock()
        with self.assertRaises(RuntimeError): D.wait_children(children,deadline=999,progress=progress,sleeper=sleeper)
        sleeper.assert_not_called();progress.assert_not_called()

    def test_completed_children_report_progress_then_finish_without_sleep(self):
        progress=Mock(); sleeper=Mock()
        D.wait_children([SimpleNamespace(poll=lambda:0)]*2,deadline=999,progress=progress,sleeper=sleeper)
        progress.assert_called_once();sleeper.assert_not_called()

    def test_global_deadline_cannot_leave_workers_running_indefinitely(self):
        sleeper=Mock()
        with self.assertRaises(TimeoutError):
            D.wait_children([SimpleNamespace(poll=lambda:None)]*2,deadline=100,
                            progress=Mock(),sleeper=sleeper,clock=lambda:101)
        sleeper.assert_not_called()

    def test_stop_only_uses_registered_popen_handles_and_escalates_if_needed(self):
        running=Mock(); running.poll.return_value=None
        running.wait.side_effect=[subprocess.TimeoutExpired('synthetic_child',10),0]
        finished=Mock();finished.poll.return_value=0
        D.stop_children([running,finished])
        running.terminate.assert_called_once();running.kill.assert_called_once()
        finished.terminate.assert_not_called();finished.kill.assert_not_called()

    def test_gpu_and_timeout_identity_errors_are_not_ordinary_sample_errors(self):
        from medical_conflict_rag.contracts import IdentityError
        for error in [TimeoutError('synthetic timeout'),RuntimeError('synthetic OOM'),IdentityError('synthetic identity')]:
            self.assertNotIsInstance(error,D.M.R.ORDINARY_ERRORS)

    def test_question_wrapper_uses_frozen_loop_without_extra_model_input_fields(self):
        question=SimpleNamespace(question_id='synthetic_question',question='Synthetic original question')
        cfg=dict(loop=dict(strategy='A',candidate_limit=20,old_max=0,new_min=4,
            pool_order='old_first',novelty='retrieval_batch',max_turns=4,query_mode='full_gap_v1'))
        answer=dict(answer='Synthetic answer',citation_ids=[])
        result=SimpleNamespace(final_answer=answer,stop_reason='sufficient',traces=[{}],
            memory=SimpleNamespace(view=lambda:[]))
        ports=object();sink=Mock()
        with patch.object(D.M.R.gap.ADAPTER,'run_gap_pipeline',return_value=result) as loop:
            row=D.question_row(question,cfg,ports,sink)
            args,kwargs=loop.call_args
            self.assertEqual(args[:2],(question.question_id,question.question))
            self.assertEqual(args[2].query_mode,'full_gap_v1')
            self.assertIs(args[3],ports);self.assertEqual(kwargs,dict(trace_sink=sink))
        self.assertEqual(row['answer'],answer);self.assertEqual(row['turns'],1)

    def test_question_wrapper_retains_invalid_question_identity(self):
        question=SimpleNamespace(question_id='synthetic_question',question='Synthetic question')
        cfg=dict(loop=dict(strategy='A',candidate_limit=20,old_max=0,new_min=4,
            pool_order='old_first',novelty='retrieval_batch',max_turns=4,query_mode='full_gap_v1'))
        with patch.object(D.M.R.gap.ADAPTER,'run_gap_pipeline',side_effect=ValueError('synthetic format error')):
            row=D.question_row(question,cfg,object(),Mock())
        self.assertEqual(row['question_id'],question.question_id)
        self.assertIsNone(row['answer']);self.assertEqual(row['error']['type'],'ValueError')

    def test_question_wrapper_propagates_critical_errors_without_new_attempt(self):
        question=SimpleNamespace(question_id='synthetic_question',question='Synthetic question')
        cfg=dict(loop=dict(strategy='A',candidate_limit=20,old_max=0,new_min=4,
            pool_order='old_first',novelty='retrieval_batch',max_turns=4,query_mode='full_gap_v1'))
        with patch.object(D.M.R.gap.ADAPTER,'run_gap_pipeline',side_effect=TimeoutError('synthetic timeout')) as loop:
            with self.assertRaises(TimeoutError): D.question_row(question,cfg,object(),Mock())
            loop.assert_called_once()


if __name__ == '__main__': unittest.main()
