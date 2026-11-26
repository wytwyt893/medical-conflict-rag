"""New QA entry must remain blocked before CUDA/weight access without exact approval."""
from importlib import import_module
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

M = import_module('experiments.02_research.07_treerag_reproduction.tree04_full_v1.pipeline')


def manifest():
    return dict(schema='tree_route_a_pipeline_v1', scope='smoke', question_count=5,
        question_ids=[f'synthetic_question_{i}' for i in range(5)], max_pool=128,
        seed_top_k=20, final_top_k=20, max_turns=4, judge_lora=None, label_hard_filter=False,
        maximum_retrieval_calls=20, maximum_generation_calls=65)


class PipelineGuardTests(unittest.TestCase):
    def test_expired_deadline_is_not_extended_by_resetting_the_alarm(self):
        self.assertEqual(M.remaining_seconds(100,now=89.4),10)
        for now in [99.5,100,101]:
            with self.assertRaises(TimeoutError):M.remaining_seconds(100,now=now)

    def test_unapproved_smoke_is_blocked_before_gpu_probe_or_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'manifest.json').write_text(json.dumps(manifest()))
            (run/'gpu_approval.json').write_text(json.dumps(dict(approved=False,closed=False)))
            with patch.object(M.C,'reserve_idle') as reserve:
                with self.assertRaises(PermissionError):M.execute(run)
                reserve.assert_not_called()
            self.assertFalse((run/'gpu_run_01').exists())

    def test_full_or_duplicate_question_scope_cannot_borrow_smoke_approval(self):
        for changed in [dict(manifest(),scope='full'),dict(manifest(),question_ids=['same']*5)]:
            with tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp);(run/'manifest.json').write_text(json.dumps(changed))
                (run/'gpu_approval.json').write_text(json.dumps(dict(approved=True,closed=False,scope='smoke')))
                with self.assertRaises(ValueError):M.validate(run,approved=True)


if __name__=='__main__':unittest.main()
