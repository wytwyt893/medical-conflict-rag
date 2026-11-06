"""GPU approval cannot be inherited from old broad permission or another batch."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[2] / "experiments/01_baseline/04_pipeline_qa/run_smoke.py"
spec = importlib.util.spec_from_file_location("smoke_authorization", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GpuAuthorizationTests(unittest.TestCase):
    def test_old_broad_permission_does_not_authorize_a_new_run(self):
        with self.assertRaises(ValueError):
            module.require_gpu_approval({"gpu_execution_approved": True,
                "authorization_scope": "routine_tests_within_agreed_research_plan"}, "new_run", "new_config")

    def test_approval_is_specific_to_one_run_and_config(self):
        runtime = {"gpu_execution_approved": True, "authorization_scope": "per_run_explicit_approval_required",
                   "approved_run": "run_a", "approved_config": "config_a"}
        module.require_gpu_approval(runtime, "run_a", "config_a")
        for run_id, config in [("run_b", "config_a"), ("run_a", "config_b")]:
            with self.assertRaises(ValueError):module.require_gpu_approval(runtime, run_id, config)

    def test_cleared_permission_stops_before_any_gpu_query(self):
        with self.assertRaises(ValueError):
            module.require_gpu_approval({"gpu_execution_approved": False,
                "authorization_scope": "per_run_explicit_approval_required", "approved_run": "", "approved_config": ""},
                "run_a", "config_a")


if __name__ == "__main__": unittest.main()
