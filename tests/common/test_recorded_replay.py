"""A cached replay must reject changed inputs rather than hide the difference."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[2] / "experiments/01_baseline/04_pipeline_qa/replay_smoke_cpu.py"
SPEC = importlib.util.spec_from_file_location("recorded_replay", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from medical_conflict_rag.contracts import IdentityError


class RecordedReplayTests(unittest.TestCase):
    def test_changed_query_stops_replay(self):
        ports = MODULE.RecordedPorts("Q", [{"retrieval_query": "original", "turn": 1, "retrieval_hits": []}])
        with self.assertRaises(IdentityError):ports.retrieve("changed", 1)

    def test_unknown_turn_is_not_filled_with_last_output(self):
        ports = MODULE.RecordedPorts("Q", [])
        with self.assertRaises(IdentityError):ports.retrieve("Q", 1)

    def test_absent_model_stage_is_not_synthesized(self):
        ports = MODULE.RecordedPorts("Q", [{"retrieval_query": "Q", "turn": 1, "retrieval_hits": []}])
        ports.retrieve("Q", 1)
        with self.assertRaises(IdentityError):ports.raw("reasoner_raw")


if __name__ == "__main__":
    unittest.main()
