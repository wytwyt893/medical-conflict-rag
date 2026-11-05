"""Paper-formula edge cases; synthetic decisions only, no clinical labels."""
import importlib.util
from pathlib import Path
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "experiments/02_research/01_conflict_benchmark/conflict_metrics.py"
SPEC = importlib.util.spec_from_file_location("conflict_metrics", ENTRY)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ConflictMetricsTests(unittest.TestCase):
    pairs = [{"pair_id": "p:1", "current_id": "v1:current", "outdated_id": "v1:wrong"}]

    def test_correct_pair(self):
        r = MODULE.calculate(self.pairs, {"v1:current": True, "v1:wrong": False})
        self.assertEqual((r["ecda_adh"], r["ecda_rej"], r["ecda_all"], r["ikcr"]), (1, 1, 1, 0))

    def test_endorse_both_is_conflict(self):
        r = MODULE.calculate(self.pairs, {"v1:current": True, "v1:wrong": True})
        self.assertEqual((r["ecda_all"], r["ikcr"]), (0.5, 1))

    def test_reject_both_has_undefined_ikcr(self):
        r = MODULE.calculate(self.pairs, {"v1:current": False, "v1:wrong": False})
        self.assertIsNone(r["ikcr"])
        self.assertEqual(r["active_pairs"], 0)
        self.assertEqual(r["ecda_all"], 0.5)

    def test_missing_predictions_block_scores(self):
        r = MODULE.calculate(self.pairs, {"v1:current": True})
        self.assertFalse(r["scores_ready"])
        self.assertIsNone(r["ecda_all"])
        self.assertEqual(r["prediction_coverage"], 0.5)

    def test_integers_and_strings_are_not_boolean_predictions(self):
        for value in (1, 0, "Yes", "false", None):
            r = MODULE.calculate(self.pairs, {"v1:current": value, "v1:wrong": False})
            self.assertFalse(r["scores_ready"])

    def test_active_pair_denominator(self):
        pairs = self.pairs + [{"pair_id": "p:2", "current_id": "v1:c2", "outdated_id": "v1:w2"}]
        r = MODULE.calculate(pairs, {"v1:current": True, "v1:wrong": True, "v1:c2": False, "v1:w2": False})
        self.assertEqual(r["ikcr"], 1)
        self.assertEqual(r["both_rejected_pairs"], 1)

    def test_duplicate_pair_or_reused_scenario_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.calculate(self.pairs * 2, {})

    def test_extra_prediction_id_is_not_silently_ignored(self):
        with self.assertRaises(ValueError):
            MODULE.calculate(self.pairs, {"foreign": True})


if __name__ == "__main__":
    unittest.main()
