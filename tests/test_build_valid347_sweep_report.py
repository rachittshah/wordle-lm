import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import build_r0_valid347_sweep_report as sweep


def _entry(**overrides):
    value = {
        "solved": 341,
        "targets_evaluated": 347,
        "invalid_attempts_count": 0,
        "repeated_output_attempts_count": 0,
        "games_with_repeated_valid_guess_count": 0,
        "mean_turns_failures_as_7": 3.8,
        "p95_turns": 5,
        "distributions": {"top_raw_outputs": [], "status_counts": {}},
    }
    value.update(overrides)
    return value


class TestPromotionGate(unittest.TestCase):
    def test_exact_boundary_passes(self):
        self.assertTrue(sweep.gate_check(_entry())["gate_passed"])

    def test_each_repetition_gate_fails(self):
        for field in (
            "repeated_output_attempts_count",
            "games_with_repeated_valid_guess_count",
        ):
            with self.subTest(field=field):
                self.assertFalse(sweep.gate_check(_entry(**{field: 1}))["gate_passed"])

    def test_partial_solve_summary_is_truthful(self):
        summary = sweep.summarize_failure_modes(_entry(solved=3))
        self.assertIn("Only 3/347", summary["note"])
        self.assertNotIn("All games were unsolved", summary["note"])

    def test_zero_solve_summary_is_truthful(self):
        summary = sweep.summarize_failure_modes(_entry(solved=0))
        self.assertIn("All games were unsolved", summary["note"])


if __name__ == "__main__":
    unittest.main()
