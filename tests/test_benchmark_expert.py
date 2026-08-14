import json
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SCRIPT = REPO_ROOT / 'scripts' / 'benchmark_expert.py'


class TestBenchmarkExpertReportSchema(unittest.TestCase):
    def setUp(self):
        self.fixtures = REPO_ROOT / 'tests' / 'fixtures'

    def _run_benchmark(self, tmpdir):
        cache_path = Path(tmpdir) / 'matrix.json'
        output_path = Path(tmpdir) / 'report.json'
        result = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--solutions', str(self.fixtures / 'solutions.txt'),
                '--guesses', str(self.fixtures / 'allowed_guesses.txt'),
                '--cache', str(cache_path),
                '--output', str(output_path),
            ],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        with open(output_path) as f:
            report = json.load(f)
        return report, cache_path

    def test_report_schema_and_json_native_types(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report, _ = self._run_benchmark(tmpdir)

        for key in (
            'timestamp', 'environment', 'policy', 'lexicon_manifest',
            'matrix', 'timing', 'first_guess', 'metrics', 'failures',
        ):
            self.assertIn(key, report)

        self.assertIn('python_version', report['environment'])
        self.assertIn('numpy_version', report['environment'])
        self.assertIn('platform', report['environment'])

        self.assertIn('objective', report['policy'])
        self.assertIsInstance(report['policy']['objective'], str)

        self.assertIn('lexicon_hash', report['matrix'])
        self.assertIn('num_guesses', report['matrix'])
        self.assertIn('num_solutions', report['matrix'])
        self.assertTrue(report['matrix']['built_fresh'])
        self.assertFalse(report['matrix']['loaded_from_cache'])

        self.assertIn('matrix_build_or_load_seconds', report['timing'])
        self.assertIn('gameplay_seconds', report['timing'])
        self.assertIsInstance(report['timing']['matrix_build_or_load_seconds'], float)
        self.assertIsInstance(report['timing']['gameplay_seconds'], float)

        self.assertIn('solve_rate', report['metrics'])
        self.assertIsInstance(report['first_guess'], str)
        self.assertIsInstance(report['failures'], list)

        # Full round-trip through json must succeed with only native types.
        json.dumps(report)

    def test_worst_case_reflects_actual_achieved_not_configured_max_turns(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report, _ = self._run_benchmark(tmpdir)

        self.assertIn('worst_case', report)
        self.assertIn('configured_max_turns', report['worst_case'])
        self.assertIn('actual_max_attempts_achieved', report['worst_case'])
        self.assertIn('paths', report['worst_case'])

        self.assertLessEqual(
            report['worst_case']['actual_max_attempts_achieved'],
            report['worst_case']['configured_max_turns'],
        )

        for path in report['worst_case']['paths']:
            self.assertEqual(path['num_turns'], report['worst_case']['actual_max_attempts_achieved'])

        # Backward-compatible alias must match the corrected worst_case paths.
        self.assertEqual(report['max_turns_paths'], report['worst_case']['paths'])

    def test_second_run_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report1, cache_path = self._run_benchmark(tmpdir)
            self.assertTrue(cache_path.exists())

            output_path2 = Path(tmpdir) / 'report2.json'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(self.fixtures / 'solutions.txt'),
                    '--guesses', str(self.fixtures / 'allowed_guesses.txt'),
                    '--cache', str(cache_path),
                    '--output', str(output_path2),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path2) as f:
                report2 = json.load(f)

            self.assertFalse(report2['matrix']['built_fresh'])
            self.assertTrue(report2['matrix']['loaded_from_cache'])
            self.assertEqual(
                report1['matrix']['lexicon_hash'], report2['matrix']['lexicon_hash']
            )


if __name__ == '__main__':
    unittest.main()
