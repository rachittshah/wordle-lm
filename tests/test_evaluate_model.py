import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SCRIPT = REPO_ROOT / 'scripts' / 'evaluate_model.py'
MODEL_PATH = (
    Path.home() / '.cache' / 'huggingface' / 'hub'
    / 'models--LiquidAI--LFM2.5-350M-MLX-4bit' / 'snapshots'
    / '8188cd2d54e7a49544853ec017ae21c17f752fc5'
)


@unittest.skipUnless(MODEL_PATH.exists(), 'local MLX test model not present')
class TestEvaluateModelScript(unittest.TestCase):
    def setUp(self):
        self.fixtures = REPO_ROOT / 'tests' / 'fixtures'

    def _run(self, extra_args, tmp_output):
        return subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--solutions', str(self.fixtures / 'solutions.txt'),
                '--guesses', str(self.fixtures / 'allowed_guesses.txt'),
                '--model-path', str(MODEL_PATH),
                '--output', str(tmp_output),
                '--max-turns', '2',
                '--max-new-tokens', '4',
                # These schema-focused tests use the tiny fixture lexicon,
                # whose valid split (the new default) is empty; pin them to
                # the test split (pre-existing behavior) via the explicit
                # opt-in flag rather than testing split selection itself.
                '--split', 'test', '--allow-test-evaluation',
            ] + extra_args,
            capture_output=True, text=True,
        )

    def test_report_schema_with_manifest_skipped(self, tmp_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run(['--dataset-manifest', ''], output_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        for key in (
            'timestamp', 'environment', 'model', 'model_identity',
            'dataset_manifest', 'config', 'lexicon_manifest', 'targets',
            'timing', 'metrics', 'failures', 'worst_case', 'generation_trace',
        ):
            self.assertIn(key, report)

        self.assertIsNone(report['dataset_manifest'])

        identity = report['model_identity']
        self.assertIn('mlx_version', identity)
        self.assertIn('mlx_lm_version', identity)
        self.assertIn('architectures', identity)
        self.assertIn('model_type', identity)
        self.assertIn('quantization', identity)
        self.assertIn('config_sha256', identity)
        self.assertIn('weights_files', identity)
        self.assertGreater(len(identity['weights_files']), 0)

        self.assertIn('configured_max_turns', report['worst_case'])
        self.assertIn('actual_max_attempts_achieved', report['worst_case'])
        self.assertIn('paths', report['worst_case'])
        self.assertLessEqual(
            report['worst_case']['actual_max_attempts_achieved'],
            report['worst_case']['configured_max_turns'],
        )

        for entry in report['generation_trace']:
            self.assertIn('target', entry)
            self.assertIn('attempt_number', entry)
            self.assertIn('status', entry)
            self.assertIn('raw_output', entry)
            self.assertIn('stripped_output', entry)
            self.assertIn('elapsed_s', entry)
            self.assertIn('prompt_sha256', entry)

        # Full round-trip through json must succeed with only native types.
        json.dumps(report)

    def test_worst_case_paths_reflect_actual_not_configured_max_turns(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            # max_turns=6 configured, but max_new_tokens=1 guarantees every
            # attempt is malformed/invalid, so the game loop runs every turn
            # and the actual worst case should equal the number of turns
            # actually played, which is reported distinctly from max_turns.
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(self.fixtures / 'solutions.txt'),
                    '--guesses', str(self.fixtures / 'allowed_guesses.txt'),
                    '--model-path', str(MODEL_PATH),
                    '--output', str(output_path),
                    '--max-turns', '6',
                    '--max-new-tokens', '1',
                    '--dataset-manifest', '',
                    '--split', 'test', '--allow-test-evaluation',
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        self.assertEqual(report['worst_case']['configured_max_turns'], 6)
        self.assertEqual(
            report['worst_case']['actual_max_attempts_achieved'],
            max(p['num_turns'] for p in report['worst_case']['paths']),
        )
        self.assertEqual(report['worst_case']['paths'], report['worst_case_paths'])

    def test_dataset_manifest_validation_fails_closed_on_mismatch(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run(
                ['--dataset-manifest', str(REPO_ROOT / 'data' / 'classic_sft_v1' / 'manifest.json')],
                output_path,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('fail-closed', result.stderr)
            self.assertFalse(output_path.exists())

    def test_report_discloses_output_postprocess_and_both_raw_and_stripped(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run(['--dataset-manifest', ''], output_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        self.assertEqual(
            report['config']['decode']['output_postprocess'], 'strip_outer_whitespace_only'
        )
        for entry in report['generation_trace']:
            self.assertIn('raw_output', entry)
            self.assertIn('stripped_output', entry)
            self.assertEqual(entry['stripped_output'], entry['raw_output'].strip())

    def test_attempt_number_is_one_based_and_attempt_index_is_zero_based(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run(['--dataset-manifest', ''], output_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        by_target = {}
        for entry in report['generation_trace']:
            by_target.setdefault(entry['target'], []).append(entry)
        for entries in by_target.values():
            for i, entry in enumerate(entries):
                self.assertEqual(entry['attempt_index'], i)
                self.assertEqual(entry['attempt_number'], i + 1)

    def test_weight_files_are_hashed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run(['--dataset-manifest', ''], output_path)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        weights = report['model_identity']['weights_files']
        self.assertGreater(len(weights), 0)
        for w in weights:
            self.assertIn('sha256', w)
            self.assertEqual(len(w['sha256']), 64)

    def test_manifest_verified_and_full_split_hash_recorded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(REPO_ROOT / 'data' / 'classic' / 'solutions.txt'),
                    '--guesses', str(REPO_ROOT / 'data' / 'classic' / 'allowed_guesses.txt'),
                    '--model-path', str(MODEL_PATH),
                    '--output', str(output_path),
                    '--max-turns', '1',
                    '--max-new-tokens', '1',
                    '--limit', '1',
                    '--dataset-manifest', str(REPO_ROOT / 'data' / 'classic_sft_v1' / 'manifest.json'),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)

        self.assertTrue(report['dataset_manifest']['manifest_verified'])
        full_hash = report['dataset_manifest']['full_split_targets_hash']
        self.assertEqual(full_hash['expected_sha256'], full_hash['actual_sha256'])
        self.assertEqual(
            report['targets']['full_split_targets_sha256'], full_hash['actual_sha256']
        )
        self.assertNotEqual(
            report['targets']['evaluated_subset_targets_sha256'],
            report['targets']['full_split_targets_sha256'],
        )
        self.assertFalse(report['targets']['is_full_split_evaluated'])

    def test_dataset_manifest_validation_fails_closed_on_test_ratio_mismatch(self):
        import json as _json
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / 'manifest.json'
            real_manifest = _json.loads(
                (REPO_ROOT / 'data' / 'classic_sft_v1' / 'manifest.json').read_text()
            )
            real_manifest['test_ratio'] = 0.5  # inconsistent with 1 - train - val
            manifest_path.write_text(_json.dumps(real_manifest))

            output_path = Path(tmpdir) / 'report.json'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(REPO_ROOT / 'data' / 'classic' / 'solutions.txt'),
                    '--guesses', str(REPO_ROOT / 'data' / 'classic' / 'allowed_guesses.txt'),
                    '--model-path', str(MODEL_PATH),
                    '--output', str(output_path),
                    '--max-turns', '1',
                    '--max-new-tokens', '1',
                    '--limit', '1',
                    '--dataset-manifest', str(manifest_path),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('test_ratio', result.stderr)
            self.assertFalse(output_path.exists())

    def test_default_split_is_valid(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(REPO_ROOT / 'data' / 'classic' / 'solutions.txt'),
                    '--guesses', str(REPO_ROOT / 'data' / 'classic' / 'allowed_guesses.txt'),
                    '--model-path', str(MODEL_PATH),
                    '--output', str(output_path),
                    '--max-turns', '1',
                    '--max-new-tokens', '1',
                    '--limit', '1',
                    '--dataset-manifest', '',
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)
        self.assertEqual(report['config']['split'], 'valid')

    def _run_raw(self, extra_args, tmp_output):
        return subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--solutions', str(self.fixtures / 'solutions.txt'),
                '--guesses', str(self.fixtures / 'allowed_guesses.txt'),
                '--model-path', str(MODEL_PATH),
                '--output', str(tmp_output),
                '--max-turns', '2',
                '--max-new-tokens', '4',
            ] + extra_args,
            capture_output=True, text=True,
        )

    def test_split_test_without_allow_flag_fails_closed_before_output(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run_raw(
                ['--dataset-manifest', '', '--split', 'test'], output_path
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--allow-test-evaluation', result.stderr)
            self.assertFalse(output_path.exists())

    def test_split_test_with_allow_flag_succeeds(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = self._run_raw(
                ['--dataset-manifest', '', '--split', 'test', '--allow-test-evaluation'],
                output_path,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)
            self.assertEqual(report['config']['split'], 'test')

    def test_dataset_manifest_validation_passes_on_real_lexicon(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / 'report.json'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(REPO_ROOT / 'data' / 'classic' / 'solutions.txt'),
                    '--guesses', str(REPO_ROOT / 'data' / 'classic' / 'allowed_guesses.txt'),
                    '--model-path', str(MODEL_PATH),
                    '--output', str(output_path),
                    '--max-turns', '1',
                    '--max-new-tokens', '1',
                    '--limit', '1',
                    '--dataset-manifest', str(REPO_ROOT / 'data' / 'classic_sft_v1' / 'manifest.json'),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(output_path) as f:
                report = json.load(f)
            self.assertIsNotNone(report['dataset_manifest'])
            self.assertEqual(
                report['dataset_manifest']['path'],
                str(REPO_ROOT / 'data' / 'classic_sft_v1' / 'manifest.json'),
            )
            self.assertIn('sha256', report['dataset_manifest'])


if __name__ == '__main__':
    unittest.main()
