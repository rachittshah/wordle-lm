import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SCRIPT = REPO_ROOT / 'scripts' / 'collect_dagger.py'

sys.path.insert(0, str(REPO_ROOT / 'src'))
from wordle_lm.data import sha256_targets  # noqa: E402


class TestCollectDaggerScript(unittest.TestCase):
    def setUp(self):
        self.fixtures = REPO_ROOT / 'tests' / 'fixtures'
        self.solutions_path = self.fixtures / 'solutions.txt'
        self.guesses_path = self.fixtures / 'allowed_guesses.txt'
        self.dataset_manifest_path = self.fixtures / 'dataset_manifest.json'
        # Reconstructed train split for this fixture manifest (seed=42,
        # train_ratio=0.6, val_ratio=0.2 over the 5-word fixture lexicon).
        self.targets = ['eerie', 'robot', 'speed']
        self.hash = sha256_targets(self.targets)

    def _write_targets_file(self, tmpdir, targets):
        path = Path(tmpdir) / 'targets.txt'
        path.write_text('\n'.join(targets) + '\n')
        return path

    def _run(self, tmpdir, extra_args, dataset_manifest=None):
        output = Path(tmpdir) / 'states.jsonl'
        episodes = Path(tmpdir) / 'episodes.jsonl'
        manifest = Path(tmpdir) / 'manifest.json'
        base_args = [
            sys.executable, str(SCRIPT),
            '--solutions', str(self.solutions_path),
            '--guesses', str(self.guesses_path),
            '--output', str(output),
            '--episodes-output', str(episodes),
            '--manifest-output', str(manifest),
            '--dataset-manifest', str(dataset_manifest or self.dataset_manifest_path),
        ]
        result = subprocess.run(base_args + extra_args, capture_output=True, text=True)
        return result, output, episodes, manifest

    def test_successful_collection_with_expert_mirror_student(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(output.exists())
            self.assertTrue(episodes.exists())
            self.assertTrue(manifest.exists())

            with open(manifest) as f:
                manifest_data = json.load(f)
            self.assertEqual(manifest_data['source_split'], 'train')
            self.assertEqual(manifest_data['heldout_targets_count'], 0)
            self.assertEqual(manifest_data['targets']['sha256'], self.hash)
            self.assertEqual(manifest_data['targets']['count'], len(self.targets))
            self.assertEqual(manifest_data['dataset_manifest']['intersections'], {
                'train_valid': [], 'train_test': [], 'valid_test': [],
            })
            # expert-mirror never diverges from the expert, so no rescues occur.
            for behavior in manifest_data['behavior_counts']:
                self.assertEqual(behavior, 'student_novel')
            self.assertNotIn('solved_count', manifest_data)
            self.assertIn('episode_outcomes', manifest_data)

            with open(output) as f:
                for line in f:
                    record = json.loads(line)
                    self.assertEqual(record['source_split'], 'train')
                    self.assertIn('state_hash', record)
                    self.assertIn('teacher_action', record)
                    self.assertIn('occurrence_count', record)

            with open(episodes) as f:
                for line in f:
                    record = json.loads(line)
                    self.assertNotIn('solved', record)
                    for key in (
                        'intervention_solved', 'rescue_free_solved', 'had_rescue',
                        'rescue_count', 'terminal_action', 'terminal_action_source',
                        'intervention_turns', 'raw_counterfactual_solve',
                    ):
                        self.assertIn(key, record)

    def test_matrix_cache_required_for_model_student(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'model',
                '--model-path', '/nonexistent/model',
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--matrix-cache is required', result.stderr)
            self.assertFalse(output.exists())

    def test_extra_targets_file_must_equal_full_reconstructed_train_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            targets_path = self._write_targets_file(tmpdir, self.targets)
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
                '--targets-file', str(targets_path),
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(output.exists())

    def test_partial_heldout_injection_via_targets_file_hard_fails(self):
        # Arbitrary subset of the reconstructed train split must still fail:
        # a --targets-file can only assert equality to the FULL train set.
        with tempfile.TemporaryDirectory() as tmpdir:
            targets_path = self._write_targets_file(tmpdir, self.targets[:2])
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
                '--targets-file', str(targets_path),
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertFalse(episodes.exists())
            self.assertFalse(manifest.exists())

    def test_heldout_target_injected_into_targets_file_hard_fails(self):
        # 'civic' is in the reconstructed 'test' split for this manifest;
        # injecting it must fail before any model load or output write.
        with tempfile.TemporaryDirectory() as tmpdir:
            targets_path = self._write_targets_file(tmpdir, self.targets + ['civic'])
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
                '--targets-file', str(targets_path),
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_non_train_source_split_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'valid',
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_missing_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / 'does_not_exist.json'
            result, output, episodes, manifest = self._run(
                tmpdir, ['--source-split', 'train'], dataset_manifest=missing_path,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_malformed_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_manifest = Path(tmpdir) / 'bad_manifest.json'
            bad_manifest.write_text(json.dumps({'seed': 42}))
            result, output, episodes, manifest = self._run(
                tmpdir, ['--source-split', 'train'], dataset_manifest=bad_manifest,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_wrong_seed_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = json.loads(self.dataset_manifest_path.read_text())
            base['seed'] = 999
            bad_manifest = Path(tmpdir) / 'bad_manifest.json'
            bad_manifest.write_text(json.dumps(base))
            result, output, episodes, manifest = self._run(
                tmpdir, ['--source-split', 'train'], dataset_manifest=bad_manifest,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_wrong_lexicon_hash_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = json.loads(self.dataset_manifest_path.read_text())
            base['lexicon_manifest']['solutions_sha256'] = 'deadbeef'
            bad_manifest = Path(tmpdir) / 'bad_manifest.json'
            bad_manifest.write_text(json.dumps(base))
            result, output, episodes, manifest = self._run(
                tmpdir, ['--source-split', 'train'], dataset_manifest=bad_manifest,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_wrong_split_hash_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = json.loads(self.dataset_manifest_path.read_text())
            base['splits']['train']['targets_sha256'] = 'deadbeef'
            bad_manifest = Path(tmpdir) / 'bad_manifest.json'
            bad_manifest.write_text(json.dumps(base))
            result, output, episodes, manifest = self._run(
                tmpdir, ['--source-split', 'train'], dataset_manifest=bad_manifest,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_stochastic_temp_with_model_student_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'model',
                '--model-path', '/nonexistent/model',
                '--temp', '0.7',
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertIn('--temp must be 0.0', result.stderr)

    def test_repeat_rescue_exercised_by_fixed_word_student(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'fixed-word',
                '--fixed-word', 'abbey',
                '--max-turns', '3',
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(manifest) as f:
                manifest_data = json.load(f)
            self.assertIn('repeat_output_rescue', manifest_data['behavior_counts'])
            self.assertGreater(manifest_data['behavior_counts']['repeat_output_rescue'], 0)

    def test_unknown_repeat_policy_is_rejected_before_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--repeat-policy', 'unknown',
            ])
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('invalid choice', result.stderr)
            self.assertFalse(output.exists())
            self.assertFalse(episodes.exists())
            self.assertFalse(manifest.exists())

    def test_repeat_execute_is_bound_and_persisted_with_duplicate_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'fixed-word',
                '--fixed-word', 'abbey',
                '--max-turns', '3',
                '--repeat-policy', 'execute',
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            manifest_data = json.loads(manifest.read_text())
            episode_records = [
                json.loads(line) for line in episodes.read_text().splitlines()
            ]
            state_records = [
                json.loads(line) for line in output.read_text().splitlines()
            ]

        self.assertEqual(manifest_data['manifest_schema_version'], 2)
        self.assertEqual(manifest_data['repeat_policy'], 'execute')
        self.assertEqual(manifest_data['cli_args']['repeat_policy'], 'execute')
        self.assertGreater(
            manifest_data['behavior_counts']['repeat_output_executed'], 0
        )
        self.assertNotIn('repeat_output_rescue', manifest_data['behavior_counts'])
        self.assertGreater(
            manifest_data['episode_outcomes']['total_executed_repeat_count'], 0
        )
        self.assertTrue(all(record['repeat_policy'] == 'execute' for record in episode_records))
        self.assertTrue(any(
            attempt['behavior'] == 'repeat_output_executed'
            and attempt['executed_source'] == 'student_repeat'
            for record in episode_records
            for attempt in record['attempts']
        ))
        self.assertTrue(any(
            len(record['guesses']) != len(set(record['guesses']))
            for record in state_records
        ))

    def test_manifest_binds_identity_and_policy_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(manifest) as f:
                manifest_data = json.load(f)

        self.assertEqual(manifest_data['manifest_schema_version'], 2)
        self.assertEqual(manifest_data['repeat_policy'], 'rescue')
        self.assertEqual(manifest_data['cli_args']['repeat_policy'], 'rescue')
        self.assertEqual(manifest_data['prompt_mode'], 'raw-history')
        self.assertEqual(manifest_data['state_schema_version'], 2)
        self.assertIn('system_prompt_sha256', manifest_data)
        self.assertEqual(len(manifest_data['system_prompt_sha256']), 64)
        self.assertIn('rescue_policy', manifest_data)
        self.assertIn('version', manifest_data['rescue_policy'])
        self.assertIn('semantics', manifest_data['rescue_policy'])
        self.assertIn('code_identity', manifest_data)
        self.assertIn('repository', manifest_data['code_identity'])
        # expert-mirror is not a model-student collection: no model/matrix identity required.
        self.assertIsNone(manifest_data['model_identity'])
        self.assertIsNone(manifest_data['feedback_matrix_identity'])
        self.assertIsNone(manifest_data['decode_config'])

    def test_matrix_cache_identity_bound_when_matrix_supplied(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            matrix_cache = Path(tmpdir) / 'matrix.json'
            result, output, episodes, manifest = self._run(tmpdir, [
                '--source-split', 'train',
                '--student', 'expert-mirror',
                '--matrix-cache', str(matrix_cache),
            ])
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            with open(manifest) as f:
                manifest_data = json.load(f)

        self.assertIsNotNone(manifest_data['feedback_matrix_identity'])
        self.assertIn('matrix_content_sha256', manifest_data['feedback_matrix_identity'])
        self.assertIn('npy_raw_sha256', manifest_data['feedback_matrix_identity'])

    def test_deterministic_rerun_produces_identical_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = [
                '--source-split', 'train',
                '--student', 'fixed-word',
                '--fixed-word', 'abbey',
            ]
            result1, output1, _, _ = self._run(tmpdir, args)
            self.assertEqual(result1.returncode, 0, msg=result1.stderr)
            content1 = output1.read_text()

            with tempfile.TemporaryDirectory() as tmpdir2:
                result2, output2, _, _ = self._run(tmpdir2, args)
                self.assertEqual(result2.returncode, 0, msg=result2.stderr)
                content2 = output2.read_text()

            self.assertEqual(content1, content2)


if __name__ == '__main__':
    unittest.main()
