import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
COLLECT_SCRIPT = REPO_ROOT / 'scripts' / 'collect_dagger.py'
BUILD_SCRIPT = REPO_ROOT / 'scripts' / 'build_mixed_dataset.py'

sys.path.insert(0, str(REPO_ROOT / 'src'))
from wordle_lm.data import sha256_targets  # noqa: E402


class TestBuildMixedDatasetScript(unittest.TestCase):
    def setUp(self):
        self.fixtures = REPO_ROOT / 'tests' / 'fixtures'
        self.solutions_path = self.fixtures / 'solutions.txt'
        self.guesses_path = self.fixtures / 'allowed_guesses.txt'
        self.dataset_manifest_path = self.fixtures / 'dataset_manifest.json'
        # Reconstructed train split for the fixture manifest.
        self.targets = ['eerie', 'robot', 'speed']
        self.hash = sha256_targets(self.targets)

    def _collect_dagger(self, tmpdir, student_args=None, dataset_manifest=None, prefix='dagger'):
        student_args = student_args or ['--student', 'fixed-word', '--fixed-word', 'abbey']
        states = Path(tmpdir) / f'{prefix}_states.jsonl'
        episodes = Path(tmpdir) / f'{prefix}_episodes.jsonl'
        manifest = Path(tmpdir) / f'{prefix}_manifest.json'
        result = subprocess.run(
            [
                sys.executable, str(COLLECT_SCRIPT),
                '--solutions', str(self.solutions_path),
                '--guesses', str(self.guesses_path),
                '--dataset-manifest', str(dataset_manifest or self.dataset_manifest_path),
                '--source-split', 'train',
                '--output', str(states),
                '--episodes-output', str(episodes),
                '--manifest-output', str(manifest),
                '--max-turns', '3',
            ] + student_args,
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return states, manifest

    def _build_mixed(self, tmpdir, dagger_states, dagger_manifest, extra_args=None,
                      dataset_manifest=None):
        extra_args = extra_args or []
        output = Path(tmpdir) / 'mixed.jsonl'
        provenance = Path(tmpdir) / 'mixed_provenance.jsonl'
        manifest = Path(tmpdir) / 'mixed_manifest.json'
        result = subprocess.run(
            [
                sys.executable, str(BUILD_SCRIPT),
                '--solutions', str(self.solutions_path),
                '--guesses', str(self.guesses_path),
                '--dataset-manifest', str(dataset_manifest or self.dataset_manifest_path),
                '--dagger-states', str(dagger_states),
                '--dagger-manifest', str(dagger_manifest),
                '--output', str(output),
                '--provenance-output', str(provenance),
                '--manifest-output', str(manifest),
            ] + extra_args,
            capture_output=True, text=True,
        )
        return result, output, provenance, manifest

    def test_build_mixed_dataset_success_and_schema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest = self._collect_dagger(tmpdir)
            result, output, provenance, manifest = self._build_mixed(tmpdir, states, dagger_manifest)
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(output.exists())
            self.assertTrue(provenance.exists())
            self.assertTrue(manifest.exists())

            chat_lines = [json.loads(l) for l in output.read_text().splitlines() if l.strip()]
            prov_lines = [json.loads(l) for l in provenance.read_text().splitlines() if l.strip()]
            self.assertEqual(len(chat_lines), len(prov_lines))
            self.assertGreater(len(chat_lines), 0)

            for record in chat_lines:
                self.assertEqual(set(record.keys()), {'messages'})
                messages = record['messages']
                self.assertEqual(len(messages), 3)
                self.assertEqual(messages[0]['role'], 'system')
                self.assertEqual(messages[1]['role'], 'user')
                self.assertEqual(messages[2]['role'], 'assistant')
                for msg in messages:
                    self.assertEqual(set(msg.keys()), {'role', 'content'})

            for record in prov_lines:
                self.assertIn('source_pool', record)
                self.assertIn(record['source_pool'], {'root_mechanics', 'expert_non_root', 'dagger'})

            with open(manifest) as f:
                manifest_data = json.load(f)
            self.assertEqual(manifest_data['source_split'], 'train')
            self.assertEqual(manifest_data['heldout_targets_count'], 0)
            self.assertEqual(manifest_data['train_targets']['sha256'], self.hash)
            pools = manifest_data['pools']
            self.assertAlmostEqual(pools['root_mechanics']['target_fraction'], 0.10)
            self.assertAlmostEqual(pools['expert_non_root']['target_fraction'], 0.40)
            self.assertAlmostEqual(pools['dagger_unique']['target_fraction'], 0.50)
            # DAgger pool is used in full (never resampled).
            self.assertEqual(pools['dagger_unique']['sampled_count'], pools['dagger_unique']['unique_count'])

    def test_root_pool_never_exceeds_monoculture_cap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest = self._collect_dagger(tmpdir)
            result, output, provenance, manifest = self._build_mixed(
                tmpdir, states, dagger_manifest,
                extra_args=['--max-root-item-repeats', '1'],
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            prov_lines = [json.loads(l) for l in provenance.read_text().splitlines() if l.strip()]
            root_records = [r for r in prov_lines if r['source_pool'] == 'root_mechanics']
            counts = {}
            for r in root_records:
                key = (r['raw_prompt'], r['raw_completion'])
                counts[key] = counts.get(key, 0) + 1
            for key, count in counts.items():
                self.assertLessEqual(count, 1)

    def test_dagger_manifest_source_split_mismatch_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest_path = self._collect_dagger(tmpdir)

            with open(dagger_manifest_path) as f:
                tampered = json.load(f)
            tampered['source_split'] = 'valid'
            tampered_path = Path(tmpdir) / 'tampered_manifest.json'
            tampered_path.write_text(json.dumps(tampered))

            result, output, provenance, manifest = self._build_mixed(tmpdir, states, tampered_path)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_dagger_manifest_target_hash_pin_mismatch_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest_path = self._collect_dagger(tmpdir)

            with open(dagger_manifest_path) as f:
                tampered = json.load(f)
            tampered['targets']['sha256'] = 'not-the-real-hash'
            tampered_path = Path(tmpdir) / 'tampered_manifest2.json'
            tampered_path.write_text(json.dumps(tampered))

            result, output, provenance, manifest = self._build_mixed(tmpdir, states, tampered_path)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_swapped_states_file_hard_fails(self):
        # A states file that doesn't match the manifest's declared
        # output_jsonl_sha256 (e.g. swapped/tampered) must be rejected.
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest = self._collect_dagger(tmpdir)
            other_states, _ = self._collect_dagger(
                tmpdir, student_args=['--student', 'fixed-word', '--fixed-word', 'plant'],
                prefix='dagger2',
            )
            # Point --dagger-states at a different (still-valid-looking) file
            # than the one the manifest actually describes.
            swapped_path = Path(tmpdir) / 'swapped_states.jsonl'
            swapped_path.write_text(other_states.read_text())

            result, output, provenance, manifest = self._build_mixed(tmpdir, swapped_path, dagger_manifest)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('SHA-256', result.stderr)
            self.assertFalse(output.exists())

    def test_missing_dataset_manifest_hard_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest = self._collect_dagger(tmpdir)
            missing = Path(tmpdir) / 'missing_manifest.json'
            result, output, provenance, manifest = self._build_mixed(
                tmpdir, states, dagger_manifest, dataset_manifest=missing,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_deterministic_rerun_produces_identical_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            states, dagger_manifest = self._collect_dagger(tmpdir)

            result1, output1, prov1, _ = self._build_mixed(tmpdir, states, dagger_manifest)
            self.assertEqual(result1.returncode, 0, msg=result1.stderr)
            content1 = output1.read_text()
            prov_content1 = prov1.read_text()

            with tempfile.TemporaryDirectory() as tmpdir2:
                result2, output2, prov2, _ = self._build_mixed(tmpdir2, states, dagger_manifest)
                self.assertEqual(result2.returncode, 0, msg=result2.stderr)
                content2 = output2.read_text()
                prov_content2 = prov2.read_text()

            self.assertEqual(content1, content2)
            self.assertEqual(prov_content1, prov_content2)


if __name__ == '__main__':
    unittest.main()
