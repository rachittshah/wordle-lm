import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / 'src'))

from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.provenance import (  # noqa: E402
    load_dataset_manifest,
    reconstruct_and_validate_train_targets,
)

FIXTURES = REPO_ROOT / 'tests' / 'fixtures'
DATASET_MANIFEST_PATH = FIXTURES / 'dataset_manifest.json'


def make_lexicon():
    return Lexicon.from_files(FIXTURES / 'solutions.txt', FIXTURES / 'allowed_guesses.txt')


class TestReconstructAndValidateTrainTargets(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.train_targets = ['eerie', 'robot', 'speed']
        self.valid_targets = ['vivid']
        self.test_targets = ['civic']

    def _tampered_manifest_path(self, tmpdir_path, mutate_fn):
        base = json.loads(DATASET_MANIFEST_PATH.read_text())
        mutate_fn(base)
        path = Path(tmpdir_path) / 'manifest.json'
        path.write_text(json.dumps(base))
        return path

    def test_reconstructs_expected_train_split(self):
        result = reconstruct_and_validate_train_targets(DATASET_MANIFEST_PATH, self.lex)
        self.assertEqual(result['train_targets'], sorted(self.train_targets))
        self.assertEqual(result['valid_targets'], sorted(self.valid_targets))
        self.assertEqual(result['test_targets'], sorted(self.test_targets))

    def test_pairwise_intersections_are_computed_and_empty(self):
        result = reconstruct_and_validate_train_targets(DATASET_MANIFEST_PATH, self.lex)
        self.assertEqual(result['intersections'], {
            'train_valid': [], 'train_test': [], 'valid_test': [],
        })

    def test_missing_manifest_hard_fails(self, ):
        with self.assertRaises(ValueError):
            reconstruct_and_validate_train_targets('/nonexistent/manifest.json', self.lex)

    def test_malformed_manifest_missing_required_fields_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'manifest.json'
            path.write_text(json.dumps({'seed': 42}))
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_non_json_manifest_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'manifest.json'
            path.write_text('not json{{{')
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_wrong_seed_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._tampered_manifest_path(tmpdir, lambda m: m.__setitem__('seed', 7))
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_wrong_lexicon_hash_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._tampered_manifest_path(
                tmpdir, lambda m: m['lexicon_manifest'].__setitem__('solutions_sha256', 'deadbeef'),
            )
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_wrong_split_count_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._tampered_manifest_path(
                tmpdir, lambda m: m['splits']['train'].__setitem__('target_count', 999),
            )
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_wrong_split_hash_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = self._tampered_manifest_path(
                tmpdir, lambda m: m['splits']['valid'].__setitem__('targets_sha256', 'deadbeef'),
            )
            with self.assertRaises(ValueError):
                reconstruct_and_validate_train_targets(path, self.lex)

    def test_arbitrary_subset_targets_file_hard_fails(self):
        with self.assertRaises(ValueError):
            reconstruct_and_validate_train_targets(
                DATASET_MANIFEST_PATH, self.lex, targets_file_targets=self.train_targets[:2],
            )

    def test_partial_heldout_injection_targets_file_hard_fails(self):
        injected = self.train_targets + self.valid_targets
        with self.assertRaises(ValueError):
            reconstruct_and_validate_train_targets(
                DATASET_MANIFEST_PATH, self.lex, targets_file_targets=injected,
            )

    def test_exact_full_train_targets_file_passes(self):
        result = reconstruct_and_validate_train_targets(
            DATASET_MANIFEST_PATH, self.lex, targets_file_targets=self.train_targets,
        )
        self.assertEqual(result['train_targets'], sorted(self.train_targets))

    def test_duplicate_targets_file_hard_fails(self):
        with self.assertRaises(ValueError):
            reconstruct_and_validate_train_targets(
                DATASET_MANIFEST_PATH, self.lex,
                targets_file_targets=self.train_targets + [self.train_targets[0]],
            )


class TestLoadDatasetManifest(unittest.TestCase):
    def test_loads_valid_manifest(self):
        manifest = load_dataset_manifest(DATASET_MANIFEST_PATH)
        self.assertEqual(manifest['seed'], 42)

    def test_missing_splits_field_hard_fails(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'manifest.json'
            path.write_text(json.dumps({
                'seed': 42, 'train_ratio': 0.6, 'val_ratio': 0.2,
                'lexicon_manifest': {},
            }))
            with self.assertRaises(ValueError):
                load_dataset_manifest(path)


if __name__ == '__main__':
    unittest.main()
