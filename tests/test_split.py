import unittest
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.split import make_stable_split, save_split, load_split, group_by_target


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.trajectories = [
            {'target': 'eerie', 'data': 'a'},
            {'target': 'eerie', 'data': 'b'},
            {'target': 'speed', 'data': 'c'},
            {'target': 'vivid', 'data': 'd'},
            {'target': 'civic', 'data': 'e'},
            {'target': 'robot', 'data': 'f'},
        ]

    def test_group_by_target(self):
        groups = group_by_target(self.trajectories)
        self.assertEqual(len(groups['eerie']), 2)
        self.assertEqual(len(groups['speed']), 1)
        self.assertEqual(len(groups), 5)

    def test_make_stable_split_ratios(self):
        split = make_stable_split(self.trajectories, seed=42, train_ratio=0.6, val_ratio=0.2)

        total_targets = len(set(t['target'] for t in self.trajectories))
        expected_train = int(total_targets * 0.6)
        expected_val = int(total_targets * 0.2)

        train_targets = set(t['target'] for t in split['train'])
        val_targets = set(t['target'] for t in split['val'])
        test_targets = set(t['target'] for t in split['test'])

        self.assertEqual(len(train_targets), expected_train)
        self.assertEqual(len(val_targets), expected_val)

    def test_make_stable_split_no_overlap(self):
        split = make_stable_split(self.trajectories, seed=42)

        train_targets = set(t['target'] for t in split['train'])
        val_targets = set(t['target'] for t in split['val'])
        test_targets = set(t['target'] for t in split['test'])

        self.assertEqual(len(train_targets & val_targets), 0)
        self.assertEqual(len(val_targets & test_targets), 0)
        self.assertEqual(len(train_targets & test_targets), 0)

    def test_make_stable_split_deterministic(self):
        split1 = make_stable_split(self.trajectories, seed=42)
        split2 = make_stable_split(self.trajectories, seed=42)

        train_targets1 = set(t['target'] for t in split1['train'])
        train_targets2 = set(t['target'] for t in split2['train'])
        self.assertEqual(train_targets1, train_targets2)

    def test_make_stable_split_different_seed(self):
        split1 = make_stable_split(self.trajectories, seed=42)
        split2 = make_stable_split(self.trajectories, seed=123)

        train_targets1 = set(t['target'] for t in split1['train'])
        train_targets2 = set(t['target'] for t in split2['train'])
        self.assertNotEqual(train_targets1, train_targets2)

    def test_save_and_load_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            split = make_stable_split(self.trajectories, seed=42)
            manifest = save_split(split, tmpdir, seed=42)

            loaded = load_split(tmpdir)

            self.assertEqual(len(loaded['train']), len(split['train']))
            self.assertEqual(len(loaded['val']), len(split['val']))
            self.assertEqual(len(loaded['test']), len(split['test']))

    def test_manifest_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            split = make_stable_split(self.trajectories, seed=42)
            manifest = save_split(split, tmpdir, seed=42)

            self.assertIn('seed', manifest)
            self.assertIn('train_ratio', manifest)
            self.assertIn('val_ratio', manifest)
            self.assertIn('test_ratio', manifest)
            self.assertIn('splits', manifest)

            for split_name in ['train', 'val', 'test']:
                self.assertIn(split_name, manifest['splits'])
                self.assertIn('count', manifest['splits'][split_name])
                self.assertIn('sha256', manifest['splits'][split_name])

    def test_split_file_integrity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            split = make_stable_split(self.trajectories, seed=42)
            manifest = save_split(split, tmpdir, seed=42)

            train_count = manifest['splits']['train']['count']
            loaded_train = load_split(tmpdir)['train']
            self.assertEqual(len(loaded_train), train_count)

    def test_split_input_order_stable(self):
        # Shuffle trajectories before split
        import random
        shuffled1 = self.trajectories.copy()
        random.shuffle(shuffled1)

        shuffled2 = self.trajectories.copy()
        random.shuffle(shuffled2)

        split1 = make_stable_split(shuffled1, seed=42)
        split2 = make_stable_split(shuffled2, seed=42)

        # Should get same train targets regardless of input order
        train_targets1 = set(t['target'] for t in split1['train'])
        train_targets2 = set(t['target'] for t in split2['train'])
        self.assertEqual(train_targets1, train_targets2)

    def test_split_ratio_validation_invalid_sum(self):
        # Ratios must sum to < 1
        with self.assertRaises(ValueError):
            make_stable_split(self.trajectories, train_ratio=0.7, val_ratio=0.4)

    def test_split_ratio_validation_zero_test(self):
        # Valid: ratios sum to < 1
        split = make_stable_split(self.trajectories, train_ratio=0.5, val_ratio=0.4)
        self.assertGreater(len(split['test']), 0)

    def test_split_ratio_validation_boundary(self):
        # Edge case: exactly 0.99
        split = make_stable_split(self.trajectories, train_ratio=0.6, val_ratio=0.39)
        self.assertIsNotNone(split)


if __name__ == '__main__':
    unittest.main()
