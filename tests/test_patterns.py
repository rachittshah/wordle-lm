import itertools
import unittest
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.patterns import FeedbackMatrix, load_or_build_matrix
from wordle_lm.game import encode_pattern, score as pure_score
from wordle_lm.lexicon import Lexicon


class TestFeedbackMatrix(unittest.TestCase):
    def setUp(self):
        self.solutions = ['eerie', 'speed', 'vivid']
        self.guesses = ['eerie', 'speed', 'vivid', 'abbey', 'hello']

    def test_create_matrix_no_numpy(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        self.assertEqual(matrix.use_numpy, False)
        self.assertIsNone(matrix.matrix)
        self.assertIsNotNone(matrix._dict)

    def test_create_matrix_with_numpy(self):
        try:
            import numpy
            matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
            self.assertEqual(matrix.use_numpy, True)
            self.assertIsNotNone(matrix.matrix)
        except ImportError:
            self.skipTest("NumPy not available")

    def test_get_pattern_exact_match(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        pattern_id = matrix.get_pattern('eerie', 'eerie')
        self.assertEqual(pattern_id, encode_pattern('GGGGG'))

    def test_get_pattern_string(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        pattern = matrix.get_pattern_string('eerie', 'eerie')
        self.assertEqual(pattern, 'GGGGG')

    def test_get_all_patterns_for_guess(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        patterns = matrix.get_all_patterns_for_guess('eerie')
        self.assertEqual(len(patterns), len(self.solutions))

    def test_invalid_guess(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        with self.assertRaises(ValueError):
            matrix.get_pattern('notguess', 'eerie')

    def test_invalid_solution(self):
        matrix = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        with self.assertRaises(ValueError):
            matrix.get_pattern('eerie', 'notsol')

    def test_deterministic(self):
        matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        matrix2 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)

        for guess in self.guesses:
            p1 = matrix1.get_all_patterns_for_guess(guess)
            p2 = matrix2.get_all_patterns_for_guess(guess)
            self.assertEqual(p1, p2)

    def test_lexicon_hash(self):
        matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        matrix2 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        self.assertEqual(matrix1.lexicon_hash, matrix2.lexicon_hash)

    def test_save_load_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
            matrix1.save(path)

            matrix2 = FeedbackMatrix.load(path)
            self.assertEqual(matrix1.lexicon_hash, matrix2.lexicon_hash)
            self.assertEqual(sorted(matrix1.allowed_guesses), sorted(matrix2.allowed_guesses))
            self.assertEqual(sorted(matrix1.solutions), sorted(matrix2.solutions))

            for guess in self.guesses:
                for sol in self.solutions:
                    p1 = matrix1.get_pattern(guess, sol)
                    p2 = matrix2.get_pattern(guess, sol)
                    self.assertEqual(p1, p2)

    def test_matrix_parity_numpy_vs_dict(self):
        """Verify numpy and dict backends produce identical results."""
        matrix_dict = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        try:
            import numpy
            matrix_numpy = FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
        except ImportError:
            self.skipTest("NumPy not available")

        for guess in self.guesses:
            for sol in self.solutions:
                p_dict = matrix_dict.get_pattern(guess, sol)
                p_numpy = matrix_numpy.get_pattern(guess, sol)
                self.assertEqual(p_dict, p_numpy,
                    f"Pattern mismatch for {guess} vs {sol}: dict={p_dict}, numpy={p_numpy}")

    def test_matrix_parity_all_patterns(self):
        """Verify numpy and dict backends produce identical patterns for all guesses."""
        matrix_dict = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
        try:
            import numpy
            matrix_numpy = FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
        except ImportError:
            self.skipTest("NumPy not available")

        for guess in self.guesses:
            patterns_dict = matrix_dict.get_all_patterns_for_guess(guess)
            patterns_numpy = matrix_numpy.get_all_patterns_for_guess(guess)
            self.assertEqual(patterns_dict, patterns_numpy,
                f"All patterns mismatch for {guess}")

    def test_save_load_numpy_with_validation(self):
        """Test numpy matrix save/load with shape and dtype validation."""
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy not available")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            # Create with sorted inputs to ensure consistency
            sorted_guesses = sorted(self.guesses)
            sorted_solutions = sorted(self.solutions)
            matrix1 = FeedbackMatrix(sorted_guesses, sorted_solutions, use_numpy=True)
            matrix1.save(path)

            matrix2 = FeedbackMatrix.load(path)

            # Verify shape and dtype
            self.assertEqual(matrix2.matrix.shape, (len(sorted_guesses), len(sorted_solutions)))
            self.assertEqual(matrix2.matrix.dtype, numpy.uint8)

            # Verify all patterns match (use only guesses in both matrices)
            for guess in sorted_guesses:
                for sol in sorted_solutions:
                    p1 = matrix1.get_pattern(guess, sol)
                    p2 = matrix2.get_pattern(guess, sol)
                    self.assertEqual(p1, p2, f"Pattern mismatch for {guess} vs {sol}")


class TestFeedbackMatrixAdversarial(unittest.TestCase):
    def setUp(self):
        self.solutions = ['eerie', 'speed', 'vivid']
        self.guesses = ['eerie', 'speed', 'vivid', 'abbey', 'hello']

    def test_rejects_duplicate_guesses(self):
        with self.assertRaises(ValueError):
            FeedbackMatrix(self.guesses + ['eerie'], self.solutions, use_numpy=False)

    def test_rejects_duplicate_solutions(self):
        with self.assertRaises(ValueError):
            FeedbackMatrix(self.guesses, self.solutions + ['speed'], use_numpy=False)

    def test_rejects_invalid_word_in_guesses(self):
        with self.assertRaises(ValueError):
            FeedbackMatrix(self.guesses + ['BADWORD'], self.solutions, use_numpy=False)

    def test_rejects_solution_not_in_allowed_guesses(self):
        with self.assertRaises(ValueError):
            FeedbackMatrix(self.solutions, self.solutions + ['zonal'], use_numpy=False)

    def test_canonicalizes_to_sorted_unique(self):
        shuffled_guesses = list(reversed(self.guesses))
        matrix = FeedbackMatrix(shuffled_guesses, self.solutions, use_numpy=False)
        self.assertEqual(matrix.allowed_guesses, sorted(self.guesses))
        self.assertEqual(matrix.solutions, sorted(self.solutions))

    def test_numpy_build_never_calls_game_score(self):
        """The NumPy matrix builder must be genuinely vectorized: it must
        never call game.score for any (guess, solution) pair."""
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy not available")

        with patch('wordle_lm.patterns.score') as mock_score:
            FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
            mock_score.assert_not_called()

    def test_numpy_matrix_exhaustive_parity_with_pure_score(self):
        """Exhaustive fixture parity: every (guess, solution) NumPy pattern
        must match the pure-Python score() encoding, including duplicate
        letter edge cases."""
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy not available")

        guesses = ['abbey', 'eerie', 'speed', 'vivid', 'geese', 'civic', 'hello', 'world']
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'geese']
        matrix = FeedbackMatrix(guesses, solutions, use_numpy=True)

        for guess, sol in itertools.product(guesses, solutions):
            expected = encode_pattern(pure_score(guess, sol))
            actual = matrix.get_pattern(guess, sol)
            self.assertEqual(
                actual, expected,
                f"Mismatch for guess={guess} sol={sol}: expected {expected}, got {actual}"
            )

    def test_save_load_schema_version_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
            matrix1.save(path)

            import json
            with open(path) as f:
                data = json.load(f)
            self.assertIn('schema_version', data)

    def test_load_relative_npy_and_hashes(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy not available")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
            matrix1.save(path)

            import json
            with open(path) as f:
                data = json.load(f)
            self.assertTrue(data['matrix_file'].endswith('.npy'))
            self.assertNotIn('/', data['matrix_file'])
            self.assertIn('matrix_sha256', data)
            self.assertIn('shape', data)
            self.assertIn('dtype', data)

            matrix2 = FeedbackMatrix.load(path)
            for guess in self.guesses:
                for sol in self.solutions:
                    self.assertEqual(matrix1.get_pattern(guess, sol), matrix2.get_pattern(guess, sol))

    def test_load_rejects_wrong_expected_guesses(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
            matrix1.save(path)

            with self.assertRaises(ValueError):
                FeedbackMatrix.load(path, expected_guesses=['abbey', 'eerie'])

    def test_load_rejects_wrong_expected_solutions(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
            matrix1.save(path)

            with self.assertRaises(ValueError):
                FeedbackMatrix.load(path, expected_solutions=['eerie'])

    def test_load_accepts_correct_expected_lexicons(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=False)
            matrix1.save(path)

            matrix2 = FeedbackMatrix.load(
                path,
                expected_guesses=list(reversed(self.guesses)),
                expected_solutions=list(reversed(self.solutions)),
            )
            self.assertEqual(matrix2.allowed_guesses, sorted(self.guesses))

    def test_load_detects_corrupted_matrix_file(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not available")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(self.guesses, self.solutions, use_numpy=True)
            matrix1.save(path)

            npy_path = Path(tmpdir) / 'matrix.npy'
            corrupted = np.load(npy_path)
            corrupted = corrupted.copy()
            corrupted[0, 0] = (int(corrupted[0, 0]) + 1) % 243
            np.save(npy_path, corrupted)

            with self.assertRaises(ValueError):
                FeedbackMatrix.load(path)

    def test_unsorted_input_regression_save_load_lookups(self):
        """Construct with unsorted guesses/solutions, save/load, and verify
        every lookup remains correct against pure score()."""
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy not available")

        unsorted_guesses = ['world', 'abbey', 'eerie', 'hello', 'speed', 'vivid']
        unsorted_solutions = ['vivid', 'eerie', 'speed']

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'matrix.json'
            matrix1 = FeedbackMatrix(unsorted_guesses, unsorted_solutions, use_numpy=True)
            matrix1.save(path)
            matrix2 = FeedbackMatrix.load(path)

            for guess in unsorted_guesses:
                for sol in unsorted_solutions:
                    expected = encode_pattern(pure_score(guess, sol))
                    self.assertEqual(matrix1.get_pattern(guess, sol), expected)
                    self.assertEqual(matrix2.get_pattern(guess, sol), expected)


class TestLoadOrBuildMatrix(unittest.TestCase):
    def setUp(self):
        self.solutions = ['eerie', 'speed', 'vivid']
        self.guesses = ['eerie', 'speed', 'vivid', 'abbey', 'hello']
        self.lex = Lexicon(solutions=self.solutions, allowed_guesses=self.guesses)

    def test_builds_and_saves_on_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / 'matrix.json'
            self.assertFalse(cache_path.exists())

            matrix, built = load_or_build_matrix(self.lex, cache_path)
            self.assertTrue(built)
            self.assertTrue(cache_path.exists())
            self.assertEqual(matrix.allowed_guesses, sorted(self.guesses))

    def test_reuses_cache_on_second_call(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / 'matrix.json'

            matrix1, built1 = load_or_build_matrix(self.lex, cache_path)
            self.assertTrue(built1)

            matrix2, built2 = load_or_build_matrix(self.lex, cache_path)
            self.assertFalse(built2)
            self.assertEqual(matrix1.lexicon_hash, matrix2.lexicon_hash)

    def test_mismatched_lexicon_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / 'matrix.json'
            load_or_build_matrix(self.lex, cache_path)

            other_lex = Lexicon(
                solutions=['eerie', 'speed'],
                allowed_guesses=['eerie', 'speed', 'abbey'],
            )
            with self.assertRaises(ValueError):
                load_or_build_matrix(other_lex, cache_path)


if __name__ == '__main__':
    unittest.main()
