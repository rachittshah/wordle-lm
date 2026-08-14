import unittest
import sys
import hashlib
from pathlib import Path

# Add src to path so we can import wordle_lm
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm import Lexicon, score


class TestLexiconCreation(unittest.TestCase):
    def test_create_with_lists(self):
        solutions = ['eerie', 'speed', 'vivid']
        guesses = ['eerie', 'speed', 'vivid', 'abbey', 'hello']
        lex = Lexicon(solutions=solutions, allowed_guesses=guesses)
        self.assertEqual(lex.solutions, set(solutions))
        self.assertEqual(lex.allowed_guesses, set(guesses))

    def test_solutions_must_be_in_guesses(self):
        solutions = ['eerie', 'unknown']
        guesses = ['eerie', 'abbey']
        with self.assertRaises(ValueError):
            Lexicon(solutions=solutions, allowed_guesses=guesses)

    def test_invalid_word_in_solutions(self):
        with self.assertRaises(ValueError):
            Lexicon(solutions=['notfour'], allowed_guesses=['notfour'])

    def test_invalid_word_in_guesses(self):
        with self.assertRaises(ValueError):
            Lexicon(solutions=['eerie'], allowed_guesses=['eerie', 'Bad!!'])

    def test_empty_lexicon(self):
        lex = Lexicon(solutions=[], allowed_guesses=[])
        self.assertEqual(lex.solutions, set())
        self.assertEqual(lex.allowed_guesses, set())

    def test_deduplication(self):
        solutions = ['eerie', 'eerie', 'speed']
        guesses = ['eerie', 'eerie', 'speed', 'abbey', 'abbey']
        lex = Lexicon(solutions=solutions, allowed_guesses=guesses)
        self.assertEqual(len(lex.solutions), 2)
        self.assertEqual(len(lex.allowed_guesses), 3)


class TestLexiconFiltering(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        guesses = solutions + ['geese', 'abbey', 'salty', 'plant', 'stone']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)

    def test_filter_by_score_eerie_geese(self):
        # score('eerie', 'geese') = 'YGBBG'
        candidates = list(self.lex.allowed_guesses)
        result = self.lex.filter_by_score(candidates, 'eerie', 'YGBBG')
        # The target that produces YGBBG when guessing eerie is 'geese'
        self.assertIn('geese', result)

    def test_filter_by_score_exact_match(self):
        candidates = list(self.lex.allowed_guesses)
        result = self.lex.filter_by_score(candidates, 'eerie', 'GGGGG')
        self.assertEqual(result, ['eerie'])

    def test_filter_by_score_no_match(self):
        candidates = list(self.lex.allowed_guesses)
        result = self.lex.filter_by_score(candidates, 'abcde', 'GGGGG')
        self.assertEqual(result, [])

    def test_filter_vivid_civic(self):
        candidates = list(self.lex.allowed_guesses)
        result = self.lex.filter_by_score(candidates, 'vivid', 'BGGGB')
        self.assertIn('civic', result)

    def test_filter_eerie_speed(self):
        candidates = list(self.lex.allowed_guesses)
        result = self.lex.filter_by_score(candidates, 'eerie', 'YYBBB')
        self.assertIn('speed', result)

    def test_filter_invalid_pattern(self):
        candidates = list(self.lex.allowed_guesses)
        with self.assertRaises(ValueError):
            self.lex.filter_by_score(candidates, 'eerie', 'YYBBBX')

    def test_filter_with_empty_candidates(self):
        result = self.lex.filter_by_score([], 'eerie', 'GGGGG')
        self.assertEqual(result, [])


class TestLexiconMetadata(unittest.TestCase):
    def test_metadata_hash_consistency(self):
        lex1 = Lexicon(
            solutions=['eerie', 'speed'],
            allowed_guesses=['eerie', 'speed', 'abbey']
        )
        lex2 = Lexicon(
            solutions=['eerie', 'speed'],
            allowed_guesses=['eerie', 'speed', 'abbey']
        )
        self.assertEqual(lex1.metadata_hash(), lex2.metadata_hash())

    def test_metadata_hash_different_solutions(self):
        lex1 = Lexicon(
            solutions=['eerie', 'speed'],
            allowed_guesses=['eerie', 'speed', 'abbey']
        )
        lex2 = Lexicon(
            solutions=['eerie', 'vivid'],
            allowed_guesses=['eerie', 'vivid', 'abbey']
        )
        self.assertNotEqual(lex1.metadata_hash(), lex2.metadata_hash())

    def test_metadata_hash_is_sha256(self):
        lex = Lexicon(
            solutions=['eerie'],
            allowed_guesses=['eerie', 'abbey']
        )
        hash_val = lex.metadata_hash()
        # SHA256 hex digest is 64 characters
        self.assertEqual(len(hash_val), 64)
        self.assertTrue(all(c in '0123456789abcdef' for c in hash_val))

    def test_metadata_hash_order_independent(self):
        lex1 = Lexicon(
            solutions=['eerie', 'speed'],
            allowed_guesses=['abbey', 'eerie', 'speed']
        )
        lex2 = Lexicon(
            solutions=['speed', 'eerie'],
            allowed_guesses=['speed', 'abbey', 'eerie']
        )
        self.assertEqual(lex1.metadata_hash(), lex2.metadata_hash())


class TestLexiconFromFiles(unittest.TestCase):
    def test_load_from_fixtures(self):
        fixtures_dir = Path(__file__).parent / 'fixtures'
        solutions_file = fixtures_dir / 'solutions.txt'
        guesses_file = fixtures_dir / 'allowed_guesses.txt'

        lex = Lexicon.from_files(solutions_file, guesses_file)

        # Check that solutions are loaded
        self.assertGreater(len(lex.solutions), 0)
        self.assertGreater(len(lex.allowed_guesses), 0)

        # Check that all solutions are in allowed guesses
        self.assertTrue(lex.solutions.issubset(lex.allowed_guesses))

        # Check specific words from fixtures
        self.assertIn('eerie', lex.solutions)
        self.assertIn('eerie', lex.allowed_guesses)

    def test_load_nonexistent_file(self):
        with self.assertRaises(FileNotFoundError):
            Lexicon.from_files('/nonexistent/path1.txt', '/nonexistent/path2.txt')

    def test_load_deduplicates(self):
        # Create test files with duplicates
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            solutions_file = Path(tmpdir) / 'solutions.txt'
            guesses_file = Path(tmpdir) / 'guesses.txt'

            solutions_file.write_text('eerie\neerie\nspeed\n')
            guesses_file.write_text('eerie\nspeed\nspeed\nabbey\n')

            lex = Lexicon.from_files(solutions_file, guesses_file)

            self.assertEqual(len(lex.solutions), 2)
            self.assertEqual(len(lex.allowed_guesses), 3)

    def test_strict_lowercase_validation_solutions(self):
        # Non-lowercase words in solutions file should raise error
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            solutions_file = Path(tmpdir) / 'solutions.txt'
            guesses_file = Path(tmpdir) / 'guesses.txt'

            solutions_file.write_text('Eerie\n')
            guesses_file.write_text('eerie\n')

            with self.assertRaises(ValueError) as ctx:
                Lexicon.from_files(solutions_file, guesses_file)
            self.assertIn('Non-lowercase', str(ctx.exception))

    def test_strict_lowercase_validation_guesses(self):
        # Non-lowercase words in guesses file should raise error
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            solutions_file = Path(tmpdir) / 'solutions.txt'
            guesses_file = Path(tmpdir) / 'guesses.txt'

            solutions_file.write_text('eerie\n')
            guesses_file.write_text('EERIE\nabbey\n')

            with self.assertRaises(ValueError) as ctx:
                Lexicon.from_files(solutions_file, guesses_file)
            self.assertIn('Non-lowercase', str(ctx.exception))

    def test_strict_import_rejects_invalid_words(self):
        # Non-5-letter words should be rejected
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            solutions_file = Path(tmpdir) / 'solutions.txt'
            guesses_file = Path(tmpdir) / 'guesses.txt'

            solutions_file.write_text('eerie\n')
            guesses_file.write_text('hi\neerie\n')

            with self.assertRaises(ValueError):
                Lexicon.from_files(solutions_file, guesses_file)


class TestLexiconFilterByScoreAdversarial(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid']
        guesses = solutions + ['abbey']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)

    def test_filter_by_score_calls_validate_feedback(self):
        from unittest.mock import patch
        import wordle_lm.lexicon as lexicon_mod

        with patch.object(lexicon_mod, 'validate_feedback', wraps=lexicon_mod.validate_feedback) as mock_validate:
            self.lex.filter_by_score(['eerie', 'speed'], 'abbey', 'BYBBB')
            mock_validate.assert_called_once_with('BYBBB')

    def test_filter_by_score_rejects_lowercase_pattern_chars(self):
        with self.assertRaises(ValueError):
            self.lex.filter_by_score(['eerie'], 'abbey', 'bybbb')

    def test_filter_by_score_rejects_non_string_pattern(self):
        with self.assertRaises(TypeError):
            self.lex.filter_by_score(['eerie'], 'abbey', 12345)

    def test_filter_by_score_rejects_wrong_length_pattern(self):
        with self.assertRaises(ValueError):
            self.lex.filter_by_score(['eerie'], 'abbey', 'BYB')


if __name__ == '__main__':
    unittest.main()
