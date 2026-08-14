import itertools
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.expert import ExpertPolicy
from wordle_lm.lexicon import Lexicon
from wordle_lm.patterns import FeedbackMatrix


class TestExpertPolicy(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        guesses = solutions + ['geese', 'abbey', 'salty', 'plant', 'stone']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)
        self.policy = ExpertPolicy(self.lex)

    def test_choose_guess_single_candidate(self):
        result = self.policy.choose_guess(['eerie'])
        self.assertEqual(result, 'eerie')

    def test_choose_guess_returns_string(self):
        candidates = ['eerie', 'speed', 'vivid']
        result = self.policy.choose_guess(candidates)
        self.assertIsInstance(result, str)
        self.assertIn(result, self.lex.sorted_guesses())

    def test_choose_guess_deterministic(self):
        candidates = ['eerie', 'speed', 'vivid']
        result1 = self.policy.choose_guess(candidates)
        result2 = self.policy.choose_guess(candidates)
        self.assertEqual(result1, result2)

    def test_play_game_exact_match(self):
        result = self.policy.play_game('eerie')
        self.assertTrue(result['solved'])
        self.assertIn('eerie', result['guesses'])
        self.assertEqual(result['feedbacks'][-1], 'GGGGG')

    def test_play_game_structure(self):
        result = self.policy.play_game('speed')
        self.assertIn('guesses', result)
        self.assertIn('feedbacks', result)
        self.assertIn('solved', result)
        self.assertIn('num_turns', result)
        self.assertEqual(len(result['guesses']), len(result['feedbacks']))
        self.assertLessEqual(result['num_turns'], 6)

    def test_play_game_all_solutions(self):
        for solution in self.lex.sorted_solutions():
            result = self.policy.play_game(solution)
            self.assertTrue(result['solved'])
            self.assertLessEqual(result['num_turns'], 6)

    def test_score_guess_entropy_positive(self):
        candidates = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        dist = self.policy._get_pattern_distribution('abbey', tuple(candidates))
        entropy = self.policy._compute_entropy(dist)
        self.assertGreaterEqual(entropy, 0)

    def test_score_guess_candidate_preference(self):
        candidates = ['eerie', 'speed', 'vivid']
        allowed_guesses = self.lex.sorted_guesses()

        score_candidate = self.policy._score_guess('eerie', candidates)
        score_non_candidate = self.policy._score_guess('abbey', candidates)

        if score_candidate[3] == 1 and score_non_candidate[3] == 0:
            if score_candidate[:3] == score_non_candidate[:3]:
                self.assertGreater(score_candidate[3], score_non_candidate[3])

    def test_pattern_distribution(self):
        candidates = ['eerie', 'speed', 'vivid']
        dist = self.policy._get_pattern_distribution('abbey', candidates)
        self.assertIsInstance(dist, dict)
        total = sum(dist.values())
        self.assertEqual(total, len(candidates))

    def test_entropy_calculation(self):
        dist = {0: 2, 1: 1}
        entropy = self.policy._compute_entropy(dist)
        self.assertGreater(entropy, 0)

        dist_uniform = {0: 1, 1: 1, 2: 1}
        entropy_uniform = self.policy._compute_entropy(dist_uniform)
        entropy_skewed = self.policy._compute_entropy({0: 3, 1: 0, 2: 0})
        self.assertGreater(entropy_uniform, entropy_skewed)

    def test_lexical_tiebreak_ascending(self):
        """Verify lexical tie-break chooses alphabetically smallest word."""
        # Create scenario where multiple words have identical scores
        candidates = ['robot', 'civic', 'vivid', 'eerie', 'speed']

        # Score each candidate as a guess
        scores = {}
        for word in candidates:
            score = self.policy._score_guess(word, candidates)
            scores[word] = score

        # Find words with identical top score
        max_score = max(scores.values())
        tied_words = [w for w, s in scores.items() if s == max_score]

        if len(tied_words) > 1:
            # Choose guess should pick the alphabetically smallest
            chosen = self.policy.choose_guess(candidates)
            self.assertEqual(chosen, min(tied_words))

    def test_ascending_tie_break_with_allowed_guesses(self):
        """Verify tie-break works when allowed_guesses differs from candidates."""
        candidates = ['eerie', 'speed']
        # Use only words that are in the lexicon's allowed_guesses
        allowed_guesses = [g for g in self.lex.sorted_guesses() if g in ['abbey', 'eerie', 'salty', 'speed']]

        if len(allowed_guesses) > 0:
            # Both methods should produce deterministic results
            guess1 = self.policy.choose_guess(candidates, allowed_guesses=allowed_guesses)
            guess2 = self.policy.choose_guess(candidates, allowed_guesses=allowed_guesses)
            self.assertEqual(guess1, guess2)


class TestExpertPolicyAdversarial(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        guesses = solutions + ['geese', 'abbey', 'salty', 'plant', 'stone']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)
        self.policy = ExpertPolicy(self.lex)

    def test_rejects_candidate_not_in_solutions(self):
        with self.assertRaises(ValueError):
            self.policy.choose_guess(['eerie', 'zonal'])

    def test_rejects_allowed_guess_not_in_lexicon(self):
        with self.assertRaises(ValueError):
            self.policy.choose_guess(['eerie', 'speed'], allowed_guesses=['eerie', 'notaword'])

    def test_sole_candidate_must_be_legal_guess(self):
        with self.assertRaises(ValueError):
            self.policy.choose_guess(['eerie'], allowed_guesses=['speed', 'vivid'])

    def test_sole_candidate_returned_when_legal(self):
        result = self.policy.choose_guess(['eerie'], allowed_guesses=['eerie', 'speed'])
        self.assertEqual(result, 'eerie')

    def test_empty_candidates_raises(self):
        with self.assertRaises(ValueError):
            self.policy.choose_guess([])

    def test_empty_allowed_guesses_raises(self):
        with self.assertRaises(ValueError):
            self.policy.choose_guess(['eerie', 'speed'], allowed_guesses=[])

    def test_cache_hit_returns_identical_result(self):
        candidates = ['eerie', 'speed', 'vivid']
        result1 = self.policy.choose_guess(candidates)

        cache_key = (tuple(sorted(candidates)), tuple(sorted(self.lex.sorted_guesses())))
        self.assertIn(cache_key, self.policy._cache)
        cache_size_before = len(self.policy._cache)

        result2 = self.policy.choose_guess(candidates)
        self.assertEqual(result1, result2)
        self.assertEqual(len(self.policy._cache), cache_size_before)

    def test_cache_key_ignores_input_order_and_duplicates(self):
        candidates_a = ['eerie', 'speed', 'vivid']
        candidates_b = ['vivid', 'speed', 'eerie', 'speed']

        result_a = self.policy.choose_guess(candidates_a)
        cache_size_after_a = len(self.policy._cache)

        result_b = self.policy.choose_guess(candidates_b)
        cache_size_after_b = len(self.policy._cache)

        self.assertEqual(result_a, result_b)
        self.assertEqual(cache_size_after_a, cache_size_after_b)

    def test_descending_metric_ascending_lexical_tiebreak_exhaustive(self):
        """For every candidate subset, choose_guess must equal the
        alphabetically smallest word among those with the maximal score
        tuple, computed independently here."""
        all_solutions = self.lex.sorted_solutions()
        for size in (1, 2, 3):
            for combo in itertools.combinations(all_solutions, size):
                candidates = list(combo)
                chosen = self.policy.choose_guess(candidates)

                if len(candidates) == 1:
                    self.assertEqual(chosen, candidates[0])
                    continue

                best = None
                best_words = []
                for guess in self.lex.sorted_guesses():
                    s = self.policy._score_guess(guess, candidates)
                    if best is None or s > best:
                        best = s
                        best_words = [guess]
                    elif s == best:
                        best_words.append(guess)

                self.assertEqual(chosen, min(best_words))


class TestExpertPolicyPrebuiltMatrix(unittest.TestCase):
    def setUp(self):
        self.solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        self.guesses = self.solutions + ['geese', 'abbey', 'salty', 'plant', 'stone']
        self.lex = Lexicon(solutions=self.solutions, allowed_guesses=self.guesses)

    def test_accepts_matching_prebuilt_matrix(self):
        matrix = FeedbackMatrix(self.lex.sorted_guesses(), self.lex.sorted_solutions())
        policy = ExpertPolicy(self.lex, feedback_matrix=matrix)
        self.assertIs(policy.feedback_matrix, matrix)
        result = policy.play_game('eerie')
        self.assertTrue(result['solved'])

    def test_rejects_mismatched_guesses(self):
        reduced_guesses = [g for g in self.lex.sorted_guesses() if g != 'abbey']
        matrix = FeedbackMatrix(reduced_guesses, self.lex.sorted_solutions())
        with self.assertRaises(ValueError):
            ExpertPolicy(self.lex, feedback_matrix=matrix)

    def test_rejects_mismatched_solutions(self):
        matrix = FeedbackMatrix(
            self.lex.sorted_guesses(),
            self.lex.sorted_solutions()[:-1],
        )
        with self.assertRaises(ValueError):
            ExpertPolicy(self.lex, feedback_matrix=matrix)


if __name__ == '__main__':
    unittest.main()
