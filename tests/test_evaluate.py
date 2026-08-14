import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.evaluate import GameRunner, RandomPolicy
from wordle_lm.lexicon import Lexicon


class TestGameRunner(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        guesses = solutions + ['abbey', 'hello', 'world', 'geese', 'stone']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)

    def test_create_runner_expert(self):
        runner = GameRunner(self.lex, policy='expert')
        self.assertIsNotNone(runner.policy)

    def test_run_single_game(self):
        runner = GameRunner(self.lex, policy='expert')
        result = runner.run_game('eerie')

        self.assertIn('guesses', result)
        self.assertIn('feedbacks', result)
        self.assertIn('solved', result)
        self.assertIn('num_turns', result)

    def test_run_game_solves_target(self):
        runner = GameRunner(self.lex, policy='expert')
        result = runner.run_game('eerie')

        self.assertTrue(result['solved'])
        self.assertLessEqual(result['num_turns'], 6)

    def test_run_all_games(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()

        self.assertEqual(len(results), len(self.lex.sorted_solutions()))
        for result in results:
            self.assertIn('target', result)
            self.assertIn('solved', result)

    def test_compute_metrics_basic(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertIn('total_games', metrics)
        self.assertIn('solved', metrics)
        self.assertIn('unsolved', metrics)
        self.assertIn('solve_rate', metrics)

    def test_compute_metrics_solved_stats(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        if metrics['solved'] > 0:
            self.assertIn('solved_mean_turns', metrics)
            self.assertIn('solved_median_turns', metrics)
            self.assertIn('solved_max_turns', metrics)

    def test_compute_metrics_turn_distribution(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        if metrics['solved'] > 0:
            self.assertIn('turn_distribution', metrics)
            total_turns = sum(
                count for count in metrics['turn_distribution'].values()
            )
            self.assertEqual(total_turns, metrics['solved'])

    def test_compute_metrics_quality_checks(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertIn('invalid_feedback_rate', metrics)
        self.assertIn('invalid_format_rate', metrics)
        self.assertIn('invalid_lexicon_rate', metrics)
        self.assertIn('repeated_guess_rate', metrics)
        self.assertIn('candidate_consistency_rate', metrics)

        self.assertLessEqual(metrics['invalid_feedback_rate'], 1.0)
        self.assertLessEqual(metrics['invalid_format_rate'], 1.0)
        self.assertLessEqual(metrics['invalid_lexicon_rate'], 1.0)
        self.assertLessEqual(metrics['repeated_guess_rate'], 1.0)
        self.assertLessEqual(metrics['candidate_consistency_rate'], 1.0)

    def test_expert_high_solve_rate(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertGreater(metrics['solve_rate'], 0.8)

    def test_expert_no_invalid_feedback(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertEqual(metrics['invalid_feedback_rate'], 0.0)

    def test_expert_no_repeated_guesses(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertEqual(metrics['repeated_guess_rate'], 0.0)

    def test_metrics_consistency_check(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        total = metrics['solved'] + metrics['unsolved']
        self.assertEqual(total, metrics['total_games'])

    def test_custom_policy_callable(self):
        def dummy_policy(candidates, allowed_guesses):
            return candidates[0]

        runner = GameRunner(self.lex, policy=dummy_policy)
        result = runner.run_game('eerie')

        self.assertIn('guesses', result)
        self.assertIn('feedbacks', result)

    def test_invalid_policy_raises_error(self):
        with self.assertRaises(ValueError):
            GameRunner(self.lex, policy='invalid')

    def test_failures_as_7_in_mean_turns(self):
        """Verify failures are treated as 7 turns in metrics."""
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        # For expert policy, all should be solved, but verify metric structure
        if metrics['unsolved'] > 0:
            # If any unsolved, verify they contribute 7 to mean_turns calculation
            turns_with_failures = [r['num_turns'] for r in results if r['solved']]
            turns_with_failures += [7] * metrics['unsolved']

            self.assertAlmostEqual(metrics['mean_turns'], sum(turns_with_failures) / len(turns_with_failures), places=5)

    def test_unsolved_game_tracking(self):
        """Verify unsolved targets are tracked in metrics."""
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        if metrics['unsolved'] > 0:
            self.assertIn('unsolved_targets', metrics)
            self.assertEqual(len(metrics['unsolved_targets']), metrics['unsolved'])

    def test_turn_distribution_only_solved(self):
        """Verify turn distribution only includes solved games."""
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        if 'turn_distribution' in metrics:
            # Sum of turn distribution should equal solved count
            total_in_dist = sum(metrics['turn_distribution'].values())
            self.assertEqual(total_in_dist, metrics['solved'])

    def test_quality_check_repeated_guesses_random(self):
        """Verify random policy produces repeated guesses."""
        def repeating_policy(candidates, allowed_guesses):
            # Always pick the same guess
            return allowed_guesses[0]

        runner = GameRunner(self.lex, policy=repeating_policy)
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        # Random/repeating policy should have repeated guesses
        self.assertGreater(metrics['repeated_guess_rate'], 0)

    def test_quality_check_invalid_and_random_handling(self):
        """Verify metrics handle invalid guesses and random policy."""
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        # Expert should have no quality issues
        self.assertEqual(metrics['invalid_feedback_rate'], 0.0)
        self.assertEqual(metrics['invalid_format_rate'], 0.0)
        self.assertEqual(metrics['invalid_lexicon_rate'], 0.0)
        self.assertEqual(metrics['repeated_guess_rate'], 0.0)


class TestGameRunnerAdversarial(unittest.TestCase):
    def setUp(self):
        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        guesses = solutions + ['abbey', 'hello', 'world', 'geese', 'stone']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)

    def test_random_policy_string_creates_runner(self):
        runner = GameRunner(self.lex, policy='random', seed=1)
        self.assertIsInstance(runner.policy, RandomPolicy)

    def test_invalid_type_output_recorded_and_not_crashing(self):
        def bad_policy(candidates, allowed_guesses):
            return 12345  # not a string

        runner = GameRunner(self.lex, policy=bad_policy)
        result = runner.run_game('eerie')

        self.assertEqual(result['num_turns'], 6)
        self.assertFalse(result['solved'])
        self.assertTrue(all(a['status'] == 'invalid_type' for a in result['attempts']))
        self.assertEqual(result['guesses'], [])
        self.assertEqual(result['feedbacks'], [])

    def test_invalid_format_output_recorded_without_scoring(self):
        def bad_policy(candidates, allowed_guesses):
            return 'nope'  # wrong length

        runner = GameRunner(self.lex, policy=bad_policy)
        result = runner.run_game('eerie')

        self.assertEqual(result['num_turns'], 6)
        self.assertFalse(result['solved'])
        for attempt in result['attempts']:
            self.assertEqual(attempt['status'], 'invalid_format')
            self.assertIsNone(attempt['feedback'])

    def test_invalid_lexicon_output_recorded_without_scoring(self):
        def bad_policy(candidates, allowed_guesses):
            return 'zzzzz'  # valid shape, not in lexicon

        runner = GameRunner(self.lex, policy=bad_policy)
        result = runner.run_game('eerie')

        self.assertEqual(result['num_turns'], 6)
        self.assertFalse(result['solved'])
        for attempt in result['attempts']:
            self.assertEqual(attempt['status'], 'invalid_lexicon')
            self.assertIsNone(attempt['feedback'])

    def test_attempts_count_toward_six_history_only_valid(self):
        calls = iter(['zzzzz', 'eerie'])

        def mixed_policy(candidates, allowed_guesses):
            return next(calls)

        runner = GameRunner(self.lex, policy=mixed_policy)
        result = runner.run_game('eerie')

        self.assertEqual(result['num_turns'], 2)
        self.assertEqual(len(result['attempts']), 2)
        self.assertEqual(result['guesses'], ['eerie'])
        self.assertEqual(result['feedbacks'], ['GGGGG'])
        self.assertTrue(result['solved'])

    def test_per_attempt_status_present(self):
        runner = GameRunner(self.lex, policy='expert')
        result = runner.run_game('eerie')
        self.assertIn('attempts', result)
        for attempt in result['attempts']:
            self.assertIn('status', attempt)
            self.assertIn(attempt['status'], {'valid', 'invalid_type', 'invalid_format', 'invalid_lexicon'})

    def test_random_policy_does_not_reset_each_turn(self):
        """A stateful random policy must advance its RNG across calls
        instead of restarting from the same seed every turn (which would
        always yield the exact same guess)."""
        policy = RandomPolicy(self.lex.sorted_guesses(), seed=7)
        picks = [policy(self.lex.sorted_solutions(), self.lex.sorted_guesses()) for _ in range(10)]
        self.assertGreater(len(set(picks)), 1)

    def test_two_runners_same_seed_reproduce_full_games(self):
        runner1 = GameRunner(self.lex, policy='random', seed=99)
        runner2 = GameRunner(self.lex, policy='random', seed=99)

        results1 = runner1.run_all_games()
        results2 = runner2.run_all_games()

        for r1, r2 in zip(results1, results2):
            self.assertEqual(r1['guesses'], r2['guesses'])
            self.assertEqual(r1['feedbacks'], r2['feedbacks'])
            self.assertEqual(r1['solved'], r2['solved'])

    def test_metrics_invalid_and_candidate_guess_rate(self):
        state = {'count': 0}

        def half_bad_policy(candidates, allowed_guesses):
            state['count'] += 1
            if state['count'] % 2 == 1:
                return 'zzzzz'  # every other attempt is invalid
            return sorted(candidates)[0]

        runner = GameRunner(self.lex, policy=half_bad_policy)
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertIn('invalid_attempt_rate', metrics)
        self.assertIn('invalid_type_rate', metrics)
        self.assertIn('repeated_attempt_rate', metrics)
        self.assertIn('feedback_integrity_rate', metrics)
        self.assertIn('candidate_guess_rate', metrics)
        self.assertGreater(metrics['invalid_lexicon_rate'], 0)
        self.assertGreater(metrics['candidate_guess_rate'], 0)
        self.assertEqual(metrics['feedback_integrity_rate'], 1.0)

    def test_candidate_consistency_rate_perfect_is_one(self):
        """All expert games have internally-consistent feedback, so
        candidate_consistency_rate (1.0 == consistent/perfect) must be 1.0."""
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)
        self.assertEqual(metrics['candidate_consistency_rate'], 1.0)

    def test_candidate_consistency_rate_drops_with_tampered_feedback(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()

        # Tamper with one game's feedback so it no longer matches
        # score(guess, target); this must be reflected as *less* than 1.0
        # perfect consistency, not more.
        tampered = [dict(r) for r in results]
        for r in tampered:
            if r['feedbacks']:
                r['feedbacks'] = ['BBBBB' if f != 'BBBBB' else 'GGGGG' for f in r['feedbacks']]
                break

        metrics = runner.compute_metrics(tampered)
        self.assertLess(metrics['candidate_consistency_rate'], 1.0)

    def test_candidate_consistency_rate_no_evidence_is_none(self):
        runner = GameRunner(self.lex, policy='expert')
        rate, denominator = runner._check_candidate_consistency([])
        self.assertIsNone(rate)
        self.assertEqual(denominator, 0)

    def test_candidate_consistency_rate_none_when_no_valid_guesses_in_metrics(self):
        def always_invalid_policy(candidates, allowed_guesses):
            return 'zzzzz'

        runner = GameRunner(self.lex, policy=always_invalid_policy)
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertIsNone(metrics['candidate_consistency_rate'])
        self.assertEqual(metrics['candidate_consistency_denominator_games'], 0)
        self.assertIsNone(metrics['feedback_integrity_rate'])
        self.assertEqual(metrics['feedback_integrity_denominator_valid_attempts'], 0)

    def test_candidate_consistency_and_integrity_denominators_for_expert(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertEqual(metrics['candidate_consistency_rate'], 1.0)
        self.assertEqual(metrics['candidate_consistency_denominator_games'], len(results))
        self.assertEqual(metrics['feedback_integrity_rate'], 1.0)
        self.assertGreater(metrics['feedback_integrity_denominator_valid_attempts'], 0)

    def test_games_with_repeated_output_rate_all_invalid_repeats(self):
        def always_same_invalid(candidates, allowed_guesses):
            return 'answer'  # wrong length, repeats every attempt

        runner = GameRunner(self.lex, policy=always_same_invalid)
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertEqual(metrics['games_with_repeated_output_rate'], 1.0)
        # 6 attempts per game, first is not a repeat, remaining 5 are
        self.assertAlmostEqual(metrics['repeated_output_attempt_rate'], 5 / 6)

    def test_games_with_repeated_output_rate_no_repeats(self):
        runner = GameRunner(self.lex, policy='expert')
        results = runner.run_all_games()
        metrics = runner.compute_metrics(results)

        self.assertEqual(metrics['games_with_repeated_output_rate'], 0.0)
        self.assertEqual(metrics['repeated_output_attempt_rate'], 0.0)

    def test_legacy_two_arg_callable_receives_candidates_and_allowed(self):
        seen = []

        def dummy_policy(candidates, allowed_guesses):
            seen.append((list(candidates), list(allowed_guesses)))
            return 'eerie'

        runner = GameRunner(self.lex, policy=dummy_policy)
        runner.run_game('eerie')

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], self.lex.sorted_solutions())
        self.assertEqual(seen[0][1], self.lex.sorted_guesses())

    def test_select_guess_policy_receives_full_history(self):
        seen = []

        class HistoryPolicy:
            def __init__(self):
                self.calls = iter(['zzzzz', 'eerie'])

            def select_guess(self, guesses, feedbacks, candidates, allowed_guesses):
                seen.append((list(guesses), list(feedbacks)))
                return next(self.calls)

        runner = GameRunner(self.lex, policy=HistoryPolicy())
        result = runner.run_game('eerie')

        self.assertEqual(seen[0], ([], []))
        self.assertEqual(seen[1], ([], []))  # zzzzz was invalid, never added to history
        self.assertTrue(result['solved'])

    def test_select_guess_policy_history_grows_with_valid_guesses(self):
        seen = []

        class HistoryPolicy:
            def __init__(self):
                self.calls = iter(['abbey', 'eerie'])

            def select_guess(self, guesses, feedbacks, candidates, allowed_guesses):
                seen.append((list(guesses), list(feedbacks)))
                return next(self.calls)

        runner = GameRunner(self.lex, policy=HistoryPolicy())
        result = runner.run_game('eerie')

        self.assertEqual(seen[0], ([], []))
        self.assertEqual(seen[1][0], ['abbey'])
        self.assertEqual(len(seen[1][1]), 1)
        self.assertTrue(result['solved'])

    def test_never_calls_score_on_invalid_guess(self):
        from unittest.mock import patch

        def bad_policy(candidates, allowed_guesses):
            return 'nope'

        runner = GameRunner(self.lex, policy=bad_policy)
        with patch('wordle_lm.evaluate.score') as mock_score:
            runner.run_game('eerie')
            mock_score.assert_not_called()


if __name__ == '__main__':
    unittest.main()
