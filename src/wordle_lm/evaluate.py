import statistics
import random
from collections import Counter
from .game import score, validate_feedback, validate_word
from .expert import ExpertPolicy

VALID_STATUSES = frozenset({'valid', 'invalid_type', 'invalid_format', 'invalid_lexicon'})


class RandomPolicy:
    """
    Stateful seeded random policy.

    A single `random.Random` instance is created once and reused across
    every turn and every game a runner plays with this policy, so the
    sequence of guesses advances continuously rather than restarting from
    the same seed on every call (which would otherwise always yield the
    same guess).
    """

    def __init__(self, allowed_guesses, seed=42):
        if not allowed_guesses:
            raise ValueError("No allowed guesses available")
        self.allowed_guesses = list(allowed_guesses)
        self.rng = random.Random(seed)

    def __call__(self, candidates, allowed_guesses):
        return self.rng.choice(self.allowed_guesses)


class GameRunner:
    """
    Run closed-loop Wordle games and collect metrics.
    """

    def __init__(self, lexicon, policy='expert', seed=42):
        """
        Initialize game runner.

        Args:
            lexicon: Lexicon instance
            policy: 'expert', 'random', an ExpertPolicy instance (reused
                as-is, never rebuilt), an object exposing
                select_guess(guesses, feedbacks, candidates, allowed_guesses)
                -> guess (e.g. MlxWordlePolicy), or a legacy callable
                fn(candidates, allowed_guesses) -> guess
            seed: Random seed (used for the 'random' policy)
        """
        self.lexicon = lexicon
        self.seed = seed

        if isinstance(policy, ExpertPolicy):
            self.policy = policy
        elif policy == 'expert':
            self.policy = ExpertPolicy(lexicon)
        elif policy == 'random':
            self.policy = RandomPolicy(lexicon.sorted_guesses(), seed=seed)
        elif hasattr(policy, 'select_guess'):
            self.policy = policy
        elif callable(policy):
            self.policy = policy
        else:
            raise ValueError(f"Invalid policy: {policy}")

    def _classify_and_score(self, raw_guess, candidates, solution):
        """
        Classify a raw policy output without ever calling score() on
        anything that isn't a validated, in-lexicon guess.

        Returns (status, feedback_or_None).
        """
        if not isinstance(raw_guess, str):
            return 'invalid_type', None
        try:
            validate_word(raw_guess)
        except (TypeError, ValueError):
            return 'invalid_format', None
        if raw_guess not in self.lexicon.allowed_guesses:
            return 'invalid_lexicon', None

        feedback = score(raw_guess, solution)
        return 'valid', feedback

    def _run_policy_loop(self, guess_fn, solution, max_turns):
        """
        Run a game turn loop against an arbitrary guess function.

        `guess_fn(guesses, feedbacks, candidates, allowed_guesses)` receives
        the full turn history plus the current candidate/allowed-guess
        state; legacy two-arg callables `fn(candidates, allowed_guesses)`
        are also supported (see `_build_guess_fn`).

        Every attempt (valid or not) counts toward max_turns. Only valid,
        in-lexicon guesses are scored and added to guess/feedback history
        used for candidate filtering; invalid outputs are recorded with
        their status and penalized but never passed to score().
        """
        attempts = []
        guesses = []
        feedbacks = []
        candidates = list(self.lexicon.sorted_solutions())
        seen_valid_guesses = set()
        solved = False

        seen_raw_outputs = set()

        for turn in range(max_turns):
            allowed = self.lexicon.sorted_guesses()
            raw_guess = guess_fn(guesses, feedbacks, candidates, allowed)

            status, feedback = self._classify_and_score(raw_guess, candidates, solution)
            was_candidate = status == 'valid' and raw_guess in candidates
            repeat = status == 'valid' and raw_guess in seen_valid_guesses
            # output_repeat tracks exact repetition of the raw policy output
            # across attempts in this game regardless of validity status,
            # unlike `repeat` which is scoped to valid, in-lexicon guesses.
            output_repeat = raw_guess in seen_raw_outputs
            seen_raw_outputs.add(raw_guess)

            attempts.append({
                'turn': turn,
                'guess': raw_guess,
                'status': status,
                'feedback': feedback,
                'was_candidate': was_candidate,
                'repeat': repeat,
                'output_repeat': output_repeat,
            })

            if status == 'valid':
                guesses.append(raw_guess)
                feedbacks.append(feedback)
                seen_valid_guesses.add(raw_guess)

                if feedback == 'GGGGG':
                    solved = True
                    break

                candidates = self.lexicon.filter_by_score(candidates, raw_guess, feedback)
                if not candidates:
                    break

        return {
            'attempts': attempts,
            'guesses': guesses,
            'feedbacks': feedbacks,
            'solved': solved,
            'num_turns': len(attempts),
        }

    def _build_guess_fn(self):
        """
        Build a history-aware guess_fn(guesses, feedbacks, candidates,
        allowed_guesses) -> raw_guess from self.policy.

        Supports:
        - ExpertPolicy instances: choose_guess(candidates)
        - Objects exposing select_guess(guesses, feedbacks, candidates,
          allowed_guesses) (e.g. MlxWordlePolicy): full history is passed
          through.
        - Legacy two-arg callables fn(candidates, allowed_guesses) (e.g.
          RandomPolicy, plain functions): history is dropped, preserving
          prior behavior exactly.
        """
        policy = self.policy

        if isinstance(policy, ExpertPolicy):
            return lambda guesses, feedbacks, candidates, allowed_guesses: policy.choose_guess(candidates)

        if hasattr(policy, 'select_guess'):
            return lambda guesses, feedbacks, candidates, allowed_guesses: policy.select_guess(
                guesses, feedbacks, candidates, allowed_guesses
            )

        return lambda guesses, feedbacks, candidates, allowed_guesses: policy(candidates, allowed_guesses)

    def run_game(self, solution, max_turns=6):
        """
        Run single game.

        Args:
            solution: Target solution word
            max_turns: Maximum turns allowed (default 6)

        Returns:
            dict with game result, including a per-attempt 'attempts' list
            (with 'status' for every attempt, valid or not).
        """
        guess_fn = self._build_guess_fn()
        return self._run_policy_loop(guess_fn, solution, max_turns)

    def run_all_games(self, solutions=None, max_turns=6):
        """
        Run games for all solutions.

        Args:
            solutions: List of solutions (default: all in lexicon)
            max_turns: Maximum turns per game

        Returns:
            List of game results
        """
        if solutions is None:
            solutions = self.lexicon.sorted_solutions()

        results = []
        for sol in solutions:
            result = self.run_game(sol, max_turns=max_turns)
            result['target'] = sol
            results.append(result)
        return results

    def compute_metrics(self, results):
        """
        Compute aggregate metrics from game results.

        Failures contribute score 7 to primary (failures-as-7) metrics.

        Args:
            results: List of game results from run_all_games

        Returns:
            dict with metrics
        """
        if not results:
            raise ValueError("No results to analyze")

        solved_games = [r for r in results if r['solved']]
        unsolved_games = [r for r in results if not r['solved']]

        num_solved = len(solved_games)
        num_unsolved = len(unsolved_games)
        total = len(results)

        solve_rate = num_solved / total if total > 0 else 0

        turns_solved = [r['num_turns'] for r in solved_games]
        turns_with_failures = turns_solved + [7] * num_unsolved

        metrics = {
            'total_games': total,
            'solved': num_solved,
            'unsolved': num_unsolved,
            'solve_rate': solve_rate,
        }

        if turns_with_failures:
            metrics['mean_turns'] = statistics.mean(turns_with_failures)
            metrics['median_turns'] = statistics.median(turns_with_failures)
            if len(turns_with_failures) >= 20:
                metrics['p95_turns'] = statistics.quantiles(turns_with_failures, n=20)[18]
            else:
                metrics['p95_turns'] = max(turns_with_failures)
            metrics['max_turns'] = max(turns_with_failures)
            metrics['min_turns'] = min(turns_with_failures)

        if turns_solved:
            metrics['solved_mean_turns'] = statistics.mean(turns_solved)
            metrics['solved_median_turns'] = statistics.median(turns_solved)
            if len(turns_solved) >= 20:
                metrics['solved_p95_turns'] = statistics.quantiles(turns_solved, n=20)[18]
            else:
                metrics['solved_p95_turns'] = max(turns_solved)
            metrics['solved_max_turns'] = max(turns_solved)
            metrics['solved_min_turns'] = min(turns_solved)

            turn_dist = Counter(turns_solved)
            metrics['turn_distribution'] = dict(sorted(turn_dist.items()))

        if unsolved_games:
            metrics['unsolved_mean_turns'] = statistics.mean(
                [r['num_turns'] for r in unsolved_games]
            )
            metrics['unsolved_targets'] = sorted([r['target'] for r in unsolved_games])

        total_turns = sum(r['num_turns'] for r in results)
        metrics['mean_turns_all'] = total_turns / total

        metrics['invalid_feedback_rate'] = self._check_invalid_feedback(results)
        metrics['invalid_format_rate'] = self._check_attempt_status_rate(results, 'invalid_format')
        metrics['invalid_lexicon_rate'] = self._check_attempt_status_rate(results, 'invalid_lexicon')
        metrics['invalid_type_rate'] = self._check_attempt_status_rate(results, 'invalid_type')
        metrics['invalid_attempt_rate'] = self._check_invalid_attempt_rate(results)
        metrics['repeated_guess_rate'] = self._check_repeated_guesses(results)
        metrics['repeated_attempt_rate'] = self._check_repeated_attempt_rate(results)

        consistency_rate, consistency_games = self._check_candidate_consistency(results)
        metrics['candidate_consistency_rate'] = consistency_rate
        metrics['candidate_consistency_denominator_games'] = consistency_games

        integrity_rate, integrity_attempts = self._check_feedback_integrity(results)
        metrics['feedback_integrity_rate'] = integrity_rate
        metrics['feedback_integrity_denominator_valid_attempts'] = integrity_attempts

        metrics['candidate_guess_rate'] = self._check_candidate_guess_rate(results)
        metrics['games_with_repeated_output_rate'] = self._check_games_with_repeated_output(results)
        metrics['repeated_output_attempt_rate'] = self._check_repeated_output_attempt_rate(results)

        return metrics

    def _iter_attempts(self, results):
        for result in results:
            for attempt in result.get('attempts', []):
                yield result, attempt

    def _check_invalid_feedback(self, results):
        """Check fraction of recorded (valid) feedbacks that fail validation."""
        invalid_count = 0
        total_feedbacks = 0

        for result in results:
            for feedback in result['feedbacks']:
                total_feedbacks += 1
                try:
                    validate_feedback(feedback)
                except ValueError:
                    invalid_count += 1

        return invalid_count / total_feedbacks if total_feedbacks > 0 else 0

    def _check_attempt_status_rate(self, results, status):
        """Fraction of all attempts (valid + invalid) with the given status."""
        total = 0
        matching = 0
        for _, attempt in self._iter_attempts(results):
            total += 1
            if attempt['status'] == status:
                matching += 1
        return matching / total if total > 0 else 0

    def _check_invalid_attempt_rate(self, results):
        """Fraction of all attempts that were not valid legal guesses."""
        total = 0
        invalid = 0
        for _, attempt in self._iter_attempts(results):
            total += 1
            if attempt['status'] != 'valid':
                invalid += 1
        return invalid / total if total > 0 else 0

    def _check_repeated_guesses(self, results):
        """Check fraction of games with at least one repeated valid guess."""
        repeated_count = 0
        total_games = len(results)

        for result in results:
            guesses = result['guesses']
            if len(guesses) != len(set(guesses)):
                repeated_count += 1

        return repeated_count / total_games if total_games > 0 else 0

    def _check_repeated_attempt_rate(self, results):
        """Fraction of valid attempts that repeat an earlier valid guess in the same game."""
        total_valid = 0
        repeats = 0
        for _, attempt in self._iter_attempts(results):
            if attempt['status'] == 'valid':
                total_valid += 1
                if attempt['repeat']:
                    repeats += 1
        return repeats / total_valid if total_valid > 0 else 0

    def _check_candidate_consistency(self, results):
        """
        Fraction of games with at least one valid guess (i.e. games that
        offer evidence to check) whose every recorded feedback matches an
        independent recomputation of score(guess, target): 1.0 means fully
        consistent/perfect, matching the field name `candidate_consistency_rate`.

        Denominator: number of games with at least one valid guess. If no
        game has any valid guess, there is no evidence to evaluate and the
        rate is None (not 1.0 or 0.0) rather than a vacuous default.
        """
        consistent_count = 0
        games_with_evidence = 0

        for result in results:
            guesses = result['guesses']
            if not guesses:
                continue
            games_with_evidence += 1
            feedbacks = result['feedbacks']
            target = result['target']

            game_consistent = True
            for guess, feedback in zip(guesses, feedbacks):
                expected_feedback = score(guess, target)
                if feedback != expected_feedback:
                    game_consistent = False
                    break

            if game_consistent:
                consistent_count += 1

        if games_with_evidence == 0:
            return None, 0
        return consistent_count / games_with_evidence, games_with_evidence

    def _check_feedback_integrity(self, results):
        """
        Fraction of valid attempts whose recorded feedback matches an
        independent recomputation of score(guess, target).

        Denominator: total number of valid attempts across all games. If
        there are no valid attempts at all, there is no evidence to
        evaluate and the rate is None rather than a vacuous default.
        """
        total_valid = 0
        consistent = 0
        for result, attempt in self._iter_attempts(results):
            if attempt['status'] != 'valid':
                continue
            total_valid += 1
            expected = score(attempt['guess'], result['target'])
            if expected == attempt['feedback']:
                consistent += 1
        if total_valid == 0:
            return None, 0
        return consistent / total_valid, total_valid

    def _check_games_with_repeated_output(self, results):
        """
        Fraction of games with at least one repeated raw policy output
        across attempts, over ALL attempts regardless of validity status.

        Denominator: total number of games.
        """
        total_games = len(results)
        repeated_count = 0
        for result in results:
            if any(a['output_repeat'] for a in result.get('attempts', [])):
                repeated_count += 1
        return repeated_count / total_games if total_games > 0 else 0

    def _check_repeated_output_attempt_rate(self, results):
        """
        Fraction of ALL attempts (valid or not) whose raw output exactly
        repeats an earlier raw output within the same game.

        Denominator: total number of attempts across all games.
        """
        total = 0
        repeats = 0
        for _, attempt in self._iter_attempts(results):
            total += 1
            if attempt['output_repeat']:
                repeats += 1
        return repeats / total if total > 0 else 0

    def _check_candidate_guess_rate(self, results):
        """
        Fraction of valid guesses that were a possible solution (member of
        the remaining candidate set) before that guess was made. This is
        purely descriptive of solving efficiency, not a hard-mode legality
        claim (guesses need not be candidates to be legal).
        """
        total_valid = 0
        was_candidate_count = 0
        for _, attempt in self._iter_attempts(results):
            if attempt['status'] != 'valid':
                continue
            total_valid += 1
            if attempt['was_candidate']:
                was_candidate_count += 1
        return was_candidate_count / total_valid if total_valid > 0 else 0
