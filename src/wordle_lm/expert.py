import math
from collections import Counter
from .patterns import FeedbackMatrix
from .game import score

try:
    import numpy as np
except ImportError:
    np = None


DEFAULT_ENDGAME_THRESHOLD = 15


class ExpertPolicy:
    """
    Deterministic expert policy for Wordle.

    This is a heuristic teacher, NOT an optimal solver / exhaustive search:
    it never looks more than one ply ahead and never proves worst-case
    turn-count optimality.

    Above `endgame_threshold` candidates remaining, every allowed guess is
    scored by the entropy-first objective:
    1. Entropy (information gain)
    2. Expected survivors after worst bucket
    3. Worst bucket size
    4. Preference for candidate solutions
    5. Lexical tie-break (ascending)

    At or below `endgame_threshold` candidates remaining, the objective
    switches to an "entropy + late-game minimax" heuristic that prioritizes
    bounding the worst case over maximizing average information: it ranks
    guesses by
    1. Smallest worst-case feedback bucket (one-ply minimax on bucket size)
    2. Smallest expected survivors
    3. Highest entropy
    4. Preference for candidate solutions
    5. Lexical tie-break (ascending)

    This late-game switch is still a single-ply heuristic (it does not
    search multiple turns ahead or guarantee an optimal number of turns to
    solve); it only re-prioritizes the same one-ply signals to bias toward
    bounding the worst case once few candidates remain.

    Set `endgame_threshold=None` (or `0`) to disable the switch and always
    use the entropy-first objective.
    """

    def __init__(self, lexicon, use_numpy=None, feedback_matrix=None,
                 endgame_threshold=DEFAULT_ENDGAME_THRESHOLD):
        """
        Initialize expert policy.

        Args:
            lexicon: Lexicon instance with solutions and allowed_guesses
            use_numpy: Pass to FeedbackMatrix for performance (ignored if
                feedback_matrix is given)
            feedback_matrix: Optional prebuilt FeedbackMatrix to reuse (e.g.
                loaded from a cache file). Its canonical guesses/solutions
                must exactly match the lexicon's.
            endgame_threshold: When the number of remaining candidates is
                <= this value, switch to the late-game minimax-first
                heuristic objective (see class docstring). Pass `None` or
                `0` to always use the entropy-first objective. Default 15.
        """
        self.lexicon = lexicon
        self.endgame_threshold = endgame_threshold or None

        if feedback_matrix is not None:
            expected_guesses = sorted(set(lexicon.sorted_guesses()))
            expected_solutions = sorted(set(lexicon.sorted_solutions()))
            if feedback_matrix.allowed_guesses != expected_guesses:
                raise ValueError(
                    "Prebuilt feedback_matrix allowed_guesses do not match lexicon"
                )
            if feedback_matrix.solutions != expected_solutions:
                raise ValueError(
                    "Prebuilt feedback_matrix solutions do not match lexicon"
                )
            self.feedback_matrix = feedback_matrix
        else:
            self.feedback_matrix = FeedbackMatrix(
                lexicon.sorted_guesses(),
                lexicon.sorted_solutions(),
                use_numpy=use_numpy
            )
        self._cache = {}

    def _validate_inputs(self, candidates, allowed_guesses):
        allowed_set = set(self.lexicon.allowed_guesses)
        solution_set = set(self.lexicon.solutions)

        for cand in candidates:
            if cand not in solution_set:
                raise ValueError(f"Candidate not a valid solution: {cand}")

        for guess in allowed_guesses:
            if guess not in allowed_set:
                raise ValueError(f"Guess not in allowed lexicon: {guess}")

    def choose_guess(self, candidates, allowed_guesses=None):
        """
        Choose best guess deterministically.

        Args:
            candidates: List of remaining possible solutions (must be a subset
                of lexicon.solutions)
            allowed_guesses: List of allowed guesses (must be a subset of
                lexicon.allowed_guesses; default: all)

        Returns:
            Single best guess word
        """
        if allowed_guesses is None:
            allowed_guesses = self.lexicon.sorted_guesses()

        if not candidates:
            raise ValueError("No candidates available")
        if not allowed_guesses:
            raise ValueError("No allowed guesses available")

        self._validate_inputs(candidates, allowed_guesses)

        candidates_key = tuple(sorted(set(candidates)))
        allowed_key = tuple(sorted(set(allowed_guesses)))

        if len(candidates_key) == 1:
            sole = candidates_key[0]
            if sole not in set(allowed_guesses):
                raise ValueError(
                    f"Sole candidate {sole!r} is not a legal guess in allowed_guesses"
                )
            return sole

        # cache_key omits endgame_threshold: the cache dict itself is per-instance
        # (self._cache = {} in __init__) and endgame_threshold is fixed for the
        # instance's lifetime, so results are never cross-contaminated between
        # policies configured with different thresholds.
        cache_key = (candidates_key, allowed_key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        best_guess = self._compute_best_guess(candidates_key, allowed_key)
        self._cache[cache_key] = best_guess
        return best_guess

    def _is_endgame(self, n_candidates):
        """Whether n_candidates remaining triggers the late-game objective switch."""
        return self.endgame_threshold is not None and n_candidates <= self.endgame_threshold

    def _compute_best_guess(self, candidates, allowed_guesses):
        """Compute the best guess, given already-canonicalized tuples."""
        n_candidates = len(candidates)
        candidates_set = set(candidates)
        endgame = self._is_endgame(n_candidates)

        best_score_tuple = None
        best_guesses = []

        for guess in allowed_guesses:
            pattern_distribution = self._get_pattern_distribution(guess, candidates)
            score_tuple = self._score_from_distribution(
                pattern_distribution, n_candidates, guess in candidates_set, endgame
            )

            if best_score_tuple is None or score_tuple > best_score_tuple:
                best_score_tuple = score_tuple
                best_guesses = [guess]
            elif score_tuple == best_score_tuple:
                best_guesses.append(guess)

        return min(best_guesses)

    def _score_guess(self, guess, candidates):
        """Score a single guess against candidates (public for testing/inspection)."""
        pattern_distribution = self._get_pattern_distribution(guess, tuple(candidates))
        endgame = self._is_endgame(len(candidates))
        return self._score_from_distribution(
            pattern_distribution, len(candidates), guess in set(candidates), endgame
        )

    def _score_from_distribution(self, pattern_distribution, n_candidates, is_candidate, endgame=False):
        """
        Compute the sort-descending score tuple for a guess.

        Entropy-first (default, `endgame=False`):
            (entropy, -expected_survivors, -worst_bucket, is_candidate)

        Late-game minimax-first heuristic (`endgame=True`, used when
        candidates remaining <= endgame_threshold): re-orders the same
        one-ply signals to prioritize bounding the worst case:
            (-worst_bucket, -expected_survivors, entropy, is_candidate)

        Lexical tie-break is handled separately by the caller.
        """
        if not pattern_distribution:
            return (-math.inf, 0, 0, False)

        entropy = self._compute_entropy(pattern_distribution)
        worst_bucket = max(pattern_distribution.values())
        expected_survivors = sum(
            count * count / n_candidates
            for count in pattern_distribution.values()
        )
        candidate_flag = 1 if is_candidate else 0

        if endgame:
            return (-worst_bucket, -expected_survivors, entropy, candidate_flag)
        return (entropy, -expected_survivors, -worst_bucket, candidate_flag)

    def _get_pattern_distribution(self, guess, candidates):
        """
        Get distribution of patterns for guess vs candidates.

        Uses NumPy row slices + bincount when the feedback matrix backend is
        NumPy; falls back to per-candidate lookups against the dict backend
        otherwise.

        Returns dict {pattern_id: count}.
        """
        if self.feedback_matrix.use_numpy:
            i = self.feedback_matrix.guess_to_idx[guess]
            sol_indices = [self.feedback_matrix.sol_to_idx[c] for c in candidates]
            row = self.feedback_matrix.matrix[i, sol_indices]
            counts = np.bincount(row, minlength=243)
            nonzero = np.nonzero(counts)[0]
            return {int(pid): int(counts[pid]) for pid in nonzero}
        else:
            patterns = Counter()
            for cand in candidates:
                pattern = self.feedback_matrix.get_pattern(guess, cand)
                patterns[pattern] += 1
            return patterns

    def _compute_entropy(self, pattern_distribution):
        """
        Compute Shannon entropy of pattern distribution.

        Higher entropy = more information.
        """
        total = sum(pattern_distribution.values())
        if total == 0:
            return 0

        entropy = 0
        for count in pattern_distribution.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        return entropy

    def play_game(self, solution, max_turns=6):
        """
        Play complete game with expert policy.

        Args:
            solution: Target solution word
            max_turns: Maximum number of turns (default 6)

        Returns:
            dict with keys:
            - guesses: List of guesses made
            - feedbacks: List of feedback patterns
            - solved: Boolean, whether solution was found
            - num_turns: Number of turns taken
        """
        guesses = []
        feedbacks = []
        candidates = list(self.lexicon.sorted_solutions())

        for turn in range(max_turns):
            guess = self.choose_guess(candidates)
            guesses.append(guess)

            feedback = score(guess, solution)
            feedbacks.append(feedback)

            if feedback == 'GGGGG':
                return {
                    'guesses': guesses,
                    'feedbacks': feedbacks,
                    'solved': True,
                    'num_turns': turn + 1,
                }

            candidates = self.lexicon.filter_by_score(candidates, guess, feedback)
            if not candidates:
                return {
                    'guesses': guesses,
                    'feedbacks': feedbacks,
                    'solved': False,
                    'num_turns': turn + 1,
                }

        return {
            'guesses': guesses,
            'feedbacks': feedbacks,
            'solved': False,
            'num_turns': max_turns,
        }
