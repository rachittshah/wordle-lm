import hashlib
import json
from pathlib import Path
from .game import score, validate_word, encode_pattern, decode_pattern

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

SCHEMA_VERSION = 2


def _canonicalize(words, label):
    """Validate every word, reject duplicates, return sorted unique list."""
    words = list(words)
    for word in words:
        validate_word(word)
    seen = set()
    dupes = set()
    for w in words:
        if w in seen:
            dupes.add(w)
        seen.add(w)
    if dupes:
        raise ValueError(f"Duplicate {label}: {sorted(dupes)}")
    return sorted(words)


class FeedbackMatrix:
    """
    Cached feedback matrix for all (guess, solution) pairs.

    Can use NumPy uint8 array for efficiency or fallback to pure Python dict.
    Validates lexicon consistency via SHA-256 hash.
    """

    def __init__(self, allowed_guesses, solutions, use_numpy=None):
        """
        Initialize feedback matrix.

        Args:
            allowed_guesses: List of words that can be guessed (validated, deduped, sorted)
            solutions: List of valid solutions (validated, deduped, sorted; must be a subset
                of allowed_guesses)
            use_numpy: True to force NumPy, False for pure-Python, None for auto-detect
        """
        self.allowed_guesses = _canonicalize(allowed_guesses, "allowed_guesses")
        self.solutions = _canonicalize(solutions, "solutions")

        allowed_set = set(self.allowed_guesses)
        missing = [s for s in self.solutions if s not in allowed_set]
        if missing:
            raise ValueError(f"Solutions not in allowed guesses: {missing}")

        self.guess_to_idx = {w: i for i, w in enumerate(self.allowed_guesses)}
        self.sol_to_idx = {w: i for i, w in enumerate(self.solutions)}

        self.lexicon_hash = self._compute_lexicon_hash()

        if use_numpy is None:
            use_numpy = HAS_NUMPY

        if use_numpy and HAS_NUMPY:
            self._build_numpy_matrix()
        else:
            self._build_dict_matrix()

    def _compute_lexicon_hash(self):
        """SHA-256 hash of the canonical (sorted, deduped) guess and solution lists."""
        data = '|'.join([
            ','.join(self.allowed_guesses),
            ','.join(self.solutions),
        ])
        return hashlib.sha256(data.encode()).hexdigest()

    def _build_numpy_matrix(self):
        """
        Build uint8 matrix: matrix[guess_idx, sol_idx] = pattern_id.

        Vectorized per-guess: for each guess, compares the guess's letters
        against every solution's letters simultaneously (a column of solutions),
        using a two-pass duplicate-aware algorithm operating on NumPy arrays
        rather than calling game.score per pair.
        """
        self.use_numpy = True
        n_guesses = len(self.allowed_guesses)
        n_sols = len(self.solutions)
        self.matrix = np.zeros((n_guesses, n_sols), dtype=np.uint8)

        if n_sols == 0 or n_guesses == 0:
            self._dict = None
            return

        # sol_chars[j, k] = ordinal of letter k of solution j
        sol_chars = np.array(
            [[ord(c) for c in sol] for sol in self.solutions],
            dtype=np.int16,
        )  # shape (n_sols, 5)

        for i, guess in enumerate(self.allowed_guesses):
            guess_chars = np.array([ord(c) for c in guess], dtype=np.int16)  # shape (5,)

            # exact[j, k] = True if guess[k] == sol[j, k]
            exact = sol_chars == guess_chars[np.newaxis, :]  # (n_sols, 5)

            codes = np.zeros((n_sols, 5), dtype=np.int8)  # 2=G, 1=Y, 0=B
            codes[exact] = 2

            # Count of each letter remaining in solution (not consumed by greens),
            # per solution row, letter-by-letter two-pass duplicate handling.
            remaining_counts = np.zeros((n_sols, 5), dtype=np.int16)
            for k in range(5):
                # count of guess_chars[k] among non-green solution positions
                is_candidate_letter = (sol_chars == guess_chars[k]) & (~exact)
                remaining_counts[:, k] = is_candidate_letter.sum(axis=1)

            # Per-character running budget of yellows already assigned to that
            # letter value, so repeated letters in the guess share one pool of
            # available (non-green) occurrences in the solution.
            char_used = {}
            for k in range(5):
                is_green = exact[:, k]
                c = guess_chars[k]
                used = char_used.get(c, np.zeros(n_sols, dtype=np.int16))
                available = remaining_counts[:, k] - used
                is_yellow = (~is_green) & (available > 0)
                codes[is_yellow, k] = 1
                char_used[c] = used + is_yellow.astype(np.int16)

            pattern_ids = codes[:, 0] * 81 + codes[:, 1] * 27 + codes[:, 2] * 9 + codes[:, 3] * 3 + codes[:, 4]
            self.matrix[i, :] = pattern_ids.astype(np.uint8)

        self._dict = None

    def _build_dict_matrix(self):
        """Build dict: {(guess, sol): pattern_id}."""
        self.use_numpy = False
        self.matrix = None
        self._dict = {}
        for guess in self.allowed_guesses:
            for sol in self.solutions:
                pattern = score(guess, sol)
                pattern_id = encode_pattern(pattern)
                self._dict[(guess, sol)] = pattern_id

    def get_pattern(self, guess, solution):
        """Get pattern_id for guess vs solution. Returns int 0-242."""
        if guess not in self.guess_to_idx:
            raise ValueError(f"Guess not in lexicon: {guess}")
        if solution not in self.sol_to_idx:
            raise ValueError(f"Solution not in lexicon: {solution}")

        if self.use_numpy:
            i = self.guess_to_idx[guess]
            j = self.sol_to_idx[solution]
            return int(self.matrix[i, j])
        else:
            return self._dict[(guess, solution)]

    def get_pattern_string(self, guess, solution):
        """Get pattern string (e.g., 'BGGGB') for guess vs solution."""
        pattern_id = self.get_pattern(guess, solution)
        return decode_pattern(pattern_id)

    def get_all_patterns_for_guess(self, guess):
        """Get pattern_ids for all solutions when guessing this word."""
        if guess not in self.guess_to_idx:
            raise ValueError(f"Guess not in lexicon: {guess}")

        if self.use_numpy:
            i = self.guess_to_idx[guess]
            return list(int(x) for x in self.matrix[i, :])
        else:
            return [self._dict[(guess, sol)] for sol in self.solutions]

    def save(self, path):
        """Save matrix to disk with lexicon hash, schema version, shape/dtype and hashes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'schema_version': SCHEMA_VERSION,
            'lexicon_hash': self.lexicon_hash,
            'use_numpy': self.use_numpy,
            'allowed_guesses': self.allowed_guesses,
            'solutions': self.solutions,
            'allowed_guesses_sha256': hashlib.sha256(
                ','.join(self.allowed_guesses).encode()
            ).hexdigest(),
            'solutions_sha256': hashlib.sha256(
                ','.join(self.solutions).encode()
            ).hexdigest(),
        }

        if self.use_numpy:
            matrix_file = path.with_suffix('.npy')
            np.save(matrix_file, self.matrix)
            data['matrix_file'] = matrix_file.name
            data['shape'] = list(self.matrix.shape)
            data['dtype'] = str(self.matrix.dtype)
            data['matrix_sha256'] = hashlib.sha256(self.matrix.tobytes()).hexdigest()
        else:
            data['matrix'] = {
                f"{g}|{s}": pid
                for (g, s), pid in self._dict.items()
            }

        with open(path, 'w') as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path, expected_guesses=None, expected_solutions=None, mmap_mode=None):
        """
        Load matrix from disk, validating schema, lexicon hash, and shape/dtype.

        Args:
            path: Path to the metadata JSON file (matrix .npy stored alongside).
            expected_guesses: If given, must exactly match the saved canonical
                allowed_guesses list (after canonicalization).
            expected_solutions: If given, must exactly match the saved canonical
                solutions list (after canonicalization).
            mmap_mode: Passed to np.load for the .npy matrix file.
        """
        path = Path(path)
        with open(path, 'r') as f:
            data = json.load(f)

        if data.get('schema_version') != SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: expected {SCHEMA_VERSION}, got {data.get('schema_version')}"
            )

        matrix = FeedbackMatrix.__new__(FeedbackMatrix)
        matrix.allowed_guesses = list(data['allowed_guesses'])
        matrix.solutions = list(data['solutions'])

        if matrix.allowed_guesses != sorted(set(matrix.allowed_guesses)):
            raise ValueError("Saved allowed_guesses are not canonical (sorted unique)")
        if matrix.solutions != sorted(set(matrix.solutions)):
            raise ValueError("Saved solutions are not canonical (sorted unique)")

        if expected_guesses is not None:
            canon_expected_guesses = _canonicalize(expected_guesses, "expected_guesses")
            if canon_expected_guesses != matrix.allowed_guesses:
                raise ValueError("Loaded allowed_guesses do not match expected_guesses")

        if expected_solutions is not None:
            canon_expected_solutions = _canonicalize(expected_solutions, "expected_solutions")
            if canon_expected_solutions != matrix.solutions:
                raise ValueError("Loaded solutions do not match expected_solutions")

        if hashlib.sha256(','.join(matrix.allowed_guesses).encode()).hexdigest() != data['allowed_guesses_sha256']:
            raise ValueError("allowed_guesses_sha256 mismatch")
        if hashlib.sha256(','.join(matrix.solutions).encode()).hexdigest() != data['solutions_sha256']:
            raise ValueError("solutions_sha256 mismatch")

        matrix.guess_to_idx = {w: i for i, w in enumerate(matrix.allowed_guesses)}
        matrix.sol_to_idx = {w: i for i, w in enumerate(matrix.solutions)}
        matrix.lexicon_hash = data['lexicon_hash']
        matrix.use_numpy = data['use_numpy']

        current_hash = matrix._compute_lexicon_hash()
        if current_hash != matrix.lexicon_hash:
            raise ValueError(
                f"Lexicon mismatch: expected {matrix.lexicon_hash}, got {current_hash}"
            )

        if matrix.use_numpy:
            matrix_file = path.parent / data['matrix_file']
            if not matrix_file.exists():
                raise FileNotFoundError(f"Matrix file not found: {matrix_file}")
            if not HAS_NUMPY:
                raise RuntimeError("NumPy required to load this matrix but is not available")
            matrix.matrix = np.load(matrix_file, mmap_mode=mmap_mode)
            expected_shape = tuple(data['shape'])
            if matrix.matrix.shape != expected_shape:
                raise ValueError(
                    f"Matrix shape mismatch: expected {expected_shape}, got {matrix.matrix.shape}"
                )
            if str(matrix.matrix.dtype) != data['dtype']:
                raise ValueError(
                    f"Matrix dtype mismatch: expected {data['dtype']}, got {matrix.matrix.dtype}"
                )
            actual_shape = (len(matrix.allowed_guesses), len(matrix.solutions))
            if matrix.matrix.shape != actual_shape:
                raise ValueError(
                    f"Matrix shape mismatch: expected {actual_shape}, got {matrix.matrix.shape}"
                )
            if matrix.matrix.dtype != np.uint8:
                raise ValueError(
                    f"Matrix dtype mismatch: expected uint8, got {matrix.matrix.dtype}"
                )
            computed_hash = hashlib.sha256(np.asarray(matrix.matrix).tobytes()).hexdigest()
            if computed_hash != data['matrix_sha256']:
                raise ValueError("matrix_sha256 mismatch: matrix file contents corrupted")
            matrix._dict = None
        else:
            matrix._dict = {}
            for key_str, pid in data['matrix'].items():
                g, s = key_str.split('|')
                matrix._dict[(g, s)] = pid

        return matrix


def load_or_build_matrix(lexicon, cache_path, use_numpy=None):
    """
    Load a validated FeedbackMatrix from cache_path if present, otherwise
    build one from lexicon and save it to cache_path.

    Returns (matrix, built) where built is True if the matrix was freshly
    built (cache miss or invalid) and False if it was loaded from cache.
    """
    cache_path = Path(cache_path)
    guesses = lexicon.sorted_guesses()
    solutions = lexicon.sorted_solutions()

    if cache_path.exists():
        matrix = FeedbackMatrix.load(
            cache_path, expected_guesses=guesses, expected_solutions=solutions
        )
        return matrix, False

    matrix = FeedbackMatrix(guesses, solutions, use_numpy=use_numpy)
    matrix.save(cache_path)
    return matrix, True
