import hashlib
from pathlib import Path
from .game import validate_word, score, validate_feedback


class Lexicon:
    """
    Manages Wordle game lexicon with solutions and allowed guesses.
    """

    def __init__(self, solutions=None, allowed_guesses=None):
        """
        Initialize lexicon with solutions and allowed guesses.

        Args:
            solutions: List of valid solution words
            allowed_guesses: List of words that can be guessed (must include all solutions)
        """
        self.solutions = set(solutions or [])
        self.allowed_guesses = set(allowed_guesses or [])

        # Validate all words
        for word in self.solutions:
            validate_word(word)
        for word in self.allowed_guesses:
            validate_word(word)

        # Ensure all solutions are in allowed guesses
        if not self.solutions.issubset(self.allowed_guesses):
            missing = self.solutions - self.allowed_guesses
            raise ValueError(f"Solutions not in allowed guesses: {missing}")

    @classmethod
    def from_files(cls, solutions_path, guesses_path):
        """
        Load lexicon from two word list files.

        Files should contain one word per line. Automatically deduplicates.
        Rejects any non-lowercase ASCII word with path+line errors.
        """
        def load_words(path):
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"Word list not found: {path}")
            words = []
            with open(path, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    word = line.strip()
                    if word:
                        if not word.islower():
                            raise ValueError(f"Non-lowercase word in {path}:{line_num}: {word}")
                        validate_word(word)
                        words.append(word)
            return set(words)

        solutions = load_words(solutions_path)
        guesses = load_words(guesses_path)
        return cls(solutions=sorted(solutions), allowed_guesses=sorted(guesses))

    def filter_by_score(self, candidates, guess, pattern):
        """
        Filter candidates to only those producing exact pattern when guessed.

        Args:
            candidates: List of candidate words
            guess: The guessed word
            pattern: Expected feedback pattern (e.g., 'BGGGB')

        Returns:
            List of candidates that would produce this exact pattern
        """
        validate_word(guess)
        validate_feedback(pattern)

        result = []
        for candidate in candidates:
            if score(guess, candidate) == pattern:
                result.append(candidate)
        return result

    def metadata_hash(self):
        """
        Compute SHA-256 hash of lexicon data.

        Hash includes sorted solutions and allowed guesses.
        """
        data = '|'.join([
            ','.join(sorted(self.solutions)),
            ','.join(sorted(self.allowed_guesses)),
        ])
        return hashlib.sha256(data.encode()).hexdigest()

    def sorted_solutions(self):
        """Return deterministically sorted solutions list."""
        return sorted(self.solutions)

    def sorted_guesses(self):
        """Return deterministically sorted allowed guesses list."""
        return sorted(self.allowed_guesses)

    def manifest(self):
        """
        Return manifest with separate SHA-256s and counts.

        Returns dict with:
        - solutions_count: Number of solutions
        - guesses_count: Number of allowed guesses
        - solutions_sha256: SHA-256 of sorted solutions
        - guesses_sha256: SHA-256 of sorted allowed guesses
        - lexicon_sha256: Combined hash of both
        """
        sorted_sols = self.sorted_solutions()
        sorted_gss = self.sorted_guesses()

        sols_data = ','.join(sorted_sols)
        gss_data = ','.join(sorted_gss)

        sols_hash = hashlib.sha256(sols_data.encode()).hexdigest()
        gss_hash = hashlib.sha256(gss_data.encode()).hexdigest()
        combined_hash = self.metadata_hash()

        return {
            'solutions_count': len(sorted_sols),
            'guesses_count': len(sorted_gss),
            'solutions_sha256': sols_hash,
            'guesses_sha256': gss_hash,
            'lexicon_sha256': combined_hash,
        }
