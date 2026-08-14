"""Tests for classic lexicon fetcher with mocked downloads."""

import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Import the fetch module
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import fetch_classic_lexicon as fetcher


class TestFetchClassicLexicon(unittest.TestCase):
    """Test the classic lexicon fetcher."""

    def setUp(self):
        """Set up test fixtures."""
        # Generate valid test data (only valid 5-letter alphabetic words)
        import string

        # Create base words
        base_guesses = ["aback", "abase", "abate", "abbey", "abbot"]
        base_solutions = ["aback", "abase", "abate", "abbey", "abbot"]

        # Generate additional valid 5-letter words
        letters = string.ascii_lowercase
        guess_words = set(base_guesses)
        for i in range(12967):
            # Generate word from letter combinations
            idx = i
            word = ""
            for _ in range(5):
                word += letters[idx % 26]
                idx //= 26
            guess_words.add(word)

        solution_words = set(base_solutions)
        for i in range(2310):
            # Generate word from letter combinations (different pattern)
            idx = 1000 + i
            word = ""
            for _ in range(5):
                word += letters[idx % 26]
                idx //= 26
            solution_words.add(word)

        # Ensure all solutions are in guesses and get exactly right counts
        solution_words = solution_words & guess_words
        guess_words = sorted(guess_words)[:12972]
        solution_words = sorted(guess_words[:2315])

        self.valid_guesses = "\n".join(guess_words) + "\n"
        self.valid_solutions = "\n".join(solution_words) + "\n"

        self.guesses_bytes = self.valid_guesses.encode("utf-8")
        self.solutions_bytes = self.valid_solutions.encode("utf-8")

        self.guesses_hash = hashlib.sha256(self.guesses_bytes).hexdigest()
        self.solutions_hash = hashlib.sha256(
            self.solutions_bytes
        ).hexdigest()

    def test_compute_sha256(self):
        """Test SHA256 computation."""
        data = b"hello"
        expected = hashlib.sha256(data).hexdigest()
        result = fetcher.compute_sha256(data)
        self.assertEqual(result, expected)

    def test_normalize_wordlist(self):
        """Test wordlist normalization."""
        # Test with mixed case and whitespace
        input_data = b"HELLO\nworld\nHELLO\n  APPLE  \n"
        result = fetcher.normalize_wordlist(input_data)

        # Should be lowercase, sorted, unique, with newlines
        lines = result.decode("utf-8").strip().split("\n")
        self.assertIn("apple", lines)
        self.assertIn("hello", lines)
        self.assertIn("world", lines)
        self.assertEqual(len(set(lines)), len(lines))  # All unique

    def test_normalize_wordlist_rejects_non_5_letter(self):
        """Test that normalization rejects non-5-letter words."""
        input_data = b"hello\nhi\nworld"  # "hi" is not 5 letters
        with self.assertRaises(ValueError) as cm:
            fetcher.normalize_wordlist(input_data)
        self.assertIn("Invalid word", str(cm.exception))

    def test_normalize_wordlist_rejects_non_alpha(self):
        """Test that normalization rejects non-alphabetic words."""
        input_data = b"hello\nhel1o\nworld"  # "hel1o" has a number
        with self.assertRaises(ValueError) as cm:
            fetcher.normalize_wordlist(input_data)
        self.assertIn("Invalid word", str(cm.exception))

    def test_normalize_wordlist_rejects_non_ascii_alpha(self):
        """
        Python's str.isalpha() accepts non-ASCII letters (e.g. accented
        characters), which the old check would have silently passed as
        "valid" 5-letter words. Strict a-z validation must reject them.
        """
        input_data = "hello\ncafé1\nworld".encode("utf-8")
        with self.assertRaises(ValueError) as cm:
            fetcher.normalize_wordlist(input_data)
        self.assertIn("Invalid word", str(cm.exception))

        # A genuinely 5-character non-ASCII "letter" word must also fail.
        input_data_5char = "hello\ncafés\nworld".encode("utf-8")
        with self.assertRaises(ValueError):
            fetcher.normalize_wordlist(input_data_5char)

    def test_normalize_wordlist_accepts_only_strict_lowercase_ascii(self):
        """Every word in normalized output must be exactly a-z, length 5."""
        input_data = b"HELLO\nworld\nAPPLE\n"
        result = fetcher.normalize_wordlist(input_data)
        for word in result.decode("utf-8").strip().split("\n"):
            self.assertEqual(len(word), 5)
            self.assertTrue(set(word).issubset(set("abcdefghijklmnopqrstuvwxyz")))

    def test_license_url_pinned_to_configured_commit(self):
        """LICENSE_URL must reference the same pinned commit as SOURCE_FILES,
        not a mutable branch ref like 'main'."""
        self.assertIn(fetcher.REPO_COMMIT, fetcher.LICENSE_URL)
        self.assertNotIn("/main/", fetcher.LICENSE_URL)
        self.assertTrue(fetcher.LICENSE_URL.startswith(fetcher.REPO_URL_BASE))

    @patch("fetch_classic_lexicon.download_file")
    def test_fetch_and_verify_success(self, mock_download):
        """Test successful fetch and verification."""
        # Mock the download function to return our test data
        def download_side_effect(url):
            if "wordlist_orig_all" in url:
                return self.guesses_bytes
            elif "wordlist_orig_hidden" in url:
                return self.solutions_bytes

        mock_download.side_effect = download_side_effect

        # We need to temporarily modify the expected hashes for this test
        original_guesses_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_all"
        ]["hash"]
        original_solutions_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_hidden"
        ]["hash"]
        original_expected_all = fetcher.EXPECTED_NORMALIZED[
            "allowed_guesses"
        ]["hash"]
        original_expected_hidden = fetcher.EXPECTED_NORMALIZED[
            "solutions"
        ]["hash"]

        # Set hashes to our test values
        fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
            self.guesses_hash
        )
        fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
            self.solutions_hash
        )

        normalized_guesses = fetcher.normalize_wordlist(self.guesses_bytes)
        normalized_solutions = fetcher.normalize_wordlist(
            self.solutions_bytes
        )
        normalized_guesses_hash = fetcher.compute_sha256(
            normalized_guesses
        )
        normalized_solutions_hash = fetcher.compute_sha256(
            normalized_solutions
        )

        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
            normalized_guesses_hash
        )
        fetcher.EXPECTED_NORMALIZED["solutions"]["hash"] = (
            normalized_solutions_hash
        )
        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["count"] = len(
            normalized_guesses.decode("utf-8").strip().split("\n")
        )
        fetcher.EXPECTED_NORMALIZED["solutions"]["count"] = len(
            normalized_solutions.decode("utf-8").strip().split("\n")
        )

        try:
            normalized_data, manifest = fetcher.fetch_and_verify()

            # Verify manifest structure
            self.assertEqual(manifest["repo"],
                           "https://github.com/alex1770/wordle")
            self.assertIn("commit", manifest)
            self.assertIn("source_files", manifest)
            self.assertIn("normalized", manifest)

            # Verify normalized data
            self.assertIn("allowed_guesses", normalized_data)
            self.assertIn("solutions", normalized_data)

        finally:
            # Restore original hashes
            fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
                original_guesses_hash
            )
            fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
                original_solutions_hash
            )
            fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
                original_expected_all
            )
            fetcher.EXPECTED_NORMALIZED["solutions"]["hash"] = (
                original_expected_hidden
            )

    @patch("fetch_classic_lexicon.download_file")
    def test_fetch_fails_on_source_hash_mismatch(self, mock_download):
        """Test that fetch fails if source hash doesn't match."""
        mock_download.return_value = b"wrong_data"

        with self.assertRaises(ValueError) as cm:
            fetcher.fetch_and_verify()
        self.assertIn("Hash mismatch", str(cm.exception))

    @patch("fetch_classic_lexicon.download_file")
    def test_fetch_fails_on_normalized_hash_mismatch(self, mock_download):
        """Test that fetch fails if normalized hash doesn't match."""
        # Return valid source data but we'll have wrong expected hash
        mock_download.side_effect = lambda url: (
            self.guesses_bytes
            if "wordlist_orig_all" in url
            else self.solutions_bytes
        )

        # Temporarily modify source hashes to be correct
        original_guesses_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_all"
        ]["hash"]
        original_solutions_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_hidden"
        ]["hash"]

        fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
            self.guesses_hash
        )
        fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
            self.solutions_hash
        )

        try:
            # Now the fetch should fail on normalized hash
            with self.assertRaises(ValueError) as cm:
                fetcher.fetch_and_verify()
            self.assertIn("Normalized hash mismatch", str(cm.exception))
        finally:
            # Restore original hashes
            fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
                original_guesses_hash
            )
            fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
                original_solutions_hash
            )

    @patch("fetch_classic_lexicon.download_file")
    def test_fetch_fails_on_count_mismatch(self, mock_download):
        """Test that fetch fails if count doesn't match."""
        # Create data with wrong count (only 100 valid 5-letter words)
        import string
        letters = string.ascii_lowercase
        wrong_words = []
        for i in range(100):
            idx = i
            word = ""
            for _ in range(5):
                word += letters[idx % 26]
                idx //= 26
            wrong_words.append(word)

        wrong_guesses = "\n".join(sorted(set(wrong_words))) + "\n"

        mock_download.side_effect = lambda url: (
            wrong_guesses.encode("utf-8")
            if "wordlist_orig_all" in url
            else self.solutions_bytes
        )

        # Temporarily modify source and expected hashes
        original_guesses_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_all"
        ]["hash"]
        original_expected_count = fetcher.EXPECTED_NORMALIZED[
            "allowed_guesses"
        ]["count"]
        original_expected_hash = fetcher.EXPECTED_NORMALIZED[
            "allowed_guesses"
        ]["hash"]

        wrong_guesses_bytes = wrong_guesses.encode("utf-8")
        wrong_hash = hashlib.sha256(wrong_guesses_bytes).hexdigest()
        normalized_wrong = fetcher.normalize_wordlist(wrong_guesses_bytes)
        normalized_wrong_hash = hashlib.sha256(normalized_wrong).hexdigest()

        fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = wrong_hash
        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
            normalized_wrong_hash
        )
        # Set count to something else to trigger mismatch
        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["count"] = 50

        try:
            with self.assertRaises(ValueError) as cm:
                fetcher.fetch_and_verify()
            self.assertIn("Count mismatch", str(cm.exception))
        finally:
            fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
                original_guesses_hash
            )
            fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["count"] = (
                original_expected_count
            )
            fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
                original_expected_hash
            )

    @patch("fetch_classic_lexicon.download_file")
    def test_fetch_fails_if_solutions_not_in_guesses(self, mock_download):
        """Test that fetch fails if a solution is not in allowed guesses."""
        # Create solutions that contain a word not in guesses
        import string
        letters = string.ascii_lowercase

        # Generate guess words
        guess_words = set(["aback", "abase", "abate", "abbey", "abbot"])
        for i in range(12967):
            idx = i
            word = ""
            for _ in range(5):
                word += letters[idx % 26]
                idx //= 26
            guess_words.add(word)

        # Create solutions with one word NOT in guesses
        solution_words = set(["aback", "abase", "abate", "abbey", "abbot", "zzzzz"])
        for i in range(100):
            idx = 1000 + i
            word = ""
            for _ in range(5):
                word += letters[idx % 26]
                idx //= 26
            solution_words.add(word)

        guesses = "\n".join(sorted(guess_words)) + "\n"
        solutions = "\n".join(sorted(solution_words)) + "\n"

        mock_download.side_effect = lambda url: (
            guesses.encode("utf-8")
            if "wordlist_orig_all" in url
            else solutions.encode("utf-8")
        )

        # Temporarily modify source hashes and expected values
        guesses_bytes = guesses.encode("utf-8")
        solutions_bytes = solutions.encode("utf-8")
        guesses_hash = hashlib.sha256(guesses_bytes).hexdigest()
        solutions_hash = hashlib.sha256(solutions_bytes).hexdigest()

        original_guesses_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_all"
        ]["hash"]
        original_solutions_hash = fetcher.SOURCE_FILES[
            "wordlist_orig_hidden"
        ]["hash"]
        original_expected_all = fetcher.EXPECTED_NORMALIZED[
            "allowed_guesses"
        ]["hash"]
        original_expected_hidden = fetcher.EXPECTED_NORMALIZED[
            "solutions"
        ]["hash"]

        fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = guesses_hash
        fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
            solutions_hash
        )

        normalized_guesses = fetcher.normalize_wordlist(guesses_bytes)
        normalized_solutions = fetcher.normalize_wordlist(solutions_bytes)
        normalized_guesses_hash = fetcher.compute_sha256(
            normalized_guesses
        )
        normalized_solutions_hash = fetcher.compute_sha256(
            normalized_solutions
        )

        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
            normalized_guesses_hash
        )
        fetcher.EXPECTED_NORMALIZED["solutions"]["hash"] = (
            normalized_solutions_hash
        )
        fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["count"] = len(
            normalized_guesses.decode("utf-8").strip().split("\n")
        )
        fetcher.EXPECTED_NORMALIZED["solutions"]["count"] = len(
            normalized_solutions.decode("utf-8").strip().split("\n")
        )

        try:
            with self.assertRaises(ValueError) as cm:
                fetcher.fetch_and_verify()
            self.assertIn("Solutions not in allowed_guesses",
                        str(cm.exception))
        finally:
            # Restore original hashes
            fetcher.SOURCE_FILES["wordlist_orig_all"]["hash"] = (
                original_guesses_hash
            )
            fetcher.SOURCE_FILES["wordlist_orig_hidden"]["hash"] = (
                original_solutions_hash
            )
            fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["hash"] = (
                original_expected_all
            )
            fetcher.EXPECTED_NORMALIZED["solutions"]["hash"] = (
                original_expected_hidden
            )

    def test_expected_constants(self):
        """Test that expected constants are properly defined."""
        # Verify all required constants exist
        self.assertIn("wordlist_orig_all", fetcher.SOURCE_FILES)
        self.assertIn("wordlist_orig_hidden", fetcher.SOURCE_FILES)
        self.assertIn("allowed_guesses", fetcher.EXPECTED_NORMALIZED)
        self.assertIn("solutions", fetcher.EXPECTED_NORMALIZED)

        # Verify structure
        for file_key in ["wordlist_orig_all", "wordlist_orig_hidden"]:
            self.assertIn("url", fetcher.SOURCE_FILES[file_key])
            self.assertIn("hash", fetcher.SOURCE_FILES[file_key])

        for lex_key in ["allowed_guesses", "solutions"]:
            self.assertIn("count",
                        fetcher.EXPECTED_NORMALIZED[lex_key])
            self.assertIn("hash",
                        fetcher.EXPECTED_NORMALIZED[lex_key])

        # Verify counts match documented values
        self.assertEqual(
            fetcher.EXPECTED_NORMALIZED["allowed_guesses"]["count"],
            12972
        )
        self.assertEqual(
            fetcher.EXPECTED_NORMALIZED["solutions"]["count"],
            2315
        )


if __name__ == "__main__":
    unittest.main()
