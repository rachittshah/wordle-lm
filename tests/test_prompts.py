import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.prompts import PromptBuilder, SYSTEM_PROMPT


class TestPromptBuilder(unittest.TestCase):
    def setUp(self):
        self.builder_raw = PromptBuilder(mode='raw-history')
        self.builder_assisted = PromptBuilder(mode='candidate-assisted')

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            PromptBuilder(mode='invalid')

    def test_raw_history_prompt_no_history(self):
        prompt = self.builder_raw.build_raw_history_prompt([], [])
        self.assertIn('Wordle Game', prompt)
        self.assertNotIn('Target', prompt)

    def test_raw_history_prompt_with_history(self):
        guesses = ['abbey', 'speed']
        feedbacks = ['BYBBB', 'GGGGG']
        prompt = self.builder_raw.build_raw_history_prompt(guesses, feedbacks)

        self.assertIn('abbey', prompt)
        self.assertIn('BYBBB', prompt)
        self.assertIn('speed', prompt)
        self.assertIn('GGGGG', prompt)
        self.assertNotIn('Target', prompt)

    def test_candidate_assisted_prompt(self):
        guesses = ['abbey']
        feedbacks = ['BYBBB']
        candidates = ['eerie', 'speed', 'vivid']

        prompt = self.builder_assisted.build_candidate_assisted_prompt(
            guesses, feedbacks, candidates
        )

        self.assertIn('abbey', prompt)
        self.assertIn('BYBBB', prompt)
        self.assertIn('Remaining candidates', prompt)
        self.assertIn('eerie', prompt)

    def test_candidate_assisted_required_for_mode(self):
        guesses = ['abbey']
        feedbacks = ['BYBBB']

        with self.assertRaises(ValueError):
            self.builder_assisted.build_prompt(guesses, feedbacks)

    def test_mismatched_lengths(self):
        guesses = ['abbey', 'speed']
        feedbacks = ['BYBBB']

        with self.assertRaises(ValueError):
            self.builder_raw.build_raw_history_prompt(guesses, feedbacks)

    def test_raw_history_no_target(self):
        guesses = ['abbey', 'speed']
        feedbacks = ['BYBBB', 'GGGGG']
        prompt = self.builder_raw.build_raw_history_prompt(guesses, feedbacks)

        self.assertNotIn('Target', prompt)
        self.assertNotIn('target', prompt.lower().replace('remaining candidates', ''))

    def test_prompt_with_next_guess_marker(self):
        guesses = ['abbey']
        feedbacks = ['BYBBB']
        prompt = self.builder_raw.build_raw_history_prompt(guesses, feedbacks, include_next=True)

        self.assertIn('Next guess:', prompt)

    def test_prompt_without_next_guess_marker(self):
        guesses = ['abbey']
        feedbacks = ['BYBBB']
        prompt = self.builder_raw.build_raw_history_prompt(guesses, feedbacks, include_next=False)

        self.assertNotIn('Next guess:', prompt)

    def test_candidate_count_in_prompt(self):
        guesses = ['abbey']
        feedbacks = ['BYBBB']
        candidates = ['eerie', 'speed', 'vivid', 'civic', 'robot']

        prompt = self.builder_assisted.build_candidate_assisted_prompt(
            guesses, feedbacks, candidates
        )

        self.assertIn('(5)', prompt)


class TestSystemPrompt(unittest.TestCase):
    def test_system_prompt_is_stable_string(self):
        self.assertIsInstance(SYSTEM_PROMPT, str)
        self.assertGreater(len(SYSTEM_PROMPT), 0)

    def test_system_prompt_explains_feedback_letters(self):
        self.assertIn('B', SYSTEM_PROMPT)
        self.assertIn('Y', SYSTEM_PROMPT)
        self.assertIn('G', SYSTEM_PROMPT)

    def test_system_prompt_requires_single_lowercase_five_letter_output(self):
        lowered = SYSTEM_PROMPT.lower()
        self.assertIn('lowercase', lowered)
        self.assertIn('five-letter', lowered)
        self.assertIn('exactly one', lowered)

    def test_system_prompt_no_target_leakage(self):
        self.assertNotIn('Target:', SYSTEM_PROMPT)

    def test_system_prompt_deterministic_across_imports(self):
        import importlib
        import wordle_lm.prompts as prompts_mod
        importlib.reload(prompts_mod)
        self.assertEqual(prompts_mod.SYSTEM_PROMPT, SYSTEM_PROMPT)


if __name__ == '__main__':
    unittest.main()
