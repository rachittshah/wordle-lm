import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.model_policy import MlxWordlePolicy
from wordle_lm.prompts import PromptBuilder, SYSTEM_PROMPT
from wordle_lm.evaluate import GameRunner
from wordle_lm.lexicon import Lexicon


class FakeTokenizer:
    """Records apply_chat_template calls and renders a simple deterministic template."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        self.calls.append({
            'messages': messages,
            'add_generation_prompt': add_generation_prompt,
            'tokenize': tokenize,
        })
        rendered = ''.join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered


class FakeModel:
    pass


class TestMlxWordlePolicyPromptParity(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel()

    def _make_policy(self, generate_fn):
        return MlxWordlePolicy(
            model=self.model,
            tokenizer=self.tokenizer,
            generate_fn=generate_fn,
        )

    def test_prompt_matches_training_prompt_builder(self):
        captured = {}

        def generate_fn(model, tokenizer, text, max_tokens):
            captured['text'] = text
            captured['max_tokens'] = max_tokens
            return 'crane'

        policy = self._make_policy(generate_fn)
        guesses = ['soare']
        feedbacks = ['BYBGB']
        policy.select_guess(guesses, feedbacks)

        builder = PromptBuilder(mode='raw-history')
        expected_user_prompt = builder.build_raw_history_prompt(guesses, feedbacks)

        call = self.tokenizer.calls[-1]
        self.assertEqual(call['messages'][0], {'role': 'system', 'content': SYSTEM_PROMPT})
        self.assertEqual(call['messages'][1], {'role': 'user', 'content': expected_user_prompt})
        self.assertTrue(call['add_generation_prompt'])
        self.assertFalse(call['tokenize'])

        expected_text = (
            f"<system>{SYSTEM_PROMPT}</system>"
            f"<user>{expected_user_prompt}</user><assistant>"
        )
        self.assertEqual(captured['text'], expected_text)
        self.assertEqual(captured['max_tokens'], 8)

    def test_empty_history_prompt_matches_builder(self):
        def generate_fn(model, tokenizer, text, max_tokens):
            return 'crane'

        policy = self._make_policy(generate_fn)
        policy.select_guess([], [])

        builder = PromptBuilder(mode='raw-history')
        expected_user_prompt = builder.build_raw_history_prompt([], [])
        call = self.tokenizer.calls[-1]
        self.assertEqual(call['messages'][1]['content'], expected_user_prompt)

    def test_prompt_parity_across_multiple_turns(self):
        def generate_fn(model, tokenizer, text, max_tokens):
            return 'crane'

        policy = self._make_policy(generate_fn)
        builder = PromptBuilder(mode='raw-history')

        histories = [
            ([], []),
            (['soare'], ['BYBGB']),
            (['soare', 'clint'], ['BYBGB', 'BBGYB']),
        ]
        for guesses, feedbacks in histories:
            policy.select_guess(guesses, feedbacks)
            expected = builder.build_raw_history_prompt(guesses, feedbacks)
            self.assertEqual(self.tokenizer.calls[-1]['messages'][1]['content'], expected)


class TestMlxWordlePolicyRawOutputPreservation(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel()

    def _policy_with_output(self, raw_output):
        def generate_fn(model, tokenizer, text, max_tokens):
            return raw_output

        return MlxWordlePolicy(model=self.model, tokenizer=self.tokenizer, generate_fn=generate_fn)

    def test_returns_stripped_but_not_lowercased_output(self):
        policy = self._policy_with_output('  CRANE\n')
        result = policy.select_guess([], [])
        self.assertEqual(result, 'CRANE')

    def test_does_not_salvage_malformed_output(self):
        policy = self._policy_with_output('not a five letter word at all')
        result = policy.select_guess([], [])
        self.assertEqual(result, 'not a five letter word at all')

    def test_does_not_truncate_short_or_garbage_output(self):
        policy = self._policy_with_output('BY')
        result = policy.select_guess([], [])
        self.assertEqual(result, 'BY')

    def test_diagnostics_record_raw_and_stripped_text_and_timing(self):
        policy = self._policy_with_output('  crane ')
        policy.select_guess(['soare'], ['BYBGB'])

        self.assertEqual(len(policy.diagnostics), 1)
        diag = policy.diagnostics[0]
        self.assertEqual(diag['raw_output'], '  crane ')
        self.assertEqual(diag['stripped_output'], 'crane')
        self.assertIn('chat_prompt', diag)
        self.assertIn('user_prompt', diag)
        self.assertIn('elapsed_s', diag)
        self.assertGreaterEqual(diag['elapsed_s'], 0)
        self.assertEqual(diag['turn'], 1)


class TestMlxWordlePolicyHistoryPropagation(unittest.TestCase):
    def test_history_grows_across_closed_loop_game(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        seen_histories = []

        scripted_guesses = iter(['eerie'])

        def generate_fn(m, t, text, max_tokens):
            return next(scripted_guesses)

        policy = MlxWordlePolicy(model=model, tokenizer=tokenizer, generate_fn=generate_fn)

        orig_select = policy.select_guess

        def spy_select(guesses, feedbacks, candidates=None, allowed_guesses=None):
            seen_histories.append((list(guesses), list(feedbacks)))
            return orig_select(guesses, feedbacks, candidates, allowed_guesses)

        policy.select_guess = spy_select

        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        allowed = solutions + ['abbey', 'hello', 'world', 'geese', 'stone']
        lexicon = Lexicon(solutions=solutions, allowed_guesses=allowed)
        runner = GameRunner(lexicon, policy=policy)

        result = runner.run_game('eerie')

        self.assertEqual(seen_histories, [([], [])])
        self.assertTrue(result['solved'])
        self.assertEqual(result['guesses'], ['eerie'])

    def test_history_includes_prior_turns_on_multi_turn_game(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        seen_histories = []

        scripted_guesses = iter(['abbey', 'eerie'])

        def generate_fn(m, t, text, max_tokens):
            return next(scripted_guesses)

        policy = MlxWordlePolicy(model=model, tokenizer=tokenizer, generate_fn=generate_fn)
        orig_select = policy.select_guess

        def spy_select(guesses, feedbacks, candidates=None, allowed_guesses=None):
            seen_histories.append((list(guesses), list(feedbacks)))
            return orig_select(guesses, feedbacks, candidates, allowed_guesses)

        policy.select_guess = spy_select

        solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
        allowed = solutions + ['abbey', 'hello', 'world', 'geese', 'stone']
        lexicon = Lexicon(solutions=solutions, allowed_guesses=allowed)
        runner = GameRunner(lexicon, policy=policy)

        result = runner.run_game('eerie')

        self.assertEqual(seen_histories[0], ([], []))
        self.assertEqual(seen_histories[1][0], ['abbey'])
        self.assertEqual(len(seen_histories[1][1]), 1)
        self.assertTrue(result['solved'])


class TestMlxWordlePolicyModeSeparation(unittest.TestCase):
    def test_candidate_assisted_mode_rejected(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()

        def generate_fn(m, t, text, max_tokens):
            return 'crane'

        with self.assertRaises(ValueError):
            MlxWordlePolicy(
                model=model, tokenizer=tokenizer, generate_fn=generate_fn,
                mode='candidate-assisted',
            )

    def test_legacy_two_arg_call_unsupported(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()

        def generate_fn(m, t, text, max_tokens):
            return 'crane'

        policy = MlxWordlePolicy(model=model, tokenizer=tokenizer, generate_fn=generate_fn)
        with self.assertRaises(TypeError):
            policy(['eerie'], ['eerie'])


class TestModelPolicyLazyImport(unittest.TestCase):
    def test_importing_module_with_fakes_never_imports_mlx_lm(self):
        src_dir = str(Path(__file__).parent.parent / 'src')
        script = textwrap.dedent(f"""
            import sys
            sys.path.insert(0, {src_dir!r})

            class BlockMlxLm:
                def find_spec(self, name, path=None, target=None):
                    if name == 'mlx_lm' or name.startswith('mlx_lm.'):
                        raise ImportError("mlx_lm must not be imported for this test")
                    return None

            sys.meta_path.insert(0, BlockMlxLm())

            from wordle_lm.model_policy import MlxWordlePolicy, MLX_AVAILABLE
            assert MLX_AVAILABLE is False, "expected MLX_AVAILABLE False when mlx_lm is blocked"
            assert 'mlx_lm' not in sys.modules

            class FakeTokenizer:
                def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
                    return 'prompt'

            class FakeModel:
                pass

            def generate_fn(model, tokenizer, text, max_tokens):
                return 'crane'

            policy = MlxWordlePolicy(
                model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            )
            result = policy.select_guess([], [])
            assert result == 'crane'
            assert 'mlx_lm' not in sys.modules

            print("OK")
        """)
        proc = subprocess.run(
            [sys.executable, '-c', script],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn('OK', proc.stdout)


if __name__ == '__main__':
    unittest.main()
