"""
Adversarial coverage for raw-generation provenance and deterministic
caching in the DAgger collector: MlxWordlePolicy structured generation
records, opt-in exact decision caching, diagnostics retention modes, and
StudentProposal-based rollout classification/aggregation. All model
interaction is via injected fake model/tokenizer/generate_fn; no real MLX
load ever happens.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.model_policy import MlxWordlePolicy
from wordle_lm.lexicon import Lexicon
from wordle_lm.expert import ExpertPolicy
from wordle_lm.evaluate import GameRunner
from wordle_lm.rollouts import (
    StudentProposal,
    run_dagger_episode,
    aggregate_training_examples,
    make_student_select_fn,
    BEHAVIOR_STUDENT_NOVEL,
    BEHAVIOR_INVALID_RESCUE,
    PROPOSAL_SOURCE_STRUCTURED_GENERATION,
    PROPOSAL_SOURCE_LEGACY_STRIPPED,
)


class FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        self.calls += 1
        rendered = ''.join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered


class FakeModel:
    pass


def make_lexicon():
    solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
    guesses = solutions + ['abbey', 'hello', 'world', 'stone', 'salty']
    return Lexicon(solutions=solutions, allowed_guesses=guesses)


class TestStructuredGenerationRecord(unittest.TestCase):
    def _policy(self, generate_fn, **kwargs):
        return MlxWordlePolicy(model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn, **kwargs)

    def test_whitespace_changing_output_raw_vs_stripped(self):
        policy = self._policy(lambda m, t, text, mt: '  CRANE\n')
        record = policy.generate_with_record([], [])
        self.assertEqual(record['raw_output'], '  CRANE\n')
        self.assertEqual(record['stripped_output'], 'CRANE')
        self.assertTrue(record['outer_whitespace_changed'])
        self.assertIn('prompt_sha256', record)
        self.assertIn('elapsed_s', record)
        self.assertFalse(record['cache_hit'])

    def test_select_guess_still_returns_stripped_string(self):
        policy = self._policy(lambda m, t, text, mt: '  crane ')
        self.assertEqual(policy.select_guess([], []), 'crane')

    def test_no_whitespace_change_flag_false(self):
        policy = self._policy(lambda m, t, text, mt: 'crane')
        record = policy.generate_with_record([], [])
        self.assertFalse(record['outer_whitespace_changed'])
        self.assertEqual(record['raw_output'], 'crane')


class TestExactDecisionCache(unittest.TestCase):
    def test_repeated_identical_call_hits_cache_once(self):
        calls = []

        def generate_fn(m, t, text, mt):
            calls.append(text)
            return 'crane'

        policy = MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            temp=0.0, enable_cache=True,
        )
        r1 = policy.generate_with_record([], [])
        r2 = policy.generate_with_record([], [])
        self.assertEqual(len(calls), 1)
        self.assertFalse(r1['cache_hit'])
        self.assertTrue(r2['cache_hit'])
        self.assertEqual(policy.cache_stats, {'enabled': True, 'hits': 1, 'misses': 1, 'entries': 1})

    def test_different_prompt_is_a_cache_miss(self):
        calls = []

        def generate_fn(m, t, text, mt):
            calls.append(text)
            return 'crane'

        policy = MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            temp=0.0, enable_cache=True,
        )
        policy.generate_with_record([], [])
        policy.generate_with_record(['abbey'], ['BBBBB'])
        self.assertEqual(len(calls), 2)
        self.assertEqual(policy.cache_stats['misses'], 2)
        self.assertEqual(policy.cache_stats['hits'], 0)
        self.assertEqual(policy.cache_stats['entries'], 2)

    def test_nonzero_temp_cache_rejected(self):
        with self.assertRaises(ValueError):
            MlxWordlePolicy(
                model=FakeModel(), tokenizer=FakeTokenizer(),
                generate_fn=lambda m, t, text, mt: 'crane',
                temp=0.7, enable_cache=True,
            )

    def test_cache_disabled_by_default_calls_every_time(self):
        calls = []

        def generate_fn(m, t, text, mt):
            calls.append(text)
            return 'crane'

        policy = MlxWordlePolicy(model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn)
        policy.generate_with_record([], [])
        policy.generate_with_record([], [])
        self.assertEqual(len(calls), 2)
        self.assertEqual(policy.cache_stats['enabled'], False)


class TestDiagnosticsRetention(unittest.TestCase):
    def _make(self, **kwargs):
        return MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(),
            generate_fn=lambda m, t, text, mt: 'crane', **kwargs,
        )

    def test_full_retention_keeps_everything(self):
        policy = self._make()
        for _ in range(5):
            policy.generate_with_record([], [])
        self.assertEqual(len(policy.diagnostics), 5)

    def test_none_retention_keeps_nothing_but_record_still_returned(self):
        policy = self._make(diagnostics_retention='none')
        record = policy.generate_with_record([], [])
        self.assertEqual(record['stripped_output'], 'crane')
        self.assertEqual(len(policy.diagnostics), 0)

    def test_bounded_retention_caps_entries(self):
        policy = self._make(diagnostics_retention='bounded', diagnostics_max_entries=3)
        for _ in range(10):
            policy.generate_with_record([], [])
        self.assertEqual(len(policy.diagnostics), 3)

    def test_bounded_retention_requires_max_entries(self):
        with self.assertRaises(ValueError):
            self._make(diagnostics_retention='bounded')


class TestStudentProposalClassificationAndAggregation(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.expert = ExpertPolicy(self.lex)

    def test_structured_proposal_whitespace_classified_correctly(self):
        proposal = StudentProposal(
            stripped_output='abbey', classified_output='abbey', raw_output='  abbey\n',
            raw_output_available=True, outer_whitespace_changed=True,
            proposal_source=PROPOSAL_SOURCE_STRUCTURED_GENERATION,
        )
        def student(guesses, feedbacks, candidates, allowed):
            return proposal

        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        attempt = result['attempts'][0]
        self.assertEqual(attempt['behavior'], BEHAVIOR_STUDENT_NOVEL)
        self.assertEqual(attempt['executed_action'], 'abbey')
        self.assertEqual(attempt['raw_student_output'], '  abbey\n')
        self.assertEqual(attempt['stripped_student_output'], 'abbey')
        self.assertTrue(attempt['raw_output_available'])
        self.assertTrue(attempt['outer_whitespace_changed'])
        self.assertEqual(attempt['proposal_source'], PROPOSAL_SOURCE_STRUCTURED_GENERATION)

    def test_persisted_generation_record_excludes_wall_clock_timing(self):
        generation_record = {
            'raw_output': 'abbey',
            'stripped_output': 'abbey',
            'prompt_sha256': 'a' * 64,
            'elapsed_s': 1.2345,
        }
        proposal = StudentProposal(
            stripped_output='abbey', classified_output='abbey', raw_output='abbey',
            generation_record=generation_record,
        )

        def student(guesses, feedbacks, candidates, allowed):
            return proposal

        result = run_dagger_episode(
            self.lex, self.expert, student, 'eerie', max_turns=1
        )
        persisted = result['attempts'][0]['generation_record']
        self.assertEqual(persisted, {
            'raw_output': 'abbey',
            'stripped_output': 'abbey',
            'prompt_sha256': 'a' * 64,
        })
        self.assertEqual(generation_record['elapsed_s'], 1.2345)

    def test_legacy_string_student_marked_raw_unavailable(self):
        def student(guesses, feedbacks, candidates, allowed):
            return 'abbey'

        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        attempt = result['attempts'][0]
        self.assertEqual(attempt['proposal_source'], PROPOSAL_SOURCE_LEGACY_STRIPPED)
        self.assertFalse(attempt['raw_output_available'])
        self.assertIsNone(attempt['raw_student_output'])
        self.assertEqual(attempt['stripped_student_output'], 'abbey')

    def test_invalid_raw_output_still_rescued_via_classified_output(self):
        proposal = StudentProposal(
            stripped_output='not a word', classified_output='not a word',
            raw_output='  not a word  \n', raw_output_available=True,
            outer_whitespace_changed=True,
        )
        def student(guesses, feedbacks, candidates, allowed):
            return proposal

        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        attempt = result['attempts'][0]
        self.assertEqual(attempt['behavior'], BEHAVIOR_INVALID_RESCUE)
        self.assertEqual(attempt['executed_source'], 'expert_rescue')

    def test_aggregation_tracks_raw_and_stripped_counts_separately(self):
        proposal = StudentProposal(
            stripped_output='abbey', classified_output='abbey', raw_output='  abbey\n',
            raw_output_available=True, outer_whitespace_changed=True,
        )
        def student(guesses, feedbacks, candidates, allowed):
            return proposal

        episodes = [run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)]
        examples = aggregate_training_examples(episodes)
        self.assertEqual(len(examples), 1)
        entry = examples[0]
        self.assertIn(repr('  abbey\n'), entry['raw_proposal_counts'])
        self.assertIn(repr('abbey'), entry['stripped_proposal_counts'])

    def test_legacy_student_never_contributes_fake_raw_count(self):
        def student(guesses, feedbacks, candidates, allowed):
            return 'abbey'

        episodes = [run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)]
        examples = aggregate_training_examples(episodes)
        entry = examples[0]
        self.assertEqual(entry['raw_proposal_counts'], {})
        self.assertIn(repr('abbey'), entry['stripped_proposal_counts'])


class TestModelPolicyStructuredProposalIntegration(unittest.TestCase):
    def test_propose_guess_returns_student_proposal_with_generation_record(self):
        def generate_fn(m, t, text, mt):
            return '  abbey\n'

        policy = MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            temp=0.0, enable_cache=True, diagnostics_retention='none',
        )
        proposal = policy.propose_guess([], [], [], [])
        self.assertIsInstance(proposal, StudentProposal)
        self.assertEqual(proposal.raw_output, '  abbey\n')
        self.assertEqual(proposal.stripped_output, 'abbey')
        self.assertTrue(proposal.raw_output_available)
        self.assertTrue(proposal.outer_whitespace_changed)
        self.assertEqual(proposal.proposal_source, PROPOSAL_SOURCE_STRUCTURED_GENERATION)
        self.assertIsNotNone(proposal.generation_record)
        self.assertEqual(len(policy.diagnostics), 0)

    def test_make_student_select_fn_prefers_propose_guess(self):
        def generate_fn(m, t, text, mt):
            return 'abbey'

        policy = MlxWordlePolicy(model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn)
        select_fn = make_student_select_fn(policy)
        result = select_fn([], [], [], [])
        self.assertIsInstance(result, StudentProposal)

    def test_four_arg_collector_integration_with_cache(self):
        calls = []

        def generate_fn(m, t, text, mt):
            calls.append(text)
            return 'abbey'

        lex = make_lexicon()
        expert = ExpertPolicy(lex)
        policy = MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            temp=0.0, enable_cache=True, diagnostics_retention='bounded', diagnostics_max_entries=2,
        )
        student_select_fn = make_student_select_fn(policy)
        result = run_dagger_episode(lex, expert, student_select_fn, 'eerie', max_turns=6)
        self.assertTrue(result['solved'] or result['num_turns'] > 0)
        self.assertGreaterEqual(policy.cache_stats['entries'], 1)
        self.assertLessEqual(len(policy.diagnostics), 2)


class TestEvaluatorBackwardCompatibility(unittest.TestCase):
    def test_evaluator_select_guess_returns_plain_string_unaffected_by_cache_or_retention(self):
        scripted = iter(['eerie'])

        def generate_fn(m, t, text, mt):
            return next(scripted)

        policy = MlxWordlePolicy(
            model=FakeModel(), tokenizer=FakeTokenizer(), generate_fn=generate_fn,
            temp=0.0, enable_cache=True,
        )
        lexicon = make_lexicon()
        runner = GameRunner(lexicon, policy=policy)
        result = runner.run_game('eerie')
        self.assertTrue(result['solved'])
        self.assertEqual(result['guesses'], ['eerie'])


if __name__ == '__main__':
    unittest.main()
