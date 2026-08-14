import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.lexicon import Lexicon
from wordle_lm.expert import ExpertPolicy
from wordle_lm.rollouts import (
    run_dagger_episode,
    collect_dagger_episodes,
    aggregate_training_examples,
    validate_train_targets,
    deterministic_weighted_sample,
    BEHAVIOR_INVALID_RESCUE,
    BEHAVIOR_REPEAT_EXECUTED,
    BEHAVIOR_REPEAT_RESCUE,
    BEHAVIOR_STUDENT_NOVEL,
    REPEAT_POLICY_EXECUTE,
)
FIXTURES = Path(__file__).parent / 'fixtures'
DATASET_MANIFEST_PATH = FIXTURES / 'dataset_manifest.json'


def make_lexicon():
    solutions = ['eerie', 'speed', 'vivid', 'civic', 'robot']
    guesses = solutions + ['abbey', 'hello', 'world', 'stone', 'salty']
    return Lexicon(solutions=solutions, allowed_guesses=guesses)


class TestValidateTrainTargets(unittest.TestCase):
    """
    validate_train_targets is now a thin wrapper over
    wordle_lm.provenance.reconstruct_and_validate_train_targets; detailed
    manifest-validation edge cases live in tests/test_provenance.py. This
    class only checks the wrapper's own contract (source_split gate,
    passthrough of targets_file_targets, return shape).
    """
    def setUp(self):
        # Must match the lexicon dataset_manifest.json was generated from.
        self.lex = Lexicon.from_files(
            FIXTURES / 'solutions.txt', FIXTURES / 'allowed_guesses.txt'
        )
        # Reconstructed train split for tests/fixtures/dataset_manifest.json.
        self.targets = ['eerie', 'robot', 'speed']

    def test_valid_manifest_reconstructs_train_split(self):
        result, provenance = validate_train_targets('train', DATASET_MANIFEST_PATH, self.lex)
        self.assertEqual(result, sorted(self.targets))
        self.assertEqual(provenance['train_targets'], sorted(self.targets))

    def test_source_split_not_train_hard_fails(self):
        with self.assertRaises(ValueError):
            validate_train_targets('valid', DATASET_MANIFEST_PATH, self.lex)
        with self.assertRaises(ValueError):
            validate_train_targets('test', DATASET_MANIFEST_PATH, self.lex)

    def test_matching_targets_file_passes(self):
        result, _ = validate_train_targets(
            'train', DATASET_MANIFEST_PATH, self.lex, targets_file_targets=self.targets,
        )
        self.assertEqual(result, sorted(self.targets))

    def test_partial_targets_file_hard_fails(self):
        with self.assertRaises(ValueError):
            validate_train_targets(
                'train', DATASET_MANIFEST_PATH, self.lex, targets_file_targets=self.targets[:1],
            )


class FakeStudent:
    """Deterministic scripted student: returns queued outputs, then repeats the last one."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def __call__(self, guesses, feedbacks, candidates, allowed):
        idx = min(self.calls, len(self.outputs) - 1)
        self.calls += 1
        return self.outputs[idx]


class TestRunDaggerEpisode(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.expert = ExpertPolicy(self.lex)

    def test_invalid_output_is_rescued_and_episode_advances(self):
        student = FakeStudent([12345, 'notaword!', 'xx'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=3)

        first_attempt = result['attempts'][0]
        self.assertEqual(first_attempt['behavior'], BEHAVIOR_INVALID_RESCUE)
        self.assertEqual(first_attempt['executed_source'], 'expert_rescue')
        self.assertEqual(first_attempt['executed_action'], first_attempt['expert_action'])
        self.assertIsNotNone(first_attempt['diagnostic'])
        # Episode must still advance (never stall on a rescue) until solved or capped.
        self.assertLessEqual(len(result['attempts']), 3)
        self.assertTrue(result['solved'] or len(result['attempts']) == 3)

    def test_out_of_lexicon_word_is_rescued(self):
        student = FakeStudent(['zzzzz'])  # valid format, not in allowed_guesses
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        attempt = result['attempts'][0]
        self.assertEqual(attempt['behavior'], BEHAVIOR_INVALID_RESCUE)
        self.assertEqual(attempt['executed_source'], 'expert_rescue')

    def test_repeat_output_is_rescued_not_looped(self):
        # 'abbey' is legal; force the student to repeat it every turn.
        student = FakeStudent(['abbey', 'abbey', 'abbey'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=3)

        first = result['attempts'][0]
        self.assertEqual(first['behavior'], BEHAVIOR_STUDENT_NOVEL)
        self.assertEqual(first['executed_action'], 'abbey')

        second = result['attempts'][1]
        self.assertEqual(second['behavior'], BEHAVIOR_REPEAT_RESCUE)
        self.assertEqual(second['executed_source'], 'expert_rescue')
        self.assertNotEqual(second['executed_action'], 'abbey')
        # Game must advance (no infinite loop) until solved or capped.
        self.assertLessEqual(len(result['attempts']), 3)
        self.assertTrue(result['solved'] or len(result['attempts']) == 3)

    def test_repeat_output_can_be_executed_into_observable_history(self):
        student = FakeStudent(['abbey', 'abbey', 'abbey'])
        result = run_dagger_episode(
            self.lex,
            self.expert,
            student,
            'eerie',
            max_turns=3,
            repeat_policy=REPEAT_POLICY_EXECUTE,
        )

        first, second, third = result['attempts']
        self.assertEqual(first['behavior'], BEHAVIOR_STUDENT_NOVEL)
        self.assertEqual(second['behavior'], BEHAVIOR_REPEAT_EXECUTED)
        self.assertEqual(second['executed_action'], 'abbey')
        self.assertEqual(second['executed_source'], 'student_repeat')
        self.assertEqual(second['repeat_policy'], REPEAT_POLICY_EXECUTE)
        self.assertEqual(first['feedback'], second['feedback'])
        # The next teacher-labelled state contains the repeat instead of an
        # expert rescue, which is the r2 history-conditioning intervention.
        self.assertEqual(
            result['training_examples'][2]['guesses'],
            ['abbey', 'abbey'],
        )
        self.assertEqual(
            result['training_examples'][2]['feedbacks'],
            [first['feedback'], second['feedback']],
        )
        # Replaying an identical legal guess/feedback pair is idempotent for
        # candidates even though it creates a distinct observable history.
        self.assertEqual(
            result['training_examples'][1]['candidate_sha256'],
            result['training_examples'][2]['candidate_sha256'],
        )
        self.assertEqual(
            result['training_examples'][1]['candidate_count'],
            result['training_examples'][2]['candidate_count'],
        )
        self.assertEqual(third['executed_source'], 'student_repeat')
        self.assertFalse(result['had_rescue'])
        self.assertEqual(result['rescue_count'], 0)

    def test_invalid_output_is_still_rescued_under_execute_policy(self):
        student = FakeStudent(['???'])
        result = run_dagger_episode(
            self.lex,
            self.expert,
            student,
            'eerie',
            max_turns=1,
            repeat_policy=REPEAT_POLICY_EXECUTE,
        )
        attempt = result['attempts'][0]
        self.assertEqual(attempt['behavior'], BEHAVIOR_INVALID_RESCUE)
        self.assertEqual(attempt['executed_source'], 'expert_rescue')
        self.assertEqual(attempt['executed_action'], attempt['expert_action'])

    def test_unknown_repeat_policy_hard_fails_before_student_call(self):
        student = FakeStudent(['abbey'])
        with self.assertRaisesRegex(ValueError, 'repeat_policy'):
            run_dagger_episode(
                self.lex, self.expert, student, 'eerie', repeat_policy='unknown'
            )
        self.assertEqual(student.calls, 0)

        with self.assertRaisesRegex(ValueError, 'repeat_policy'):
            run_dagger_episode(
                self.lex, self.expert, student, 'eerie', repeat_policy=[]
            )
        self.assertEqual(student.calls, 0)

    def test_novel_legal_action_is_executed_as_student_and_advances_state(self):
        student = FakeStudent(['abbey'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        attempt = result['attempts'][0]
        self.assertEqual(attempt['behavior'], BEHAVIOR_STUDENT_NOVEL)
        self.assertEqual(attempt['executed_source'], 'student')
        self.assertEqual(attempt['executed_action'], 'abbey')
        self.assertEqual(result['num_turns'], 1)

    def test_rescued_solve_is_not_counted_as_student_source(self):
        # Student always outputs an invalid token; expert must eventually solve via rescue.
        student = FakeStudent(['???'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=6)
        self.assertTrue(result['solved'])
        for attempt in result['attempts']:
            self.assertNotEqual(attempt['executed_source'], 'student')

    def test_one_expert_label_per_nonterminal_state(self):
        student = FakeStudent(['abbey'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=6)
        self.assertEqual(len(result['training_examples']), len(result['attempts']))
        for ex, attempt in zip(result['training_examples'], result['attempts']):
            self.assertEqual(ex['turn'], attempt['turn'])
            self.assertEqual(ex['target'], 'eerie')
            self.assertNotIn('Target:', ex['raw_prompt'])

    def test_target_not_a_solution_hard_fails(self):
        student = FakeStudent(['abbey'])
        with self.assertRaises(ValueError):
            run_dagger_episode(self.lex, self.expert, student, 'hello', max_turns=1)

    def test_max_turns_cap_respected(self):
        student = FakeStudent(['salty'])
        result = run_dagger_episode(self.lex, self.expert, student, 'robot', max_turns=6)
        self.assertLessEqual(result['num_turns'], 6)


class TestAggregateTrainingExamples(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.expert = ExpertPolicy(self.lex)

    def test_duplicate_states_aggregate_with_occurrence_and_behavior_counts(self):
        # Both episodes' turn-0 state is identical (empty history), so their
        # turn-0 expert-label example must collapse into one aggregated entry.
        student = FakeStudent(['abbey'])
        episodes = collect_dagger_episodes(self.lex, self.expert, student, ['eerie', 'speed'], max_turns=1)
        examples = aggregate_training_examples(episodes)

        root_examples = [e for e in examples if e['raw_prompt'] == episodes[0]['training_examples'][0]['raw_prompt']]
        self.assertEqual(len(root_examples), 1)
        root = root_examples[0]
        self.assertEqual(root['occurrence_count'], 2)
        self.assertEqual(root['episodes'], sorted(['eerie', 'speed']))
        self.assertEqual(root['source_split'], 'train')
        self.assertIn(BEHAVIOR_STUDENT_NOVEL, root['behavior_counts'])
        self.assertEqual(root['behavior_counts'][BEHAVIOR_STUDENT_NOVEL], 2)

    def test_determinism_across_runs_and_episode_order(self):
        # History-aware (not call-count-based) so results don't depend on episode order.
        def history_student(guesses, feedbacks, candidates, allowed):
            outputs = ['abbey', 'stone']
            return outputs[min(len(guesses), len(outputs) - 1)]

        episodes1 = collect_dagger_episodes(self.lex, self.expert, history_student, ['eerie', 'speed'], max_turns=2)
        episodes2 = collect_dagger_episodes(self.lex, self.expert, history_student, ['speed', 'eerie'], max_turns=2)

        ex1 = aggregate_training_examples(episodes1)
        ex2 = aggregate_training_examples(list(reversed(episodes2)))

        self.assertEqual(ex1, ex2)

    def test_output_sorted_deterministically_by_key(self):
        student = FakeStudent(['abbey', 'stone'])
        episodes = collect_dagger_episodes(self.lex, self.expert, student, ['eerie', 'speed', 'vivid'], max_turns=2)
        examples = aggregate_training_examples(episodes)
        keys = [(e['state_hash'], e['teacher_action']) for e in examples]
        self.assertEqual(keys, sorted(keys))

    def test_repeat_execution_aggregation_preserves_behavior_and_source(self):
        student = FakeStudent(['abbey', 'abbey'])
        episodes = collect_dagger_episodes(
            self.lex,
            self.expert,
            student,
            ['eerie'],
            max_turns=2,
            repeat_policy=REPEAT_POLICY_EXECUTE,
        )
        examples = aggregate_training_examples(episodes)
        repeated_state = next(example for example in examples if example['turn'] == 1)
        self.assertEqual(
            repeated_state['behavior_counts'],
            {BEHAVIOR_REPEAT_EXECUTED: 1},
        )
        self.assertEqual(
            repeated_state['executed_source_counts'],
            {'student_repeat': 1},
        )


class RepeatingExpert:
    """Fake expert that always proposes the same fixed word, to exercise fail-closed teacher-label integrity."""

    def __init__(self, word):
        self.word = word

    def choose_guess(self, candidates, allowed):
        return self.word


class IllegalExpert:
    def choose_guess(self, candidates, allowed):
        return 'zzzzz'


class TestExpertLabelIntegrity(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()

    def test_expert_repeating_seen_word_fails_closed(self):
        expert = RepeatingExpert('abbey')
        student = FakeStudent(['abbey', 'stone'])
        with self.assertRaises(ValueError):
            run_dagger_episode(self.lex, expert, student, 'eerie', max_turns=3)

    def test_expert_illegal_guess_fails_closed(self):
        expert = IllegalExpert()
        student = FakeStudent(['abbey'])
        with self.assertRaises(ValueError):
            run_dagger_episode(self.lex, expert, student, 'eerie', max_turns=1)


class TestCandidateReplayInvariants(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.expert = ExpertPolicy(self.lex)

    def test_target_retained_in_candidates_every_turn(self):
        from wordle_lm.rollouts import reconstruct_candidates
        student = FakeStudent(['abbey', 'stone'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=3)
        guesses, feedbacks = [], []
        for attempt in result['attempts']:
            candidates_before = reconstruct_candidates(self.lex, guesses, feedbacks)
            self.assertIn('eerie', candidates_before)
            guesses.append(attempt['executed_action'])
            feedbacks.append(attempt['feedback'])

    def test_candidate_sha256_recorded_and_stable(self):
        student = FakeStudent(['abbey'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=1)
        ex = result['training_examples'][0]
        self.assertIn('candidate_sha256', ex)
        self.assertEqual(ex['candidate_count'], len(self.lex.sorted_solutions()))

    def test_corrupted_incremental_candidates_are_caught(self):
        # Monkeypatch the module-level replay helper to silently return a
        # wrong (drifted) candidate set; the pre-action cross-check must
        # catch the mismatch against the incrementally-maintained set.
        import wordle_lm.rollouts as rollouts_module
        original = rollouts_module.reconstruct_candidates

        def corrupting_reconstruct(lexicon, guesses, feedbacks):
            result = original(lexicon, guesses, feedbacks)
            return result + ['bogus']

        rollouts_module.reconstruct_candidates = corrupting_reconstruct
        try:
            student = FakeStudent(['abbey'])
            with self.assertRaises(ValueError):
                run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=6)
        finally:
            rollouts_module.reconstruct_candidates = original


class TestHonestOutcomeFields(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()
        self.expert = ExpertPolicy(self.lex)

    def test_all_invalid_but_expert_rescued_solve(self):
        student = FakeStudent(['???'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=6)
        self.assertTrue(result['solved'])
        self.assertTrue(result['had_rescue'])
        self.assertTrue(result['intervention_solved'])
        self.assertFalse(result['rescue_free_solved'])
        self.assertEqual(result['rescue_count'], len(result['attempts']))
        self.assertEqual(result['terminal_action_source'], 'expert_rescue')
        self.assertEqual(result['raw_counterfactual_solve'], 'unobservable_after_intervention')

    def test_fully_rescue_free_student_trajectory(self):
        # Mirror the expert exactly: always novel, legal, unseen -> never rescued.
        mirror = ExpertPolicy(self.lex)
        def student(guesses, feedbacks, candidates, allowed):
            return mirror.choose_guess(candidates, allowed)

        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=6)
        self.assertFalse(result['had_rescue'])
        self.assertEqual(result['rescue_count'], 0)
        self.assertEqual(result['intervention_turns'], [])
        self.assertEqual(result['raw_counterfactual_solve'], 'not_applicable_no_intervention')
        if result['solved']:
            self.assertTrue(result['rescue_free_solved'])
            self.assertFalse(result['intervention_solved'])
            self.assertEqual(result['terminal_action_source'], 'student')

    def test_manifest_uses_honest_names_not_bare_solved(self):
        from wordle_lm.rollouts import build_collection_manifest
        student = FakeStudent(['???'])
        episodes = collect_dagger_episodes(self.lex, self.expert, student, ['eerie'], max_turns=6)
        examples = aggregate_training_examples(episodes)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / 'out.jsonl'
            out_path.write_text('')
            manifest = build_collection_manifest(
                seed=1, cli_args={}, lexicon=self.lex, targets=['eerie'],
                examples=examples, episodes=episodes, student_identity={'kind': 'fixed'},
                source_split='train', output_jsonl_path=out_path,
                dataset_provenance={
                    'manifest_path': 'x', 'manifest_sha256': 'x',
                    'train_targets': [], 'valid_targets': [], 'test_targets': [],
                    'intersections': {'train_valid': [], 'train_test': [], 'valid_test': []},
                },
            )
        outcomes = manifest['episode_outcomes']
        self.assertNotIn('solved', outcomes)
        self.assertNotIn('solved_count', outcomes)
        self.assertIn('rescue_free_solved', outcomes)
        self.assertIn('intervention_solved', outcomes)
        self.assertIn('total_rescue_count', outcomes)

    def test_manifest_rejects_mislabeled_episode_policy(self):
        from wordle_lm.rollouts import build_collection_manifest
        student = FakeStudent(['abbey'])
        episodes = collect_dagger_episodes(
            self.lex, self.expert, student, ['eerie'], max_turns=1
        )
        episodes[0]['repeat_policy'] = REPEAT_POLICY_EXECUTE
        examples = aggregate_training_examples(episodes)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / 'out.jsonl'
            out_path.write_text('')
            with self.assertRaisesRegex(ValueError, 'Episode 0 repeat_policy'):
                build_collection_manifest(
                    seed=1, cli_args={}, lexicon=self.lex, targets=['eerie'],
                    examples=examples, episodes=episodes,
                    student_identity={'kind': 'fixed'}, source_split='train',
                    output_jsonl_path=out_path,
                    dataset_provenance={
                        'manifest_path': 'x', 'manifest_sha256': 'x',
                        'train_targets': [], 'valid_targets': [], 'test_targets': [],
                        'intersections': {
                            'train_valid': [], 'train_test': [], 'valid_test': [],
                        },
                    },
                )


class TestAggregateFailsClosedOnConflict(unittest.TestCase):
    def _episode(self, state_hash, teacher_action, raw_prompt, turn=0, target='eerie',
                 guesses=None, feedbacks=None, candidate_sha256='sha', candidate_count=5):
        example = {
            'state_hash': state_hash,
            'teacher_action': teacher_action,
            'raw_prompt': raw_prompt,
            'prompt_mode': 'raw-history',
            'turn': turn,
            'target': target,
            'guesses': guesses or [],
            'feedbacks': feedbacks or [],
            'candidate_sha256': candidate_sha256,
            'candidate_count': candidate_count,
        }
        attempt = {
            'turn': turn, 'state_hash': state_hash, 'raw_student_output': 'abbey',
            'behavior': BEHAVIOR_STUDENT_NOVEL, 'executed_action': 'abbey',
            'executed_source': 'student', 'expert_action': teacher_action,
            'feedback': 'BBBBB', 'diagnostic': None,
        }
        return {'target': target, 'attempts': [attempt], 'training_examples': [example], 'solved': False}

    def test_conflicting_teacher_action_for_same_state_hash_fails(self):
        ep1 = self._episode('h1', 'stone', 'prompt-A')
        ep2 = self._episode('h1', 'salty', 'prompt-A')
        with self.assertRaises(ValueError):
            aggregate_training_examples([ep1, ep2])

    def test_conflicting_prompt_for_same_state_hash_fails(self):
        ep1 = self._episode('h1', 'stone', 'prompt-A')
        ep2 = self._episode('h1', 'stone', 'prompt-B')
        with self.assertRaises(ValueError):
            aggregate_training_examples([ep1, ep2])

    def test_conflicting_candidate_hash_for_same_state_hash_fails(self):
        ep1 = self._episode('h1', 'stone', 'prompt-A', candidate_sha256='shaA')
        ep2 = self._episode('h1', 'stone', 'prompt-A', candidate_sha256='shaB')
        with self.assertRaises(ValueError):
            aggregate_training_examples([ep1, ep2])

    def test_consistent_duplicate_states_aggregate_cleanly(self):
        ep1 = self._episode('h1', 'stone', 'prompt-A', target='eerie')
        ep2 = self._episode('h1', 'stone', 'prompt-A', target='speed')
        results = aggregate_training_examples([ep1, ep2])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['occurrence_count'], 2)
        self.assertEqual(results[0]['episodes'], ['eerie', 'speed'])


class TestDuplicateLetterMultiTurn(unittest.TestCase):
    """Duplicate-letter feedback correctness across multi-turn episodes."""

    def setUp(self):
        solutions = ['eerie', 'civic', 'vivid']
        guesses = solutions + ['abbey', 'aabbc', 'eeeee']
        self.lex = Lexicon(solutions=solutions, allowed_guesses=guesses)
        self.expert = ExpertPolicy(self.lex)

    def test_duplicate_letter_guess_after_novel_student_action(self):
        student = FakeStudent(['eeeee', 'abbey'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=2)
        first = result['attempts'][0]
        self.assertEqual(first['executed_action'], 'eeeee')
        self.assertEqual(first['feedback'], 'GGBBG')

    def test_duplicate_letter_guess_after_rescue(self):
        # 'eeeee' then an invalid token forces a rescue; verify feedback for
        # the duplicate-letter guess stays independently verified afterward.
        student = FakeStudent(['eeeee', '???'])
        result = run_dagger_episode(self.lex, self.expert, student, 'eerie', max_turns=2)
        first, second = result['attempts'][0], result['attempts'][1]
        self.assertEqual(first['feedback'], 'GGBBG')
        self.assertEqual(second['executed_source'], 'expert_rescue')


class TestDeterministicWeightedSample(unittest.TestCase):
    def test_repeatable_for_fixed_inputs(self):
        pool = ['a', 'b', 'c']
        s1 = deterministic_weighted_sample(pool, 7, seed=1)
        s2 = deterministic_weighted_sample(pool, 7, seed=1)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 7)

    def test_max_item_repeats_caps_single_item_and_prevents_monoculture(self):
        pool = ['only-item']
        sampled = deterministic_weighted_sample(pool, 10, seed=1, max_item_repeats=1)
        self.assertEqual(sampled, ['only-item'])  # capped, not repeated 10x

    def test_empty_pool_or_zero_quota(self):
        self.assertEqual(deterministic_weighted_sample([], 5, seed=1), [])
        self.assertEqual(deterministic_weighted_sample(['a'], 0, seed=1), [])


if __name__ == '__main__':
    unittest.main()
