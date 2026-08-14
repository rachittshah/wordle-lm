import copy
import hashlib
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.data import DEFAULT_PROMPT_MODE  # noqa: E402
from wordle_lm.expert import ExpertPolicy  # noqa: E402
from wordle_lm.history_contrast import (
    CANONICAL_MIN_UNIQUE_PAIRS,
    CANONICAL_PAIR_COUNT,
    CANONICAL_PAIR_POOL_OCCURRENCES,
    CANONICAL_PAIR_POOL_UNIQUE,
    CANONICAL_PAIR_TICKET_CAPACITY,
    CANONICAL_TOTAL_ROWS,
    HistoryContrastError,
    canonical_json_sha256,
    dedupe_replay_states,
    materialize_aligned_arms,
    reconcile_collection,
    sample_pair_tickets,
    sample_shared_replay,
    validate_aligned_arms,
    validate_exact_teacher_actions,
)  # noqa: E402
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.prompts import PromptBuilder  # noqa: E402
from wordle_lm.rollouts import (
    BEHAVIOR_REPEAT_EXECUTED,
    REPEAT_POLICY_EXECUTE,
    aggregate_training_examples,
    run_dagger_episode,
)  # noqa: E402


def _execute_collection_fixture():
    """Two targets share one observed repeat transition with two occurrences."""

    lexicon = Lexicon(
        solutions=["vivid", "civic"],
        allowed_guesses=["vivid", "civic", "abbey"],
    )
    expert = ExpertPolicy(lexicon)

    def fixed_abbey(guesses, feedbacks, candidates, allowed):
        return "abbey"

    episodes = [
        run_dagger_episode(
            lexicon,
            expert,
            fixed_abbey,
            target,
            max_turns=3,
            repeat_policy=REPEAT_POLICY_EXECUTE,
        )
        for target in lexicon.solutions
    ]
    states = aggregate_training_examples(episodes)
    behavior_counts = Counter(
        attempt["behavior"]
        for episode in episodes
        for attempt in episode["attempts"]
    )
    solved = sum(episode["solved"] for episode in episodes)
    manifest = {
        "manifest_schema_version": 2,
        "repeat_policy": REPEAT_POLICY_EXECUTE,
        "episode_count": len(episodes),
        "unique_training_examples": len(states),
        "total_expert_labels_emitted": sum(
            len(episode["attempts"]) for episode in episodes
        ),
        "behavior_counts": dict(sorted(behavior_counts.items())),
        "episode_outcomes": {
            "rescue_free_solved": sum(
                episode["rescue_free_solved"] for episode in episodes
            ),
            "intervention_solved": sum(
                episode["intervention_solved"] for episode in episodes
            ),
            "games_with_rescue": sum(episode["had_rescue"] for episode in episodes),
            "total_rescue_count": sum(
                episode["rescue_count"] for episode in episodes
            ),
            "total_executed_repeat_count": behavior_counts[
                BEHAVIOR_REPEAT_EXECUTED
            ],
            "unsolved": len(episodes) - solved,
        },
    }
    return lexicon, expert, states, episodes, manifest


def _fake_state(
    name,
    *,
    turn=2,
    candidate_count=2,
    teacher="civic",
    guesses=None,
    feedbacks=None,
    candidate_sha256=None,
):
    guesses = ["vivid"] * turn if guesses is None else list(guesses)
    feedbacks = ["BBBBB"] * turn if feedbacks is None else list(feedbacks)
    return {
        "state_hash": hashlib.sha256(name.encode()).hexdigest(),
        "raw_prompt": PromptBuilder().build_raw_history_prompt(guesses, feedbacks),
        "prompt_mode": DEFAULT_PROMPT_MODE,
        "turn": turn,
        "guesses": guesses,
        "feedbacks": feedbacks,
        "candidate_count": candidate_count,
        "candidate_sha256": candidate_sha256
        or hashlib.sha256(f"candidates:{name}".encode()).hexdigest(),
        "teacher_action": teacher,
        "episodes": ["vivid"],
        "source_split": "train",
        "source_pool": "dagger",
        "selection_stratum": "fixture",
    }


def _fake_pair(name, occurrence_count=1, *, anchor_turn=1):
    feedback = "BBBBB"
    episodes = [f"episode-{name}-{index}" for index in range(occurrence_count)]
    anchor = _fake_state(
        f"{name}:anchor",
        turn=anchor_turn,
        guesses=["abbey"] * anchor_turn,
        feedbacks=[feedback] * anchor_turn,
        candidate_sha256=hashlib.sha256(f"{name}:candidates".encode()).hexdigest(),
    )
    successor = _fake_state(
        f"{name}:successor",
        turn=anchor_turn + 1,
        guesses=anchor["guesses"] + ["abbey"],
        feedbacks=anchor["feedbacks"] + [feedback],
        candidate_sha256=anchor["candidate_sha256"],
    )
    anchor["episodes"] = list(episodes)
    successor["episodes"] = list(episodes)
    payload = {
        "anchor_state_hash": anchor["state_hash"],
        "successor_state_hash": successor["state_hash"],
        "executed_action": "abbey",
        "feedback": feedback,
    }
    return {
        "pair_id": canonical_json_sha256(payload),
        **payload,
        "anchor_turn": anchor_turn,
        "occurrence_count": occurrence_count,
        "episodes": episodes,
        "candidate_count": anchor["candidate_count"],
        "candidate_sha256": anchor["candidate_sha256"],
        "teacher_action": anchor["teacher_action"],
        "anchor": anchor,
        "successor": successor,
    }


class TestCollectionReconciliation(unittest.TestCase):
    def test_reconciles_every_attempt_and_extracts_only_observed_pairs(self):
        lexicon, _, states, episodes, manifest = _execute_collection_fixture()

        state_index, pairs, report = reconcile_collection(
            states,
            episodes,
            manifest,
            lexicon=lexicon,
            train_targets=set(lexicon.solutions),
            max_turns=3,
        )

        self.assertEqual(len(state_index), 3)
        self.assertEqual(report["attempts"], 6)
        self.assertTrue(report["all_attempts_reconciled"])
        self.assertTrue(report["all_states_reconciled"])
        self.assertEqual(report["eligible_unique_pairs"], 1)
        self.assertEqual(report["eligible_pair_occurrences"], 2)
        self.assertEqual(report["excluded_repeat_occurrences"], {"no_successor": 2})
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair["occurrence_count"], 2)
        self.assertEqual(pair["episodes"], sorted(lexicon.solutions))
        self.assertEqual(pair["anchor"]["teacher_action"], pair["successor"]["teacher_action"])
        self.assertEqual(pair["anchor"]["candidate_sha256"], pair["successor"]["candidate_sha256"])
        self.assertEqual(
            pair["successor"]["guesses"],
            pair["anchor"]["guesses"] + [pair["executed_action"]],
        )

    def test_episode_and_state_tampering_fail_closed(self):
        lexicon, _, states, episodes, manifest = _execute_collection_fixture()
        cases = []

        bad = copy.deepcopy(episodes)
        bad[0]["attempts"][1]["state_hash"] = "0" * 64
        cases.append((states, bad, manifest, "state_hash mismatch"))

        bad = copy.deepcopy(episodes)
        bad[0]["attempts"][1]["expert_action"] = "abbey"
        cases.append((states, bad, manifest, "teacher mismatch"))

        bad = copy.deepcopy(episodes)
        bad[0]["attempts"][1]["executed_source"] = "student"
        cases.append((states, bad, manifest, "executed_source mismatch"))

        bad_states = copy.deepcopy(states)
        bad_states[0]["occurrence_count"] += 1
        cases.append((bad_states, episodes, manifest, "occurrence_count"))

        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["total_expert_labels_emitted"] += 1
        cases.append((states, episodes, bad_manifest, "expert-label count"))

        for state_rows, episode_rows, collection_manifest, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(HistoryContrastError, message):
                    reconcile_collection(
                        state_rows,
                        episode_rows,
                        collection_manifest,
                        lexicon=lexicon,
                        train_targets=set(lexicon.solutions),
                        max_turns=3,
                    )

    def test_requires_exact_train_coverage_schema2_and_execute_policy(self):
        lexicon, _, states, episodes, manifest = _execute_collection_fixture()

        with self.assertRaisesRegex(HistoryContrastError, "exact frozen train"):
            reconcile_collection(
                states,
                episodes[:1],
                {**manifest, "episode_count": 1},
                lexicon=lexicon,
                train_targets=set(lexicon.solutions),
                max_turns=3,
            )
        with self.assertRaisesRegex(HistoryContrastError, "schema 2"):
            reconcile_collection(
                states,
                episodes,
                {**manifest, "manifest_schema_version": 1},
                lexicon=lexicon,
                train_targets=set(lexicon.solutions),
                max_turns=3,
            )
        with self.assertRaisesRegex(HistoryContrastError, "repeat_policy='execute'"):
            reconcile_collection(
                states,
                episodes,
                {**manifest, "repeat_policy": "rescue"},
                lexicon=lexicon,
                train_targets=set(lexicon.solutions),
                max_turns=3,
            )

    def test_exact_teacher_actions_are_independently_recomputed(self):
        lexicon, expert, states, _, _ = _execute_collection_fixture()
        report = validate_exact_teacher_actions(states, lexicon=lexicon, expert_policy=expert)
        self.assertEqual(report["states_verified"], len(states))
        self.assertTrue(report["exact_expert_actions_recomputed"])

        tampered = copy.deepcopy(states)
        record = tampered[-1]
        record["teacher_action"] = next(
            word for word in lexicon.allowed_guesses if word != record["teacher_action"]
        )
        with self.assertRaisesRegex(HistoryContrastError, "Teacher action mismatch"):
            validate_exact_teacher_actions(
                tampered,
                lexicon=lexicon,
                expert_policy=expert,
            )

    def test_replay_deduplication_rejects_conflicting_semantics(self):
        row = _fake_state("dedupe")
        duplicate = copy.deepcopy(row)
        self.assertEqual(dedupe_replay_states([row, duplicate]), [row])

        duplicate["teacher_action"] = "vivid"
        with self.assertRaisesRegex(HistoryContrastError, "conflicting semantics"):
            dedupe_replay_states([row, duplicate])


class TestDeterministicSampling(unittest.TestCase):
    def _replay_pool(self):
        return [
            _fake_state("root", turn=0, guesses=[], feedbacks=[], candidate_count=8),
            _fake_state("turn1-a", turn=1, candidate_count=4),
            _fake_state("turn1-b", turn=1, candidate_count=3),
            _fake_state("later-a", turn=2, candidate_count=4),
            _fake_state("later-b", turn=3, candidate_count=2),
            _fake_state("singleton-a", turn=2, candidate_count=1),
            _fake_state("singleton-b", turn=4, candidate_count=1),
        ]

    def test_shared_quota_selection_is_deterministic_capped_and_nonredistributing(self):
        quotas = {
            "root": 2,
            "turn1_non_singleton": 3,
            "later_non_singleton": 4,
            "singleton": 2,
        }
        caps = {
            "root": 2,
            "turn1_non_singleton": 2,
            "later_non_singleton": 2,
            "singleton": 1,
        }
        first, first_report = sample_shared_replay(
            self._replay_pool(), seed=19, quotas=quotas, caps=caps
        )
        second, second_report = sample_shared_replay(
            list(reversed(self._replay_pool())), seed=19, quotas=quotas, caps=caps
        )
        def signature(rows):
            return [
                (row["category"], row["repeat_index"], row["state"]["state_hash"])
                for row in rows
            ]
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first_report, second_report)
        self.assertEqual(first_report["rows"], sum(quotas.values()))
        self.assertFalse(first_report["silent_redistribution"])
        for category, stats in first_report["categories"].items():
            self.assertLessEqual(stats["max_selected_state_repeats"], caps[category])

        short = dict(quotas)
        short["singleton"] = 3
        with self.assertRaisesRegex(HistoryContrastError, "singleton capacity"):
            sample_shared_replay(
                self._replay_pool(), quotas=short, caps=caps
            )

    def test_canonical_census_is_not_silently_relaxed_for_fixtures(self):
        with self.assertRaisesRegex(HistoryContrastError, "Canonical shared pool census"):
            sample_shared_replay(self._replay_pool())

        quotas = {category: 1 for category in (
            "root", "turn1_non_singleton", "later_non_singleton", "singleton"
        )}
        caps = dict(quotas)
        rows, report = sample_shared_replay(
            self._replay_pool(), quotas=quotas, caps=caps
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(report["rows"], 4)

    def test_pair_tickets_are_deterministic_and_never_fabricated(self):
        pairs = [
            _fake_pair("a", 3),
            _fake_pair("b", 2),
            _fake_pair("c", 1),
            _fake_pair("d", 4),
        ]
        first, first_report = sample_pair_tickets(
            pairs,
            quota=7,
            max_pair_repeats=2,
            min_unique_pairs=4,
            seed=7,
        )
        second, second_report = sample_pair_tickets(
            list(reversed(pairs)),
            quota=7,
            max_pair_repeats=2,
            min_unique_pairs=4,
            seed=7,
        )
        def signature(rows):
            return [
                (row["pair"]["pair_id"], row["repeat_index"], row["source_episode"])
                for row in rows
            ]
        self.assertEqual(signature(first), signature(second))
        self.assertEqual(first_report, second_report)
        self.assertEqual(first_report["fabricated_tickets"], 0)
        selected = Counter(row["pair"]["pair_id"] for row in first)
        observed = {pair["pair_id"]: pair["occurrence_count"] for pair in pairs}
        self.assertTrue(all(count <= observed[pair_id] for pair_id, count in selected.items()))
        self.assertLessEqual(max(selected.values()), 2)

        with self.assertRaisesRegex(HistoryContrastError, "capacity"):
            sample_pair_tickets(
                pairs,
                quota=5,
                max_pair_repeats=1,
                min_unique_pairs=1,
            )

        bad = copy.deepcopy(pairs)
        bad[0]["occurrence_count"] += 1
        with self.assertRaisesRegex(HistoryContrastError, "linkage mismatch"):
            sample_pair_tickets(
                bad,
                quota=1,
                max_pair_repeats=1,
                min_unique_pairs=1,
            )

    def test_canonical_pair_census_retains_all_444_observed_pairs(self):
        occurrence_counts = [175, *([5] * 145), 2, *([1] * 297)]
        self.assertEqual(len(occurrence_counts), CANONICAL_PAIR_POOL_UNIQUE)
        self.assertEqual(sum(occurrence_counts), CANONICAL_PAIR_POOL_OCCURRENCES)
        self.assertEqual(
            sum(min(count, 5) for count in occurrence_counts),
            CANONICAL_PAIR_TICKET_CAPACITY,
        )
        pairs = [
            _fake_pair(f"canonical-{index}", occurrence_count)
            for index, occurrence_count in enumerate(occurrence_counts)
        ]

        tickets, report = sample_pair_tickets(pairs)

        self.assertEqual(len(tickets), CANONICAL_PAIR_COUNT)
        self.assertEqual(report["minimum_unique_pairs"], CANONICAL_MIN_UNIQUE_PAIRS)
        self.assertEqual(report["unique_pair_pool"], CANONICAL_PAIR_POOL_UNIQUE)
        self.assertEqual(
            report["observed_pair_occurrences"],
            CANONICAL_PAIR_POOL_OCCURRENCES,
        )
        self.assertEqual(
            report["capped_ticket_capacity"],
            CANONICAL_PAIR_TICKET_CAPACITY,
        )
        self.assertEqual(report["selected_unique_pairs"], CANONICAL_PAIR_POOL_UNIQUE)
        self.assertEqual(report["fabricated_tickets"], 0)


class TestAlignedMaterialization(unittest.TestCase):
    @staticmethod
    def _tickets(shared_count, pair_count):
        shared = [
            {
                "category": "later_non_singleton",
                "repeat_index": 0,
                "state": _fake_state(f"shared-{index}"),
            }
            for index in range(shared_count)
        ]
        pairs = [
            {
                "pair": _fake_pair(f"pair-{index}"),
                "repeat_index": 0,
                "source_episode": f"episode-pair-{index}-0",
            }
            for index in range(pair_count)
        ]
        return shared, pairs

    def test_canonical_4096_rows_and_1024_pairs_are_aligned_and_adjacent(self):
        shared, pairs = self._tickets(2048, CANONICAL_PAIR_COUNT)
        arms, alignment = materialize_aligned_arms(shared, pairs)

        self.assertEqual(alignment["rows_per_arm"], CANONICAL_TOTAL_ROWS)
        self.assertEqual(alignment["differing_user_prompt_rows"], CANONICAL_PAIR_COUNT)
        self.assertTrue(alignment["identical_assistant_target_stream"])
        self.assertTrue(alignment["identical_candidate_identity_stream"])
        self.assertEqual(
            [row["slot_id"] for row in arms["contrast"]["provenance"]],
            [row["slot_id"] for row in arms["anchor_control"]["provenance"]],
        )

        pair_rows = [
            (index, row)
            for index, row in enumerate(arms["contrast"]["provenance"])
            if row["component"] == "history_contrast_pair"
        ]
        by_ticket = {}
        for index, row in pair_rows:
            key = (row["contrast_pair_id"], row["pair_repeat_index"])
            by_ticket.setdefault(key, []).append((index, row["slot_role"]))
        self.assertEqual(len(by_ticket), CANONICAL_PAIR_COUNT)
        for slots in by_ticket.values():
            self.assertEqual(
                [role for _, role in slots],
                ["repeat_anchor", "post_repeat_successor"],
            )
            self.assertEqual(slots[1][0], slots[0][0] + 1)

    def test_chat_hashes_and_only_planned_user_histories_may_differ(self):
        shared, pairs = self._tickets(2, 2)
        arms, alignment = materialize_aligned_arms(
            shared,
            pairs,
            expected_rows=6,
            expected_pair_count=2,
        )
        self.assertEqual(alignment["differing_user_prompt_rows"], 2)
        for arm in arms.values():
            for chat, provenance in zip(
                arm["train"], arm["provenance"], strict=True
            ):
                self.assertEqual(
                    provenance["chat_record_sha256"],
                    canonical_json_sha256(chat),
                )

        bad = copy.deepcopy(arms)
        bad["contrast"]["train"][0]["messages"][2]["content"] = "vivid"
        with self.assertRaisesRegex(HistoryContrastError, "chat/provenance hash"):
            validate_aligned_arms(bad, expected_rows=6, expected_pair_count=2)

        bad = copy.deepcopy(arms)
        variant_index = next(
            index
            for index, row in enumerate(bad["contrast"]["provenance"])
            if row["slot_role"] == "post_repeat_successor"
        )
        bad["anchor_control"]["train"][variant_index]["messages"][2]["content"] = "vivid"
        bad["anchor_control"]["provenance"][variant_index]["teacher_action"] = "vivid"
        bad["anchor_control"]["provenance"][variant_index]["chat_record_sha256"] = (
            canonical_json_sha256(bad["anchor_control"]["train"][variant_index])
        )
        with self.assertRaisesRegex(HistoryContrastError, "assistant targets differ"):
            validate_aligned_arms(bad, expected_rows=6, expected_pair_count=2)

    def test_materialization_is_byte_semantically_deterministic(self):
        shared, pairs = self._tickets(6, 4)
        first, first_alignment = materialize_aligned_arms(
            shared,
            pairs,
            seed=31,
            expected_rows=14,
            expected_pair_count=4,
        )
        second, second_alignment = materialize_aligned_arms(
            list(reversed(shared)),
            list(reversed(pairs)),
            seed=31,
            expected_rows=14,
            expected_pair_count=4,
        )
        self.assertEqual(first, second)
        self.assertEqual(first_alignment, second_alignment)

    def test_validator_binds_arm_component_and_pair_lineage_across_slots(self):
        shared, pairs = self._tickets(2, 2)

        def fresh_arms():
            arms, _ = materialize_aligned_arms(
                shared,
                pairs,
                expected_rows=6,
                expected_pair_count=2,
            )
            return arms

        cases = []

        bad = fresh_arms()
        bad["contrast"]["provenance"][0]["arm"] = "anchor_control"
        cases.append(bad)

        bad = fresh_arms()
        shared_index = next(
            index
            for index, row in enumerate(bad["contrast"]["provenance"])
            if row["component"] == "shared_replay"
        )
        bad["contrast"]["provenance"][shared_index]["component"] = "forged"
        bad["anchor_control"]["provenance"][shared_index]["component"] = "forged"
        cases.append(bad)

        bad = fresh_arms()
        anchor_index = next(
            index
            for index, row in enumerate(bad["contrast"]["provenance"])
            if row["slot_role"] == "repeat_anchor"
        )
        bad["contrast"]["provenance"][anchor_index]["state_hash"] = "0" * 64
        bad["anchor_control"]["provenance"][anchor_index]["state_hash"] = "0" * 64
        cases.append(bad)

        bad = fresh_arms()
        variant_index = next(
            index
            for index, row in enumerate(bad["contrast"]["provenance"])
            if row["slot_role"] == "post_repeat_successor"
        )
        for arm in bad.values():
            arm["train"][variant_index]["messages"][2]["content"] = "vivid"
            arm["provenance"][variant_index]["teacher_action"] = "vivid"
            arm["provenance"][variant_index]["chat_record_sha256"] = (
                canonical_json_sha256(arm["train"][variant_index])
            )
        cases.append(bad)

        for index, bad_arms in enumerate(cases):
            with self.subTest(case=index):
                with self.assertRaises(HistoryContrastError):
                    validate_aligned_arms(
                        bad_arms,
                        expected_rows=6,
                        expected_pair_count=2,
                    )

    def test_validator_rejects_detached_pair_ticket_metadata(self):
        shared, pairs = self._tickets(2, 2)

        def fresh_arms():
            arms, _ = materialize_aligned_arms(
                shared,
                pairs,
                expected_rows=6,
                expected_pair_count=2,
            )
            return arms

        def first_ticket_indices(arms):
            pair_id = next(
                row["contrast_pair_id"]
                for row in arms["contrast"]["provenance"]
                if row["component"] == "history_contrast_pair"
            )
            return [
                index
                for index, row in enumerate(arms["contrast"]["provenance"])
                if row.get("contrast_pair_id") == pair_id
            ]

        bad = fresh_arms()
        _, variant_index = first_ticket_indices(bad)
        alternate_episode = "alternate-observed-episode"
        for arm in bad.values():
            arm["provenance"][variant_index]["episodes"].append(alternate_episode)
            arm["provenance"][variant_index]["pair_source_episode"] = alternate_episode
        with self.assertRaisesRegex(HistoryContrastError, "detached anchor/variant lineage"):
            validate_aligned_arms(bad, expected_rows=6, expected_pair_count=2)

        bad = fresh_arms()
        ticket_indices = first_ticket_indices(bad)
        for arm in bad.values():
            for index in ticket_indices:
                arm["provenance"][index]["contrast_pair_id"] = "0" * 64
        with self.assertRaisesRegex(HistoryContrastError, "pair ID does not bind"):
            validate_aligned_arms(bad, expected_rows=6, expected_pair_count=2)

        bad = fresh_arms()
        anchor_index, _ = first_ticket_indices(bad)
        for arm in bad.values():
            arm["provenance"][anchor_index]["pair_source_episode"] = "not-observed"
        with self.assertRaisesRegex(HistoryContrastError, "absent from state lineage"):
            validate_aligned_arms(bad, expected_rows=6, expected_pair_count=2)

        for invalid_index in (-1, 5, True):
            bad = fresh_arms()
            ticket_indices = first_ticket_indices(bad)
            for arm in bad.values():
                for index in ticket_indices:
                    arm["provenance"][index]["pair_repeat_index"] = invalid_index
            with self.subTest(invalid_index=invalid_index):
                with self.assertRaisesRegex(HistoryContrastError, "repeat index"):
                    validate_aligned_arms(
                        bad,
                        expected_rows=6,
                        expected_pair_count=2,
                    )


if __name__ == "__main__":
    unittest.main()
