import hashlib
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.mixing import (
    DAGGER_STRATUM_DISAGREEMENT,
    DAGGER_STRATUM_INVALID,
    DAGGER_STRATUM_OTHER,
    DAGGER_STRATUM_REPEAT,
    assign_exclusive_pool_ownership,
    candidate_count_bin,
    dagger_stratum,
    materialize_mixture,
    sample_dagger_states,
)


def state_hash(label):
    return hashlib.sha256(label.encode()).hexdigest()


def record(label, *, turn=2, candidates=10, stratum=None):
    behavior_counts = {"student_novel": 1}
    disagree = 0
    if stratum == DAGGER_STRATUM_INVALID:
        behavior_counts = {"invalid_output_rescue": 1}
    elif stratum == DAGGER_STRATUM_REPEAT:
        behavior_counts = {"repeat_output_rescue": 1}
    elif stratum == DAGGER_STRATUM_DISAGREEMENT:
        disagree = 1
    return {
        "state_hash": state_hash(label),
        "raw_prompt": f"prompt:{label}",
        "raw_completion": "crane",
        "teacher_action": "crane",
        "prompt_mode": "raw-history",
        "turn": turn,
        "guesses": ["soare", "adieu", "crane", "slate", "pious"][:turn],
        "feedbacks": ["BBBBB"] * turn,
        "candidate_count": candidates,
        "candidate_sha256": state_hash(f"candidates:{label}"),
        "occurrence_count": 1,
        "episodes": ["eerie"],
        "behavior_counts": behavior_counts,
        "student_expert_agree": 0 if disagree else 1,
        "student_expert_disagree": disagree,
        "source_split": "train",
    }


class TestCandidateBins(unittest.TestCase):
    def test_boundaries(self):
        expected = {
            1: "1",
            2: "2-4",
            4: "2-4",
            5: "5-15",
            15: "5-15",
            16: "16-63",
            63: "16-63",
            64: "64+",
        }
        self.assertEqual({value: candidate_count_bin(value) for value in expected}, expected)

    def test_invalid_count_rejected(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                candidate_count_bin(value)


class TestDaggerStrata(unittest.TestCase):
    def test_duplicate_history_uses_repeat_recovery_bucket(self):
        item = record('repeat-history')
        item['guesses'] = ['soare', 'soare']
        item['behavior_counts'] = {'student_novel': 1}
        self.assertEqual(dagger_stratum(item), DAGGER_STRATUM_REPEAT)

    def test_repeat_executing_predecessor_is_not_mislabeled_as_repeat_history(self):
        item = record('repeat-predecessor', turn=1)
        item['behavior_counts'] = {'repeat_output_executed': 1}
        item['student_expert_agree'] = 0
        self.assertEqual(dagger_stratum(item), DAGGER_STRATUM_OTHER)


class TestExactMixture(unittest.TestCase):
    @staticmethod
    def abundant_pools():
        expert = [record("root", turn=0, candidates=2315)]
        expert.extend(
            record(f"expert-{index}", turn=1 + index % 5, candidates=1 + index % 100)
            for index in range(1016)
        )
        dagger = []
        sizes = {
            DAGGER_STRATUM_INVALID: 256,
            DAGGER_STRATUM_REPEAT: 256,
            DAGGER_STRATUM_DISAGREEMENT: 308,
            DAGGER_STRATUM_OTHER: 205,
        }
        for stratum, size in sizes.items():
            dagger.extend(
                record(
                    f"dagger-{stratum}-{index}",
                    turn=1 + index % 5,
                    candidates=1 + index % 100,
                    stratum=stratum,
                )
                for index in range(size)
            )
        return expert, dagger

    def test_default_is_exact_8192_with_pinned_quotas_and_caps(self):
        expert, dagger = self.abundant_pools()
        mixture, manifest = materialize_mixture(expert, dagger)
        self.assertEqual(len(mixture), 8192)
        self.assertEqual(manifest["pool_quotas"], {"dagger": 4096, "expert": 4096})
        source_counts = Counter(item["source_pool"] for item in mixture)
        self.assertEqual(source_counts, {"expert": 4096, "dagger": 4096})

        root_hash = state_hash("root")
        state_counts = Counter(item["record"]["state_hash"] for item in mixture)
        self.assertEqual(state_counts[root_hash], 32)
        self.assertLessEqual(max(count for key, count in state_counts.items() if key != root_hash), 4)

        dagger_counts = Counter(
            dagger_stratum(item["record"])
            for item in mixture
            if item["source_pool"] == "dagger"
        )
        self.assertEqual(dagger_counts, {
            DAGGER_STRATUM_INVALID: 1024,
            DAGGER_STRATUM_REPEAT: 1024,
            DAGGER_STRATUM_DISAGREEMENT: 1229,
            DAGGER_STRATUM_OTHER: 819,
        })

    def test_input_order_does_not_change_output(self):
        expert, dagger = self.abundant_pools()
        first, _ = materialize_mixture(expert, dagger)
        random.Random(99).shuffle(expert)
        random.Random(101).shuffle(dagger)
        second, _ = materialize_mixture(expert, dagger)
        self.assertEqual(
            [item["sample_instance_id"] for item in first],
            [item["sample_instance_id"] for item in second],
        )

    def test_shortage_redistributes_in_declared_priority(self):
        pool = []
        for stratum in (
            DAGGER_STRATUM_REPEAT,
            DAGGER_STRATUM_DISAGREEMENT,
            DAGGER_STRATUM_OTHER,
        ):
            pool.extend(
                record(f"{stratum}-{index}", stratum=stratum)
                for index in range(10)
            )
        selected, stats = sample_dagger_states(
            pool, 20, seed=42, max_state_repeats=4
        )
        self.assertEqual(len(selected), 20)
        self.assertEqual(stats["requested"][DAGGER_STRATUM_INVALID], 5)
        self.assertEqual(stats["allocated_after_redistribution"][DAGGER_STRATUM_REPEAT], 10)
        self.assertEqual(stats["redistributed_in"][DAGGER_STRATUM_REPEAT], 5)

    def test_insufficient_capped_capacity_fails(self):
        pool = [record("only", stratum=DAGGER_STRATUM_REPEAT)]
        with self.assertRaises(ValueError):
            sample_dagger_states(pool, 5, seed=42, max_state_repeats=4)

    def test_unknown_behavior_key_fails(self):
        bad = record("bad-behavior")
        bad["behavior_counts"] = {"mystery_behavior": 1}
        with self.assertRaises(ValueError):
            dagger_stratum(bad)

    def test_exclusive_ownership_prefers_root_then_nonroot_dagger(self):
        root = record("root", turn=0)
        shared_expert = record("shared", turn=2)
        shared_dagger = record("shared", turn=2, stratum=DAGGER_STRATUM_REPEAT)
        root_dagger = record("root", turn=0, stratum=DAGGER_STRATUM_OTHER)
        experts, daggers, stats = assign_exclusive_pool_ownership(
            [root, shared_expert], [root_dagger, shared_dagger]
        )
        self.assertEqual([item["state_hash"] for item in experts], [root["state_hash"]])
        self.assertEqual([item["state_hash"] for item in daggers], [shared_dagger["state_hash"]])
        self.assertEqual(stats["root_overlap_removed_from_dagger"], 1)
        self.assertEqual(stats["nonroot_overlap_removed_from_expert"], 1)

    def test_conflicting_cross_source_label_fails(self):
        expert = record("shared")
        dagger = record("shared")
        dagger["teacher_action"] = "slate"
        with self.assertRaises(ValueError):
            assign_exclusive_pool_ownership([expert], [dagger])

    def test_conflicting_cross_source_prompt_fails(self):
        expert = record("shared-prompt")
        dagger = record("shared-prompt")
        dagger["raw_prompt"] = "different prompt"
        with self.assertRaises(ValueError):
            assign_exclusive_pool_ownership([expert], [dagger])


if __name__ == "__main__":
    unittest.main()
