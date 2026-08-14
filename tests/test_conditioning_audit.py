import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import audit_r1_conditioning as audit_script
from wordle_lm.conditioning_audit import (
    ConditioningAuditError,
    audit_checkpoint_trace,
    build_teacher_index,
    validate_training_package_rows,
)
from wordle_lm.data import DEFAULT_PROMPT_MODE, compute_state_hash, sha256_targets
from wordle_lm.game import score
from wordle_lm.lexicon import Lexicon
from wordle_lm.prompts import PromptBuilder, SYSTEM_PROMPT


def _provenance(guesses, feedbacks, teacher_action, **overrides):
    record = {
        "state_hash": compute_state_hash(
            guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE
        ),
        "guesses": list(guesses),
        "feedbacks": list(feedbacks),
        "turn": len(guesses),
        "prompt_mode": DEFAULT_PROMPT_MODE,
        "teacher_action": teacher_action,
        "source_pool": "expert",
        "selection_stratum": "expert",
        "candidate_count": 2,
        "candidate_count_bin": "2-4",
    }
    record.update(overrides)
    return record


def _trace_entry(target, attempt_index, output, *, status=None, prompt_hash="a" * 64):
    if status is None:
        status = "valid" if len(output) == 5 else "invalid_format"
    return {
        "target": target,
        "attempt_index": attempt_index,
        "attempt_number": attempt_index + 1,
        "raw_output": output,
        "stripped_output": output,
        "status": status,
        "prompt_sha256": prompt_hash,
    }


def _report(trace, *, games=1, solved=0, repeated_outputs=0, repeated_valid=0):
    valid_attempts = sum(entry["status"] == "valid" for entry in trace)
    invalid_format = sum(entry["status"] == "invalid_format" for entry in trace)
    invalid_lexicon = sum(entry["status"] == "invalid_lexicon" for entry in trace)
    return {
        "generation_trace": trace,
        "timing": {"total_attempts": len(trace)},
        "metrics": {
            "total_games": games,
            "solved": solved,
            "unsolved": games - solved,
            "repeated_output_attempt_rate": repeated_outputs / len(trace),
            "repeated_attempt_rate": repeated_valid / valid_attempts if valid_attempts else 0,
            "invalid_attempt_rate": (len(trace) - valid_attempts) / len(trace),
            "invalid_format_rate": invalid_format / len(trace),
            "invalid_lexicon_rate": invalid_lexicon / len(trace),
        },
    }


class TestTeacherIndex(unittest.TestCase):
    def test_validates_hashes_and_reports_training_skew(self):
        root = _provenance([], [], "soare", candidate_count=2315, candidate_count_bin="64+")
        singleton = _provenance(
            ["soare"],
            ["GGGGB"],
            "soapy",
            source_pool="dagger",
            selection_stratum="repeat_rescue",
            candidate_count=1,
            candidate_count_bin="1",
        )

        teacher_index, summary = build_teacher_index([root, singleton, singleton])

        self.assertEqual(len(teacher_index), 2)
        self.assertEqual(summary["rows"], 3)
        self.assertEqual(summary["unique_states"], 2)
        self.assertEqual(summary["skew"]["candidate_count_eq_1_rows"], 2)
        self.assertEqual(summary["skew"]["turn_le_1_rows"], 3)

    def test_tampered_hash_and_conflicting_teacher_fail_closed(self):
        row = _provenance([], [], "soare")
        tampered = {**row, "state_hash": "0" * 64}
        with self.assertRaisesRegex(ConditioningAuditError, "state_hash mismatch"):
            build_teacher_index([tampered])

        conflicting = {**row, "teacher_action": "clint"}
        with self.assertRaisesRegex(ConditioningAuditError, "conflicting"):
            build_teacher_index([row, conflicting])

    def test_chat_candidate_and_train_lineage_are_independently_verified(self):
        lexicon = Lexicon(
            solutions=["aback", "abbey"],
            allowed_guesses=["aback", "abbey", "soare"],
        )
        raw_prompt = PromptBuilder().build_raw_history_prompt([], [])
        provenance = _provenance(
            [],
            [],
            "soare",
            candidate_count=2,
            candidate_count_bin="2-4",
            candidate_sha256=sha256_targets(["aback", "abbey"]),
            raw_prompt=raw_prompt,
            episodes=["aback", "abbey"],
            source_split="train",
        )
        train_record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": raw_prompt},
                {"role": "assistant", "content": "soare"},
            ]
        }
        canonical = json.dumps(train_record, sort_keys=True, separators=(",", ":"))
        provenance["chat_record_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()

        result = validate_training_package_rows(
            [train_record],
            [provenance],
            lexicon=lexicon,
            train_targets={"aback", "abbey"},
        )
        self.assertEqual(result["chat_rows_verified"], 1)
        self.assertEqual(result["unique_states_replayed"], 1)

        heldout = {**provenance, "episodes": ["other"]}
        with self.assertRaisesRegex(ConditioningAuditError, "held-out"):
            validate_training_package_rows(
                [train_record],
                [heldout],
                lexicon=lexicon,
                train_targets={"aback", "abbey"},
            )

        wrong_chat = copy.deepcopy(train_record)
        wrong_chat["messages"][2]["content"] = "aback"
        with self.assertRaisesRegex(ConditioningAuditError, "chat hash mismatch"):
            validate_training_package_rows(
                [wrong_chat],
                [provenance],
                lexicon=lexicon,
                train_targets={"aback", "abbey"},
            )


class TestCheckpointTraceAudit(unittest.TestCase):
    def test_invalid_attempt_advances_attempt_not_history(self):
        target = "aback"
        first_feedback = score("soare", target)
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        next_hash = compute_state_hash(
            ["soare"], [first_feedback], prompt_mode=DEFAULT_PROMPT_MODE
        )
        teacher_index = {root_hash: "soare", next_hash: "clint"}
        trace = [
            _trace_entry(target, 0, "no", prompt_hash="a" * 64),
            _trace_entry(target, 1, "soare", prompt_hash="a" * 64),
            _trace_entry(target, 2, "clint", prompt_hash="b" * 64),
        ]

        result = audit_checkpoint_trace(
            _report(trace),
            teacher_index,
            allowed_guesses={"soare", "clint", target},
            valid_targets={target},
        )

        self.assertEqual(result["by_attempt_index"]["0"]["attempts"], 1)
        self.assertEqual(result["by_attempt_index"]["1"]["attempts"], 1)
        self.assertEqual(result["by_history_depth"]["0"]["attempts"], 2)
        self.assertEqual(result["by_history_depth"]["1"]["attempts"], 1)
        self.assertEqual(
            result["by_history_depth"]["0"]["teacher_matches_on_seen"], 1
        )
        self.assertEqual(
            result["by_history_depth"]["1"]["teacher_matches_on_seen"], 1
        )

    def test_repeated_output_and_repeated_valid_are_counted_exactly(self):
        target = "aback"
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        trace = [
            _trace_entry(target, 0, "soare"),
            _trace_entry(target, 1, "soare", prompt_hash="b" * 64),
        ]
        teacher_index = {
            root_hash: "soare",
            compute_state_hash(
                ["soare"], [score("soare", target)], prompt_mode=DEFAULT_PROMPT_MODE
            ): "clint",
        }

        result = audit_checkpoint_trace(
            _report(trace, repeated_outputs=1, repeated_valid=1),
            teacher_index,
            allowed_guesses={"soare", "clint", target},
            valid_targets={target},
        )

        self.assertEqual(result["repeated_output_attempts"], 1)
        self.assertEqual(result["repeated_valid_attempts"], 1)
        self.assertEqual(
            result["by_history_depth"]["1"]["repeated_valid_attempts"]["seen"],
            1,
        )

    def test_trace_tampering_fails_closed(self):
        target = "aback"
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        teacher_index = {root_hash: target}
        base = _trace_entry(target, 0, "no")

        cases = {
            "status mismatch": {**base, "status": "valid"},
            "raw/stripped output mismatch": {**base, "raw_output": "different"},
            "prompt_sha256 is invalid": {**base, "prompt_sha256": "bad"},
            "attempt_number mismatch": {**base, "attempt_number": 9},
        }
        for expected, entry in cases.items():
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(ConditioningAuditError, expected):
                    audit_checkpoint_trace(
                        _report([entry]),
                        teacher_index,
                        allowed_guesses={target},
                        valid_targets={target},
                    )

    def test_same_state_must_keep_same_prompt_hash(self):
        target = "aback"
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        trace = [
            _trace_entry(target, 0, "no", prompt_hash="a" * 64),
            _trace_entry(target, 1, "no", prompt_hash="b" * 64),
        ]
        with self.assertRaisesRegex(ConditioningAuditError, "prompt hash differs"):
            audit_checkpoint_trace(
                _report(trace, repeated_outputs=1),
                {root_hash: target},
                allowed_guesses={target},
                valid_targets={target},
            )

    def test_short_unsolved_trace_and_metric_drift_fail_closed(self):
        target = "aback"
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        trace = [_trace_entry(target, 0, "no")]
        with self.assertRaisesRegex(ConditioningAuditError, "ended after 1 attempts"):
            audit_checkpoint_trace(
                _report(trace),
                {root_hash: "soare"},
                allowed_guesses={target, "soare"},
                valid_targets={target},
                expected_max_attempts=2,
            )

        report = _report(trace)
        report["metrics"]["invalid_attempt_rate"] = 0
        with self.assertRaisesRegex(ConditioningAuditError, "invalid count mismatch"):
            audit_checkpoint_trace(
                report,
                {root_hash: "soare"},
                allowed_guesses={target, "soare"},
                valid_targets={target},
            )

    def test_attempt_after_solve_and_noncontiguous_targets_fail(self):
        root_hash = compute_state_hash([], [], prompt_mode=DEFAULT_PROMPT_MODE)
        solved_trace = [
            _trace_entry("aback", 0, "aback"),
            _trace_entry("aback", 1, "aback"),
        ]
        with self.assertRaisesRegex(ConditioningAuditError, "after .* was solved"):
            audit_checkpoint_trace(
                _report(solved_trace, solved=1, repeated_outputs=1),
                {root_hash: "aback"},
                allowed_guesses={"aback"},
                valid_targets={"aback"},
            )

        noncontiguous = [
            _trace_entry("aback", 0, "no"),
            _trace_entry("abbey", 0, "no"),
            _trace_entry("aback", 1, "no"),
        ]
        with self.assertRaisesRegex(ConditioningAuditError, "non-contiguous"):
            audit_checkpoint_trace(
                _report(noncontiguous, games=2, repeated_outputs=1),
                {root_hash: "soare"},
                allowed_guesses={"aback", "abbey", "soare"},
                valid_targets={"aback", "abbey"},
            )


class TestEvaluationBinding(unittest.TestCase):
    def _binding_fixture(self, manifest_path):
        targets = ["aback"]
        target_hash = sha256_targets(targets)
        lexicon_manifest = {"identity": "fixture"}
        report = {
            "config": {
                "split": "valid",
                "prompt_mode": "raw-history",
                "limit": None,
                "max_turns": 6,
                "decode": {
                    "temp": 0.0,
                    "max_new_tokens": 8,
                    "sampler": "greedy",
                    "output_postprocess": "strip_outer_whitespace_only",
                },
            },
            "lexicon_manifest": lexicon_manifest,
            "dataset_manifest": {
                "path": str(manifest_path),
                "sha256": "manifest-sha",
                "manifest_verified": True,
            },
            "targets": {
                "is_full_split_evaluated": True,
                "evaluated_count": 1,
                "evaluated_subset_targets_sha256": target_hash,
            },
            "metrics": {"solved": 0, "unsolved": 1, "solve_rate": 0.0},
            "timing": {"total_attempts": 1},
            "model_identity": {
                "adapter_identity": {
                    "weight_files": [{"sha256": "adapter-sha"}]
                }
            },
        }
        sweep_entry = {
            "targets_evaluated": 1,
            "target_subset_sha256": target_hash,
            "is_full_split_evaluated": True,
            "dataset_manifest_verified": True,
            "solved": 0,
            "unsolved": 1,
            "solve_rate": 0.0,
            "total_attempts": 1,
            "adapter_hashes": {"adapters_safetensors_sha256": "adapter-sha"},
        }
        kwargs = {
            "dataset_manifest_path": manifest_path.resolve(),
            "dataset_manifest_sha256": "manifest-sha",
            "lexicon_manifest": lexicon_manifest,
            "valid_targets": targets,
        }
        return report, sweep_entry, kwargs

    def test_accepts_exact_full_validation_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text("{}")
            report, sweep_entry, kwargs = self._binding_fixture(manifest_path)
            audit_script._validate_eval_report(report, sweep_entry, **kwargs)

    def test_rejects_test_or_noncanonical_decode_and_identity_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text("{}")
            report, sweep_entry, kwargs = self._binding_fixture(manifest_path)
            mutations = [
                ("validation only", lambda value: value["config"].update(split="test")),
                (
                    "decode protocol",
                    lambda value: value["config"]["decode"].update(temp=0.5),
                ),
                (
                    "Validation target hash mismatch",
                    lambda value: value["targets"].update(
                        evaluated_subset_targets_sha256="0" * 64
                    ),
                ),
                (
                    "adapter identity mismatch",
                    lambda value: value["model_identity"]["adapter_identity"].update(
                        weight_files=[{"sha256": "different"}]
                    ),
                ),
            ]
            for expected, mutate in mutations:
                with self.subTest(expected=expected):
                    changed = copy.deepcopy(report)
                    mutate(changed)
                    with self.assertRaisesRegex(ConditioningAuditError, expected):
                        audit_script._validate_eval_report(
                            changed, sweep_entry, **kwargs
                        )

    def test_atomic_output_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "audit.json"
            value = {"z": 1, "a": {"b": 2}}
            audit_script._atomic_write_json(output, value)
            first = output.read_bytes()
            audit_script._atomic_write_json(output, json.loads(first))
            self.assertEqual(output.read_bytes(), first)

    def test_repo_paths_are_portable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.assertEqual(
                audit_script._portable_path(root / "reports" / "audit.json", root),
                "reports/audit.json",
            )


if __name__ == "__main__":
    unittest.main()
