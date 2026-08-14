import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
COLLECT_SCRIPT = REPO_ROOT / "scripts" / "collect_dagger.py"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_mixed_dataset.py"

sys.path.insert(0, str(REPO_ROOT / "src"))
from wordle_lm.patterns import FeedbackMatrix  # noqa: E402
from wordle_lm.prompts import SYSTEM_PROMPT  # noqa: E402
from wordle_lm.rollouts import (  # noqa: E402
    LEGACY_RESCUE_POLICY_SEMANTICS,
    LEGACY_RESCUE_POLICY_VERSION,
)


class TestBuildMixedDatasetScript(unittest.TestCase):
    def setUp(self):
        self.fixtures = REPO_ROOT / "tests" / "fixtures"
        self.solutions_path = self.fixtures / "solutions.txt"
        self.guesses_path = self.fixtures / "allowed_guesses.txt"

    def _prepare_inputs(self, tmpdir):
        tmpdir = Path(tmpdir)
        valid_record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "# Wordle Game\n\n"},
                {"role": "assistant", "content": "abbey"},
            ]
        }
        valid_path = tmpdir / "valid.jsonl"
        valid_path.write_text(json.dumps(valid_record) + "\n")

        manifest = json.loads((self.fixtures / "dataset_manifest.json").read_text())
        manifest["splits"]["valid"].update({
            "example_count": 1,
            "file_sha256": hashlib.sha256(valid_path.read_bytes()).hexdigest(),
        })
        manifest_path = tmpdir / "dataset_manifest.json"
        manifest_path.write_text(json.dumps(manifest))

        solutions = [line.strip() for line in self.solutions_path.read_text().splitlines()]
        guesses = [line.strip() for line in self.guesses_path.read_text().splitlines()]
        matrix_path = tmpdir / "patterns.json"
        FeedbackMatrix(guesses, solutions, use_numpy=True).save(matrix_path)
        return manifest_path, valid_path, matrix_path

    def _collect_dagger(
        self, tmpdir, manifest_path, prefix="dagger", word="abbey",
        repeat_policy="rescue",
    ):
        states = Path(tmpdir) / f"{prefix}_states.jsonl"
        episodes = Path(tmpdir) / f"{prefix}_episodes.jsonl"
        manifest = Path(tmpdir) / f"{prefix}_manifest.json"
        result = subprocess.run(
            [
                sys.executable,
                str(COLLECT_SCRIPT),
                "--solutions",
                str(self.solutions_path),
                "--guesses",
                str(self.guesses_path),
                "--dataset-manifest",
                str(manifest_path),
                "--source-split",
                "train",
                "--student",
                "fixed-word",
                "--fixed-word",
                word,
                "--output",
                str(states),
                "--episodes-output",
                str(episodes),
                "--manifest-output",
                str(manifest),
                "--max-turns",
                "3",
                "--repeat-policy",
                repeat_policy,
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return states, manifest

    def _build(
        self,
        tmpdir,
        manifest_path,
        matrix_path,
        states,
        dagger_manifest,
        name="r1",
        allow_nonmodel=True,
        allow_noncanonical=True,
    ):
        output_dir = Path(tmpdir) / name
        command = [
                sys.executable,
                str(BUILD_SCRIPT),
                "--solutions",
                str(self.solutions_path),
                "--guesses",
                str(self.guesses_path),
                "--dataset-manifest",
                str(manifest_path),
                "--matrix-cache",
                str(matrix_path),
                "--dagger-states",
                str(states),
                "--dagger-manifest",
                str(dagger_manifest),
                "--total-size",
                "8",
                "--max-state-repeats",
                "4",
                "--max-root-total",
                "2",
                "--output-dir",
                str(output_dir),
            ]
        if allow_nonmodel:
            command.append("--allow-nonmodel-collection")
        if allow_noncanonical:
            command.append("--allow-noncanonical")
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
        )
        return result, output_dir

    def test_noncanonical_shape_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest,
                allow_nonmodel=True,
                allow_noncanonical=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("noncanonical", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_nonmodel_collection_requires_explicit_testing_flag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest,
                allow_nonmodel=False,
                allow_noncanonical=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("model-student", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_builds_exact_safe_package(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, valid_path, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            result, output_dir = self._build(
                tmpdir, manifest_path, matrix_path, states, dagger_manifest
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {"train.jsonl", "valid.jsonl", "train_provenance.jsonl", "manifest.json"},
            )
            self.assertFalse((output_dir / "test.jsonl").exists())
            self.assertEqual((output_dir / "valid.jsonl").read_bytes(), valid_path.read_bytes())

            train = [json.loads(line) for line in (output_dir / "train.jsonl").read_text().splitlines()]
            provenance = [
                json.loads(line)
                for line in (output_dir / "train_provenance.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(train), 8)
            self.assertEqual(len(provenance), 8)
            self.assertEqual(Counter(row["source_pool"] for row in provenance), {"expert": 4, "dagger": 4})
            for record in train:
                self.assertEqual(set(record), {"messages"})
                self.assertEqual(
                    [message["role"] for message in record["messages"]],
                    ["system", "user", "assistant"],
                )
            for chat, provenance_row in zip(train, provenance):
                canonical = json.dumps(chat, sort_keys=True, separators=(",", ":"))
                self.assertEqual(
                    provenance_row["chat_record_sha256"],
                    hashlib.sha256(canonical.encode()).hexdigest(),
                )

            manifest = json.loads((output_dir / "manifest.json").read_text())
            self.assertEqual(manifest["sampling"]["total_size"], 8)
            self.assertEqual(manifest["outputs"]["train"]["record_count"], 8)
            self.assertTrue(manifest["outputs"]["valid"]["byte_identical_to_parent"])
            self.assertFalse(manifest["outputs"]["test"]["present"])
            self.assertEqual(manifest["test_examples_read"], 0)

    def test_schema_v1_collection_is_accepted_as_implicit_rescue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["manifest_schema_version"] = 1
            dagger_manifest.pop("repeat_policy")
            dagger_manifest["cli_args"].pop("repeat_policy")
            # Schema-v1 policy text remains historical provenance; policy
            # resolution is intentionally the implicit legacy rescue mode.
            dagger_manifest["rescue_policy"] = {
                "version": LEGACY_RESCUE_POLICY_VERSION,
                "semantics": LEGACY_RESCUE_POLICY_SEMANTICS,
            }
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="legacy-v1",
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue((output_dir / "manifest.json").exists())

    def test_r1_builder_rejects_execute_mode_collection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(
                tmpdir, manifest_path, repeat_policy="execute"
            )
            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="wrong-builder",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("r2 package builder", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_manifest_behavior_totals_must_match_summed_states(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            behavior = next(iter(dagger_manifest["behavior_counts"]))
            dagger_manifest["behavior_counts"][behavior] += 1
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="bad-behavior-totals",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("behavior_counts do not match", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_execute_action_must_be_a_guess_already_in_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(
                tmpdir, manifest_path, repeat_policy="execute"
            )
            records = [json.loads(line) for line in states.read_text().splitlines()]
            repeated = next(
                record for record in records
                if record["behavior_counts"].get("repeat_output_executed", 0) > 0
            )
            repeat_count = repeated["behavior_counts"]["repeat_output_executed"]
            repeated["executed_action_counts"] = {"stone": repeat_count}
            states.write_text(
                "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
            )
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["output_jsonl_sha256"] = hashlib.sha256(
                states.read_bytes()
            ).hexdigest()
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="bad-repeat-action",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("executed-action/history semantics disagree", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_rescue_action_must_equal_teacher_action(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            records = [json.loads(line) for line in states.read_text().splitlines()]
            rescued = next(
                record for record in records
                if record["behavior_counts"].get("repeat_output_rescue", 0) > 0
            )
            replacement = next(
                word
                for word in self.guesses_path.read_text().splitlines()
                if word not in rescued["guesses"] and word != rescued["teacher_action"]
            )
            action_counts = dict(rescued["executed_action_counts"])
            teacher_count = action_counts.pop(rescued["teacher_action"])
            action_counts[replacement] = action_counts.get(replacement, 0) + teacher_count
            rescued["executed_action_counts"] = action_counts
            states.write_text(
                "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
            )
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["output_jsonl_sha256"] = hashlib.sha256(
                states.read_bytes()
            ).hexdigest()
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="bad-rescue-action",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("teacher-action execution count disagrees", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_episode_link_must_be_consistent_with_replayed_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            records = [json.loads(line) for line in states.read_text().splitlines()]
            singleton = next(
                record for record in records
                if record["candidate_count"] == 1 and len(record["episodes"]) == 1
            )
            train_targets = ["eerie", "robot", "speed"]
            singleton["episodes"] = [
                next(target for target in train_targets if target not in singleton["episodes"])
            ]
            states.write_text(
                "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
            )
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["output_jsonl_sha256"] = hashlib.sha256(
                states.read_bytes()
            ).hexdigest()
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="bad-episode-link",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("inconsistent with its replayed candidate set", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_boolean_manifest_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["manifest_schema_version"] = True
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="bool-schema",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unsupported DAgger collection", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_swapped_states_file_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            other_states, _ = self._collect_dagger(
                tmpdir, manifest_path, prefix="other", word="plant"
            )
            states.write_bytes(other_states.read_bytes())
            result, output_dir = self._build(
                tmpdir, manifest_path, matrix_path, states, dagger_manifest
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("hash", result.stderr.lower())
            self.assertFalse(output_dir.exists())

    def test_valid_hash_mismatch_fails_and_test_is_never_copied(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, valid_path, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            valid_path.write_text("tampered\n")
            (Path(tmpdir) / "test.jsonl").write_text("do-not-read-or-copy\n")
            result, output_dir = self._build(
                tmpdir, manifest_path, matrix_path, states, dagger_manifest
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("valid.jsonl hash mismatch", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_output_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            result1, output1 = self._build(
                tmpdir, manifest_path, matrix_path, states, dagger_manifest, name="r1a"
            )
            result2, output2 = self._build(
                tmpdir, manifest_path, matrix_path, states, dagger_manifest, name="r1b"
            )
            self.assertEqual(result1.returncode, 0, msg=result1.stderr)
            self.assertEqual(result2.returncode, 0, msg=result2.stderr)
            self.assertEqual(
                (output1 / "train.jsonl").read_bytes(),
                (output2 / "train.jsonl").read_bytes(),
            )
            self.assertEqual(
                (output1 / "train_provenance.jsonl").read_bytes(),
                (output2 / "train_provenance.jsonl").read_bytes(),
            )

    def test_collection_must_bind_same_dataset_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest = self._collect_dagger(tmpdir, manifest_path)
            changed = json.loads(manifest_path.read_text())
            changed["audit_note"] = "same splits, different manifest bytes"
            changed_path = Path(tmpdir) / "changed_manifest.json"
            changed_path.write_text(json.dumps(changed))
            result, output_dir = self._build(
                tmpdir,
                changed_path,
                matrix_path,
                states,
                dagger_manifest,
                name="changed",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dataset-manifest hashes differ", result.stderr)
            self.assertFalse(output_dir.exists())

    def test_partial_root_episode_linkage_fails_even_with_rehashed_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, _, matrix_path = self._prepare_inputs(tmpdir)
            states, dagger_manifest_path = self._collect_dagger(tmpdir, manifest_path)
            records = [json.loads(line) for line in states.read_text().splitlines()]
            root = next(record for record in records if record["turn"] == 0)
            root["episodes"] = root["episodes"][:-1]
            states.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records))
            dagger_manifest = json.loads(dagger_manifest_path.read_text())
            dagger_manifest["output_jsonl_sha256"] = hashlib.sha256(states.read_bytes()).hexdigest()
            dagger_manifest_path.write_text(json.dumps(dagger_manifest))

            result, output_dir = self._build(
                tmpdir,
                manifest_path,
                matrix_path,
                states,
                dagger_manifest_path,
                name="partial",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("episode linkage count", result.stderr)
            self.assertFalse(output_dir.exists())


if __name__ == "__main__":
    unittest.main()
