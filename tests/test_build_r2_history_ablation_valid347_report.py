import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_r2_history_ablation_valid347_report as auditor  # noqa: E402
from wordle_lm.data import sha256_file  # noqa: E402
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.split import make_stable_split  # noqa: E402


def _word(index):
    letters = []
    for _ in range(5):
        index, remainder = divmod(index, 26)
        letters.append(chr(ord("a") + remainder))
    return "".join(reversed(letters))


def _file_record(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


class SyntheticSweep:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.words = [_word(index) for index in range(2315)]
        self._build_validation_inputs()
        self._build_training_outputs_and_preflight()
        self._build_checkpoints_and_reports()

    def path(self, relative):
        return self.root / relative

    def report_path(self, arm, step):
        return self.path(auditor.ARM_SPECS[arm]["report_template"].format(step=step))

    def checkpoint_path(self, arm, step):
        return self.path(
            auditor.ARM_SPECS[arm]["checkpoint_template"].format(step=step)
        )

    def _build_validation_inputs(self):
        solutions = self.path(auditor.SOLUTIONS_PATH)
        guesses = self.path(auditor.GUESSES_PATH)
        solutions.parent.mkdir(parents=True)
        solutions.write_text("\n".join(self.words) + "\n")
        guesses.write_text("\n".join(self.words) + "\n")
        self.lexicon = Lexicon.from_files(solutions, guesses)
        split = make_stable_split(
            [{"target": target} for target in self.lexicon.sorted_solutions()],
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
        )
        self.valid_targets = sorted(row["target"] for row in split["val"])
        self.valid_hash = auditor._sha256_targets(self.valid_targets)
        self.assert_fixture(len(self.valid_targets) == 347)
        manifest = {
            "seed": 42,
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15000000000000005,
            "lexicon_manifest": self.lexicon.manifest(),
            "splits": {
                "valid": {
                    "target_count": 347,
                    "targets_sha256": self.valid_hash,
                }
            },
        }
        manifest_path = self.path(auditor.DATASET_MANIFEST)
        manifest_path.parent.mkdir(parents=True)
        manifest_path.write_text(json.dumps(manifest))
        self.manifest_hash = sha256_file(manifest_path)

    def _build_training_outputs_and_preflight(self):
        self.base_identity = {
            "adapter_path": None,
            "model_path": str(self.path("model")),
            "mlx_version": "0.31.1",
            "mlx_lm_version": "0.31.1",
            "config_sha256": "1" * 64,
            "architectures": ["FixtureModel"],
            "model_type": "fixture",
            "declared_hidden_size": 8,
            "declared_num_hidden_layers": 2,
            "declared_vocab_size": 128,
            "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
            "stated_param_range": "fixture",
            "weights_files": [
                {"filename": "model.safetensors", "size_bytes": 5, "sha256": "2" * 64}
            ],
            "tokenizer_assets": [
                {"filename": "tokenizer.json", "size_bytes": 5, "sha256": "3" * 64}
            ],
        }
        launch_arms = {}
        self.adapter_configs = {}
        for arm in auditor.ARM_ORDER:
            run_dir = self.path(auditor.ARM_SPECS[arm]["run_dir"])
            run_dir.mkdir(parents=True)
            adapter_config = {
                "arm": arm,
                "rank": 16,
                "resume_adapter_file": "r1-step-1200/adapters.safetensors",
            }
            self.adapter_configs[arm] = adapter_config
            (run_dir / "adapter_config.json").write_text(json.dumps(adapter_config))
            for step in auditor.STEPS:
                (run_dir / f"{step:07d}_adapters.safetensors").write_bytes(
                    f"{arm}-weights-{step}".encode()
                )
            (run_dir / "adapters.safetensors").write_bytes(
                (run_dir / "0000400_adapters.safetensors").read_bytes()
            )
            launch_arms[arm] = {
                "status": "completed",
                "return_code": 0,
                "output_identity": {
                    "path": str(run_dir),
                    "files": {
                        path.name: {
                            "sha256": sha256_file(path),
                            "size_bytes": path.stat().st_size,
                        }
                        for path in sorted(run_dir.iterdir())
                    },
                },
            }
        preflight = {
            "status": "passed",
            "launch_requested": True,
            "test_lock": {
                "heldout_targets_count": 0,
                "test_examples_read_by_builder": 0,
                "test_examples_read_by_preflight": 0,
                "test_files_present": False,
            },
            "dataset_package": {
                "test_jsonl_present": False,
                "test_examples_read_by_preflight": 0,
                "source_file_sha256": {
                    auditor.DATASET_MANIFEST: self.manifest_hash,
                    auditor.SOLUTIONS_PATH: sha256_file(self.path(auditor.SOLUTIONS_PATH)),
                    auditor.GUESSES_PATH: sha256_file(self.path(auditor.GUESSES_PATH)),
                },
            },
            "model_identity": self.base_identity,
            "launch": {
                "requested": True,
                "status": "completed",
                "input_snapshot": {"test_files_present": False},
                "arms": launch_arms,
            },
        }
        preflight_path = self.path(auditor.PREFLIGHT_REPORT)
        preflight_path.parent.mkdir(parents=True)
        preflight_path.write_text(json.dumps(preflight))
        self.preflight_hash = sha256_file(preflight_path)

    def _build_checkpoints_and_reports(self):
        for arm in auditor.ARM_ORDER:
            run_dir = self.path(auditor.ARM_SPECS[arm]["run_dir"])
            for step in auditor.STEPS:
                checkpoint = self.checkpoint_path(arm, step)
                checkpoint.mkdir(parents=True)
                config_dst = checkpoint / "adapter_config.json"
                weights_dst = checkpoint / "adapters.safetensors"
                config_dst.write_bytes((run_dir / "adapter_config.json").read_bytes())
                weights_dst.write_bytes(
                    (run_dir / f"{step:07d}_adapters.safetensors").read_bytes()
                )
                manifest = {
                    "run_dir": auditor.ARM_SPECS[arm]["run_dir"],
                    "step": step,
                    "output_dir": checkpoint.relative_to(self.root).as_posix(),
                    "adapter_config": {
                        "source": _file_record(run_dir / "adapter_config.json", self.root),
                        "destination": _file_record(config_dst, self.root),
                    },
                    "adapters_safetensors": {
                        "source": _file_record(
                            run_dir / f"{step:07d}_adapters.safetensors", self.root
                        ),
                        "destination": _file_record(weights_dst, self.root),
                    },
                }
                (checkpoint / "manifest.json").write_text(json.dumps(manifest))
                report_path = self.report_path(arm, step)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(self._raw_report(arm, step, checkpoint))
                )

    def _raw_report(self, arm, step, checkpoint):
        trace = [
            {
                "target": target,
                "attempt_number": 1,
                "attempt_index": 0,
                "status": "valid",
                "raw_output": target,
                "stripped_output": target,
                "elapsed_s": 0.001,
                "prompt_sha256": "4" * 64,
            }
            for target in self.valid_targets
        ]
        worst_paths = [
            {
                "target": target,
                "num_turns": 1,
                "guesses": [target],
                "feedbacks": ["GGGGG"],
                "solved": True,
            }
            for target in self.valid_targets
        ]
        config_hash = sha256_file(checkpoint / "adapter_config.json")
        weight_hash = sha256_file(checkpoint / "adapters.safetensors")
        weight_size = (checkpoint / "adapters.safetensors").stat().st_size
        model_identity = copy.deepcopy(self.base_identity)
        model_identity["adapter_path"] = str(checkpoint)
        model_identity["adapter_identity"] = {
            "adapter_path": str(checkpoint),
            "adapter_config": self.adapter_configs[arm],
            "adapter_config_sha256": config_hash,
            "weight_files": [
                {
                    "filename": "adapters.safetensors",
                    "size_bytes": weight_size,
                    "sha256": weight_hash,
                }
            ],
            "file_hashes_sha256": {
                "adapter_config.json": config_hash,
                "adapters.safetensors": weight_hash,
            },
        }
        return {
            "timestamp": f"2026-01-01T00:0{step // 100}:00Z",
            "environment": {"python_version": "fixture", "platform": "fixture"},
            "model": {
                "model_path": self.base_identity["model_path"],
                "adapter_path": str(checkpoint),
            },
            "model_identity": model_identity,
            "dataset_manifest": {
                "path": auditor.DATASET_MANIFEST,
                "sha256": self.manifest_hash,
                "manifest_verified": True,
                "full_split_targets_hash": {
                    "expected_sha256": self.valid_hash,
                    "actual_sha256": self.valid_hash,
                },
            },
            "config": copy.deepcopy(auditor.EXPECTED_CONFIG),
            "lexicon_manifest": self.lexicon.manifest(),
            "targets": {
                "full_split_count": 347,
                "full_split_targets_sha256": self.valid_hash,
                "evaluated_count": 347,
                "evaluated_subset_targets_sha256": self.valid_hash,
                "is_full_split_evaluated": True,
            },
            "timing": {
                "total_attempts": 347,
                "per_call_diagnostics_summary": {"count": 347},
            },
            "metrics": {
                "total_games": 347,
                "solved": 347,
                "unsolved": 0,
                "solve_rate": 1.0,
                "mean_turns": 1,
                "median_turns": 1,
                "p95_turns": 1.0,
                "max_turns": 1,
                "min_turns": 1,
                "solved_mean_turns": 1,
                "solved_median_turns": 1,
                "solved_p95_turns": 1.0,
                "solved_max_turns": 1,
                "solved_min_turns": 1,
                "turn_distribution": {"1": 347},
                "mean_turns_all": 1.0,
                "invalid_feedback_rate": 0.0,
                "invalid_format_rate": 0.0,
                "invalid_lexicon_rate": 0.0,
                "invalid_type_rate": 0.0,
                "invalid_attempt_rate": 0.0,
                "repeated_guess_rate": 0.0,
                "repeated_attempt_rate": 0.0,
                "candidate_consistency_rate": 1.0,
                "candidate_consistency_denominator_games": 347,
                "feedback_integrity_rate": 1.0,
                "feedback_integrity_denominator_valid_attempts": 347,
                "candidate_guess_rate": 1.0,
                "games_with_repeated_output_rate": 0.0,
                "repeated_output_attempt_rate": 0.0,
            },
            "failures": [],
            "worst_case": {
                "configured_max_turns": 6,
                "actual_max_attempts_achieved": 1,
                "paths": worst_paths,
            },
            "worst_case_paths": worst_paths,
            "generation_trace": trace,
        }

    def load_json(self, relative_or_path):
        path = Path(relative_or_path)
        if not path.is_absolute():
            path = self.path(path)
        return json.loads(path.read_text())

    def write_json(self, relative_or_path, value):
        path = Path(relative_or_path)
        if not path.is_absolute():
            path = self.path(path)
        path.write_text(json.dumps(value))

    def audit(self, *, expected_preflight_hash=None):
        preflight_hash = expected_preflight_hash or sha256_file(
            self.path(auditor.PREFLIGHT_REPORT)
        )
        with (
            mock.patch.object(
                auditor,
                "EXPECTED_DATASET_MANIFEST_SHA256",
                self.manifest_hash,
            ),
            mock.patch.object(
                auditor,
                "EXPECTED_VALID_TARGETS_SHA256",
                self.valid_hash,
            ),
        ):
            return auditor.build_report(
                self.root,
                expected_preflight_sha256=preflight_hash,
            )

    @staticmethod
    def assert_fixture(condition):
        if not condition:
            raise AssertionError("Synthetic fixture assumption failed")


class TestJointR2SweepAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.fixture = SyntheticSweep(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_eight_report_matrix_passes(self):
        report = self.fixture.audit()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["canonical_steps"], [100, 200, 300, 400])
        self.assertEqual(report["canonical_arms"], ["contrast", "anchor_control"])
        self.assertEqual(report["input_identity"]["raw_report_count"], 8)
        self.assertEqual(report["input_identity"]["checkpoint_count"], 8)
        self.assertEqual(len(report["global_ranking"]), 8)
        self.assertEqual(len(report["matched_steps"]), 4)
        self.assertTrue(report["promotion"]["model_ready"])
        self.assertEqual(report["promotion"]["eligible_checkpoint_count"], 8)
        for matched in report["matched_steps"]:
            self.assertTrue(
                all(value == 0 for value in matched["contrast_minus_control"].values())
            )

    def test_missing_report_or_wrong_checkpoint_step_fails_closed(self):
        missing = self.fixture.report_path("contrast", 200)
        missing.unlink()
        with self.assertRaisesRegex(auditor.SweepAuditError, "raw evaluation is missing"):
            self.fixture.audit()

        missing.write_text(
            json.dumps(
                self.fixture._raw_report(
                    "contrast", 200, self.fixture.checkpoint_path("contrast", 200)
                )
            )
        )
        manifest_path = self.fixture.checkpoint_path("anchor_control", 300) / "manifest.json"
        manifest = self.fixture.load_json(manifest_path)
        manifest["step"] = 200
        self.fixture.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(auditor.SweepAuditError, "declares wrong step"):
            self.fixture.audit()

    def test_preflight_completion_and_test_lock_are_required(self):
        preflight_path = self.fixture.path(auditor.PREFLIGHT_REPORT)
        original = preflight_path.read_bytes()
        mutations = (
            (lambda value: value.update(status="failed"), "did not pass"),
            (
                lambda value: value["launch"].update(status="running"),
                "joint launch is incomplete",
            ),
            (
                lambda value: value["launch"]["arms"]["contrast"].update(return_code=1),
                "did not exit zero",
            ),
            (
                lambda value: value["test_lock"].update(test_files_present=True),
                "test lock differs",
            ),
            (
                lambda value: value["launch"]["input_snapshot"].update(
                    test_files_present=True
                ),
                "snapshot contained test data",
            ),
        )
        for mutate, message in mutations:
            with self.subTest(message=message):
                value = json.loads(original)
                mutate(value)
                preflight_path.write_text(json.dumps(value))
                with self.assertRaisesRegex(auditor.SweepAuditError, message):
                    self.fixture.audit()
                preflight_path.write_bytes(original)

    def test_hard_pinned_preflight_hash_rejects_changed_bytes(self):
        preflight_path = self.fixture.path(auditor.PREFLIGHT_REPORT)
        value = self.fixture.load_json(preflight_path)
        value["untrusted_extra"] = True
        self.fixture.write_json(preflight_path, value)
        with self.assertRaisesRegex(auditor.SweepAuditError, "hard pin"):
            self.fixture.audit(expected_preflight_hash=self.fixture.preflight_hash)

    def test_checkpoint_source_and_raw_adapter_hashes_are_bound(self):
        manifest_path = self.fixture.checkpoint_path("contrast", 100) / "manifest.json"
        original_manifest = manifest_path.read_bytes()
        manifest = json.loads(original_manifest)
        manifest["adapters_safetensors"]["source"]["sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(auditor.SweepAuditError, "source weights hash differs"):
            self.fixture.audit()
        manifest_path.write_bytes(original_manifest)

        report_path = self.fixture.report_path("anchor_control", 400)
        report = self.fixture.load_json(report_path)
        report["model_identity"]["adapter_identity"]["weight_files"][0]["sha256"] = (
            "f" * 64
        )
        self.fixture.write_json(report_path, report)
        with self.assertRaisesRegex(auditor.SweepAuditError, "weight identity differs"):
            self.fixture.audit()

    def test_wrong_split_limit_decode_manifest_or_target_hash_is_rejected(self):
        report_path = self.fixture.report_path("contrast", 300)
        original = report_path.read_bytes()
        mutations = (
            (lambda value: value["config"].update(split="test"), "config differs"),
            (lambda value: value["config"].update(limit=10), "config differs"),
            (
                lambda value: value["config"]["decode"].update(temp=0.1),
                "config differs",
            ),
            (
                lambda value: value["dataset_manifest"].update(manifest_verified=False),
                "was not verified",
            ),
            (
                lambda value: value["targets"].update(
                    evaluated_subset_targets_sha256="0" * 64
                ),
                "target evidence differs",
            ),
        )
        for mutate, message in mutations:
            with self.subTest(message=message):
                value = json.loads(original)
                mutate(value)
                report_path.write_text(json.dumps(value))
                with self.assertRaisesRegex(auditor.SweepAuditError, message):
                    self.fixture.audit()
                report_path.write_bytes(original)

    def test_trace_order_status_and_metrics_are_independently_recomputed(self):
        report_path = self.fixture.report_path("anchor_control", 200)
        original = report_path.read_bytes()

        report = json.loads(original)
        report["generation_trace"][0], report["generation_trace"][1] = (
            report["generation_trace"][1],
            report["generation_trace"][0],
        )
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "target order/set differs"):
            self.fixture.audit()
        report_path.write_bytes(original)

        report = json.loads(original)
        report["generation_trace"][0]["status"] = "invalid_format"
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "trace status differs"):
            self.fixture.audit()
        report_path.write_bytes(original)

        report = json.loads(original)
        report["metrics"]["solved"] = 346
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "metric solved differs"):
            self.fixture.audit()

    def test_secondary_metrics_and_path_evidence_are_recomputed(self):
        report_path = self.fixture.report_path("anchor_control", 100)
        original = report_path.read_bytes()

        report = json.loads(original)
        report["metrics"]["candidate_guess_rate"] = 0.5
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "candidate_guess_rate"):
            self.fixture.audit()
        report_path.write_bytes(original)

        report = json.loads(original)
        report["worst_case"]["paths"][0]["feedbacks"] = ["BBBBB"]
        report["worst_case_paths"] = report["worst_case"]["paths"]
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "worst-case evidence"):
            self.fixture.audit()

    def test_unsolved_trace_must_run_all_six_attempts(self):
        report_path = self.fixture.report_path("contrast", 100)
        report = self.fixture.load_json(report_path)
        report["generation_trace"][0]["raw_output"] = self.fixture.valid_targets[1]
        report["generation_trace"][0]["stripped_output"] = self.fixture.valid_targets[1]
        self.fixture.write_json(report_path, report)

        with self.assertRaisesRegex(
            auditor.SweepAuditError, "unsolved target ended before six attempts"
        ):
            self.fixture.audit()

    def test_environment_and_first_prompt_must_match_all_eight(self):
        report_path = self.fixture.report_path("contrast", 400)
        original = report_path.read_bytes()
        report = json.loads(original)
        report["environment"]["platform"] = "different"
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "environments differ"):
            self.fixture.audit()
        report_path.write_bytes(original)

        report = json.loads(original)
        report["generation_trace"][0]["prompt_sha256"] = "9" * 64
        report_path.write_text(json.dumps(report))
        with self.assertRaisesRegex(auditor.SweepAuditError, "prompts are not identical"):
            self.fixture.audit()

    def test_atomic_publication_is_fresh_and_no_clobber(self):
        report = self.fixture.audit()
        output = self.fixture.path(auditor.OUTPUT_PATH)
        auditor.atomic_write_fresh_json(output, report)
        self.assertEqual(json.loads(output.read_text()), report)
        with self.assertRaisesRegex(auditor.SweepAuditError, "already exists"):
            auditor.atomic_write_fresh_json(output, report)

    def test_snapshot_and_publication_reject_path_replacement_races(self):
        source = self.fixture.path("race.json")
        displaced = self.fixture.path("race-original.json")
        source.write_text('{"trusted": true}')
        original_read = auditor.os.read
        replaced = False

        def racing_read(descriptor, count):
            nonlocal replaced
            data = original_read(descriptor, count)
            if not replaced:
                source.rename(displaced)
                source.write_text('{"trusted": false}')
                replaced = True
            return data

        with (
            mock.patch.object(auditor.os, "read", racing_read),
            self.assertRaisesRegex(auditor.SweepAuditError, "changed while"),
        ):
            auditor._load_json_snapshot(source, "racing JSON")

        publish_parent = self.fixture.path("publish")
        displaced_parent = self.fixture.path("publish-original")
        publish_parent.mkdir()
        output = publish_parent / "sweep.json"
        original_link = auditor.os.link

        def racing_link(*args, **kwargs):
            publish_parent.rename(displaced_parent)
            publish_parent.mkdir()
            return original_link(*args, **kwargs)

        with (
            mock.patch.object(auditor.os, "link", racing_link),
            self.assertRaisesRegex(auditor.SweepAuditError, "directory changed"),
        ):
            auditor.atomic_write_fresh_json(output, {"trusted": True})
        self.assertFalse(output.exists())
        self.assertFalse((displaced_parent / output.name).exists())

    def test_publication_rehashes_the_linked_output_before_success(self):
        publish_parent = self.fixture.path("publish-content-race")
        publish_parent.mkdir()
        output = publish_parent / "sweep.json"
        original_link = auditor.os.link

        def corrupting_link(*args, **kwargs):
            result = original_link(*args, **kwargs)
            output.write_text('{"trusted": false}\n')
            return result

        with (
            mock.patch.object(auditor.os, "link", corrupting_link),
            self.assertRaisesRegex(auditor.SweepAuditError, "bytes differ"),
        ):
            auditor.atomic_write_fresh_json(output, {"trusted": True})
        self.assertFalse(output.exists())

    def test_a_test_named_file_is_never_opened(self):
        forbidden = self.fixture.path("data/classic_sft_v1/test.jsonl")
        forbidden.write_text("must remain unread\n")
        original_os_open = auditor.os.open

        def guarded_os_open(path, *args, **kwargs):
            if Path(path).name == "test.jsonl":
                raise AssertionError("Auditor opened test.jsonl")
            return original_os_open(path, *args, **kwargs)

        with mock.patch.object(auditor.os, "open", guarded_os_open):
            report = self.fixture.audit()
        self.assertEqual(report["test_lock"]["test_files_opened"], 0)
        self.assertEqual(forbidden.read_text(), "must remain unread\n")


class TestPromotionGate(unittest.TestCase):
    def _entry(self, **overrides):
        entry = {
            "solved": 341,
            "targets_evaluated": 347,
            "invalid_attempts_count": 0,
            "repeated_output_attempts_count": 0,
            "games_with_repeated_valid_guess_count": 0,
            "mean_turns_failures_as_7": 3.8,
            "p95_turns": 5,
        }
        entry.update(overrides)
        return entry

    def test_exact_gate_boundary_passes(self):
        self.assertTrue(auditor.gate_check(self._entry())["gate_passed"])

    def test_every_gate_fails_closed_beyond_boundary(self):
        mutations = {
            "solved": 340,
            "targets_evaluated": 346,
            "invalid_attempts_count": 1,
            "repeated_output_attempts_count": 1,
            "games_with_repeated_valid_guess_count": 1,
            "mean_turns_failures_as_7": 3.80001,
            "p95_turns": 5.1,
        }
        for field, value in mutations.items():
            with self.subTest(field=field):
                self.assertFalse(
                    auditor.gate_check(self._entry(**{field: value}))["gate_passed"]
                )


if __name__ == "__main__":
    unittest.main()
