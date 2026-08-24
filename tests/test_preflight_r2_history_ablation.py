import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import preflight_r2_history_ablation as preflight  # noqa: E402


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages,
        tools=None,
        add_generation_prompt=False,
        return_dict=False,
    ):
        del tools, return_dict
        tokens = [101]
        role_tokens = {"system": 11, "user": 12, "assistant": 13}
        for message in messages:
            tokens.extend([role_tokens[message["role"]], len(message["content"])])
        if add_generation_prompt:
            tokens.append(13)
        return tokens


class ChatDataset:
    def __init__(
        self,
        records,
        tokenizer,
        *,
        suffix=(201, 202),
        bad_prefix=False,
        empty_suffix=False,
        extra_tokens=0,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.suffix = list(suffix)
        self.bad_prefix = bad_prefix
        self.empty_suffix = empty_suffix
        self.extra_tokens = extra_tokens
        self.mask_prompt = True
        self.chat_key = "messages"

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    def process(self, record):
        prompt = self.tokenizer.apply_chat_template(
            record["messages"][:-1],
            add_generation_prompt=True,
            return_dict=False,
        )
        if self.bad_prefix:
            prompt = [999, *prompt[1:]]
        suffix = [] if self.empty_suffix else self.suffix
        return prompt + suffix + [77] * self.extra_tokens, len(prompt)


def _chat_records(count=2, assistant="civic"):
    return [
        {
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": f"history-{index}"},
                {"role": "assistant", "content": assistant},
            ]
        }
        for index in range(count)
    ]


def _token_report(count, processed_hash, suffix_hash):
    return {
        "record_count": count,
        "raw_record_itemlen_values": [1],
        "processed_tokens_offsets_sha256": processed_hash,
        "assistant_suffix_token_stream_sha256": suffix_hash,
    }


def _processed_rows(count, *, long_prefix_rows=0):
    rows = []
    for index in range(count):
        length = 34 if index < long_prefix_rows else 2
        rows.append(
            {
                "tokens": [1] * length,
                "offset": 1,
                "assistant_suffix_tokens": [9],
                "assistant_content": "civic",
            }
        )
    return rows


def _mocked_tokenization_case():
    contrast = _processed_rows(4096)
    control = _processed_rows(4096, long_prefix_rows=264 * 8)
    valid = _processed_rows(1206)
    schedule = {
        "flattened_row_indices": list(range(3200)),
        "first_400_batch_indices": list(range(400)),
    }
    expected_hashes = {
        "contrast_train_processed": "contrast-processed",
        "control_train_processed": "control-processed",
        "train_assistant_suffix": "train-suffix",
        "valid_processed": "valid-processed",
        "valid_assistant_suffix": "valid-suffix",
        "selected_3200_assistant_suffix": preflight._canonical_json_sha256(
            [[9] for _ in range(3200)]
        ),
        "contrast_padded_shapes": preflight._canonical_json_sha256([33] * 400),
        "control_padded_shapes": preflight._canonical_json_sha256(
            [65] * 264 + [33] * 136
        ),
    }
    reports_and_rows = [
        (_token_report(4096, "contrast-processed", "train-suffix"), contrast),
        (_token_report(1206, "valid-processed", "valid-suffix"), valid),
        (_token_report(4096, "control-processed", "train-suffix"), control),
        (_token_report(1206, "valid-processed", "valid-suffix"), copy.deepcopy(valid)),
    ]
    datasets = {
        arm: {"train": object(), "valid": object(), "test_count": 0}
        for arm in ("contrast", "anchor_control")
    }
    configs = {
        arm: {"max_seq_length": 256, "batch_size": 8}
        for arm in ("contrast", "anchor_control")
    }
    return configs, datasets, schedule, expected_hashes, reports_and_rows


class TestExactConfigs(unittest.TestCase):
    def test_checked_in_configs_are_exact_and_only_paths_differ(self):
        configs = {
            arm: preflight._yaml_config(path)
            for arm, path in preflight.CANONICAL_CONFIG_PATHS.items()
        }
        self.assertEqual(preflight.validate_configs(configs), configs)
        for arm, path in preflight.CANONICAL_CONFIG_PATHS.items():
            with self.subTest(arm=arm):
                self.assertEqual(
                    preflight.sha256_file(path),
                    preflight.EXPECTED_CONFIG_SHA256[arm],
                )
        differences = {
            key
            for key in configs["contrast"]
            if configs["contrast"][key] != configs["anchor_control"][key]
        }
        self.assertEqual(differences, preflight.ALLOWED_ARM_DIFFERENCES)

    def test_difference_outside_allowlist_is_rejected(self):
        arm_config = copy.deepcopy(preflight.ARM_CONFIG)
        arm_config["contrast"]["learning_rate"] = 2.0e-5
        configs = {
            arm: preflight.COMMON_CONFIG | arm_config[arm]
            for arm in ("contrast", "anchor_control")
        }
        with mock.patch.object(preflight, "ARM_CONFIG", arm_config):
            with self.assertRaisesRegex(
                preflight.PreflightError,
                "outside data/adapter_path",
            ):
                preflight.validate_configs(configs)

    def test_missing_extra_and_changed_canonical_values_are_rejected(self):
        base = {
            arm: preflight.COMMON_CONFIG | preflight.ARM_CONFIG[arm]
            for arm in ("contrast", "anchor_control")
        }
        mutations = []
        missing = copy.deepcopy(base)
        del missing["contrast"]["seed"]
        mutations.append((missing, "missing"))
        extra = copy.deepcopy(base)
        extra["anchor_control"]["unexpected"] = True
        mutations.append((extra, "unexpected"))
        changed = copy.deepcopy(base)
        changed["contrast"]["iters"] = 401
        mutations.append((changed, "canonical values"))
        for configs, message in mutations:
            with self.subTest(message=message):
                with self.assertRaisesRegex(preflight.PreflightError, message):
                    preflight.validate_configs(configs)


class TestScheduleAndExposure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.provenance = {
            arm: preflight._load_jsonl(
                preflight.PACKAGE_ROOT / arm / "train_provenance.jsonl",
                f"{arm} provenance fixture",
            )
            for arm in ("contrast", "anchor_control")
        }

    def test_canonical_provenance_has_exact_seed42_schedule_and_exposure(self):
        schedule = preflight.build_training_schedule(self.provenance)
        self.assertEqual(
            schedule["hashes"],
            {
                "full_512_batch_permutation_sha256": (
                    preflight.EXPECTED_FULL_BATCH_PERMUTATION_SHA256
                ),
                "first_400_batch_indices_sha256": (
                    preflight.EXPECTED_FIRST_400_BATCHES_SHA256
                ),
                "flattened_3200_row_indices_sha256": (
                    preflight.EXPECTED_FIRST_3200_ROWS_SHA256
                ),
            },
        )
        self.assertEqual(schedule["exposure"], preflight.EXPECTED_EXPOSURE)
        self.assertEqual(len(set(schedule["flattened_row_indices"])), 3200)
        self.assertEqual(schedule["epoch_fraction"], 0.78125)

    def test_exposure_mutation_is_rejected(self):
        mutated = {arm: list(rows) for arm, rows in self.provenance.items()}
        selected_index = preflight.build_training_schedule(self.provenance)[
            "flattened_row_indices"
        ][0]
        changed = dict(mutated["anchor_control"][selected_index])
        changed["raw_prompt"] = "a deliberately different prompt"
        mutated["anchor_control"][selected_index] = changed
        with self.assertRaisesRegex(
            preflight.PreflightError, "Training exposure differs"
        ):
            preflight.build_training_schedule(mutated)


class TestPackageGates(unittest.TestCase):
    def test_canonical_package_passes_and_test_is_locked(self):
        package = preflight.validate_paired_package()
        self.assertFalse(package["identity"]["test_jsonl_present"])
        self.assertEqual(package["identity"]["test_examples_read_by_preflight"], 0)
        self.assertEqual(
            package["identity"]["manifest_sha256"],
            preflight.EXPECTED_PACKAGE_MANIFEST_SHA256,
        )

    def test_test_enabled_manifest_is_rejected(self):
        manifest = json.loads((preflight.PACKAGE_ROOT / "manifest.json").read_text())
        manifest["outputs"]["test"] = {"enabled": True, "present": True}
        with mock.patch.object(preflight, "_load_json_object", return_value=manifest):
            with self.assertRaisesRegex(
                preflight.PreflightError,
                "test absent and disabled",
            ):
                preflight.validate_paired_package()

    def test_extra_test_file_is_rejected_by_exact_inventory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            package_root = Path(tmpdir)
            (package_root / "manifest.json").write_text("{}")
            for arm in ("contrast", "anchor_control"):
                arm_dir = package_root / arm
                arm_dir.mkdir()
                for name in (
                    "manifest.json",
                    "train.jsonl",
                    "train_provenance.jsonl",
                    "valid.jsonl",
                ):
                    (arm_dir / name).write_text("{}\n")
            self.assertEqual(
                len(preflight._verify_exact_package_inventory(package_root)), 9
            )
            (package_root / "contrast" / "test.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(preflight.PreflightError, "inventory differs"):
                preflight._verify_exact_package_inventory(package_root)

    def test_root_manifest_hash_mismatch_fails_before_loading_records(self):
        with mock.patch.object(preflight, "sha256_file", return_value="0" * 64):
            with mock.patch.object(preflight, "_load_json_object") as load_json:
                with self.assertRaisesRegex(
                    preflight.PreflightError,
                    "hard-pinned artifact",
                ):
                    preflight.validate_paired_package()
        load_json.assert_not_called()


class TestIdentityGates(unittest.TestCase):
    def test_checkpoint_identity_mismatch_from_current_adapter_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            config_path = checkpoint / "adapter_config.json"
            weights_path = checkpoint / "adapters.safetensors"
            config_path.write_text("{}\n")
            weights_path.write_bytes(b"weights")
            config_hash = preflight.sha256_file(config_path)
            weights_hash = preflight.sha256_file(weights_path)
            manifest = {
                "step": 1200,
                "adapters_safetensors": {"destination": {"sha256": weights_hash}},
            }
            manifest_path = checkpoint / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            manifest_hash = preflight.sha256_file(manifest_path)
            expected_adapter = {
                "adapter_config_sha256": config_hash,
                "weight_files": [
                    {
                        "filename": "adapters.safetensors",
                        "size_bytes": len(b"weights"),
                        "sha256": weights_hash,
                    }
                ],
            }
            current_adapter = copy.deepcopy(expected_adapter)
            current_adapter["weight_files"][0]["sha256"] = "wrong"
            package_manifest = {
                "r2_collection": {
                    "model_identity": {"adapter_identity": expected_adapter}
                }
            }
            with (
                mock.patch.object(preflight, "CHECKPOINT_DIR", checkpoint),
                mock.patch.object(
                    preflight,
                    "EXPECTED_CHECKPOINT_MANIFEST_SHA256",
                    manifest_hash,
                ),
                mock.patch.object(
                    preflight,
                    "EXPECTED_ADAPTER_CONFIG_SHA256",
                    config_hash,
                ),
                mock.patch.object(
                    preflight,
                    "EXPECTED_ADAPTER_WEIGHT_SHA256",
                    weights_hash,
                ),
                mock.patch.object(
                    preflight,
                    "gather_adapter_identity",
                    return_value=current_adapter,
                ),
            ):
                with self.assertRaisesRegex(
                    preflight.PreflightError,
                    "Current adapter weights differ",
                ):
                    preflight.validate_checkpoint_identity(package_manifest, root)

    def test_source_version_mismatch_fails_before_source_inspection(self):
        versions = {
            "mlx": preflight.EXPECTED_MLX_VERSION,
            "mlx-lm": "0.31.0",
            "numpy": preflight.EXPECTED_NUMPY_VERSION,
            "transformers": preflight.EXPECTED_TRANSFORMERS_VERSION,
            "tokenizers": preflight.EXPECTED_TOKENIZERS_VERSION,
        }
        with (
            mock.patch.object(
                preflight.importlib.metadata,
                "version",
                side_effect=lambda distribution: versions[distribution],
            ),
            mock.patch.object(preflight.importlib.util, "find_spec") as find_spec,
        ):
            with self.assertRaisesRegex(preflight.PreflightError, "exactly 0.31.1"):
                preflight.validate_mlx_source()
        find_spec.assert_not_called()


class TestInspectTokenizedDataset(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def test_happy_path_reports_exact_processed_suffixes(self):
        dataset = ChatDataset(_chat_records(), self.tokenizer)
        report, processed = preflight.inspect_tokenized_dataset(
            "train",
            dataset,
            self.tokenizer,
            max_seq_length=32,
            batch_size=2,
        )
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["raw_record_itemlen_values"], [1])
        self.assertEqual(report["over_max_seq_length_count"], 0)
        self.assertEqual(
            [row["assistant_suffix_tokens"] for row in processed],
            [[201, 202], [201, 202]],
        )

    def test_truncation_is_rejected(self):
        dataset = ChatDataset(
            _chat_records(),
            self.tokenizer,
            extra_tokens=40,
        )
        with self.assertRaisesRegex(preflight.PreflightError, "would be truncated"):
            preflight.inspect_tokenized_dataset(
                "train", dataset, self.tokenizer, max_seq_length=16, batch_size=2
            )

    def test_prompt_prefix_mismatch_is_rejected(self):
        dataset = ChatDataset(
            _chat_records(),
            self.tokenizer,
            bad_prefix=True,
        )
        with self.assertRaisesRegex(preflight.PreflightError, "full-token prefix"):
            preflight.inspect_tokenized_dataset(
                "train", dataset, self.tokenizer, max_seq_length=32, batch_size=2
            )

    def test_empty_assistant_suffix_is_rejected(self):
        dataset = ChatDataset(
            _chat_records(),
            self.tokenizer,
            empty_suffix=True,
        )
        with self.assertRaisesRegex(
            preflight.PreflightError, "prompt offset is invalid"
        ):
            preflight.inspect_tokenized_dataset(
                "train", dataset, self.tokenizer, max_seq_length=32, batch_size=2
            )

    def test_invalid_assistant_target_is_rejected(self):
        dataset = ChatDataset(_chat_records(assistant="CIVIC"), self.tokenizer)
        with self.assertRaisesRegex(preflight.PreflightError, "lowercase word"):
            preflight.inspect_tokenized_dataset(
                "train", dataset, self.tokenizer, max_seq_length=32, batch_size=2
            )


class TestTokenizationAlignment(unittest.TestCase):
    def test_mocked_exact_loader_alignment_passes(self):
        configs, datasets, schedule, expected, reports = _mocked_tokenization_case()
        with (
            mock.patch.object(
                preflight,
                "_load_exact_mlx_datasets",
                return_value=(object(), datasets),
            ),
            mock.patch.object(
                preflight,
                "inspect_tokenized_dataset",
                side_effect=reports,
            ),
            mock.patch.object(preflight, "EXPECTED_TOKENIZATION_SHA256", expected),
        ):
            report = preflight.validate_tokenization(
                configs,
                package={},
                model_path=Path("model"),
                schedule=schedule,
            )
        self.assertTrue(report["assistant_suffix_stream_identical"])
        self.assertTrue(report["assistant_content_stream_identical"])
        self.assertEqual(report["differing_padded_shape_batches"], 264)
        self.assertFalse(
            report["optimizer_alignment_boundary"]["bitwise_common_random_numbers"]
        )

    def test_assistant_suffix_mismatch_between_arms_is_rejected(self):
        configs, datasets, schedule, expected, reports = _mocked_tokenization_case()
        reports[2][1][0]["assistant_suffix_tokens"] = [10]
        with (
            mock.patch.object(
                preflight,
                "_load_exact_mlx_datasets",
                return_value=(object(), datasets),
            ),
            mock.patch.object(
                preflight,
                "inspect_tokenized_dataset",
                side_effect=reports,
            ),
            mock.patch.object(preflight, "EXPECTED_TOKENIZATION_SHA256", expected),
        ):
            with self.assertRaisesRegex(
                preflight.PreflightError,
                "Assistant suffix tokens differ",
            ):
                preflight.validate_tokenization(
                    configs,
                    package={},
                    model_path=Path("model"),
                    schedule=schedule,
                )


class TestRuntimeAndLaunchPathGates(unittest.TestCase):
    def test_report_must_be_fresh_json_inside_reports(self):
        output = REPO_ROOT / "reports" / ".unit-r2-preflight-never-written.json"
        self.assertFalse(os.path.lexists(output))
        preflight.validate_runtime_context(
            preflight.CANONICAL_CONFIG_PATHS,
            output,
            REPO_ROOT,
        )
        with self.assertRaisesRegex(preflight.PreflightError, "inside"):
            preflight.validate_runtime_context(
                preflight.CANONICAL_CONFIG_PATHS,
                REPO_ROOT / "configs" / "unsafe.json",
                REPO_ROOT,
            )
        with tempfile.TemporaryDirectory(dir=REPO_ROOT / "reports") as tmpdir:
            existing = Path(tmpdir) / "existing.json"
            existing.write_text("{}\n")
            with self.assertRaisesRegex(preflight.PreflightError, "already exists"):
                preflight.validate_runtime_context(
                    preflight.CANONICAL_CONFIG_PATHS,
                    existing,
                    REPO_ROOT,
                )

    def test_launch_paths_enforce_test_lock_resume_and_fresh_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            package_root = root / "package"
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            resume = checkpoint / "adapters.safetensors"
            resume.write_bytes(b"r1")
            model = root / "model"
            model.mkdir()
            configs = {}
            for arm in ("contrast", "anchor_control"):
                data_dir = package_root / arm
                data_dir.mkdir(parents=True)
                (data_dir / "train.jsonl").write_text("{}\n")
                (data_dir / "valid.jsonl").write_text("{}\n")
                configs[arm] = {
                    "data": str(data_dir),
                    "adapter_path": str(root / f"adapter-{arm}"),
                    "resume_adapter_file": str(resume),
                }
            with (
                mock.patch.object(preflight, "PACKAGE_ROOT", package_root),
                mock.patch.object(preflight, "CHECKPOINT_DIR", checkpoint),
            ):
                paths = preflight.validate_launch_paths(configs, root, model)
                self.assertEqual(paths["contrast"]["resume_adapter_file"], resume)

                test_path = package_root / "contrast" / "test.jsonl"
                test_path.write_text("{}\n")
                with self.assertRaisesRegex(preflight.PreflightError, "test split"):
                    preflight.validate_launch_paths(configs, root, model)
                test_path.unlink()

                adapter = Path(configs["contrast"]["adapter_path"])
                adapter.mkdir()
                with self.assertRaisesRegex(preflight.PreflightError, "Fresh contrast"):
                    preflight.validate_launch_paths(configs, root, model)
                with self.assertRaisesRegex(
                    preflight.PreflightError,
                    "final adapter weights",
                ):
                    preflight.validate_launch_paths(
                        configs,
                        root,
                        model,
                        completed_arms=frozenset({"contrast"}),
                    )
                (adapter / "adapters.safetensors").write_bytes(b"done")
                completed = preflight.validate_launch_paths(
                    configs,
                    root,
                    model,
                    completed_arms=frozenset({"contrast"}),
                )
                self.assertEqual(completed["contrast"]["adapter_dir"], adapter)


class TestReportPublication(unittest.TestCase):
    def test_run_preflight_atomically_transitions_report_to_passed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            model = root / "model"
            model.mkdir()
            output = root / "report.json"
            config_paths = {
                "contrast": root / "contrast.yaml",
                "anchor_control": root / "control.yaml",
            }
            for path in config_paths.values():
                path.write_text("placeholder\n")
            configs = {
                arm: preflight.COMMON_CONFIG | preflight.ARM_CONFIG[arm]
                for arm in ("contrast", "anchor_control")
            }
            launch_paths = {
                arm: {
                    "data_dir": root / f"data-{arm}",
                    "adapter_dir": root / f"adapter-{arm}",
                    "resume_adapter_file": root / "resume.safetensors",
                }
                for arm in ("contrast", "anchor_control")
            }
            package = {
                "manifest": {"test_examples_read": 0, "heldout_targets_count": 0},
                "arms": {
                    arm: {"provenance": []} for arm in ("contrast", "anchor_control")
                },
                "identity": {"manifest_sha256": "package"},
            }
            original_atomic_write = preflight._atomic_write_json
            writes = []

            def record_write(path, report, *, replace):
                writes.append((report["status"], replace))
                original_atomic_write(path, report, replace=replace)

            def load_config(path):
                arm = (
                    "contrast" if path == config_paths["contrast"] else "anchor_control"
                )
                return configs[arm]

            with (
                mock.patch.object(preflight, "validate_runtime_context"),
                mock.patch.object(preflight, "_yaml_config", side_effect=load_config),
                mock.patch.object(
                    preflight,
                    "validate_launch_paths",
                    return_value=launch_paths,
                ),
                mock.patch.object(
                    preflight,
                    "require_clean_repository",
                    return_value={"repository": True, "dirty": False, "commit": "abc"},
                ),
                mock.patch.object(
                    preflight,
                    "validate_paired_package",
                    return_value=package,
                ),
                mock.patch.object(
                    preflight,
                    "validate_checkpoint_identity",
                    return_value={"checkpoint": "ok"},
                ),
                mock.patch.object(
                    preflight,
                    "validate_model_identity",
                    return_value={"model": "ok"},
                ),
                mock.patch.object(
                    preflight,
                    "validate_mlx_source",
                    return_value={"mlx": "ok"},
                ),
                mock.patch.object(
                    preflight,
                    "build_training_schedule",
                    return_value={"schedule": "ok"},
                ),
                mock.patch.object(
                    preflight,
                    "validate_tokenization",
                    return_value={"tokenization": "ok"},
                ),
                mock.patch.object(preflight, "sha256_file", return_value="config-hash"),
                mock.patch.object(
                    preflight,
                    "_reverify_launch_inputs",
                    return_value=launch_paths,
                ) as reverify,
                mock.patch.object(
                    preflight,
                    "_atomic_write_json",
                    side_effect=record_write,
                ),
            ):
                report = preflight.run_preflight(
                    config_paths,
                    model,
                    output,
                    repo_root=root,
                    launch_requested=True,
                )

            self.assertEqual(
                writes,
                [
                    ("pending_post_write_reverification", False),
                    ("passed", True),
                ],
            )
            self.assertEqual(reverify.call_count, 2)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(report["post_write_reverification"]["passed"])
            self.assertEqual(report["launch"]["status"], "ready")
            self.assertTrue(
                report["launch"]["child_reverification_immediately_before_load"]
            )
            self.assertEqual(json.loads(output.read_text()), report)


class TestChildLaunchAttestation(unittest.TestCase):
    def test_launch_snapshot_is_exact_hashed_read_only_and_test_free(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            source.mkdir()
            first = source / "train.jsonl"
            second = source / "model.safetensors"
            first.write_bytes(b"training rows\n")
            second.write_bytes(b"model bytes")
            snapshot = root / "snapshot"
            snapshot.mkdir()
            plan = {
                "data/contrast/train.jsonl": (
                    first,
                    preflight.sha256_file(first),
                ),
                "model/model.safetensors": (
                    second,
                    preflight.sha256_file(second),
                ),
            }
            try:
                with mock.patch.object(
                    preflight, "_launch_snapshot_plan", return_value=plan
                ):
                    identity = preflight.create_immutable_launch_snapshot(
                        snapshot, source
                    )
                preflight.verify_immutable_launch_snapshot(snapshot, identity)
                self.assertFalse(identity["test_files_present"])
                self.assertEqual(set(identity["files"]), set(plan))
                copied = snapshot / "data/contrast/train.jsonl"
                self.assertEqual(copied.stat().st_mode & 0o222, 0)
                copied.chmod(0o644)
                with self.assertRaisesRegex(
                    preflight.PreflightError, "remains writable"
                ):
                    preflight.verify_immutable_launch_snapshot(snapshot, identity)
            finally:
                preflight._unlock_launch_snapshot_for_cleanup(snapshot)

    def test_child_reverifies_in_process_immediately_before_mlx_run(self):
        commit = "a" * 40
        configs = {
            arm: preflight.COMMON_CONFIG | preflight.ARM_CONFIG[arm]
            for arm in ("contrast", "anchor_control")
        }
        paths = {
            "contrast": Path("contrast.yaml"),
            "anchor_control": Path("control.yaml"),
        }
        events = []

        def load_config(path):
            arm = "contrast" if path == paths["contrast"] else "anchor_control"
            return configs[arm]

        with (
            mock.patch.object(preflight, "_yaml_config", side_effect=load_config),
            mock.patch.object(
                preflight,
                "_validate_child_launch_report",
                side_effect=lambda *args: (
                    events.append("report"),
                    {"launch": {"input_snapshot": {"path": "/snapshot"}}},
                )[1],
            ),
            mock.patch.object(
                preflight,
                "_reverify_launch_inputs",
                side_effect=lambda *args: events.append("reverify"),
            ),
            mock.patch.object(
                preflight,
                "verify_immutable_launch_snapshot",
                return_value={
                    "model": Path("/snapshot/model"),
                    "checkpoint": Path("/snapshot/checkpoint/adapters.safetensors"),
                    "data": {
                        "contrast": Path("/snapshot/data/contrast"),
                        "anchor_control": Path("/snapshot/data/anchor_control"),
                    },
                },
            ),
            mock.patch(
                "mlx_lm.lora.run",
                side_effect=lambda args: events.append(("run", args)),
            ),
        ):
            result = preflight.run_attested_arm_child(
                "contrast",
                paths,
                Path("/model"),
                Path("/report.json"),
                Path("/repo"),
                frozenset(),
                commit,
                "b" * 64,
                Path("/snapshot"),
            )

        self.assertEqual(result, 0)
        self.assertEqual(events[:2], ["report", "reverify"])
        self.assertEqual(events[2][0], "run")
        self.assertEqual(events[2][1].model, "/snapshot/model")
        self.assertEqual(events[2][1].data, "/snapshot/data/contrast")
        self.assertEqual(
            events[2][1].resume_adapter_file,
            "/snapshot/checkpoint/adapters.safetensors",
        )

    def test_child_report_hash_and_running_state_are_bound(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report.json"
            report = {
                "status": "passed",
                "code_identity": {"commit": "a" * 40},
                "launch": {
                    "requested": True,
                    "status": "running",
                    "arms": {
                        "contrast": {"status": "running"},
                        "anchor_control": {"status": "pending"},
                    },
                },
            }
            output.write_text(json.dumps(report))
            digest = preflight.sha256_file(output)
            self.assertEqual(
                preflight._validate_child_launch_report(
                    output,
                    digest,
                    "a" * 40,
                    "contrast",
                    frozenset(),
                ),
                report,
            )
            with self.assertRaisesRegex(preflight.PreflightError, "changed"):
                preflight._validate_child_launch_report(
                    output,
                    "0" * 64,
                    "a" * 40,
                    "contrast",
                    frozenset(),
                )

    def test_git_commit_change_is_rejected_before_input_reverification(self):
        with (
            mock.patch.object(
                preflight,
                "gather_code_identity",
                return_value={
                    "repository": True,
                    "commit": "changed",
                    "dirty": True,
                },
            ),
            mock.patch.object(preflight, "validate_configs") as validate_configs,
        ):
            with self.assertRaisesRegex(preflight.PreflightError, "Git HEAD changed"):
                preflight._reverify_launch_inputs(
                    {},
                    {},
                    Path("/model"),
                    Path("/repo"),
                    Path("/repo/reports/report.json"),
                    expected_code_commit="attested",
                )
        validate_configs.assert_not_called()


class TestSequentialLaunch(unittest.TestCase):
    def _arguments(self):
        root = Path("/repo")
        return (
            {
                "contrast": root / "contrast.yaml",
                "anchor_control": root / "control.yaml",
            },
            {"contrast": {}, "anchor_control": {}},
            root / "model",
            root / "reports/preflight.json",
            root,
        )

    def _report(self, root):
        return {
            "status": "passed",
            "code_identity": {"commit": "attested-commit"},
            "configs": {
                arm: {"resolved_adapter_path": str(root / f"adapter-{arm}")}
                for arm in ("contrast", "anchor_control")
            },
            "launch": {
                "requested": True,
                "status": "ready",
                "arms": {
                    arm: {
                        "status": "pending",
                        "return_code": None,
                        "attested_report_sha256": None,
                        "output_identity": None,
                    }
                    for arm in ("contrast", "anchor_control")
                },
            },
        }

    def test_arms_launch_sequentially_after_each_reverification(self):
        config_paths, configs, model, output, root = self._arguments()
        paths = {
            arm: {"adapter_dir": root / f"adapter-{arm}"}
            for arm in ("contrast", "anchor_control")
        }
        report = self._report(root)
        events = []

        def reverify(*args):
            completed = args[5] if len(args) >= 6 else frozenset()
            self.assertEqual(args[6], "attested-commit")
            events.append(("reverify", tuple(sorted(completed))))
            return paths

        def run(command, cwd, check):
            del cwd, check
            arm = command[command.index("--internal-launch-arm") + 1]
            events.append(("run", arm))
            return SimpleNamespace(returncode=0)

        def validate(arm, adapter_dir):
            self.assertEqual(adapter_dir, paths[arm]["adapter_dir"])
            events.append(("validate", arm))
            return {"arm": arm}

        with (
            mock.patch.object(
                preflight, "_reverify_launch_inputs", side_effect=reverify
            ),
            mock.patch.object(preflight.subprocess, "run", side_effect=run),
            mock.patch.object(
                preflight,
                "_validate_completed_adapter",
                side_effect=validate,
            ),
            mock.patch.object(preflight, "_load_json_object", return_value=report),
            mock.patch.object(preflight, "_atomic_write_json"),
            mock.patch.object(preflight, "sha256_file", return_value="a" * 64),
            mock.patch.object(
                preflight,
                "create_immutable_launch_snapshot",
                return_value={"path": "snapshot", "files": {}},
            ),
        ):
            preflight.launch_attested_arms(
                config_paths,
                configs,
                model,
                output,
                root,
                "attested-commit",
                report,
            )

        self.assertEqual(
            events,
            [
                ("reverify", ()),
                ("run", "contrast"),
                ("validate", "contrast"),
                ("reverify", ("contrast",)),
                ("run", "anchor_control"),
                ("validate", "anchor_control"),
                ("reverify", ("anchor_control", "contrast")),
                ("validate", "contrast"),
                ("validate", "anchor_control"),
            ],
        )
        self.assertEqual(report["launch"]["status"], "completed")
        self.assertEqual(
            report["launch"]["arms"]["contrast"]["output_identity"],
            {"arm": "contrast"},
        )

    def test_failed_first_arm_prevents_control_launch(self):
        config_paths, configs, model, output, root = self._arguments()
        paths = {
            arm: {"adapter_dir": root / f"adapter-{arm}"}
            for arm in ("contrast", "anchor_control")
        }
        report = self._report(root)
        with (
            mock.patch.object(
                preflight,
                "_reverify_launch_inputs",
                return_value=paths,
            ),
            mock.patch.object(
                preflight.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=17),
            ) as run,
            mock.patch.object(preflight, "_validate_completed_adapter") as validate,
            mock.patch.object(preflight, "_load_json_object", return_value=report),
            mock.patch.object(preflight, "_atomic_write_json") as write_report,
            mock.patch.object(preflight, "sha256_file", return_value="a" * 64),
            mock.patch.object(
                preflight,
                "create_immutable_launch_snapshot",
                return_value={"path": "snapshot", "files": {}},
            ),
        ):
            with self.assertRaisesRegex(
                preflight.PreflightError,
                "contrast training exited 17",
            ):
                preflight.launch_attested_arms(
                    config_paths,
                    configs,
                    model,
                    output,
                    root,
                    "attested-commit",
                    report,
                )
        run.assert_called_once()
        validate.assert_not_called()
        self.assertEqual(report["launch"]["status"], "failed")
        self.assertEqual(report["launch"]["failed_arm"], "contrast")
        self.assertEqual(report["launch"]["arms"]["contrast"]["return_code"], 17)
        self.assertGreaterEqual(write_report.call_count, 2)


if __name__ == "__main__":
    unittest.main()
