import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import preflight_r1_training as preflight


class FakeTokenizer:
    def apply_chat_template(
        self, messages, tools=None, add_generation_prompt=False, return_dict=False
    ):
        tokens = [1]
        for message in messages:
            if message["role"] == "assistant":
                tokens.append(99)
            tokens.extend(message["tokens"])
        if add_generation_prompt and (not messages or messages[-1]["role"] != "assistant"):
            tokens.append(99)
        return tokens


class ChatDataset:
    def __init__(self, records, tokenizer, *, bad_prefix=False):
        self.records = records
        self.tokenizer = tokenizer
        self.chat_key = "messages"
        self.mask_prompt = True
        self.bad_prefix = bad_prefix

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    def process(self, record):
        messages = record["messages"]
        tokens = self.tokenizer.apply_chat_template(messages, return_dict=False)
        prompt = self.tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True, return_dict=False
        )
        if self.bad_prefix:
            tokens = [777] + tokens[1:]
        return tokens, len(prompt)


def _records(count=2, prompt_tokens=None, assistant_tokens=None, assistant_content="words"):
    prompt_tokens = [10, 11] if prompt_tokens is None else prompt_tokens
    assistant_tokens = [12, 13] if assistant_tokens is None else assistant_tokens
    return [
        {
            "messages": [
                {"role": "system", "content": "sys", "tokens": []},
                {"role": "user", "content": "prompt", "tokens": prompt_tokens},
                {
                    "role": "assistant",
                    "content": assistant_content,
                    "tokens": assistant_tokens,
                },
            ]
        }
        for _ in range(count)
    ]


class TestConfigAndPaths(unittest.TestCase):
    def test_canonical_config_passes(self):
        config = dict(preflight.CANONICAL_CONFIG)
        self.assertIs(preflight.validate_config(config), config)

    def test_wrong_fresh_base_flags_fail(self):
        base = dict(preflight.CANONICAL_CONFIG)
        for key, bad_value in (
            ("train", False),
            ("test", True),
            ("mask_prompt", False),
            ("resume_adapter_file", "r0.safetensors"),
        ):
            with self.subTest(key=key):
                config = dict(base)
                config[key] = bad_value
                with self.assertRaises(preflight.PreflightError):
                    preflight.validate_config(config)

    def test_missing_schedule_field_fails(self):
        config = dict(preflight.CANONICAL_CONFIG)
        del config["steps_per_eval"]
        with self.assertRaisesRegex(preflight.PreflightError, "missing"):
            preflight.validate_config(config)

    def test_test_file_and_existing_adapter_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "train.jsonl").write_text("{}\n")
            (data_dir / "valid.jsonl").write_text("{}\n")
            model_dir = root / "model"
            model_dir.mkdir()
            config = {"data": "data", "adapter_path": "adapter"}

            (data_dir / "test.jsonl").write_text("")
            with self.assertRaisesRegex(preflight.PreflightError, "test split"):
                preflight.validate_launch_paths(config, root, model_dir)
            (data_dir / "test.jsonl").unlink()

            (root / "adapter").mkdir()
            with self.assertRaisesRegex(preflight.PreflightError, "adapter output"):
                preflight.validate_launch_paths(config, root, model_dir)

    def test_missing_or_empty_required_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            model_dir = root / "model"
            model_dir.mkdir()
            config = {"data": "data", "adapter_path": "adapter"}

            (data_dir / "train.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(preflight.PreflightError, "valid split not found"):
                preflight.validate_launch_paths(config, root, model_dir)

            (data_dir / "valid.jsonl").write_text("")
            with self.assertRaisesRegex(preflight.PreflightError, "valid split is empty"):
                preflight.validate_launch_paths(config, root, model_dir)

    def test_dangling_test_and_adapter_symlinks_are_rejected(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "train.jsonl").write_text("{}\n")
            (data_dir / "valid.jsonl").write_text("{}\n")
            model_dir = root / "model"
            model_dir.mkdir()
            config = {"data": "data", "adapter_path": "adapter"}

            os.symlink(root / "missing-test", data_dir / "test.jsonl")
            with self.assertRaises(preflight.PreflightError):
                preflight.validate_launch_paths(config, root, model_dir)
            (data_dir / "test.jsonl").unlink()

            os.symlink(root / "missing-adapter", root / "adapter")
            with self.assertRaises(preflight.PreflightError):
                preflight.validate_launch_paths(config, root, model_dir)

    def test_runtime_context_rejects_alternate_root_and_unsafe_output(self):
        safe_output = preflight.SCRIPT_REPO_ROOT / "reports" / ".unit-preflight.json"
        self.assertFalse(os.path.lexists(safe_output))
        preflight.validate_runtime_context(
            preflight.CANONICAL_CONFIG_PATH, safe_output, preflight.SCRIPT_REPO_ROOT
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(preflight.PreflightError, "script root"):
                preflight.validate_runtime_context(
                    preflight.CANONICAL_CONFIG_PATH, safe_output, Path(tmp)
                )
        with self.assertRaisesRegex(preflight.PreflightError, "inside"):
            preflight.validate_runtime_context(
                preflight.CANONICAL_CONFIG_PATH,
                preflight.SCRIPT_REPO_ROOT / "configs" / "unsafe.json",
                preflight.SCRIPT_REPO_ROOT,
            )


class TestExactTokenGate(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()

    def test_happy_path_reports_positive_supervision(self):
        dataset = ChatDataset(_records(), self.tokenizer)
        report = preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)
        self.assertEqual(report["record_count"], 2)
        self.assertEqual(report["over_max_seq_length_count"], 0)
        self.assertGreater(report["supervised_tokens_after_cap"]["min"], 0)

    def test_too_few_rows_fails(self):
        dataset = ChatDataset(_records(count=1), self.tokenizer)
        with self.assertRaisesRegex(preflight.PreflightError, "fewer rows"):
            preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)

    def test_overlength_row_fails(self):
        dataset = ChatDataset(
            _records(prompt_tokens=list(range(20)), assistant_tokens=[12]), self.tokenizer
        )
        with self.assertRaisesRegex(preflight.PreflightError, "over max_seq_length"):
            preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)

    def test_zero_supervised_tokens_after_cap_fails(self):
        dataset = ChatDataset(
            _records(prompt_tokens=list(range(14)), assistant_tokens=[]), self.tokenizer
        )
        with self.assertRaisesRegex(preflight.PreflightError, "no supervised tokens"):
            preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)

    def test_prompt_prefix_mismatch_fails(self):
        dataset = ChatDataset(_records(), self.tokenizer, bad_prefix=True)
        with self.assertRaisesRegex(preflight.PreflightError, "prefix mismatches"):
            preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)

    def test_empty_assistant_target_fails_even_with_template_tokens(self):
        dataset = ChatDataset(_records(assistant_content=""), self.tokenizer)
        with self.assertRaisesRegex(preflight.PreflightError, "five-letter"):
            preflight.inspect_tokenized_split("train", dataset, self.tokenizer, 16, 2)


class TestHardPinnedIdentity(unittest.TestCase):
    def _identity(self, weight_hash=None):
        return {
            "mlx_lm_version": preflight.EXPECTED_MLX_LM_VERSION,
            "mlx_version": preflight.EXPECTED_MLX_VERSION,
            "config_sha256": "config-hash",
            "weights_files": [
                {
                    "filename": "model.safetensors",
                    "size_bytes": 1,
                    "sha256": weight_hash or preflight.EXPECTED_BASE_WEIGHT_SHA256,
                }
            ],
            "tokenizer_assets": [
                {"filename": "tokenizer.json", "size_bytes": 1, "sha256": "tokenizer-hash"}
            ],
        }

    def _manifest(self, adapter_hash=None):
        collection = self._identity()
        return {
            "dagger_inputs": {
                "collection_model_identity": collection,
                "collection_adapter_identity": {
                    "weight_files": [
                        {
                            "filename": "adapters.safetensors",
                            "size_bytes": 1,
                            "sha256": adapter_hash
                            or preflight.EXPECTED_R0_ADAPTER_WEIGHT_SHA256,
                        }
                    ]
                },
            },
            "cli_args": {
                "expected_base_weight_sha256": preflight.EXPECTED_BASE_WEIGHT_SHA256,
                "expected_adapter_weight_sha256": preflight.EXPECTED_R0_ADAPTER_WEIGHT_SHA256,
                "allow_noncanonical": False,
                "allow_nonmodel_collection": False,
            },
        }

    def test_wrong_current_base_hash_fails(self):
        with mock.patch.object(
            preflight, "gather_model_identity", return_value=self._identity("wrong")
        ):
            with self.assertRaisesRegex(preflight.PreflightError, "hard-pinned"):
                preflight.validate_model_identity(Path("model"), self._manifest())

    def test_wrong_collection_adapter_hash_fails(self):
        with mock.patch.object(
            preflight, "gather_model_identity", return_value=self._identity()
        ):
            with self.assertRaisesRegex(preflight.PreflightError, "r0 step-600"):
                preflight.validate_model_identity(Path("model"), self._manifest("wrong"))


class TestPackageBinding(unittest.TestCase):
    def test_hash_count_and_test_lock_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "package"
            data_dir.mkdir()
            parent_dir = root / "parent"
            parent_dir.mkdir()
            valid_records = "{\"messages\": []}\n"
            train_record = {"messages": []}
            train_lines = []
            provenance_lines = []
            train_hash = preflight._canonical_json_sha256(train_record)
            for index in range(8192):
                train_lines.append(json.dumps(train_record))
                provenance_lines.append(
                    json.dumps(
                        {
                            "chat_record_sha256": train_hash,
                            "state_hash": "root" if index < 32 else f"state-{index}",
                            "source_pool": "expert" if index < 4096 else "dagger",
                            "turn": 0 if index < 32 else 1,
                        }
                    )
                )
            (data_dir / "train.jsonl").write_text("\n".join(train_lines) + "\n")
            (data_dir / "train_provenance.jsonl").write_text(
                "\n".join(provenance_lines) + "\n"
            )
            (data_dir / "valid.jsonl").write_text(valid_records)
            (parent_dir / "valid.jsonl").write_text(valid_records)
            parent_manifest = {
                "splits": {
                    "valid": {
                        "example_count": 1,
                        "file_sha256": preflight.sha256_file(parent_dir / "valid.jsonl"),
                    }
                }
            }
            (parent_dir / "manifest.json").write_text(json.dumps(parent_manifest))

            def output(name):
                path = data_dir / name
                record_count = sum(1 for line in path.read_text().splitlines() if line)
                return {
                    "path": name,
                    "record_count": record_count,
                    "sha256": preflight.sha256_file(path),
                }

            manifest = {
                "package_schema_version": 1,
                "state_schema_version": 2,
                "sampling_algorithm_version": "balanced-repeat-tickets-v1",
                "canonical_r1": True,
                "source_split": "train",
                "heldout_targets_count": 0,
                "test_examples_read": 0,
                "dataset_manifest_input": {
                    "path": "parent/manifest.json",
                    "sha256": preflight.sha256_file(parent_dir / "manifest.json"),
                },
                "frozen_validation_source": {
                    "path": "parent/valid.jsonl",
                    "sha256": preflight.sha256_file(parent_dir / "valid.jsonl"),
                },
                "dagger_inputs": {
                    "collection_code_identity": {
                        "repository": True,
                        "dirty": False,
                        "commit": "abc",
                    }
                },
                "builder_code_identity": {
                    "repository": True,
                    "dirty": False,
                    "commit": "def",
                },
                "sampling": {
                    "total_size": 8192,
                    "pool_quotas": {"expert": 4096, "dagger": 4096},
                    "max_state_repeats": 4,
                    "max_root_total": 32,
                    "dagger_sampling": {
                        "requested": {
                            "invalid_rescue": 1024,
                            "repeat_rescue": 1024,
                            "novel_legal_disagreement": 1229,
                            "agreement_or_other": 819,
                        },
                        "allocated_after_redistribution": {
                            "invalid_rescue": 1024,
                            "repeat_rescue": 1024,
                            "novel_legal_disagreement": 1229,
                            "agreement_or_other": 819,
                        },
                    },
                },
                "outputs": {
                    "test": {"enabled": False, "present": False},
                    "train": output("train.jsonl"),
                    "train_provenance": output("train_provenance.jsonl"),
                    "valid": {
                        **output("valid.jsonl"),
                        "byte_identical_to_parent": True,
                    },
                },
            }
            (data_dir / "manifest.json").write_text(json.dumps(manifest))
            loaded, identity = preflight.validate_package(data_dir, root)
            self.assertTrue(loaded["canonical_r1"])
            self.assertEqual(identity["outputs"]["train"]["record_count"], 8192)

            bad_provenance = [json.loads(line) for line in provenance_lines]
            bad_provenance[100]["chat_record_sha256"] = "wrong"
            with self.assertRaisesRegex(preflight.PreflightError, "row binding"):
                preflight._validate_train_provenance(
                    [train_record] * 8192, bad_provenance
                )

            manifest["sampling"]["total_size"] = 8191
            (data_dir / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(preflight.PreflightError, "sample size"):
                preflight.validate_package(data_dir, root)
            manifest["sampling"]["total_size"] = 8192
            (data_dir / "manifest.json").write_text(json.dumps(manifest))

            (data_dir / "train.jsonl").write_text("{\"tampered\": true}\n")
            with self.assertRaisesRegex(preflight.PreflightError, "hash mismatch"):
                preflight.validate_package(data_dir, root)


if __name__ == "__main__":
    unittest.main()
