import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import FrozenInstanceError
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import build_r2_history_contrast_dataset as builder  # noqa: E402
from wordle_lm.data import sha256_file  # noqa: E402
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.patterns import FeedbackMatrix  # noqa: E402
from wordle_lm.provenance import (  # noqa: E402
    reconstruct_and_validate_train_targets,
)


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _file_tree(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _minimal_arms():
    train = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "history"},
            {"role": "assistant", "content": "civic"},
        ]
    }
    provenance = {
        "slot_id": "fixture:0",
        "state_hash": "a" * 64,
        "chat_record_sha256": hashlib.sha256(
            json.dumps(train, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    return {
        arm: {
            "train": [copy.deepcopy(train)],
            "provenance": [{**provenance, "arm": arm}],
        }
        for arm in ("contrast", "anchor_control")
    }


def _pinned_snapshot(relative_path, data, *, sha256=None):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return builder.PinnedFileSnapshot(
        relative_path=relative_path,
        data=data,
        sha256=sha256 or hashlib.sha256(data).hexdigest(),
        device=11,
        inode=22,
        size=len(data),
        mtime_ns=33,
        ctime_ns=44,
    )


class TestCanonicalCLIContract(unittest.TestCase):
    def test_default_invocation_is_the_exact_canonical_contract(self):
        args = builder.parse_args([])
        builder.validate_canonical_args(args)
        for name, expected in builder.CANONICAL_PATHS.items():
            self.assertEqual(getattr(args, name), expected)
        self.assertEqual(args.seed, builder.CANONICAL_SEED)
        self.assertEqual(args.rows_per_arm, builder.CANONICAL_TOTAL_ROWS)
        self.assertEqual(args.shared_rows, builder.CANONICAL_SHARED_ROWS)
        self.assertEqual(args.pair_count, builder.CANONICAL_PAIR_COUNT)
        self.assertEqual(
            args.max_pair_repeats,
            builder.CANONICAL_PAIR_MAX_REPEATS,
        )
        self.assertEqual(args.max_turns, 6)
        self.assertEqual(args.endgame_threshold, 15)

    def test_every_path_alias_and_numeric_change_is_rejected(self):
        defaults = builder.parse_args([])
        for name in builder.CANONICAL_PATHS:
            args = copy.deepcopy(defaults)
            setattr(args, name, f"./{getattr(args, name)}")
            with self.subTest(field=name):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    f"Canonical {name}",
                ):
                    builder.validate_canonical_args(args)

        for name in (
            "seed",
            "rows_per_arm",
            "shared_rows",
            "pair_count",
            "max_pair_repeats",
            "max_turns",
            "endgame_threshold",
        ):
            args = copy.deepcopy(defaults)
            setattr(args, name, getattr(args, name) + 1)
            with self.subTest(field=name):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    f"Canonical {name}",
                ):
                    builder.validate_canonical_args(args)

    def test_there_is_no_noncanonical_cli_bypass(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                builder.parse_args(["--allow-noncanonical"])

    def test_pinned_inputs_and_paths_never_name_a_test_jsonl(self):
        self.assertFalse(
            any(Path(path).name == "test.jsonl" for path in builder.CANONICAL_PATHS.values())
        )
        self.assertFalse(
            any(Path(path).name == "test.jsonl" for path in builder.EXPECTED_FILE_SHA256)
        )

    def test_checked_in_input_bytes_match_every_declared_pin(self):
        for relative_path, expected in builder.EXPECTED_FILE_SHA256.items():
            path = REPO_ROOT / relative_path
            with self.subTest(path=relative_path):
                self.assertTrue(path.is_file())
                self.assertFalse(path.is_symlink())
                self.assertEqual(sha256_file(path), expected)

    def test_main_is_bound_to_the_script_repository_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wrong_root = Path(tmpdir).resolve()
            with patch.object(builder.Path, "cwd", return_value=wrong_root):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    "from its repository root",
                ):
                    builder.main([])

    def test_clean_builder_identity_is_required(self):
        clean = {"repository": True, "commit": "a" * 40, "dirty": False}
        with patch.object(builder, "gather_code_identity", return_value=clean):
            self.assertEqual(builder._clean_builder_identity(REPO_ROOT), clean)

        for identity in (
            {**clean, "dirty": True},
            {**clean, "repository": False},
            {**clean, "commit": None},
        ):
            with self.subTest(identity=identity):
                with patch.object(builder, "gather_code_identity", return_value=identity):
                    with self.assertRaisesRegex(
                        builder.HistoryContrastBuildError,
                        "committed, clean builder code",
                    ):
                        builder._clean_builder_identity(REPO_ROOT)


class TestPinnedManifestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lexicon = Lexicon.from_files(
            REPO_ROOT / builder.CANONICAL_PATHS["solutions"],
            REPO_ROOT / builder.CANONICAL_PATHS["guesses"],
        )
        cls.dataset_provenance = reconstruct_and_validate_train_targets(
            REPO_ROOT / builder.CANONICAL_PATHS["dataset_manifest"],
            cls.lexicon,
        )
        cls.r2_manifest = json.loads(
            (REPO_ROOT / builder.CANONICAL_PATHS["r2_manifest"]).read_text()
        )
        cls.r1_manifest = json.loads(
            (
                REPO_ROOT
                / builder.CANONICAL_PATHS["r1_package"]
                / "manifest.json"
            ).read_text()
        )

    def test_checked_in_r2_manifest_satisfies_all_semantic_pins(self):
        builder.validate_r2_manifest(
            self.r2_manifest,
            lexicon=self.lexicon,
            dataset_provenance=self.dataset_provenance,
        )

    def test_r2_schema_execute_decode_turns_paths_and_model_are_fail_closed(self):
        mutations = {
            "schema": lambda value: value.update(manifest_schema_version=1),
            "repeat policy": lambda value: value.update(repeat_policy="rescue"),
            "decode": lambda value: value.update(
                decode_config={"max_new_tokens": 8, "temp": 0.1}
            ),
            "max turns": lambda value: value["cli_args"].update(max_turns=5),
            "raw history": lambda value: value.update(prompt_mode="state-id"),
            "input path": lambda value: value["cli_args"].update(
                output=f"./{builder.CANONICAL_PATHS['r2_states']}"
            ),
            "target hash": lambda value: value["targets"].update(sha256="0" * 64),
            "dataset binding": lambda value: value["dataset_manifest"].update(
                path=f"./{builder.CANONICAL_PATHS['dataset_manifest']}"
            ),
            "dirty collection": lambda value: value["code_identity"].update(dirty=True),
            "base weights": lambda value: value["model_identity"][
                "weights_files"
            ][0].update(sha256="0" * 64),
            "adapter weights": lambda value: value["model_identity"][
                "adapter_identity"
            ]["weight_files"][0].update(sha256="0" * 64),
        }
        for label, mutate in mutations.items():
            manifest = copy.deepcopy(self.r2_manifest)
            mutate(manifest)
            with self.subTest(label=label):
                with self.assertRaises(builder.HistoryContrastBuildError):
                    builder.validate_r2_manifest(
                        manifest,
                        lexicon=self.lexicon,
                        dataset_provenance=self.dataset_provenance,
                    )

    def test_checked_in_r1_manifest_satisfies_replay_package_binding(self):
        builder.validate_r1_manifest(
            self.r1_manifest,
            lexicon=self.lexicon,
            dataset_provenance=self.dataset_provenance,
        )

    def test_r1_dataset_outputs_validation_and_test_policy_are_fail_closed(self):
        mutations = {
            "schema": lambda value: value.update(package_schema_version=2),
            "dataset path": lambda value: value["dataset_manifest_input"].update(
                path=f"./{builder.CANONICAL_PATHS['dataset_manifest']}"
            ),
            "train hash": lambda value: value["outputs"]["train"].update(
                sha256="0" * 64
            ),
            "provenance alignment": lambda value: value["outputs"][
                "train_provenance"
            ].update(line_aligned_with_train=False),
            "valid binding": lambda value: value["outputs"]["valid"].update(
                byte_identical_to_parent=False
            ),
            "test present": lambda value: value["outputs"]["test"].update(present=True),
            "test read": lambda value: value.update(test_examples_read=1),
            "dirty builder": lambda value: value["builder_code_identity"].update(
                dirty=True
            ),
        }
        for label, mutate in mutations.items():
            manifest = copy.deepcopy(self.r1_manifest)
            mutate(manifest)
            with self.subTest(label=label):
                with self.assertRaises(builder.HistoryContrastBuildError):
                    builder.validate_r1_manifest(
                        manifest,
                        lexicon=self.lexicon,
                        dataset_provenance=self.dataset_provenance,
                    )

    def test_frozen_validation_is_strict_messages_only_and_never_test(self):
        valid_records = _jsonl(
            REPO_ROOT / builder.CANONICAL_PATHS["valid_jsonl"]
        )
        builder._validate_valid_records(valid_records, self.lexicon)

        extra = copy.deepcopy(valid_records)
        extra[0]["test_provenance"] = "forbidden"
        with self.assertRaisesRegex(builder.HistoryContrastBuildError, "extra keys"):
            builder._validate_valid_records(extra, self.lexicon)

        illegal = copy.deepcopy(valid_records)
        illegal[0]["messages"][2]["content"] = "xxxxx"
        with self.assertRaisesRegex(builder.HistoryContrastBuildError, "label is illegal"):
            builder._validate_valid_records(illegal, self.lexicon)


class TestSecurePathsAndHashes(unittest.TestCase):
    def test_existing_inputs_reject_aliases_escapes_and_symlink_components(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs" / "real").mkdir(parents=True)
            source = root / "inputs" / "real" / "data.json"
            source.write_text("data")
            self.assertEqual(
                builder._secure_existing_path(
                    root,
                    "inputs/real/data.json",
                    kind="file",
                ),
                source,
            )

            aliases = (
                "./inputs/real/data.json",
                "inputs/../inputs/real/data.json",
                str(source),
            )
            for alias in aliases:
                with self.subTest(alias=alias):
                    with self.assertRaises(builder.HistoryContrastBuildError):
                        builder._secure_existing_path(root, alias, kind="file")

            (root / "input-link").symlink_to(root / "inputs" / "real")
            with self.assertRaisesRegex(
                builder.HistoryContrastBuildError,
                "Symlinked input component",
            ):
                builder._secure_existing_path(
                    root,
                    "input-link/data.json",
                    kind="file",
                )

    def test_fresh_output_rejects_existing_dangling_and_symlinked_parents(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "outputs").mkdir()
            self.assertEqual(
                builder._secure_fresh_output(root, "outputs/new"),
                root / "outputs" / "new",
            )

            (root / "outputs" / "existing").mkdir()
            with self.assertRaisesRegex(builder.HistoryContrastBuildError, "already exists"):
                builder._secure_fresh_output(root, "outputs/existing")

            (root / "outputs" / "dangling").symlink_to(root / "missing")
            self.assertTrue(os.path.lexists(root / "outputs" / "dangling"))
            with self.assertRaisesRegex(builder.HistoryContrastBuildError, "already exists"):
                builder._secure_fresh_output(root, "outputs/dangling")

            (root / "real-parent").mkdir()
            (root / "parent-link").symlink_to(root / "real-parent")
            with self.assertRaisesRegex(
                builder.HistoryContrastBuildError,
                "Symlinked output parent",
            ):
                builder._secure_fresh_output(root, "parent-link/new")

            with self.assertRaises(builder.HistoryContrastBuildError):
                builder._secure_fresh_output(root, "outputs/../new")

    def test_hash_verification_happens_before_returning_any_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs" / "r1").mkdir(parents=True)
            (root / "outputs").mkdir()
            pinned = root / "inputs" / "pinned.json"
            pinned.write_bytes(b"pinned bytes")
            expected = hashlib.sha256(pinned.read_bytes()).hexdigest()
            args = SimpleNamespace(
                r1_package="inputs/r1",
                output_dir="outputs/package",
            )

            with patch.object(
                builder,
                "EXPECTED_FILE_SHA256",
                {"inputs/pinned.json": expected},
            ):
                snapshots, publication_guard = (
                    builder._verify_canonical_paths_and_hashes(root, args)
                )
            snapshot = snapshots["inputs/pinned.json"]
            self.assertEqual(snapshot.relative_path, "inputs/pinned.json")
            self.assertEqual(snapshot.data, b"pinned bytes")
            self.assertEqual(snapshot.sha256, expected)
            self.assertEqual(
                hashlib.sha256(snapshot.data).hexdigest(),
                snapshot.sha256,
            )
            self.assertEqual(publication_guard.output_path, root / "outputs" / "package")
            with self.assertRaises(TypeError):
                snapshots["other"] = snapshot
            with self.assertRaises(FrozenInstanceError):
                snapshot.data = b"mutated"

            with patch.object(
                builder,
                "EXPECTED_FILE_SHA256",
                {"inputs/pinned.json": "0" * 64},
            ):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    "Pinned input hash mismatch",
                ):
                    builder._verify_canonical_paths_and_hashes(root, args)
            self.assertFalse(publication_guard.output_path.exists())

    def test_opened_snapshot_bytes_survive_pathname_aba_replacement(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs").mkdir()
            source = root / "inputs" / "record.json"
            original_bytes = b'{"identity": "pinned"}'
            source.write_bytes(original_bytes)
            expected = hashlib.sha256(original_bytes).hexdigest()
            displaced = root / "inputs" / "record.original"
            real_open = builder._open_relative_fd

            def open_then_replace_path(repo_root, relative_path, *, kind):
                fd = real_open(repo_root, relative_path, kind=kind)
                source.rename(displaced)
                source.write_bytes(b'{"identity": "attacker"}')
                return fd

            with patch.object(
                builder,
                "_open_relative_fd",
                side_effect=open_then_replace_path,
            ):
                snapshot = builder._read_pinned_snapshot(
                    root,
                    "inputs/record.json",
                    expected,
                )

            self.assertEqual(snapshot.data, original_bytes)
            self.assertEqual(snapshot.sha256, hashlib.sha256(snapshot.data).hexdigest())
            self.assertEqual(json.loads(snapshot.data), {"identity": "pinned"})
            self.assertEqual(json.loads(source.read_bytes()), {"identity": "attacker"})
            source.unlink()
            displaced.rename(source)
            self.assertEqual(source.read_bytes(), original_bytes)

    def test_snapshot_parsers_use_verified_bytes_while_source_path_is_swapped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs" / "r1").mkdir(parents=True)
            (root / "outputs").mkdir()
            pinned_inputs = {
                "inputs/pinned.json": b'{"source": "verified"}',
                "inputs/rows.jsonl": b'{"row": "verified"}\n',
                "inputs/valid.jsonl": b'{"validation": "verified"}\n',
            }
            for relative_path, data in pinned_inputs.items():
                (root / relative_path).write_bytes(data)
            args = SimpleNamespace(
                r1_package="inputs/r1",
                output_dir="outputs/package",
            )
            expected = {
                relative_path: hashlib.sha256(data).hexdigest()
                for relative_path, data in pinned_inputs.items()
            }
            with patch.object(
                builder,
                "EXPECTED_FILE_SHA256",
                expected,
            ):
                snapshots, _ = builder._verify_canonical_paths_and_hashes(root, args)

            displaced = {}
            for relative_path in pinned_inputs:
                source = root / relative_path
                backup = source.with_suffix(source.suffix + ".original")
                source.rename(backup)
                source.write_bytes(b'{"source": "attacker"}\n')
                displaced[relative_path] = backup
            self.assertEqual(
                builder._load_json_snapshot(
                    snapshots["inputs/pinned.json"],
                    "snapshot fixture",
                ),
                {"source": "verified"},
            )
            self.assertEqual(
                builder._load_jsonl_snapshot(
                    snapshots["inputs/rows.jsonl"],
                    "snapshot rows",
                ),
                [{"row": "verified"}],
            )
            self.assertEqual(
                snapshots["inputs/valid.jsonl"].data,
                pinned_inputs["inputs/valid.jsonl"],
            )
            for relative_path, backup in displaced.items():
                source = root / relative_path
                source.unlink()
                backup.rename(source)
                self.assertEqual(source.read_bytes(), pinned_inputs[relative_path])

    def test_matrix_loader_consumes_only_verified_snapshot_bytes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs" / "r1").mkdir(parents=True)
            (root / "outputs").mkdir()
            (root / "cache").mkdir()
            lexicon = Lexicon(
                solutions=["civic", "vivid"],
                allowed_guesses=["abbey", "civic", "vivid"],
            )
            metadata_path = root / "cache" / "patterns.json"
            FeedbackMatrix(
                lexicon.sorted_guesses(),
                lexicon.sorted_solutions(),
                use_numpy=True,
            ).save(metadata_path)
            matrix_path = metadata_path.with_suffix(".npy")
            expected = {
                "cache/patterns.json": hashlib.sha256(
                    metadata_path.read_bytes()
                ).hexdigest(),
                "cache/patterns.npy": hashlib.sha256(
                    matrix_path.read_bytes()
                ).hexdigest(),
            }
            args = SimpleNamespace(
                r1_package="inputs/r1",
                output_dir="outputs/package",
            )
            with patch.object(builder, "EXPECTED_FILE_SHA256", expected):
                snapshots, _ = builder._verify_canonical_paths_and_hashes(root, args)

            metadata_path.write_bytes(b"{}")
            matrix_path.write_bytes(b"attacker matrix")
            matrix, identity = builder._load_feedback_matrix_snapshots(
                snapshots["cache/patterns.json"],
                snapshots["cache/patterns.npy"],
                lexicon,
            )
            self.assertEqual(matrix.get_pattern_string("abbey", "civic"), "BBBBB")
            self.assertEqual(
                identity["metadata_sha256"],
                expected["cache/patterns.json"],
            )
            self.assertEqual(
                identity["npy_raw_sha256"],
                expected["cache/patterns.npy"],
            )

    def test_source_output_nesting_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir).resolve()
            (root / "inputs" / "r1").mkdir(parents=True)
            pinned = root / "inputs" / "pinned.json"
            pinned.write_text("pinned")
            expected = hashlib.sha256(pinned.read_bytes()).hexdigest()
            args = SimpleNamespace(
                r1_package="inputs/r1",
                output_dir="inputs/r1/nested-output",
            )
            with patch.object(
                builder,
                "EXPECTED_FILE_SHA256",
                {"inputs/pinned.json": expected},
            ):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    "nesting is forbidden",
                ):
                    builder._verify_canonical_paths_and_hashes(root, args)


class TestPinnedSnapshotByteParsers(unittest.TestCase):
    def _dataset_provenance_fixture(self):
        solutions = [
            "abbey",
            "adieu",
            "apple",
            "arose",
            "civic",
            "crane",
            "raise",
            "slate",
            "stare",
            "vivid",
        ]
        lexicon = Lexicon(solutions=solutions, allowed_guesses=solutions)
        seed = 17
        train_ratio = 0.6
        val_ratio = 0.2
        split = builder.make_stable_split(
            [{"target": target} for target in lexicon.sorted_solutions()],
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        targets = {
            "train": sorted(row["target"] for row in split["train"]),
            "valid": sorted(row["target"] for row in split["val"]),
            "test": sorted(row["target"] for row in split["test"]),
        }
        manifest = {
            "seed": seed,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "lexicon_manifest": lexicon.manifest(),
            "splits": {
                name: {
                    "target_count": len(split_targets),
                    "targets_sha256": builder.sha256_targets(split_targets),
                }
                for name, split_targets in targets.items()
            },
        }
        snapshot = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/dataset/manifest.json",
            json.dumps(manifest, sort_keys=True),
        )
        return snapshot, lexicon, manifest, targets

    @staticmethod
    def _feedback_matrix_fixture():
        import numpy as np

        lexicon = Lexicon(
            solutions=["civic", "vivid"],
            allowed_guesses=["abbey", "civic", "vivid"],
        )
        source = FeedbackMatrix(
            lexicon.sorted_guesses(),
            lexicon.sorted_solutions(),
            use_numpy=True,
        )
        npy_buffer = BytesIO()
        np.save(npy_buffer, source.matrix, allow_pickle=False)
        npy_data = npy_buffer.getvalue()
        metadata = {
            "schema_version": builder.MATRIX_SCHEMA_VERSION,
            "lexicon_hash": source.lexicon_hash,
            "use_numpy": True,
            "allowed_guesses": source.allowed_guesses,
            "solutions": source.solutions,
            "allowed_guesses_sha256": hashlib.sha256(
                ",".join(source.allowed_guesses).encode()
            ).hexdigest(),
            "solutions_sha256": hashlib.sha256(
                ",".join(source.solutions).encode()
            ).hexdigest(),
            "matrix_file": "patterns.npy",
            "shape": list(source.matrix.shape),
            "dtype": str(source.matrix.dtype),
            "matrix_sha256": hashlib.sha256(source.matrix.tobytes()).hexdigest(),
        }
        metadata_snapshot = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/cache/patterns.json",
            json.dumps(metadata, sort_keys=True),
        )
        npy_snapshot = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/cache/patterns.npy",
            npy_data,
        )
        return lexicon, metadata, metadata_snapshot, npy_snapshot

    def test_json_and_jsonl_parse_snapshot_data_without_path_access(self):
        json_snapshot = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/json/object.json",
            b'{"identity":"snapshot","value":7}',
        )
        jsonl_snapshot = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/json/rows.jsonl",
            b'{"row":1}\n{"row":2}\n',
        )
        self.assertFalse((REPO_ROOT / json_snapshot.relative_path).exists())
        self.assertFalse((REPO_ROOT / jsonl_snapshot.relative_path).exists())

        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("path read")),
            patch.object(Path, "open", side_effect=AssertionError("path open")),
        ):
            self.assertEqual(
                builder._load_json_snapshot(json_snapshot, "fixture"),
                {"identity": "snapshot", "value": 7},
            )
            self.assertEqual(
                builder._load_jsonl_snapshot(jsonl_snapshot, "fixture rows"),
                [{"row": 1}, {"row": 2}],
            )

    def test_json_snapshot_parsers_reject_wrong_identity_and_malformed_rows(self):
        for label, snapshot, pattern in (
            ("wrong JSON identity", SimpleNamespace(data=b"{}"), "pinned file"),
            (
                "malformed JSON",
                _pinned_snapshot("missing/broken.json", b"{"),
                "Invalid object JSON",
            ),
            (
                "non-object JSON",
                _pinned_snapshot("missing/array.json", b"[]"),
                "must be a JSON object",
            ),
        ):
            with self.subTest(label=label):
                with self.assertRaisesRegex(builder.HistoryContrastBuildError, pattern):
                    builder._load_json_snapshot(snapshot, "object")

        for label, snapshot, pattern in (
            ("wrong JSONL identity", SimpleNamespace(data=b"{}\n"), "pinned file"),
            (
                "malformed JSONL",
                _pinned_snapshot("missing/broken.jsonl", b"{\n"),
                "Invalid rows JSONL",
            ),
            (
                "blank JSONL row",
                _pinned_snapshot("missing/blank.jsonl", b'{"row":1}\n\n'),
                "Blank line",
            ),
            (
                "non-object JSONL row",
                _pinned_snapshot("missing/array.jsonl", b"[]\n"),
                "Non-object row",
            ),
            (
                "empty JSONL",
                _pinned_snapshot("missing/empty.jsonl", b""),
                "is empty",
            ),
        ):
            with self.subTest(label=label):
                with self.assertRaisesRegex(builder.HistoryContrastBuildError, pattern):
                    builder._load_jsonl_snapshot(snapshot, "rows")

    def test_lexicon_is_built_from_snapshot_data_without_word_list_paths(self):
        solutions = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/words/solutions.txt",
            b"vivid\ncivic\nvivid\n",
        )
        guesses = _pinned_snapshot(
            "unmaterialized-snapshot-fixtures/words/guesses.txt",
            b"abbey\ncivic\nvivid\n",
        )
        self.assertFalse((REPO_ROOT / solutions.relative_path).exists())
        self.assertFalse((REPO_ROOT / guesses.relative_path).exists())

        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("path read")),
            patch.object(Path, "open", side_effect=AssertionError("path open")),
        ):
            lexicon = builder._lexicon_from_snapshots(solutions, guesses)
        self.assertEqual(lexicon.sorted_solutions(), ["civic", "vivid"])
        self.assertEqual(lexicon.sorted_guesses(), ["abbey", "civic", "vivid"])

    def test_lexicon_snapshot_validation_fails_closed(self):
        valid_solution = _pinned_snapshot("missing/solutions.txt", b"civic\n")
        cases = (
            (
                "wrong snapshot identity",
                SimpleNamespace(data=b"civic\n"),
                _pinned_snapshot("missing/guesses.txt", b"civic\n"),
                "pinned file snapshot",
            ),
            (
                "invalid UTF-8",
                valid_solution,
                _pinned_snapshot("missing/guesses.txt", b"civic\n\xff"),
                "Invalid UTF-8",
            ),
            (
                "non-lowercase word",
                valid_solution,
                _pinned_snapshot("missing/guesses.txt", b"CIVIC\ncivic\n"),
                "Non-lowercase word",
            ),
            (
                "solution absent from guesses",
                valid_solution,
                _pinned_snapshot("missing/guesses.txt", b"abbey\n"),
                "Invalid pinned lexicon",
            ),
        )
        for label, solution_snapshot, guess_snapshot, pattern in cases:
            with self.subTest(label=label):
                with self.assertRaisesRegex(builder.HistoryContrastBuildError, pattern):
                    builder._lexicon_from_snapshots(
                        solution_snapshot,
                        guess_snapshot,
                    )

    def test_dataset_provenance_uses_snapshot_identity_and_bytes_only(self):
        snapshot, lexicon, manifest, targets = self._dataset_provenance_fixture()
        self.assertFalse((REPO_ROOT / snapshot.relative_path).exists())

        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("path read")),
            patch.object(Path, "open", side_effect=AssertionError("path open")),
        ):
            provenance = builder._reconstruct_dataset_provenance_snapshot(
                snapshot,
                lexicon,
            )
        self.assertEqual(provenance["manifest"], manifest)
        self.assertEqual(provenance["manifest_path"], snapshot.relative_path)
        self.assertEqual(provenance["manifest_sha256"], snapshot.sha256)
        for split_name in ("train", "valid", "test"):
            self.assertEqual(provenance[f"{split_name}_targets"], targets[split_name])

    def test_dataset_provenance_rejects_manifest_identity_and_split_hash_mismatch(self):
        _, lexicon, manifest, _ = self._dataset_provenance_fixture()
        mutations = {
            "missing structural identity": lambda value: value.pop("seed"),
            "lexicon identity": lambda value: value["lexicon_manifest"].update(
                lexicon_sha256="0" * 64
            ),
            "split hash": lambda value: value["splits"]["train"].update(
                targets_sha256="0" * 64
            ),
        }
        for label, mutate in mutations.items():
            changed = copy.deepcopy(manifest)
            mutate(changed)
            snapshot = _pinned_snapshot(
                f"unmaterialized-snapshot-fixtures/dataset/{label}.json",
                json.dumps(changed, sort_keys=True),
            )
            with self.subTest(label=label):
                with self.assertRaises(builder.HistoryContrastBuildError):
                    builder._reconstruct_dataset_provenance_snapshot(
                        snapshot,
                        lexicon,
                    )

    @unittest.skipUnless(builder.HAS_NUMPY, "NumPy is required")
    def test_feedback_matrix_loads_snapshot_bytes_and_reports_snapshot_identity(self):
        lexicon, _, metadata_snapshot, npy_snapshot = self._feedback_matrix_fixture()
        self.assertFalse((REPO_ROOT / metadata_snapshot.relative_path).exists())
        self.assertFalse((REPO_ROOT / npy_snapshot.relative_path).exists())

        with (
            patch.object(Path, "read_bytes", side_effect=AssertionError("path read")),
            patch.object(Path, "open", side_effect=AssertionError("path open")),
        ):
            matrix, identity = builder._load_feedback_matrix_snapshots(
                metadata_snapshot,
                npy_snapshot,
                lexicon,
            )
        self.assertEqual(matrix.get_pattern_string("abbey", "civic"), "BBBBB")
        self.assertEqual(identity["metadata_path"], metadata_snapshot.relative_path)
        self.assertEqual(identity["metadata_sha256"], metadata_snapshot.sha256)
        self.assertEqual(identity["npy_path"], npy_snapshot.relative_path)
        self.assertEqual(identity["npy_raw_sha256"], npy_snapshot.sha256)

    @unittest.skipUnless(builder.HAS_NUMPY, "NumPy is required")
    def test_feedback_matrix_snapshot_validation_covers_identity_hash_shape_and_dtype(self):
        import numpy as np

        lexicon, metadata, _, npy_snapshot = self._feedback_matrix_fixture()

        wrong_identity = copy.deepcopy(metadata)
        wrong_identity["matrix_file"] = "different.npy"

        wrong_content_hash = copy.deepcopy(metadata)
        wrong_content_hash["matrix_sha256"] = "0" * 64

        wrong_shape_buffer = BytesIO()
        np.save(wrong_shape_buffer, np.zeros((1, 1), dtype=np.uint8), allow_pickle=False)

        wrong_dtype_buffer = BytesIO()
        expected_shape = tuple(metadata["shape"])
        np.save(
            wrong_dtype_buffer,
            np.zeros(expected_shape, dtype=np.uint16),
            allow_pickle=False,
        )

        cases = (
            (
                "matrix filename identity",
                wrong_identity,
                npy_snapshot,
                "names a different .npy snapshot",
            ),
            (
                "matrix content hash",
                wrong_content_hash,
                npy_snapshot,
                "content hash mismatch",
            ),
            (
                "raw npy snapshot hash",
                metadata,
                _pinned_snapshot(
                    npy_snapshot.relative_path,
                    npy_snapshot.data,
                    sha256="0" * 64,
                ),
                "snapshot identity does not match its immutable bytes",
            ),
            (
                "decoded matrix shape",
                metadata,
                _pinned_snapshot(
                    npy_snapshot.relative_path,
                    wrong_shape_buffer.getvalue(),
                ),
                "shape mismatch",
            ),
            (
                "decoded matrix dtype",
                metadata,
                _pinned_snapshot(
                    npy_snapshot.relative_path,
                    wrong_dtype_buffer.getvalue(),
                ),
                "dtype mismatch",
            ),
            (
                "malformed npy bytes",
                metadata,
                _pinned_snapshot(npy_snapshot.relative_path, b"not-an-npy"),
                "Invalid pinned feedback matrix .npy",
            ),
        )
        for label, metadata_value, matrix_snapshot, pattern in cases:
            metadata_snapshot = _pinned_snapshot(
                "unmaterialized-snapshot-fixtures/cache/patterns.json",
                json.dumps(metadata_value, sort_keys=True),
            )
            with self.subTest(label=label):
                with self.assertRaisesRegex(builder.HistoryContrastBuildError, pattern):
                    builder._load_feedback_matrix_snapshots(
                        metadata_snapshot,
                        matrix_snapshot,
                        lexicon,
                    )


class TestAtomicDualPackageWriter(unittest.TestCase):
    def setUp(self):
        self.valid_bytes = b'{"messages": []}\n'
        self.root_manifest = {"experiment_schema_version": 1, "test_examples_read": 0}
        self.arm_manifests = {
            arm: {"arm": arm, "heldout_targets_count": 0, "test_examples_read": 0}
            for arm in ("contrast", "anchor_control")
        }

    def test_writes_fresh_dual_package_with_bound_hashes_and_no_test_split(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "package"
            root_before = copy.deepcopy(self.root_manifest)
            arms = _minimal_arms()
            arms_before = copy.deepcopy(arms)
            manifests_before = copy.deepcopy(self.arm_manifests)

            final_manifest = builder.write_dual_package(
                output,
                arms,
                self.valid_bytes,
                self.root_manifest,
                self.arm_manifests,
            )

            self.assertEqual(self.root_manifest, root_before)
            self.assertEqual(arms, arms_before)
            self.assertEqual(self.arm_manifests, manifests_before)
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"manifest.json", "contrast", "anchor_control"},
            )
            self.assertFalse(any(path.name == "test.jsonl" for path in output.rglob("*")))
            self.assertEqual(json.loads((output / "manifest.json").read_text()), final_manifest)

            for arm in ("contrast", "anchor_control"):
                arm_dir = output / arm
                self.assertEqual(
                    {path.name for path in arm_dir.iterdir()},
                    {
                        "train.jsonl",
                        "train_provenance.jsonl",
                        "valid.jsonl",
                        "manifest.json",
                    },
                )
                self.assertEqual((arm_dir / "valid.jsonl").read_bytes(), self.valid_bytes)
                manifest = json.loads((arm_dir / "manifest.json").read_text())
                outputs = manifest["outputs"]
                self.assertEqual(outputs["train"]["record_count"], 1)
                self.assertEqual(
                    outputs["train"]["sha256"],
                    sha256_file(arm_dir / "train.jsonl"),
                )
                self.assertEqual(
                    outputs["train_provenance"]["sha256"],
                    sha256_file(arm_dir / "train_provenance.jsonl"),
                )
                self.assertEqual(
                    outputs["valid"]["sha256"],
                    sha256_file(arm_dir / "valid.jsonl"),
                )
                self.assertEqual(outputs["test"], {"present": False, "enabled": False})
                root_arm = final_manifest["outputs"]["arms"][arm]
                self.assertEqual(
                    root_arm["manifest_sha256"],
                    sha256_file(arm_dir / "manifest.json"),
                )

    def test_publication_is_byte_deterministic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first = Path(tmpdir) / "first"
            second = Path(tmpdir) / "second"
            for output in (first, second):
                builder.write_dual_package(
                    output,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                )
            self.assertEqual(_file_tree(first), _file_tree(second))

    def test_refuses_existing_dangling_and_symlink_parent_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(
                builder.HistoryContrastBuildError,
                "already exists|overwrite",
            ):
                builder.write_dual_package(
                    existing,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                )

            dangling = root / "dangling"
            dangling.symlink_to(root / "missing")
            with self.assertRaisesRegex(
                builder.HistoryContrastBuildError,
                "already exists|overwrite",
            ):
                builder.write_dual_package(
                    dangling,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                )

            real_parent = root / "real-parent"
            real_parent.mkdir()
            linked_parent = root / "linked-parent"
            linked_parent.symlink_to(real_parent)
            with self.assertRaisesRegex(builder.HistoryContrastBuildError, "symlink"):
                builder.write_dual_package(
                    linked_parent / "package",
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                )

    def test_failure_cleans_temp_tree_and_never_publishes_partial_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "package"
            original_write = builder._write_bytes_at
            calls = 0

            def fail_during_second_staged_file(directory_fd, name, data):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected write failure")
                return original_write(directory_fd, name, data)

            with patch.object(
                builder,
                "_write_bytes_at",
                side_effect=fail_during_second_staged_file,
            ):
                with self.assertRaisesRegex(RuntimeError, "injected write failure"):
                    builder.write_dual_package(
                        output,
                        _minimal_arms(),
                        self.valid_bytes,
                        self.root_manifest,
                        self.arm_manifests,
                    )
            self.assertFalse(os.path.lexists(output))
            self.assertEqual(list(root.glob(".package.*")), [])

    def test_pre_publish_check_runs_after_staging_and_failure_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            successful_output = root / "successful"
            calls = []

            def inspect_staged_tree():
                calls.append("checked")
                self.assertFalse(os.path.lexists(successful_output))
                staged = list(root.glob(".successful.*"))
                self.assertEqual(len(staged), 1)
                self.assertTrue((staged[0] / "manifest.json").is_file())
                self.assertTrue((staged[0] / "contrast" / "manifest.json").is_file())
                self.assertTrue(
                    (staged[0] / "anchor_control" / "manifest.json").is_file()
                )

            builder.write_dual_package(
                successful_output,
                _minimal_arms(),
                self.valid_bytes,
                self.root_manifest,
                self.arm_manifests,
                pre_publish_check=inspect_staged_tree,
            )
            self.assertEqual(calls, ["checked"])
            self.assertTrue(successful_output.is_dir())

            failed_output = root / "failed"

            def reject_publish():
                self.assertFalse(os.path.lexists(failed_output))
                self.assertEqual(len(list(root.glob(".failed.*"))), 1)
                raise builder.HistoryContrastBuildError("identity changed")

            with self.assertRaisesRegex(
                builder.HistoryContrastBuildError,
                "identity changed",
            ):
                builder.write_dual_package(
                    failed_output,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                    pre_publish_check=reject_publish,
                )
            self.assertFalse(os.path.lexists(failed_output))
            self.assertEqual(list(root.glob(".failed.*")), [])

    def test_destination_created_after_final_check_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "raced"
            real_noreplace = builder._atomic_rename_directory_noreplace
            raced_inode = None

            def create_destination_at_atomic_publish(parent_fd, source_name, destination_name):
                nonlocal raced_inode
                os.mkdir(destination_name, dir_fd=parent_fd)
                raced_inode = os.stat(
                    destination_name,
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                ).st_ino
                return real_noreplace(parent_fd, source_name, destination_name)

            with patch.object(
                builder,
                "_atomic_rename_directory_noreplace",
                side_effect=create_destination_at_atomic_publish,
            ):
                with self.assertRaisesRegex(
                    builder.HistoryContrastBuildError,
                    "destination appeared concurrently",
                ):
                    builder.write_dual_package(
                        output,
                        _minimal_arms(),
                        self.valid_bytes,
                        self.root_manifest,
                        self.arm_manifests,
                    )
            self.assertIsNotNone(raced_inode)
            self.assertTrue(output.is_dir())
            self.assertEqual(output.stat().st_ino, raced_inode)
            self.assertEqual(list(output.iterdir()), [])

    def test_interrupt_after_successful_rename_never_clears_published_package(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            reference = root / "reference"
            output = root / "interrupted"
            builder.write_dual_package(
                reference,
                _minimal_arms(),
                self.valid_bytes,
                self.root_manifest,
                self.arm_manifests,
            )
            expected_inventory = {
                path.relative_to(reference).as_posix()
                for path in reference.rglob("*")
            }
            expected_files = _file_tree(reference)
            real_noreplace = builder._atomic_rename_directory_noreplace

            def rename_then_interrupt(parent_fd, source_name, destination_name):
                real_noreplace(parent_fd, source_name, destination_name)
                raise KeyboardInterrupt("injected immediately after atomic rename")

            with patch.object(
                builder,
                "_atomic_rename_directory_noreplace",
                side_effect=rename_then_interrupt,
            ):
                with self.assertRaisesRegex(
                    KeyboardInterrupt,
                    "immediately after atomic rename",
                ):
                    builder.write_dual_package(
                        output,
                        _minimal_arms(),
                        self.valid_bytes,
                        self.root_manifest,
                        self.arm_manifests,
                    )

            self.assertTrue(output.is_dir())
            self.assertEqual(
                {
                    path.relative_to(output).as_posix()
                    for path in output.rglob("*")
                },
                expected_inventory,
            )
            self.assertEqual(_file_tree(output), expected_files)

    def test_no_replace_fallback_refuses_to_use_os_replace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parent_fd = os.open(tmpdir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with (
                    patch.object(builder.ctypes, "CDLL", return_value=object()),
                    patch.object(builder.os, "replace") as unsafe_replace,
                ):
                    with self.assertRaisesRegex(
                        builder.HistoryContrastBuildError,
                        "Atomic no-replace directory rename is unavailable",
                    ):
                        builder._atomic_rename_directory_noreplace(
                            parent_fd,
                            "staged",
                            "destination",
                        )
                unsafe_replace.assert_not_called()
            finally:
                os.close(parent_fd)

    def test_output_parent_inode_replacement_before_publish_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parent = root / "parent"
            parent.mkdir()
            original_parent_inode = parent.stat().st_ino
            moved_parent = root / "moved-parent"
            output = parent / "package"

            def replace_parent_inode():
                parent.rename(moved_parent)
                parent.mkdir()
                self.assertNotEqual(parent.stat().st_ino, original_parent_inode)

            with self.assertRaises(builder.HistoryContrastBuildError):
                builder.write_dual_package(
                    output,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                    pre_publish_check=replace_parent_inode,
                )
            self.assertFalse(os.path.lexists(output))
            self.assertEqual(list(parent.iterdir()), [])

    def test_staging_parent_aba_keeps_writes_bound_to_original_stage_inode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            parent = root / "parent"
            parent.mkdir()
            moved_original_parent = root / "moved-original-parent"
            attacker_parent = root / "attacker-parent"
            output = parent / "package"
            real_create_stage = builder._create_staging_directory
            real_write = builder._write_bytes_at
            stage_name = None
            parent_swapped = False

            def capture_stage(parent_fd, prefix):
                nonlocal stage_name
                result = real_create_stage(parent_fd, prefix)
                stage_name = result[0]
                return result

            def swap_parent_before_first_staged_write(directory_fd, name, data):
                nonlocal parent_swapped
                if not parent_swapped:
                    self.assertIsNotNone(stage_name)
                    parent.rename(moved_original_parent)
                    parent.mkdir()
                    (parent / stage_name / "contrast").mkdir(parents=True)
                    parent_swapped = True
                return real_write(directory_fd, name, data)

            def restore_original_parent_before_publish():
                self.assertTrue(parent_swapped)
                parent.rename(attacker_parent)
                moved_original_parent.rename(parent)

            with (
                patch.object(
                    builder,
                    "_create_staging_directory",
                    side_effect=capture_stage,
                ),
                patch.object(
                    builder,
                    "_write_bytes_at",
                    side_effect=swap_parent_before_first_staged_write,
                ),
            ):
                builder.write_dual_package(
                    output,
                    _minimal_arms(),
                    self.valid_bytes,
                    self.root_manifest,
                    self.arm_manifests,
                    pre_publish_check=restore_original_parent_before_publish,
                )

            self.assertIsNotNone(stage_name)
            self.assertTrue((output / "manifest.json").is_file())
            self.assertTrue((output / "contrast" / "train.jsonl").is_file())
            self.assertTrue((output / "anchor_control" / "train.jsonl").is_file())
            attacker_stage = attacker_parent / stage_name
            self.assertFalse((attacker_stage / "manifest.json").exists())
            self.assertEqual(list((attacker_stage / "contrast").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
