#!/usr/bin/env python3
"""Fail-closed joint preflight for the paired r2 history-ablation arms.

The gate binds both training configurations, the paired dataset package, the
selected r1 checkpoint, the local base model, and the installed MLX-LM source.
It then runs MLX-LM's own chat processing and reconstructs the exact seed-42
batch schedule before either arm may train.  The test split is never opened.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.data import sha256_file  # noqa: E402
from wordle_lm.history_contrast import (  # noqa: E402
    distribution_report,
    validate_aligned_arms,
)
from wordle_lm.identity import (  # noqa: E402
    gather_adapter_identity,
    gather_code_identity,
    gather_model_identity,
)


SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_MLX_LM_VERSION = "0.31.1"
EXPECTED_MLX_VERSION = "0.31.1"
EXPECTED_NUMPY_VERSION = "2.4.3"
EXPECTED_TRANSFORMERS_VERSION = "5.3.0"
EXPECTED_TOKENIZERS_VERSION = "0.22.2"
EXPECTED_SOURCE_SHA256 = {
    "lora.py": "6f546a387fd8b595384292bca8629676ab8333535e7e321d269e9be11b46779f",
    "tuner/trainer.py": "e977ccb3fe1580e67621b5abb455fca689237327b0dc94e43023e9182cb6cdec",
    "tuner/datasets.py": "fa112840e6ea98a4ff18428792fe2ab023999c2da51ea64b3ebdf8657a152f17",
}

CANONICAL_CONFIG_PATHS = {
    "contrast": SCRIPT_REPO_ROOT
    / "configs"
    / "lfm2_350m_qlora_r2_history_contrast.yaml",
    "anchor_control": SCRIPT_REPO_ROOT
    / "configs"
    / "lfm2_350m_qlora_r2_anchor_control.yaml",
}
EXPECTED_CONFIG_SHA256 = {
    "contrast": "42f1207c95365a06c5405b7eb53ba515fa752bae377ff83a22962a2b9455d55d",
    "anchor_control": "4ec6c4303cdc20641dacd20540a8593737dd613883a0e12f287185abfd0d1322",
}
COMMON_CONFIG = {
    "model": "LiquidAI/LFM2.5-350M-MLX-4bit",
    "train": True,
    "test": False,
    "fine_tune_type": "lora",
    "optimizer": "adamw",
    "resume_adapter_file": (
        "artifacts/checkpoints/lfm2_350m_qlora_r1_step_1200/adapters.safetensors"
    ),
    "num_layers": -1,
    "lora_parameters": {"rank": 16, "dropout": 0.05, "scale": 16},
    "optimizer_config": {"adamw": {"weight_decay": 0.01, "bias_correction": True}},
    "mask_prompt": True,
    "max_seq_length": 256,
    "seed": 42,
    "batch_size": 8,
    "grad_accumulation_steps": 1,
    "iters": 400,
    "learning_rate": 1.0e-5,
    "lr_schedule": None,
    "steps_per_report": 10,
    "steps_per_eval": 100,
    "val_batches": 25,
    "save_every": 100,
    "grad_checkpoint": False,
    "report_to": None,
    "project_name": "wordle-lm-r2-history-ablation",
}
ARM_CONFIG = {
    "contrast": {
        "data": "artifacts/datasets/classic_sft_r2_history_ablation/contrast",
        "adapter_path": "artifacts/adapters/lfm2_350m_qlora_r2_history_contrast",
    },
    "anchor_control": {
        "data": "artifacts/datasets/classic_sft_r2_history_ablation/anchor_control",
        "adapter_path": "artifacts/adapters/lfm2_350m_qlora_r2_anchor_control",
    },
}
ALLOWED_ARM_DIFFERENCES = frozenset({"data", "adapter_path"})

PACKAGE_ROOT = SCRIPT_REPO_ROOT / "artifacts/datasets/classic_sft_r2_history_ablation"
EXPECTED_PACKAGE_MANIFEST_SHA256 = (
    "1de4beb2afd3af74575e2080e8f112c2b4618b23cb7862892a8e12e9c7636bcc"
)
EXPECTED_ARM_FILE_SHA256 = {
    "contrast": {
        "manifest.json": "ff7e3936c9c00579259c95ae5614bf22b9c549af74dd6309fcb3c29bdff54385",
        "train.jsonl": "9385231fb5fc3da568943cde3cabc007758d3713e0feb50ec35e2b944e6820bd",
        "train_provenance.jsonl": "f4319401b7863cf6b29c069fa1186b446b1b369105ae46dce07a568e17ebf559",
        "valid.jsonl": "1e6c61e5fd69025fdd8e5a01b963dd2a1b7ce947609b211a352a81f45bcfd055",
    },
    "anchor_control": {
        "manifest.json": "62c084b766d4f3e7a2a263c5cc9f29576fc947029bba3f25479c3b119ac2b814",
        "train.jsonl": "5bb079d48b149348c931fb22594622ada57c872a7f6811f978ea4c45756181c1",
        "train_provenance.jsonl": "31005721670886fdfef9a10ebd467d40c84a8d23eb97bacd3169bd70c875b84e",
        "valid.jsonl": "1e6c61e5fd69025fdd8e5a01b963dd2a1b7ce947609b211a352a81f45bcfd055",
    },
}
EXPECTED_BUILDER_COMMIT = "ca2d33aedc6395ceef76e8b3c54abbfa898f3ec8"
EXPECTED_SLOT_STREAM_SHA256 = (
    "c678ccdcb075cf4c29025b24b77a824a257d58f7b4f9573be5ca9028fd0ed2a2"
)
EXPECTED_ASSISTANT_STREAM_SHA256 = (
    "86d1823aa5359306c57e0c0858720aedcffff351257fe83136eff8c2d493eea7"
)

CHECKPOINT_DIR = SCRIPT_REPO_ROOT / "artifacts/checkpoints/lfm2_350m_qlora_r1_step_1200"
EXPECTED_CHECKPOINT_MANIFEST_SHA256 = (
    "f145dd2d5aa3c3e58b86b384261bd570580ed090d7f933d3d7c5a41141a3b125"
)
EXPECTED_ADAPTER_CONFIG_SHA256 = (
    "75702087f8e3137ad7a6b78758447a32aa2bbf7558dff559982950de8ea3e7cf"
)
EXPECTED_ADAPTER_WEIGHT_SHA256 = (
    "3282738319eb8ac219763c2f23b2396d59d98a56cfcd7c945ac37aad167dd8fa"
)
EXPECTED_BASE_WEIGHT_SHA256 = (
    "f17b51362f7aa11a8dffafa6f44c625d5d695b2f76122eed11525104810ae809"
)
EXPECTED_MODEL_CONFIG_SHA256 = (
    "9a8d76fffac255e7aeba7f154fd493e5b42c55b8bf150cc3478484adec6a98ed"
)
EXPECTED_MODEL_SNAPSHOT_SHA256 = {
    "config.json": EXPECTED_MODEL_CONFIG_SHA256,
    "model.safetensors": EXPECTED_BASE_WEIGHT_SHA256,
    "tokenizer.json": "df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd",
    "tokenizer_config.json": "75c287923e252b08b0a0f1c367bbe557ab23a681d0b71c5a34e0932ddbe2f5ee",
    "generation_config.json": "1c72d35bb46c5102537eb114fea9a5c10ef928cc813401c3c12aef399c1f8e5d",
    "chat_template.jinja": "21ccd660bfc9453da1de99dd3e0ac7fedcd3a08344289850cd8f39a4a55e8a96",
}
EXPECTED_COMPLETED_ADAPTER_FILES = frozenset(
    {
        "adapter_config.json",
        "adapters.safetensors",
        "0000100_adapters.safetensors",
        "0000200_adapters.safetensors",
        "0000300_adapters.safetensors",
        "0000400_adapters.safetensors",
    }
)

EXPECTED_FULL_BATCH_PERMUTATION_SHA256 = (
    "e0c70ef70f7809d4668e3de282631c97a009c919a9a0dd17e7e00660ad28ac2f"
)
EXPECTED_FIRST_400_BATCHES_SHA256 = (
    "ae03cfac6ec3893b84ea885aa22e19530551cd88059ff335b33ab20b8c193d76"
)
EXPECTED_FIRST_3200_ROWS_SHA256 = (
    "12ff390d99e2ae10cb37855f86da6cd7edb62f0f655a8e27a8c79af5a520bc11"
)
EXPECTED_TOKENIZATION_SHA256 = {
    "contrast_train_processed": "2ddd14568199aa174e0110bf77f80edd45cc8d4387a489985449f612574c2f7b",
    "control_train_processed": "0fd1d815ffd6a251cbb598785749f10db160641125d789357ff4bab798ac44d1",
    "train_assistant_suffix": "6c19d4e19b4aed902916c3b64b325f0a826241931d549218a6138285d773ed35",
    "valid_processed": "8747273c59d9edc638e463bc8821a007aa7f8c65db00203c9adf333b8b802e41",
    "valid_assistant_suffix": "94f49b6852a1048793095bfb0f97142747955c9a9617670c3f097f6cf43e0c85",
    "selected_3200_assistant_suffix": "9436cd9cc6f055afdc97b02c1eb05b72c98a06ada759741b8ed6b70a5583a57d",
    "contrast_padded_shapes": "345ff6b84f6ddd8d248ef15862acc6f6e7a66a92c23ab1491211a350534760c5",
    "control_padded_shapes": "b73a19d5ef69706db7a3b3fada1d2ed3474e7ff6e2b2583b02ca1bbc6e6d4315",
}
EXPECTED_EXPOSURE = {
    "rows": 3200,
    "unseen_rows": 896,
    "pair_rows": 1607,
    "shared_rows": 1593,
    "pair_tickets_touched": 823,
    "fully_exposed_pair_tickets": 784,
    "single_row_pair_tickets": 39,
    "differing_user_prompt_rows": 804,
    "contrast_roles": {
        "later_non_singleton": 750,
        "post_repeat_successor": 804,
        "repeat_anchor": 803,
        "root": 20,
        "singleton": 421,
        "turn1_non_singleton": 402,
    },
    "anchor_control_roles": {
        "anchor_replay_control": 804,
        "later_non_singleton": 750,
        "repeat_anchor": 803,
        "root": 20,
        "singleton": 421,
        "turn1_non_singleton": 402,
    },
}


class PreflightError(ValueError):
    """Raised when an r2 launch invariant cannot be proven."""


def _require(condition, message):
    if not condition:
        raise PreflightError(message)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrast-config", required=True)
    parser.add_argument("--control-config", required=True)
    parser.add_argument(
        "--model-path",
        required=True,
        help="Pinned local MLX model snapshot, never a floating model id",
    )
    parser.add_argument("--output", required=True, help="Fresh JSON evidence report")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Sequentially launch contrast and anchor-control after attestation",
    )
    parser.add_argument(
        "--internal-launch-arm",
        choices=("contrast", "anchor_control"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--completed-arm",
        action="append",
        default=[],
        choices=("contrast", "anchor_control"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--expected-code-commit",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--expected-report-sha256",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--snapshot-root",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def _canonical_json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _canonical_json_sha256(value):
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _utc_now():
    return datetime.now(UTC).isoformat()


def _resolve_repo_path(repo_root, raw_path):
    path = Path(raw_path)
    return path if path.is_absolute() else repo_root / path


def _load_json_object(path, label):
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise PreflightError(f"{label} not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"{label} is invalid JSON: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    return value


def _load_jsonl(path, label):
    records = []
    try:
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                _require(line.strip(), f"Blank line in {label}:{line_number}")
                value = json.loads(line)
                _require(
                    isinstance(value, dict),
                    f"Non-object row in {label}:{line_number}",
                )
                records.append(value)
    except FileNotFoundError as exc:
        raise PreflightError(f"{label} not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"Invalid JSON in {label}: {exc}") from exc
    _require(records, f"{label} is empty: {path}")
    return records


def _yaml_config(path):
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - training dependency gate
        raise PreflightError("PyYAML is required for the r2 preflight") from exc
    try:
        value = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise PreflightError(f"Training config not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise PreflightError(f"Training config is invalid YAML: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"Training config must be a mapping: {path}")
    return value


def validate_configs(configs):
    _require(set(configs) == set(ARM_CONFIG), "Both canonical r2 arms are required")
    validated = {}
    for arm in ("contrast", "anchor_control"):
        config = configs[arm]
        expected = COMMON_CONFIG | ARM_CONFIG[arm]
        missing = sorted(set(expected) - set(config))
        extra = sorted(set(config) - set(expected))
        _require(not missing, f"{arm} config keys are missing: {missing}")
        _require(not extra, f"{arm} config has unexpected keys: {extra}")
        _require(config == expected, f"{arm} config differs from the canonical values")
        validated[arm] = config

    contrast = validated["contrast"]
    control = validated["anchor_control"]
    differing = {key for key in contrast if contrast.get(key) != control.get(key)} | {
        key for key in control if control.get(key) != contrast.get(key)
    }
    _require(
        differing == ALLOWED_ARM_DIFFERENCES,
        f"Arm configs differ outside data/adapter_path: {sorted(differing)}",
    )
    return validated


def validate_runtime_context(config_paths, output_path, repo_root):
    _require(repo_root == SCRIPT_REPO_ROOT, "Preflight root differs from script root")
    _require(
        Path.cwd().resolve() == repo_root, "Run preflight from the repository root"
    )
    for arm, expected_path in CANONICAL_CONFIG_PATHS.items():
        actual = config_paths.get(arm)
        _require(actual == expected_path, f"{arm} config path must be {expected_path}")
        _require(
            sha256_file(actual) == EXPECTED_CONFIG_SHA256[arm],
            f"{arm} config bytes differ from the hard-pinned config",
        )
    reports_path = repo_root / "reports"
    _require(
        reports_path.is_dir() and not reports_path.is_symlink(),
        f"Reports directory is missing or is a symlink: {reports_path}",
    )
    reports_root = reports_path.resolve()
    try:
        output_path.relative_to(reports_root)
    except ValueError as exc:
        raise PreflightError(f"Evidence output must be inside {reports_root}") from exc
    _require(output_path.suffix == ".json", "Evidence output must be a .json file")
    _require(
        not os.path.lexists(output_path),
        f"Evidence output already exists or is a dangling symlink: {output_path}",
    )


def _git_status_lines(repo_root):
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    _require(result.returncode == 0, "Unable to inspect Git worktree state")
    return [line for line in result.stdout.splitlines() if line]


def require_clean_repository(repo_root):
    identity = gather_code_identity(repo_root)
    _require(identity.get("repository") is True, f"Not a Git repository: {repo_root}")
    _require(
        identity.get("dirty") is False, "Repository must be clean before preflight"
    )
    _require(not _git_status_lines(repo_root), "Repository has untracked launch inputs")
    return identity


def _verify_exact_package_inventory(package_root):
    expected_files = {
        "manifest.json",
        *{
            f"{arm}/{name}"
            for arm in ("contrast", "anchor_control")
            for name in (
                "manifest.json",
                "train.jsonl",
                "train_provenance.jsonl",
                "valid.jsonl",
            )
        },
    }
    expected_dirs = {"contrast", "anchor_control"}
    actual_files = set()
    actual_dirs = set()
    _require(package_root.is_dir(), f"Paired package is missing: {package_root}")
    _require(not package_root.is_symlink(), "Paired package root may not be a symlink")
    for path in package_root.rglob("*"):
        relative = path.relative_to(package_root).as_posix()
        _require(
            not path.is_symlink(), f"Symlink is forbidden in paired package: {path}"
        )
        if path.is_file():
            actual_files.add(relative)
        elif path.is_dir():
            actual_dirs.add(relative)
        else:
            raise PreflightError(f"Non-regular package entry is forbidden: {path}")
    _require(
        actual_files == expected_files,
        f"Paired package file inventory differs: {sorted(actual_files)}",
    )
    _require(
        actual_dirs == expected_dirs,
        f"Paired package directory inventory differs: {sorted(actual_dirs)}",
    )
    _require(
        not any("test" in path.lower() for path in actual_files),
        "Paired package unexpectedly contains a test-named file",
    )
    return sorted(actual_files)


def _validate_source_file_pins(repo_root, manifest):
    pins = manifest.get("source_file_sha256")
    _require(isinstance(pins, dict) and len(pins) == 13, "Expected 13 source-file pins")
    verified = {}
    for relative_path, expected_hash in sorted(pins.items()):
        _require(
            isinstance(relative_path, str)
            and relative_path
            and not Path(relative_path).is_absolute()
            and ".." not in Path(relative_path).parts,
            f"Unsafe source-file path in package manifest: {relative_path!r}",
        )
        path = repo_root / relative_path
        _require(
            path.is_file() and not path.is_symlink(),
            f"Pinned source is missing: {path}",
        )
        actual_hash = sha256_file(path)
        _require(
            actual_hash == expected_hash,
            f"Pinned source hash mismatch for {relative_path}: {actual_hash}",
        )
        verified[relative_path] = actual_hash
    return verified


def _validate_arm_package(arm, arm_dir, root_manifest):
    expected_hashes = EXPECTED_ARM_FILE_SHA256[arm]
    for name, expected_hash in expected_hashes.items():
        path = arm_dir / name
        _require(
            path.is_file() and not path.is_symlink(), f"Missing {arm} file: {path}"
        )
        _require(
            sha256_file(path) == expected_hash,
            f"Hard-pinned {arm}/{name} hash mismatch",
        )

    manifest = _load_json_object(arm_dir / "manifest.json", f"{arm} manifest")
    _require(manifest.get("package_schema_version") == 1, f"Unsupported {arm} schema")
    _require(manifest.get("arm") == arm, f"{arm} manifest declares a different arm")
    _require(
        manifest.get("source_split") == "train", f"{arm} source split is not train"
    )
    _require(
        manifest.get("heldout_targets_count") == 0, f"{arm} includes held-out targets"
    )
    _require(
        manifest.get("test_examples_read") == 0, f"{arm} builder read test examples"
    )
    _require(
        manifest.get("experiment_manifest") == "../manifest.json",
        f"{arm} manifest does not bind the root manifest",
    )
    outputs = manifest.get("outputs")
    _require(isinstance(outputs, dict), f"{arm} outputs are missing")
    _require(
        outputs.get("test") == {"enabled": False, "present": False},
        f"{arm} manifest must declare test absent and disabled",
    )
    expected_outputs = {
        "train": ("train.jsonl", 4096),
        "train_provenance": ("train_provenance.jsonl", 4096),
        "valid": ("valid.jsonl", 1206),
    }
    records = {}
    output_identity = {}
    for key, (name, count) in expected_outputs.items():
        output = outputs.get(key)
        _require(isinstance(output, dict), f"{arm} manifest output {key!r} is missing")
        _require(output.get("path") == name, f"{arm} output path mismatch for {key}")
        _require(
            output.get("record_count") == count, f"{arm} row count mismatch for {key}"
        )
        expected_hash = expected_hashes[name]
        _require(
            output.get("sha256") == expected_hash,
            f"{arm} output hash mismatch for {key}",
        )
        loaded = _load_jsonl(arm_dir / name, f"{arm}/{name}")
        _require(len(loaded) == count, f"{arm}/{name} actual row count differs")
        records[key] = loaded
        output_identity[key] = {
            "path": f"{arm}/{name}",
            "record_count": count,
            "sha256": expected_hash,
        }
    _require(
        outputs["train_provenance"].get("line_aligned_with_train") is True,
        f"{arm} provenance does not declare line alignment",
    )
    _require(
        outputs["valid"].get("byte_identical_to_frozen_parent") is True,
        f"{arm} validation is not certified byte-identical",
    )
    _require(
        distribution_report(records["train_provenance"])
        == manifest.get("distribution"),
        f"{arm} distribution report differs from on-disk provenance",
    )
    _require(
        all(row.get("source_split") == "train" for row in records["train_provenance"]),
        f"{arm} provenance contains a non-train source",
    )

    root_output = root_manifest.get("outputs", {}).get("arms", {}).get(arm)
    _require(isinstance(root_output, dict), f"Root manifest lacks {arm} output binding")
    _require(root_output.get("path") == arm, f"Root {arm} path binding differs")
    _require(
        root_output.get("manifest_path") == f"{arm}/manifest.json"
        and root_output.get("manifest_sha256") == expected_hashes["manifest.json"],
        f"Root {arm} manifest binding differs",
    )
    for key, root_key in (
        ("train", "train_sha256"),
        ("train_provenance", "train_provenance_sha256"),
        ("valid", "valid_sha256"),
    ):
        _require(
            root_output.get(root_key) == output_identity[key]["sha256"],
            f"Root {arm} {root_key} differs",
        )
    return manifest, records, output_identity


def validate_paired_package(package_root=PACKAGE_ROOT, repo_root=SCRIPT_REPO_ROOT):
    inventory = _verify_exact_package_inventory(package_root)
    manifest_path = package_root / "manifest.json"
    _require(
        sha256_file(manifest_path) == EXPECTED_PACKAGE_MANIFEST_SHA256,
        "Paired root manifest differs from the hard-pinned artifact",
    )
    manifest = _load_json_object(manifest_path, "paired root manifest")
    _require(
        manifest.get("experiment_schema_version") == 1, "Unsupported experiment schema"
    )
    _require(
        manifest.get("canonical_r2_history_contrast") is True,
        "Package is not canonical r2",
    )
    _require(
        manifest.get("source_split") == "train", "Package source split is not train"
    )
    _require(
        manifest.get("heldout_targets_count") == 0, "Package includes held-out targets"
    )
    _require(
        manifest.get("test_examples_read") == 0, "Package builder read test examples"
    )
    _require(
        manifest.get("outputs", {}).get("test") == {"enabled": False, "present": False},
        "Root manifest must declare test absent and disabled",
    )
    _require(
        manifest.get("builder_code_identity")
        == {"commit": EXPECTED_BUILDER_COMMIT, "dirty": False, "repository": True},
        "Package builder identity differs from the clean canonical commit",
    )
    expected_alignment = {
        "rows_per_arm": 4096,
        "differing_user_prompt_rows": 1024,
        "identical_system_message_stream": True,
        "identical_assistant_target_stream": True,
        "identical_candidate_identity_stream": True,
        "slot_id_stream_sha256": EXPECTED_SLOT_STREAM_SHA256,
        "assistant_target_stream_sha256": EXPECTED_ASSISTANT_STREAM_SHA256,
    }
    _require(
        manifest.get("alignment_validation") == expected_alignment,
        "Root alignment summary differs from the canonical contract",
    )
    source_pins = _validate_source_file_pins(repo_root, manifest)

    arms = {}
    arm_manifests = {}
    arm_outputs = {}
    for arm in ("contrast", "anchor_control"):
        arm_manifest, records, output_identity = _validate_arm_package(
            arm, package_root / arm, manifest
        )
        arm_manifests[arm] = arm_manifest
        arms[arm] = {
            "train": records["train"],
            "provenance": records["train_provenance"],
        }
        arm_outputs[arm] = output_identity

    alignment = validate_aligned_arms(arms)
    _require(
        alignment == expected_alignment, "On-disk arm alignment validation differs"
    )
    contrast_valid = (package_root / "contrast/valid.jsonl").read_bytes()
    control_valid = (package_root / "anchor_control/valid.jsonl").read_bytes()
    frozen_path = repo_root / manifest["frozen_validation_source"]["path"]
    frozen_valid = frozen_path.read_bytes()
    _require(
        contrast_valid == control_valid == frozen_valid,
        "Arm validation bytes differ from the frozen validation source",
    )
    return {
        "manifest": manifest,
        "arm_manifests": arm_manifests,
        "arms": arms,
        "identity": {
            "path": package_root.relative_to(repo_root).as_posix(),
            "manifest_sha256": EXPECTED_PACKAGE_MANIFEST_SHA256,
            "inventory": inventory,
            "source_file_sha256": source_pins,
            "outputs": arm_outputs,
            "alignment": alignment,
            "test_jsonl_present": False,
            "test_examples_read_by_preflight": 0,
        },
    }


def _identity_file_map(records):
    _require(isinstance(records, list) and records, "Identity file list is empty")
    result = {}
    for record in records:
        _require(isinstance(record, dict), "Identity file record is malformed")
        name = record.get("filename")
        _require(isinstance(name, str) and name, "Identity filename is missing")
        result[name] = {
            "size_bytes": record.get("size_bytes"),
            "sha256": record.get("sha256"),
        }
    return result


def validate_checkpoint_identity(package_manifest, repo_root=SCRIPT_REPO_ROOT):
    manifest_path = CHECKPOINT_DIR / "manifest.json"
    config_path = CHECKPOINT_DIR / "adapter_config.json"
    weights_path = CHECKPOINT_DIR / "adapters.safetensors"
    expected_files = {"manifest.json", "adapter_config.json", "adapters.safetensors"}
    actual_files = {path.name for path in CHECKPOINT_DIR.iterdir() if path.is_file()}
    _require(actual_files == expected_files, "r1 checkpoint inventory differs")
    _require(
        not any(path.is_symlink() for path in CHECKPOINT_DIR.iterdir()),
        "Checkpoint symlink forbidden",
    )
    _require(
        sha256_file(manifest_path) == EXPECTED_CHECKPOINT_MANIFEST_SHA256,
        "r1 checkpoint manifest hash differs",
    )
    _require(
        sha256_file(config_path) == EXPECTED_ADAPTER_CONFIG_SHA256,
        "r1 adapter config hash differs",
    )
    _require(
        sha256_file(weights_path) == EXPECTED_ADAPTER_WEIGHT_SHA256,
        "r1 step-1,200 adapter weight hash differs",
    )
    checkpoint_manifest = _load_json_object(manifest_path, "r1 checkpoint manifest")
    _require(checkpoint_manifest.get("step") == 1200, "Checkpoint step is not 1,200")
    _require(
        checkpoint_manifest.get("adapters_safetensors", {})
        .get("destination", {})
        .get("sha256")
        == EXPECTED_ADAPTER_WEIGHT_SHA256,
        "Checkpoint manifest weight binding differs",
    )
    current = gather_adapter_identity(CHECKPOINT_DIR)
    expected = (
        package_manifest.get("r2_collection", {})
        .get("model_identity", {})
        .get("adapter_identity")
    )
    _require(isinstance(expected, dict), "Package lacks r1 adapter identity")
    _require(
        current.get("adapter_config_sha256") == expected.get("adapter_config_sha256"),
        "Current adapter config differs from the package source adapter",
    )
    _require(
        _identity_file_map(current.get("weight_files"))
        == _identity_file_map(expected.get("weight_files")),
        "Current adapter weights differ from the package source adapter",
    )
    return {
        "path": CHECKPOINT_DIR.relative_to(repo_root).as_posix(),
        "manifest_sha256": EXPECTED_CHECKPOINT_MANIFEST_SHA256,
        "adapter_config_sha256": EXPECTED_ADAPTER_CONFIG_SHA256,
        "adapter_weight_sha256": EXPECTED_ADAPTER_WEIGHT_SHA256,
        "step": 1200,
        "identity": current,
    }


def validate_model_identity(model_path, package_manifest):
    _require(
        model_path.is_dir() and not model_path.is_symlink(),
        "Model must be a local directory",
    )
    identity = gather_model_identity(model_path)
    _require(
        identity.get("mlx_lm_version") == EXPECTED_MLX_LM_VERSION,
        "mlx-lm version differs",
    )
    _require(identity.get("mlx_version") == EXPECTED_MLX_VERSION, "mlx version differs")
    _require(
        identity.get("config_sha256") == EXPECTED_MODEL_CONFIG_SHA256,
        "Model config hash differs",
    )
    _require(
        {record.get("sha256") for record in identity.get("weights_files", [])}
        == {EXPECTED_BASE_WEIGHT_SHA256},
        "Base model weights differ from the hard-pinned snapshot",
    )
    expected = package_manifest.get("r2_collection", {}).get("model_identity")
    _require(isinstance(expected, dict), "Package lacks r2 model identity")
    _require(
        identity.get("config_sha256") == expected.get("config_sha256")
        and _identity_file_map(identity.get("weights_files"))
        == _identity_file_map(expected.get("weights_files"))
        and _identity_file_map(identity.get("tokenizer_assets"))
        == _identity_file_map(expected.get("tokenizer_assets")),
        "Local model/tokenizer differs from the r2 collection identity",
    )
    return identity


def validate_mlx_source():
    versions = {}
    for distribution in ("mlx", "mlx-lm", "numpy", "transformers", "tokenizers"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    _require(
        versions["mlx-lm"] == EXPECTED_MLX_LM_VERSION, "mlx-lm must be exactly 0.31.1"
    )
    _require(versions["mlx"] == EXPECTED_MLX_VERSION, "mlx must be exactly 0.31.1")
    _require(versions["numpy"] == EXPECTED_NUMPY_VERSION, "numpy must be exactly 2.4.3")
    _require(
        versions["transformers"] == EXPECTED_TRANSFORMERS_VERSION,
        "transformers must be exactly 5.3.0",
    )
    _require(
        versions["tokenizers"] == EXPECTED_TOKENIZERS_VERSION,
        "tokenizers must be exactly 0.22.2",
    )
    spec = importlib.util.find_spec("mlx_lm")
    _require(spec is not None and spec.origin, "Cannot locate installed mlx_lm source")
    source_root = Path(spec.origin).resolve().parent
    files = {}
    texts = {}
    for relative_path, expected_hash in EXPECTED_SOURCE_SHA256.items():
        path = source_root / relative_path
        _require(path.is_file(), f"Installed MLX-LM source file is missing: {path}")
        actual_hash = sha256_file(path)
        _require(
            actual_hash == expected_hash, f"Installed {relative_path} hash differs"
        )
        files[relative_path] = {
            "path": str(path),
            "sha256": actual_hash,
        }
        texts[relative_path] = path.read_text()

    datasets_text = texts["tuner/datasets.py"]
    trainer_text = texts["tuner/trainer.py"]
    lora_text = texts["lora.py"]
    semantics = {
        "cache_itemlen_is_raw_record_len": (
            "def itemlen(self, idx: int):\n        return len(self._data[idx])"
            in datasets_text
        ),
        "cache_dataset_uses_itemlen_for_stable_sort": (
            "len_fn = lambda idx: dataset.itemlen(idx)" in trainer_text
            and "idx = sorted(range(len(dataset)), key=len_fn)" in trainer_text
        ),
        "batch_blocks_use_numpy_permutation": (
            "indices = np.random.permutation(len(batch_idx))" in trainer_text
        ),
        "run_seeds_numpy": "np.random.seed(args.seed)" in lora_text,
        "train_model_seeds_mlx": "mx.random.seed(args.seed)" in lora_text,
        "resume_loads_before_fresh_optimizer": (
            lora_text.index(
                "model.load_weights(args.resume_adapter_file, strict=False)"
            )
            < lora_text.index("opt = opt_class(learning_rate=lr, **optimizer_config)")
        ),
    }
    _require(all(semantics.values()), f"Installed MLX semantics differ: {semantics}")
    return {
        "versions": versions,
        "source_root": str(source_root),
        "files": files,
        "semantics": semantics,
    }


def build_training_schedule(provenance_by_arm):
    import numpy as np

    state = np.random.get_state()
    try:
        np.random.seed(42)
        full_permutation = [int(value) for value in np.random.permutation(512)]
    finally:
        np.random.set_state(state)
    first_400 = full_permutation[:400]
    row_indices = [
        row_index
        for block_index in first_400
        for row_index in range(block_index * 8, block_index * 8 + 8)
    ]
    hashes = {
        "full_512_batch_permutation_sha256": _canonical_json_sha256(full_permutation),
        "first_400_batch_indices_sha256": _canonical_json_sha256(first_400),
        "flattened_3200_row_indices_sha256": _canonical_json_sha256(row_indices),
    }
    _require(
        hashes["full_512_batch_permutation_sha256"]
        == EXPECTED_FULL_BATCH_PERMUTATION_SHA256,
        "Full seed-42 batch permutation differs",
    )
    _require(
        hashes["first_400_batch_indices_sha256"] == EXPECTED_FIRST_400_BATCHES_SHA256,
        "First 400 batch schedule differs",
    )
    _require(
        hashes["flattened_3200_row_indices_sha256"] == EXPECTED_FIRST_3200_ROWS_SHA256,
        "Flattened first-epoch row schedule differs",
    )
    _require(len(row_indices) == len(set(row_indices)) == 3200, "Schedule repeats rows")

    exposure = {
        "rows": len(row_indices),
        "unseen_rows": 4096 - len(row_indices),
    }
    contrast = provenance_by_arm["contrast"]
    control = provenance_by_arm["anchor_control"]
    _require(len(contrast) == len(control) == 4096, "Provenance row counts differ")
    exposure["pair_rows"] = sum(
        contrast[index]["component"] == "history_contrast_pair" for index in row_indices
    )
    exposure["shared_rows"] = len(row_indices) - exposure["pair_rows"]
    exposure["differing_user_prompt_rows"] = sum(
        contrast[index]["raw_prompt"] != control[index]["raw_prompt"]
        for index in row_indices
    )
    exposure["contrast_roles"] = dict(
        sorted(Counter(contrast[index]["slot_role"] for index in row_indices).items())
    )
    exposure["anchor_control_roles"] = dict(
        sorted(Counter(control[index]["slot_role"] for index in row_indices).items())
    )
    ticket_counts = Counter(
        (
            contrast[index].get("contrast_pair_id"),
            contrast[index].get("pair_repeat_index"),
        )
        for index in row_indices
        if contrast[index]["component"] == "history_contrast_pair"
    )
    exposure["pair_tickets_touched"] = len(ticket_counts)
    exposure["fully_exposed_pair_tickets"] = sum(
        count == 2 for count in ticket_counts.values()
    )
    exposure["single_row_pair_tickets"] = sum(
        count == 1 for count in ticket_counts.values()
    )
    _require(exposure == EXPECTED_EXPOSURE, f"Training exposure differs: {exposure}")
    return {
        "dataset_rows": 4096,
        "batch_size": 8,
        "full_batches_per_epoch": 512,
        "optimizer_updates": 400,
        "rows_consumed": 3200,
        "epoch_fraction": 0.78125,
        "hashes": hashes,
        "full_batch_permutation": full_permutation,
        "first_400_batch_indices": first_400,
        "flattened_row_indices": row_indices,
        "exposure": exposure,
    }


def _stats(values):
    _require(values, "Cannot summarize an empty numeric sequence")
    ordered = sorted(values)
    p95 = statistics.quantiles(ordered, n=20)[18] if len(ordered) >= 20 else ordered[-1]
    return {
        "min": ordered[0],
        "mean": statistics.mean(ordered),
        "p50": statistics.median(ordered),
        "p95": p95,
        "max": ordered[-1],
    }


def inspect_tokenized_dataset(name, dataset, tokenizer, max_seq_length, batch_size):
    _require(len(dataset) >= batch_size, f"{name} has fewer rows than batch size")
    _require(
        dataset.__class__.__name__ == "ChatDataset", f"{name} is not MLX ChatDataset"
    )
    _require(
        getattr(dataset, "mask_prompt", False) is True, f"{name} prompt masking is off"
    )
    _require(
        getattr(dataset, "chat_key", None) == "messages", f"{name} chat key differs"
    )

    lengths = []
    offsets = []
    supervised_counts = []
    processed = []
    processed_stream = hashlib.sha256()
    suffix_stream = hashlib.sha256()
    for index in range(len(dataset)):
        record = dataset[index]
        _require(
            set(record) == {"messages"}, f"{name}[{index}] must have one messages key"
        )
        messages = record["messages"]
        _require(
            isinstance(messages, list)
            and len(messages) == 3
            and [message.get("role") for message in messages]
            == ["system", "user", "assistant"],
            f"{name}[{index}] role schema differs",
        )
        _require(
            all(
                isinstance(message, dict)
                and set(message) == {"role", "content"}
                and isinstance(message["content"], str)
                for message in messages
            ),
            f"{name}[{index}] message schema differs",
        )
        _require(
            re.fullmatch(r"[a-z]{5}", messages[-1]["content"]) is not None,
            f"{name}[{index}] assistant target is not one lowercase word",
        )
        tokens, offset = dataset.process(record)
        token_list = [int(token) for token in tokens]
        _require(
            isinstance(offset, int)
            and not isinstance(offset, bool)
            and 0 < offset < len(token_list),
            f"{name}[{index}] prompt offset is invalid: {offset!r}",
        )
        prompt_tokens = tokenizer.apply_chat_template(
            messages[:-1],
            tools=record.get("tools"),
            add_generation_prompt=True,
            return_dict=False,
        )
        _require(
            token_list[:offset] == [int(token) for token in prompt_tokens],
            f"{name}[{index}] prompt tokens are not the full-token prefix",
        )
        _require(
            len(token_list) <= max_seq_length,
            f"{name}[{index}] would be truncated at {max_seq_length} tokens",
        )
        suffix = token_list[offset:]
        _require(suffix, f"{name}[{index}] has no supervised assistant tokens")
        payload = {
            "index": index,
            "offset": offset,
            "tokens": token_list,
        }
        processed_stream.update(_canonical_json_bytes(payload))
        processed_stream.update(b"\n")
        suffix_stream.update(
            _canonical_json_bytes({"index": index, "assistant_suffix_tokens": suffix})
        )
        suffix_stream.update(b"\n")
        processed.append(
            {
                "tokens": token_list,
                "offset": offset,
                "assistant_suffix_tokens": suffix,
                "assistant_content": messages[-1]["content"],
            }
        )
        lengths.append(len(token_list))
        offsets.append(offset)
        supervised_counts.append(len(suffix))

    return (
        {
            "record_count": len(dataset),
            "raw_record_itemlen_values": sorted(
                {len(dataset[index]) for index in range(len(dataset))}
            ),
            "full_sequence_tokens": _stats(lengths),
            "prompt_offset_tokens": _stats(offsets),
            "supervised_suffix_tokens": _stats(supervised_counts),
            "over_max_seq_length_count": 0,
            "nonpositive_supervised_count": 0,
            "prompt_prefix_mismatch_count": 0,
            "processed_tokens_offsets_sha256": processed_stream.hexdigest(),
            "assistant_suffix_token_stream_sha256": suffix_stream.hexdigest(),
        },
        processed,
    )


def _load_exact_mlx_datasets(configs, model_path):
    try:
        from mlx_lm.tuner.datasets import load_dataset
        from mlx_lm.utils import load_config, load_tokenizer
    except ImportError as exc:  # pragma: no cover - training dependency gate
        raise PreflightError("mlx-lm==0.31.1 is required for tokenization") from exc

    model_config = load_config(model_path)
    tokenizer = load_tokenizer(
        str(model_path),
        {"trust_remote_code": True},
        eos_token_ids=model_config.get("eos_token_id"),
    )
    datasets = {}
    for arm in ("contrast", "anchor_control"):
        runtime_config = dict(configs[arm])
        runtime_config["data"] = str(
            _resolve_repo_path(SCRIPT_REPO_ROOT, runtime_config["data"])
        )
        train, valid, test = load_dataset(SimpleNamespace(**runtime_config), tokenizer)
        _require(len(test) == 0, f"MLX-LM loaded test examples for {arm}")
        datasets[arm] = {"train": train, "valid": valid, "test_count": len(test)}
    return tokenizer, datasets


def validate_tokenization(configs, package, model_path, schedule):
    tokenizer, datasets = _load_exact_mlx_datasets(configs, model_path)
    arm_reports = {}
    arm_processed = {}
    valid_processed = {}
    for arm in ("contrast", "anchor_control"):
        train_report, train_processed = inspect_tokenized_dataset(
            f"{arm}.train",
            datasets[arm]["train"],
            tokenizer,
            configs[arm]["max_seq_length"],
            configs[arm]["batch_size"],
        )
        valid_report, current_valid = inspect_tokenized_dataset(
            f"{arm}.valid",
            datasets[arm]["valid"],
            tokenizer,
            configs[arm]["max_seq_length"],
            configs[arm]["batch_size"],
        )
        _require(train_report["record_count"] == 4096, f"{arm} train count differs")
        _require(
            valid_report["record_count"] == 1206, f"{arm} validation count differs"
        )
        _require(
            train_report["raw_record_itemlen_values"] == [1]
            and valid_report["raw_record_itemlen_values"] == [1],
            f"{arm} raw records do not all have MLX itemlen=1",
        )
        arm_reports[arm] = {
            "train": train_report,
            "valid": valid_report,
            "test_examples_loaded": datasets[arm]["test_count"],
        }
        arm_processed[arm] = train_processed
        valid_processed[arm] = current_valid

    contrast = arm_processed["contrast"]
    control = arm_processed["anchor_control"]
    _require(len(contrast) == len(control) == 4096, "Processed arm lengths differ")
    suffix_mismatches = []
    assistant_content_mismatches = []
    for index, (contrast_row, control_row) in enumerate(
        zip(contrast, control, strict=True)
    ):
        if (
            contrast_row["assistant_suffix_tokens"]
            != control_row["assistant_suffix_tokens"]
        ):
            suffix_mismatches.append(index)
        if contrast_row["assistant_content"] != control_row["assistant_content"]:
            assistant_content_mismatches.append(index)
    _require(
        not suffix_mismatches,
        f"Assistant suffix tokens differ between arms: {suffix_mismatches[:8]}",
    )
    _require(
        not assistant_content_mismatches,
        f"Assistant contents differ between arms: {assistant_content_mismatches[:8]}",
    )
    _require(
        valid_processed["contrast"] == valid_processed["anchor_control"],
        "Frozen validation tokenization differs between arms",
    )

    selected_indices = schedule["flattened_row_indices"]
    selected_suffixes = [
        contrast[index]["assistant_suffix_tokens"] for index in selected_indices
    ]
    selected_suffix_hash = _canonical_json_sha256(selected_suffixes)
    shape_streams = {}
    for arm, processed in arm_processed.items():
        shapes = []
        for block_index in schedule["first_400_batch_indices"]:
            batch_rows = processed[block_index * 8 : block_index * 8 + 8]
            longest = max(len(row["tokens"]) for row in batch_rows)
            padded = min(1 + 32 * ((longest + 31) // 32), 256)
            shapes.append(padded)
        shape_streams[arm] = shapes
    differing_padded_shape_batches = sum(
        left != right
        for left, right in zip(
            shape_streams["contrast"],
            shape_streams["anchor_control"],
            strict=True,
        )
    )
    shape_hashes = {
        arm: _canonical_json_sha256(shapes) for arm, shapes in shape_streams.items()
    }
    _require(
        arm_reports["contrast"]["train"]["processed_tokens_offsets_sha256"]
        == EXPECTED_TOKENIZATION_SHA256["contrast_train_processed"],
        "Contrast tokenization stream differs from the canonical runtime",
    )
    _require(
        arm_reports["anchor_control"]["train"]["processed_tokens_offsets_sha256"]
        == EXPECTED_TOKENIZATION_SHA256["control_train_processed"],
        "Control tokenization stream differs from the canonical runtime",
    )
    _require(
        arm_reports["contrast"]["train"]["assistant_suffix_token_stream_sha256"]
        == arm_reports["anchor_control"]["train"][
            "assistant_suffix_token_stream_sha256"
        ]
        == EXPECTED_TOKENIZATION_SHA256["train_assistant_suffix"],
        "Full assistant suffix token stream differs from the canonical runtime",
    )
    for arm in ("contrast", "anchor_control"):
        _require(
            arm_reports[arm]["valid"]["processed_tokens_offsets_sha256"]
            == EXPECTED_TOKENIZATION_SHA256["valid_processed"]
            and arm_reports[arm]["valid"]["assistant_suffix_token_stream_sha256"]
            == EXPECTED_TOKENIZATION_SHA256["valid_assistant_suffix"],
            f"{arm} validation tokenization hashes differ",
        )
    _require(
        selected_suffix_hash
        == EXPECTED_TOKENIZATION_SHA256["selected_3200_assistant_suffix"],
        "Selected assistant suffix stream differs",
    )
    _require(
        shape_hashes
        == {
            "contrast": EXPECTED_TOKENIZATION_SHA256["contrast_padded_shapes"],
            "anchor_control": EXPECTED_TOKENIZATION_SHA256["control_padded_shapes"],
        }
        and differing_padded_shape_batches == 264,
        "Padded batch-shape evidence differs",
    )
    return {
        "implementation": "mlx_lm.tuner.datasets.ChatDataset.process",
        "arms": arm_reports,
        "assistant_suffix_stream_identical": True,
        "assistant_content_stream_identical": True,
        "assistant_suffix_mismatch_count": 0,
        "selected_3200_assistant_suffix_tokens_sha256": selected_suffix_hash,
        "padded_shape_stream_sha256": shape_hashes,
        "differing_padded_shape_batches": differing_padded_shape_batches,
        "validation": {
            "records": 1206,
            "full_batches": 150,
            "dropped_rows_per_evaluation": 6,
            "configured_val_batches": 25,
            "rows_sampled_per_evaluation": 200,
            "tokenization_identical_between_arms": True,
        },
        "optimizer_alignment_boundary": {
            "same_starting_adapter_weights": True,
            "fresh_optimizer_per_arm": True,
            "same_numpy_and_mlx_seed": 42,
            "identical_batch_index_stream": True,
            "identical_masked_assistant_suffix_stream": True,
            "bitwise_common_random_numbers": False,
            "reason": (
                "Prompt lengths, padded shapes, and arm-specific activations can change "
                "dropout draws; this is an aligned single-seed control, not a bitwise "
                "common-random-number experiment."
            ),
        },
    }


def validate_launch_paths(configs, repo_root, model_path, completed_arms=frozenset()):
    _require(
        model_path.is_dir() and not model_path.is_symlink(), "Model path must be local"
    )
    _require(
        completed_arms <= set(configs),
        f"Unknown completed arms: {sorted(completed_arms - set(configs))}",
    )
    paths = {}
    expected_resume = CHECKPOINT_DIR / "adapters.safetensors"
    for arm in ("contrast", "anchor_control"):
        config = configs[arm]
        data_dir = _resolve_repo_path(repo_root, config["data"]).resolve()
        adapter_dir = _resolve_repo_path(repo_root, config["adapter_path"]).resolve()
        resume_file = _resolve_repo_path(
            repo_root, config["resume_adapter_file"]
        ).resolve()
        _require(
            data_dir == (PACKAGE_ROOT / arm).resolve(),
            f"{arm} data path is not the canonical package arm",
        )
        _require(
            data_dir.is_dir() and not data_dir.is_symlink(), f"{arm} data is missing"
        )
        for split in ("train", "valid"):
            path = data_dir / f"{split}.jsonl"
            _require(
                path.is_file() and path.stat().st_size > 0, f"{arm} {split} is missing"
            )
        _require(
            not os.path.lexists(data_dir / "test.jsonl"),
            f"Locked test split must be absent for {arm}",
        )
        _require(resume_file == expected_resume, f"{arm} resume adapter path differs")
        _require(
            resume_file.is_file() and not resume_file.is_symlink(),
            "Resume weights missing",
        )
        if arm in completed_arms:
            _require(adapter_dir.is_dir(), f"Completed {arm} adapter output is missing")
            _require(
                (adapter_dir / "adapters.safetensors").is_file(),
                f"Completed {arm} final adapter weights are missing",
            )
        else:
            _require(
                not os.path.lexists(adapter_dir),
                f"Fresh {arm} adapter output already exists: {adapter_dir}",
            )
        paths[arm] = {
            "data_dir": data_dir,
            "adapter_dir": adapter_dir,
            "resume_adapter_file": resume_file,
        }
    _require(
        paths["contrast"]["adapter_dir"] != paths["anchor_control"]["adapter_dir"],
        "Arm adapter outputs collide",
    )
    return paths


def _atomic_write_json(output_path, report, *, replace):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_name = handle.name
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            _require(
                output_path.is_file() and not output_path.is_symlink(),
                "Only the existing regular evidence report may be replaced",
            )
            os.replace(temp_name, output_path)
        else:
            _require(
                not os.path.lexists(output_path),
                f"Evidence output appeared concurrently: {output_path}",
            )
            try:
                os.link(temp_name, output_path)
            except FileExistsError as exc:
                raise PreflightError(
                    f"Evidence output appeared: {output_path}"
                ) from exc
            os.unlink(temp_name)
            temp_name = None
        directory_fd = os.open(output_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temp_name and os.path.lexists(temp_name):
            os.unlink(temp_name)


def _require_only_report_dirty(repo_root, output_path):
    relative_output = output_path.relative_to(repo_root).as_posix()
    lines = _git_status_lines(repo_root)
    _require(
        lines == [f"?? {relative_output}"],
        f"Worktree changed after attestation; expected only report, got {lines}",
    )


def _reverify_launch_inputs(
    config_paths,
    configs,
    model_path,
    repo_root,
    output_path,
    completed_arms=frozenset(),
    expected_code_commit=None,
):
    if expected_code_commit is not None:
        code_identity = gather_code_identity(repo_root)
        _require(
            code_identity
            == {
                "repository": True,
                "commit": expected_code_commit,
                "dirty": True,
            },
            "Git HEAD changed after attestation or the report is not the only dirty path",
        )
    for arm, path in config_paths.items():
        _require(
            path == CANONICAL_CONFIG_PATHS[arm]
            and sha256_file(path) == EXPECTED_CONFIG_SHA256[arm],
            f"{arm} config changed after attestation",
        )
    current_configs = validate_configs(
        {arm: _yaml_config(path) for arm, path in config_paths.items()}
    )
    _require(
        current_configs == configs,
        "In-memory launch configs differ from the just-attested config bytes",
    )
    package = validate_paired_package(PACKAGE_ROOT, repo_root)
    validate_checkpoint_identity(package["manifest"], repo_root)
    validate_model_identity(model_path, package["manifest"])
    validate_mlx_source()
    # Keep the data/test-lock and fresh-output check last so the child crosses
    # the smallest possible pathname-reopen window before MLX-LM loads inputs.
    paths = validate_launch_paths(configs, repo_root, model_path, completed_arms)
    _require_only_report_dirty(repo_root, output_path)
    return paths


def run_preflight(
    config_paths,
    model_path,
    output_path,
    repo_root=SCRIPT_REPO_ROOT,
    launch_requested=False,
):
    validate_runtime_context(config_paths, output_path, repo_root)
    configs = validate_configs(
        {arm: _yaml_config(path) for arm, path in config_paths.items()}
    )
    launch_paths = validate_launch_paths(configs, repo_root, model_path)
    code_identity = require_clean_repository(repo_root)
    package = validate_paired_package(PACKAGE_ROOT, repo_root)
    checkpoint_identity = validate_checkpoint_identity(package["manifest"], repo_root)
    model_identity = validate_model_identity(model_path, package["manifest"])
    mlx_identity = validate_mlx_source()
    schedule = build_training_schedule(
        {
            arm: package["arms"][arm]["provenance"]
            for arm in ("contrast", "anchor_control")
        }
    )
    tokenization = validate_tokenization(configs, package, model_path, schedule)

    report = {
        "status": "pending_post_write_reverification",
        "preflight_schema_version": 1,
        "launch_requested": launch_requested,
        "code_identity": code_identity,
        "configs": {
            arm: {
                "path": path.relative_to(repo_root).as_posix(),
                "sha256": sha256_file(path),
                "values": configs[arm],
                "resolved_data_path": str(launch_paths[arm]["data_dir"]),
                "resolved_adapter_path": str(launch_paths[arm]["adapter_dir"]),
                "adapter_path_absent": True,
            }
            for arm, path in config_paths.items()
        },
        "config_alignment": {
            "allowed_differences": sorted(ALLOWED_ARM_DIFFERENCES),
            "actual_differences": sorted(ALLOWED_ARM_DIFFERENCES),
            "all_optimization_settings_identical": True,
        },
        "dataset_package": package["identity"],
        "checkpoint_identity": checkpoint_identity,
        "model_identity": model_identity,
        "mlx_runtime": mlx_identity,
        "training_schedule": schedule,
        "validation_and_checkpoint_timing": {
            "validation_loss_loop_iterations": [1, 100, 200, 300, 400],
            "validation_loss_after_optimizer_updates": [0, 99, 199, 299, 399],
            "checkpoint_after_optimizer_updates": [100, 200, 300, 400],
            "validation_examples": 1206,
            "validation_batch_size": COMMON_CONFIG["batch_size"],
            "full_validation_batches": 150,
            "dropped_validation_examples_per_eval": 6,
            "configured_validation_batches_per_eval": COMMON_CONFIG["val_batches"],
            "evaluated_validation_examples_per_eval": (
                COMMON_CONFIG["val_batches"] * COMMON_CONFIG["batch_size"]
            ),
        },
        "tokenization": tokenization,
        "test_lock": {
            "test_files_present": False,
            "test_examples_read_by_builder": package["manifest"]["test_examples_read"],
            "test_examples_read_by_preflight": 0,
            "heldout_targets_count": package["manifest"]["heldout_targets_count"],
        },
        "launch": {
            "requested": launch_requested,
            "status": "ready" if launch_requested else "not_requested",
            "implementation": (
                "read-only byte-verified snapshot plus same-process child attestation "
                "then mlx_lm.lora.run"
            ),
            "child_reverification_immediately_before_load": True,
            "immutable_input_snapshot": True,
            "input_snapshot": None,
            "arms": {
                arm: {
                    "status": "pending" if launch_requested else "not_requested",
                    "return_code": None,
                    "attested_report_sha256": None,
                    "output_identity": None,
                }
                for arm in ("contrast", "anchor_control")
            },
        },
    }
    _atomic_write_json(output_path, report, replace=False)
    _reverify_launch_inputs(
        config_paths,
        configs,
        model_path,
        repo_root,
        output_path,
        expected_code_commit=code_identity["commit"],
    )
    report["status"] = "passed"
    report["post_write_reverification"] = {
        "passed": True,
        "only_report_dirty": True,
        "protected_inputs_rehashed": True,
        "fresh_adapter_outputs_rechecked": True,
    }
    _atomic_write_json(output_path, report, replace=True)
    _reverify_launch_inputs(
        config_paths,
        configs,
        model_path,
        repo_root,
        output_path,
        expected_code_commit=code_identity["commit"],
    )
    return report


def _launch_snapshot_plan(model_path):
    plan = {
        f"model/{name}": (model_path / name, expected_hash)
        for name, expected_hash in EXPECTED_MODEL_SNAPSHOT_SHA256.items()
    }
    plan["checkpoint/adapters.safetensors"] = (
        CHECKPOINT_DIR / "adapters.safetensors",
        EXPECTED_ADAPTER_WEIGHT_SHA256,
    )
    for arm in ("contrast", "anchor_control"):
        for name in ("train.jsonl", "valid.jsonl"):
            plan[f"data/{arm}/{name}"] = (
                PACKAGE_ROOT / arm / name,
                EXPECTED_ARM_FILE_SHA256[arm][name],
            )
    return plan


def _copy_verified_snapshot_file(source, destination, expected_hash):
    _require(source.is_file(), f"Snapshot source is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _require(
        not os.path.lexists(destination),
        f"Snapshot destination already exists: {destination}",
    )
    with source.open("rb") as source_handle, destination.open("xb") as output_handle:
        shutil.copyfileobj(source_handle, output_handle, length=1024 * 1024)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    actual_hash = sha256_file(destination)
    _require(
        actual_hash == expected_hash,
        f"Snapshot copy hash mismatch for {source}: {actual_hash}",
    )
    return {
        "source": str(source),
        "size_bytes": destination.stat().st_size,
        "sha256": actual_hash,
    }


def create_immutable_launch_snapshot(snapshot_root, model_path):
    _require(
        snapshot_root.is_dir() and not snapshot_root.is_symlink(),
        f"Snapshot root is missing or is a symlink: {snapshot_root}",
    )
    _require(not any(snapshot_root.iterdir()), "Snapshot root must start empty")
    files = {}
    for relative_path, (source, expected_hash) in sorted(
        _launch_snapshot_plan(model_path).items()
    ):
        files[relative_path] = _copy_verified_snapshot_file(
            source,
            snapshot_root / relative_path,
            expected_hash,
        )

    for path in snapshot_root.rglob("*"):
        if path.is_file():
            path.chmod(0o444)
    directories = sorted(
        (path for path in snapshot_root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for path in directories:
        path.chmod(0o555)
    snapshot_root.chmod(0o555)

    identity = {
        "path": str(snapshot_root),
        "ephemeral": True,
        "lifetime": "two-arm launch process only",
        "read_only_permissions": True,
        "test_files_present": False,
        "files": files,
    }
    verify_immutable_launch_snapshot(snapshot_root, identity)
    return identity


def verify_immutable_launch_snapshot(snapshot_root, identity):
    _require(
        snapshot_root.is_dir() and not snapshot_root.is_symlink(),
        f"Immutable launch snapshot is missing: {snapshot_root}",
    )
    _require(
        identity.get("path") == str(snapshot_root), "Snapshot path binding differs"
    )
    expected_files = identity.get("files")
    _require(isinstance(expected_files, dict), "Snapshot identity lacks its files")
    actual_files = set()
    actual_dirs = set()
    for path in snapshot_root.rglob("*"):
        relative = path.relative_to(snapshot_root).as_posix()
        _require(not path.is_symlink(), f"Snapshot symlink is forbidden: {path}")
        if path.is_file():
            actual_files.add(relative)
        elif path.is_dir():
            actual_dirs.add(relative)
        else:
            raise PreflightError(f"Snapshot contains a non-regular entry: {path}")
        _require(
            path.stat().st_mode & 0o222 == 0,
            f"Snapshot entry remains writable: {path}",
        )
    expected_dirs = {
        parent.as_posix()
        for relative_path in expected_files
        for parent in Path(relative_path).parents
        if parent != Path(".")
    }
    _require(actual_files == set(expected_files), "Snapshot file inventory differs")
    _require(actual_dirs == expected_dirs, "Snapshot directory inventory differs")
    _require(
        snapshot_root.stat().st_mode & 0o222 == 0,
        "Snapshot root remains writable",
    )
    for relative_path, record in expected_files.items():
        path = snapshot_root / relative_path
        _require(
            path.stat().st_size == record.get("size_bytes")
            and sha256_file(path) == record.get("sha256"),
            f"Immutable snapshot file changed: {relative_path}",
        )
    _require(
        not any(path.name == "test.jsonl" for path in snapshot_root.rglob("*")),
        "Immutable snapshot unexpectedly contains test.jsonl",
    )
    return {
        "model": snapshot_root / "model",
        "checkpoint": snapshot_root / "checkpoint/adapters.safetensors",
        "data": {
            arm: snapshot_root / "data" / arm for arm in ("contrast", "anchor_control")
        },
    }


def _unlock_launch_snapshot_for_cleanup(snapshot_root):
    if not snapshot_root.exists():
        return
    snapshot_root.chmod(0o700)
    for path in snapshot_root.rglob("*"):
        if path.is_dir():
            path.chmod(0o700)


def _validate_completed_adapter(arm, adapter_dir):
    _require(
        adapter_dir.is_dir() and not adapter_dir.is_symlink(),
        f"{arm} adapter output directory is missing or is a symlink",
    )
    entries = list(adapter_dir.iterdir())
    actual = {path.name for path in entries}
    _require(
        actual == EXPECTED_COMPLETED_ADAPTER_FILES,
        f"{arm} adapter output inventory differs: {sorted(actual)}",
    )
    _require(
        all(path.is_file() and not path.is_symlink() for path in entries),
        f"{arm} output contains a non-regular file or symlink",
    )
    return {
        "path": str(adapter_dir),
        "files": {
            path.name: {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(entries)
        },
    }


def _attested_arm_command(
    arm,
    config_paths,
    model_path,
    output_path,
    completed_arms,
    expected_code_commit,
    expected_report_sha256,
    snapshot_root,
):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--contrast-config",
        str(config_paths["contrast"]),
        "--control-config",
        str(config_paths["anchor_control"]),
        "--model-path",
        str(model_path),
        "--output",
        str(output_path),
        "--internal-launch-arm",
        arm,
        "--expected-code-commit",
        expected_code_commit,
        "--expected-report-sha256",
        expected_report_sha256,
        "--snapshot-root",
        str(snapshot_root),
    ]
    for completed_arm in sorted(completed_arms):
        command.extend(["--completed-arm", completed_arm])
    return command


def _validate_child_launch_report(
    output_path,
    expected_report_sha256,
    expected_code_commit,
    arm,
    completed_arms,
):
    _require(
        re.fullmatch(r"[0-9a-f]{64}", expected_report_sha256 or "") is not None,
        "Child launch requires an exact evidence-report SHA-256",
    )
    _require(
        output_path.is_file()
        and not output_path.is_symlink()
        and sha256_file(output_path) == expected_report_sha256,
        "Evidence report changed before child launch attestation",
    )
    report = _load_json_object(output_path, "r2 preflight evidence report")
    _require(report.get("status") == "passed", "Preflight report is not passed")
    _require(
        report.get("code_identity", {}).get("commit") == expected_code_commit,
        "Preflight report is bound to a different Git commit",
    )
    launch = report.get("launch")
    _require(
        isinstance(launch, dict)
        and launch.get("requested") is True
        and launch.get("status") == "running",
        "Preflight report is not in the running launch state",
    )
    arms = launch.get("arms")
    _require(isinstance(arms, dict), "Preflight report lacks per-arm launch state")
    _require(
        arms.get(arm, {}).get("status") == "running",
        f"Preflight report does not authorize the {arm} child",
    )
    _require(
        all(arms.get(done, {}).get("status") == "completed" for done in completed_arms),
        "Preflight report does not attest all declared completed arms",
    )
    return report


def run_attested_arm_child(
    arm,
    config_paths,
    model_path,
    output_path,
    repo_root,
    completed_arms,
    expected_code_commit,
    expected_report_sha256,
    snapshot_root,
):
    expected_completed = frozenset() if arm == "contrast" else frozenset({"contrast"})
    _require(
        completed_arms == expected_completed,
        f"{arm} child has invalid completed-arm state: {sorted(completed_arms)}",
    )
    _require(
        re.fullmatch(r"[0-9a-f]{40}", expected_code_commit or "") is not None,
        "Child launch requires an exact Git commit",
    )

    # Import the implementation first, then hash the loaded package's pinned
    # source files. The final operation before run() is a full rehash of the
    # private read-only snapshot that MLX-LM will actually load.
    from mlx_lm import lora

    configs = validate_configs(
        {arm_name: _yaml_config(path) for arm_name, path in config_paths.items()}
    )
    report = _validate_child_launch_report(
        output_path,
        expected_report_sha256,
        expected_code_commit,
        arm,
        completed_arms,
    )
    _reverify_launch_inputs(
        config_paths,
        configs,
        model_path,
        repo_root,
        output_path,
        completed_arms,
        expected_code_commit,
    )
    snapshot_paths = verify_immutable_launch_snapshot(
        snapshot_root,
        report.get("launch", {}).get("input_snapshot", {}),
    )
    runtime_config = dict(configs[arm])
    runtime_config["data"] = str(snapshot_paths["data"][arm])
    runtime_config["resume_adapter_file"] = str(snapshot_paths["checkpoint"])
    runtime_config["model"] = str(snapshot_paths["model"])
    lora.run(SimpleNamespace(**runtime_config))
    return 0


def _record_launch_failure(report, arm, message, return_code=None):
    launch = report["launch"]
    launch["status"] = "failed"
    launch["failed_arm"] = arm
    launch["failure"] = message
    launch["finished_at_utc"] = _utc_now()
    if arm in launch["arms"]:
        arm_report = launch["arms"][arm]
        arm_report["status"] = "failed"
        arm_report["return_code"] = return_code
        arm_report["failure"] = message
        arm_report["finished_at_utc"] = launch["finished_at_utc"]


def launch_attested_arms(
    config_paths,
    configs,
    model_path,
    output_path,
    repo_root,
    expected_code_commit,
    report,
):
    snapshot_root = Path(tempfile.mkdtemp(prefix="wordle-r2-launch-")).resolve()
    try:
        snapshot_identity = create_immutable_launch_snapshot(snapshot_root, model_path)
        report["launch"]["input_snapshot"] = snapshot_identity
        _atomic_write_json(output_path, report, replace=True)
        return _launch_attested_arms_from_snapshot(
            config_paths,
            configs,
            model_path,
            output_path,
            repo_root,
            expected_code_commit,
            report,
            snapshot_root,
        )
    finally:
        _unlock_launch_snapshot_for_cleanup(snapshot_root)
        shutil.rmtree(snapshot_root)


def _launch_attested_arms_from_snapshot(
    config_paths,
    configs,
    model_path,
    output_path,
    repo_root,
    expected_code_commit,
    report,
    snapshot_root,
):
    _require(
        _load_json_object(output_path, "r2 preflight evidence report") == report,
        "In-memory report differs from the published preflight evidence",
    )
    _require(
        report.get("launch", {}).get("status") == "ready",
        "Preflight report is not ready to launch",
    )
    completed = set()
    for arm in ("contrast", "anchor_control"):
        try:
            paths = _reverify_launch_inputs(
                config_paths,
                configs,
                model_path,
                repo_root,
                output_path,
                frozenset(completed),
                expected_code_commit,
            )
        except (PreflightError, ValueError, OSError) as exc:
            _record_launch_failure(report, arm, f"prelaunch attestation failed: {exc}")
            _atomic_write_json(output_path, report, replace=True)
            raise

        launch = report["launch"]
        launch["status"] = "running"
        launch.setdefault("started_at_utc", _utc_now())
        arm_report = launch["arms"][arm]
        arm_report["status"] = "running"
        arm_report["started_at_utc"] = _utc_now()
        _atomic_write_json(output_path, report, replace=True)
        attested_report_sha256 = sha256_file(output_path)
        command = _attested_arm_command(
            arm,
            config_paths,
            model_path,
            output_path,
            frozenset(completed),
            expected_code_commit,
            attested_report_sha256,
            snapshot_root,
        )
        print(f"Launching {arm}: {' '.join(command)}", flush=True)
        try:
            result = subprocess.run(command, cwd=repo_root, check=False)
        except OSError as exc:
            message = f"{arm} training could not start: {exc}"
            _record_launch_failure(report, arm, message)
            arm_report["command"] = command
            arm_report["attested_report_sha256"] = attested_report_sha256
            _atomic_write_json(output_path, report, replace=True)
            raise PreflightError(message) from exc
        if result.returncode != 0:
            message = f"{arm} training exited {result.returncode}"
            _record_launch_failure(report, arm, message, result.returncode)
            arm_report["command"] = command
            arm_report["attested_report_sha256"] = attested_report_sha256
            _atomic_write_json(output_path, report, replace=True)
            raise PreflightError(message)
        try:
            output_identity = _validate_completed_adapter(
                arm, paths[arm]["adapter_dir"]
            )
        except (PreflightError, ValueError, OSError) as exc:
            message = f"{arm} output validation failed: {exc}"
            _record_launch_failure(report, arm, message, result.returncode)
            arm_report["command"] = command
            arm_report["attested_report_sha256"] = attested_report_sha256
            _atomic_write_json(output_path, report, replace=True)
            raise PreflightError(message) from exc

        arm_report["status"] = "completed"
        arm_report["return_code"] = result.returncode
        arm_report["command"] = command
        arm_report["attested_report_sha256"] = attested_report_sha256
        arm_report["output_identity"] = output_identity
        arm_report["finished_at_utc"] = _utc_now()
        completed.add(arm)
        _atomic_write_json(output_path, report, replace=True)
    try:
        _reverify_launch_inputs(
            config_paths,
            configs,
            model_path,
            repo_root,
            output_path,
            frozenset(completed),
            expected_code_commit,
        )
        for arm in ("contrast", "anchor_control"):
            current_identity = _validate_completed_adapter(
                arm, Path(report["configs"][arm]["resolved_adapter_path"])
            )
            _require(
                current_identity == report["launch"]["arms"][arm]["output_identity"],
                f"{arm} output changed after its completion attestation",
            )
    except (PreflightError, ValueError, OSError) as exc:
        _record_launch_failure(
            report, "post_launch", f"post-launch attestation failed: {exc}"
        )
        _atomic_write_json(output_path, report, replace=True)
        raise
    report["launch"]["status"] = "completed"
    report["launch"]["finished_at_utc"] = _utc_now()
    _atomic_write_json(output_path, report, replace=True)
    return report


def main(argv=None):
    args = parse_args(argv)
    repo_root = SCRIPT_REPO_ROOT
    config_paths = {
        "contrast": _resolve_repo_path(repo_root, args.contrast_config).resolve(),
        "anchor_control": _resolve_repo_path(repo_root, args.control_config).resolve(),
    }
    model_path = Path(args.model_path).resolve()
    output_path = _resolve_repo_path(repo_root, args.output).resolve()
    try:
        if args.internal_launch_arm:
            _require(not args.launch, "Internal child mode may not recursively launch")
            _require(
                args.snapshot_root is not None, "Internal child requires a snapshot"
            )
            return run_attested_arm_child(
                args.internal_launch_arm,
                config_paths,
                model_path,
                output_path,
                repo_root,
                frozenset(args.completed_arm),
                args.expected_code_commit,
                args.expected_report_sha256,
                Path(args.snapshot_root).resolve(),
            )
        _require(
            not args.completed_arm
            and args.expected_code_commit is None
            and args.expected_report_sha256 is None
            and args.snapshot_root is None,
            "Internal child attestation arguments require --internal-launch-arm",
        )
        report = run_preflight(
            config_paths,
            model_path,
            output_path,
            repo_root,
            launch_requested=args.launch,
        )
        print(
            "PREFLIGHT PASSED: paired package, adapter, MLX source, tokenization, "
            "and batch schedule are attested"
        )
        print(f"Report written to: {output_path}")
        if args.launch:
            configs = validate_configs(
                {arm: _yaml_config(path) for arm, path in config_paths.items()}
            )
            launch_attested_arms(
                config_paths,
                configs,
                model_path,
                output_path,
                repo_root,
                report["code_identity"]["commit"],
                report,
            )
        return 0
    except (PreflightError, ValueError, OSError) as exc:
        print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
