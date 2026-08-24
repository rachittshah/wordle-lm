#!/usr/bin/env python3
"""Build the canonical matched r2 frozen-validation sweep report.

This is a read-only auditor for eight already-produced ``evaluate_model.py``
reports: two arms at steps 100, 200, 300, and 400.  It binds each report to
the completed joint-training attestation and packaged checkpoint, independently
reconstructs promotion metrics from the generation trace, and only then
publishes one fresh aggregate report.  It never opens a test split file.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import secrets
import stat
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.game import score  # noqa: E402
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.split import make_stable_split  # noqa: E402


SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
STEPS = (100, 200, 300, 400)
ARM_ORDER = ("contrast", "anchor_control")
ARM_SPECS = {
    "contrast": {
        "run_dir": "artifacts/adapters/lfm2_350m_qlora_r2_history_contrast",
        "checkpoint_template": (
            "artifacts/checkpoints/"
            "lfm2_350m_qlora_r2_history_contrast_step_{step}"
        ),
        "report_template": (
            "reports/r2_history_contrast_valid347_step{step}_raw.json"
        ),
    },
    "anchor_control": {
        "run_dir": "artifacts/adapters/lfm2_350m_qlora_r2_anchor_control",
        "checkpoint_template": (
            "artifacts/checkpoints/"
            "lfm2_350m_qlora_r2_anchor_control_step_{step}"
        ),
        "report_template": (
            "reports/r2_anchor_control_valid347_step{step}_raw.json"
        ),
    },
}

PREFLIGHT_REPORT = "reports/r2_history_ablation_preflight.json"
DATASET_MANIFEST = "data/classic_sft_v1/manifest.json"
SOLUTIONS_PATH = "data/classic/solutions.txt"
GUESSES_PATH = "data/classic/allowed_guesses.txt"
OUTPUT_PATH = "reports/r2_history_ablation_valid347_sweep.json"

EXPECTED_PREFLIGHT_SHA256 = (
    "b50f200ff9d9ccf17388b14c431d826f5bf902e3858f29feb34160452d4e8349"
)
EXPECTED_DATASET_MANIFEST_SHA256 = (
    "9f063035ff71d8d6d212b43130fd589ecdf3e323d8de22599704c406e10e3f59"
)
EXPECTED_VALID_TARGETS_SHA256 = (
    "9bb9dc423c0336f2e48bec07d1d6400538b4e2c5f0aa19b3de446e0dfef25376"
)
EXPECTED_VALID_TARGET_COUNT = 347

EXPECTED_CONFIG = {
    "prompt_mode": "raw-history",
    "decode": {
        "temp": 0.0,
        "max_new_tokens": 8,
        "sampler": "greedy",
        "output_postprocess": "strip_outer_whitespace_only",
    },
    "max_turns": 6,
    "split": "valid",
    "split_seed": 42,
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "limit": None,
}

RANK_KEYS = (
    "solved_desc",
    "invalid_attempts_asc",
    "mean_turns_asc",
    "repeated_output_attempts_asc",
    "step_asc",
)
GATE = {
    "min_solved": 341,
    "total_games": 347,
    "max_invalid_attempts": 0,
    "max_repeated_output_attempts": 0,
    "max_games_with_repeated_valid_guess": 0,
    "max_mean_turns_failures_as_7": 3.8,
    "max_p95_turns": 5,
}

BASE_IDENTITY_KEYS = (
    "mlx_version",
    "mlx_lm_version",
    "config_sha256",
    "architectures",
    "model_type",
    "declared_hidden_size",
    "declared_num_hidden_layers",
    "declared_vocab_size",
    "quantization",
    "stated_param_range",
    "weights_files",
    "tokenizer_assets",
)
CHECKPOINT_FILES = frozenset(
    {"manifest.json", "adapter_config.json", "adapters.safetensors"}
)
RUN_FILES = frozenset(
    {
        "adapter_config.json",
        "adapters.safetensors",
        *(f"{step:07d}_adapters.safetensors" for step in STEPS),
    }
)
TRACE_KEYS = frozenset(
    {
        "target",
        "attempt_number",
        "attempt_index",
        "status",
        "raw_output",
        "stripped_output",
        "elapsed_s",
        "prompt_sha256",
    }
)
VALID_STATUSES = frozenset(
    {"valid", "invalid_type", "invalid_format", "invalid_lexicon"}
)


class SweepAuditError(ValueError):
    """Raised when the canonical r2 sweep cannot be proven."""


def _require(condition, message):
    if not condition:
        raise SweepAuditError(message)


def _resolve(repo_root, raw_path):
    _require(
        isinstance(raw_path, (str, os.PathLike)) and str(raw_path),
        f"Path value is missing or malformed: {raw_path!r}",
    )
    path = Path(raw_path)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _relative(path, repo_root):
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def _stat_signature(value):
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _snapshot_file(path, label, *, capture_bytes=False):
    """Hash one regular file through an inode-bound descriptor exactly once."""
    path = Path(path)
    try:
        path_before = os.lstat(path)
    except OSError as exc:
        raise SweepAuditError(f"{label} is missing: {path}: {exc}") from exc
    _require(stat.S_ISREG(path_before.st_mode), f"{label} is not a regular file: {path}")

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise SweepAuditError(f"Cannot open {label}: {path}: {exc}") from exc
    digest = hashlib.sha256()
    chunks = [] if capture_bytes else None
    total = 0
    try:
        opened_before = os.fstat(descriptor)
        _require(
            stat.S_ISREG(opened_before.st_mode),
            f"{label} descriptor is not a regular file: {path}",
        )
        _require(
            (path_before.st_dev, path_before.st_ino)
            == (opened_before.st_dev, opened_before.st_ino),
            f"{label} changed while it was opened: {path}",
        )
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
            if chunks is not None:
                chunks.append(chunk)
        opened_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)

    _require(
        _stat_signature(opened_before) == _stat_signature(opened_after)
        and total == opened_before.st_size,
        f"{label} changed while it was read: {path}",
    )
    try:
        path_after = os.lstat(path)
    except OSError as exc:
        raise SweepAuditError(f"{label} disappeared after it was read: {path}") from exc
    _require(
        _stat_signature(path_after) == _stat_signature(opened_after),
        f"{label} path changed while it was read: {path}",
    )
    snapshot = {
        "path": path.resolve(),
        "sha256": digest.hexdigest(),
        "size_bytes": total,
    }
    if chunks is not None:
        snapshot["bytes"] = b"".join(chunks)
    return snapshot


def _load_json_snapshot(path, label):
    snapshot = _snapshot_file(path, label, capture_bytes=True)
    raw_bytes = snapshot.pop("bytes")
    try:
        value = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SweepAuditError(f"{label} is invalid JSON: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    return value, snapshot


def _load_words_snapshot(path, label):
    snapshot = _snapshot_file(path, label, capture_bytes=True)
    raw_bytes = snapshot.pop("bytes")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SweepAuditError(f"{label} is not UTF-8: {path}: {exc}") from exc
    words = []
    for line_number, line in enumerate(text.splitlines(), 1):
        word = line.strip()
        if not word:
            continue
        _require(
            word.islower(),
            f"Non-lowercase word in {path}:{line_number}: {word}",
        )
        words.append(word)
    return words, snapshot


def _sha256_targets(targets):
    return hashlib.sha256(",".join(sorted(targets)).encode()).hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _same_number(actual, expected, label):
    _require(
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
        f"{label} differs: report={actual!r}, recomputed={expected!r}",
    )


def _record_path_matches(record, expected_path, repo_root, label, *, snapshot=None):
    _require(isinstance(record, dict), f"{label} record is missing")
    raw_path = record.get("path")
    _require(isinstance(raw_path, str) and raw_path, f"{label} path is missing")
    _require(
        _resolve(repo_root, raw_path) == expected_path.resolve(),
        f"{label} path differs: {raw_path!r}",
    )
    snapshot = snapshot or _snapshot_file(expected_path, label)
    _require(snapshot["path"] == expected_path.resolve(), f"{label} snapshot path differs")
    _require(record.get("sha256") == snapshot["sha256"], f"{label} hash differs")
    _require(
        record.get("size_bytes") == snapshot["size_bytes"],
        f"{label} size differs",
    )
    return {
        "path": str(expected_path),
        "sha256": snapshot["sha256"],
        "size_bytes": snapshot["size_bytes"],
    }


def _validate_directory_inventory(directory, expected_files, label):
    _require(directory.is_dir() and not directory.is_symlink(), f"{label} is missing")
    entries = list(directory.iterdir())
    _require(not any(path.is_symlink() for path in entries), f"{label} contains a symlink")
    _require(all(path.is_file() for path in entries), f"{label} has a non-file entry")
    actual = {path.name for path in entries}
    _require(actual == set(expected_files), f"{label} inventory differs: {sorted(actual)}")
    return sorted(actual)


def validate_preflight(preflight_path, repo_root, expected_sha256):
    report, preflight_snapshot = _load_json_snapshot(
        preflight_path, "r2 training preflight report"
    )
    _require(
        preflight_snapshot["sha256"] == expected_sha256,
        "r2 training preflight report differs from its hard pin",
    )
    _require(report.get("status") == "passed", "r2 preflight did not pass")
    _require(report.get("launch_requested") is True, "r2 launch was not requested")

    test_lock = report.get("test_lock")
    _require(
        test_lock
        == {
            "heldout_targets_count": 0,
            "test_examples_read_by_builder": 0,
            "test_examples_read_by_preflight": 0,
            "test_files_present": False,
        },
        "r2 preflight test lock differs",
    )
    package = report.get("dataset_package", {})
    _require(package.get("test_jsonl_present") is False, "r2 package contains test data")
    _require(
        package.get("test_examples_read_by_preflight") == 0,
        "r2 preflight read test examples",
    )

    launch = report.get("launch")
    _require(isinstance(launch, dict), "r2 launch evidence is missing")
    _require(launch.get("requested") is True, "r2 launch evidence says not requested")
    _require(launch.get("status") == "completed", "r2 joint launch is incomplete")
    _require(
        launch.get("input_snapshot", {}).get("test_files_present") is False,
        "r2 launch snapshot contained test data",
    )
    arms = launch.get("arms")
    _require(isinstance(arms, dict) and set(arms) == set(ARM_ORDER), "r2 launch arms differ")

    verified_arms = {}
    for arm in ARM_ORDER:
        arm_spec = ARM_SPECS[arm]
        run_dir = _resolve(repo_root, arm_spec["run_dir"])
        inventory = _validate_directory_inventory(run_dir, RUN_FILES, f"{arm} run")
        evidence = arms[arm]
        _require(evidence.get("status") == "completed", f"{arm} training is incomplete")
        _require(evidence.get("return_code") == 0, f"{arm} training did not exit zero")
        output_identity = evidence.get("output_identity")
        _require(isinstance(output_identity, dict), f"{arm} output identity is missing")
        _require(
            _resolve(repo_root, output_identity.get("path", "")) == run_dir,
            f"{arm} output path differs from the canonical run",
        )
        files = output_identity.get("files")
        _require(isinstance(files, dict) and set(files) == RUN_FILES, f"{arm} file set differs")
        actual_files = {}
        file_snapshots = {}
        for name in sorted(RUN_FILES):
            path = run_dir / name
            record = files[name]
            snapshot = _snapshot_file(path, f"{arm}/{name}")
            actual = {
                "sha256": snapshot["sha256"],
                "size_bytes": snapshot["size_bytes"],
            }
            _require(record == actual, f"{arm}/{name} differs from preflight evidence")
            actual_files[name] = actual
            file_snapshots[name] = snapshot
        _require(
            actual_files["adapters.safetensors"]
            == actual_files["0000400_adapters.safetensors"],
            f"{arm} final adapter is not step 400",
        )
        verified_arms[arm] = {
            "run_dir": run_dir,
            "inventory": inventory,
            "files": actual_files,
            "file_snapshots": file_snapshots,
        }

    model_identity = report.get("model_identity")
    _require(isinstance(model_identity, dict), "preflight model identity is missing")
    for key in BASE_IDENTITY_KEYS:
        _require(key in model_identity, f"preflight model identity lacks {key}")

    return {
        "report": report,
        "sha256": preflight_snapshot["sha256"],
        "arms": verified_arms,
        "model_identity": model_identity,
        "source_file_sha256": package.get("source_file_sha256", {}),
    }


def validate_validation_inputs(repo_root, preflight):
    manifest_path = _resolve(repo_root, DATASET_MANIFEST)
    solutions_path = _resolve(repo_root, SOLUTIONS_PATH)
    guesses_path = _resolve(repo_root, GUESSES_PATH)
    pins = preflight["source_file_sha256"]
    manifest, manifest_snapshot = _load_json_snapshot(
        manifest_path, "classic dataset manifest"
    )
    solution_words, solutions_snapshot = _load_words_snapshot(
        solutions_path, "classic solutions"
    )
    guess_words, guesses_snapshot = _load_words_snapshot(
        guesses_path, "classic allowed guesses"
    )
    snapshots = {
        DATASET_MANIFEST: manifest_snapshot,
        SOLUTIONS_PATH: solutions_snapshot,
        GUESSES_PATH: guesses_snapshot,
    }
    expected_pins = {
        DATASET_MANIFEST: EXPECTED_DATASET_MANIFEST_SHA256,
        SOLUTIONS_PATH: pins.get(SOLUTIONS_PATH),
        GUESSES_PATH: pins.get(GUESSES_PATH),
    }
    for relative_path, expected_hash in expected_pins.items():
        _require(_is_sha256(expected_hash), f"Preflight lacks source pin for {relative_path}")
        _require(
            snapshots[relative_path]["sha256"] == expected_hash,
            f"Validation input hash differs: {snapshots[relative_path]['path']}",
        )

    _require(
        manifest_snapshot["sha256"] == EXPECTED_DATASET_MANIFEST_SHA256,
        "classic dataset manifest differs from its hard pin",
    )
    _require(manifest.get("seed") == 42, "dataset split seed differs")
    _require(manifest.get("train_ratio") == 0.7, "dataset train ratio differs")
    _require(manifest.get("val_ratio") == 0.15, "dataset validation ratio differs")
    _same_number(manifest.get("test_ratio"), 0.15, "dataset test ratio")

    lexicon = Lexicon(solutions=solution_words, allowed_guesses=guess_words)
    _require(
        manifest.get("lexicon_manifest") == lexicon.manifest(),
        "dataset manifest lexicon identity differs",
    )
    split = make_stable_split(
        [{"target": target} for target in lexicon.sorted_solutions()],
        seed=42,
        train_ratio=0.7,
        val_ratio=0.15,
    )
    valid_targets = sorted(row["target"] for row in split["val"])
    _require(
        len(valid_targets) == EXPECTED_VALID_TARGET_COUNT,
        f"Frozen validation count differs: {len(valid_targets)}",
    )
    _require(
        _sha256_targets(valid_targets) == EXPECTED_VALID_TARGETS_SHA256,
        "Frozen validation target hash differs",
    )
    valid_manifest = manifest.get("splits", {}).get("valid")
    _require(isinstance(valid_manifest, dict), "Dataset manifest lacks valid split")
    _require(
        valid_manifest.get("target_count") == EXPECTED_VALID_TARGET_COUNT
        and valid_manifest.get("targets_sha256") == EXPECTED_VALID_TARGETS_SHA256,
        "Dataset manifest valid split differs",
    )
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "lexicon": lexicon,
        "valid_targets": valid_targets,
        "identity": {
            "manifest_path": DATASET_MANIFEST,
            "manifest_sha256": manifest_snapshot["sha256"],
            "solutions_path": SOLUTIONS_PATH,
            "solutions_sha256": solutions_snapshot["sha256"],
            "guesses_path": GUESSES_PATH,
            "guesses_sha256": guesses_snapshot["sha256"],
            "valid_target_count": EXPECTED_VALID_TARGET_COUNT,
            "valid_targets_sha256": EXPECTED_VALID_TARGETS_SHA256,
        },
    }


def validate_checkpoint(arm, step, repo_root, preflight):
    spec = ARM_SPECS[arm]
    checkpoint_dir = _resolve(repo_root, spec["checkpoint_template"].format(step=step))
    inventory = _validate_directory_inventory(
        checkpoint_dir, CHECKPOINT_FILES, f"{arm} step {step} checkpoint"
    )
    manifest_path = checkpoint_dir / "manifest.json"
    manifest, manifest_snapshot = _load_json_snapshot(
        manifest_path, f"{arm} step {step} checkpoint manifest"
    )
    run_dir = preflight["arms"][arm]["run_dir"]
    _require(manifest.get("step") == step, f"{arm} checkpoint declares wrong step")
    _require(
        _resolve(repo_root, manifest.get("run_dir", "")) == run_dir,
        f"{arm} step {step} run_dir differs",
    )
    _require(
        _resolve(repo_root, manifest.get("output_dir", "")) == checkpoint_dir,
        f"{arm} step {step} output_dir differs",
    )

    config_src = run_dir / "adapter_config.json"
    weights_src = run_dir / f"{step:07d}_adapters.safetensors"
    config_dst = checkpoint_dir / "adapter_config.json"
    weights_dst = checkpoint_dir / "adapters.safetensors"
    adapter_config, config_destination_snapshot = _load_json_snapshot(
        config_dst, f"{arm} step {step} adapter config"
    )
    weights_destination_snapshot = _snapshot_file(
        weights_dst, f"{arm} step {step} packaged weights"
    )
    config_source = _record_path_matches(
        manifest.get("adapter_config", {}).get("source"),
        config_src,
        repo_root,
        f"{arm} step {step} source adapter config",
        snapshot=preflight["arms"][arm]["file_snapshots"]["adapter_config.json"],
    )
    config_destination = _record_path_matches(
        manifest.get("adapter_config", {}).get("destination"),
        config_dst,
        repo_root,
        f"{arm} step {step} packaged adapter config",
        snapshot=config_destination_snapshot,
    )
    weights_source = _record_path_matches(
        manifest.get("adapters_safetensors", {}).get("source"),
        weights_src,
        repo_root,
        f"{arm} step {step} source weights",
        snapshot=preflight["arms"][arm]["file_snapshots"][
            f"{step:07d}_adapters.safetensors"
        ],
    )
    weights_destination = _record_path_matches(
        manifest.get("adapters_safetensors", {}).get("destination"),
        weights_dst,
        repo_root,
        f"{arm} step {step} packaged weights",
        snapshot=weights_destination_snapshot,
    )
    _require(config_source["sha256"] == config_destination["sha256"], "Config copy differs")
    _require(weights_source["sha256"] == weights_destination["sha256"], "Weight copy differs")
    _require(
        {
            "sha256": weights_source["sha256"],
            "size_bytes": weights_source["size_bytes"],
        }
        == preflight["arms"][arm]["files"][f"{step:07d}_adapters.safetensors"],
        f"{arm} step {step} is not the preflight-attested training output",
    )
    _require(
        {
            "sha256": config_source["sha256"],
            "size_bytes": config_source["size_bytes"],
        }
        == preflight["arms"][arm]["files"]["adapter_config.json"],
        f"{arm} adapter config is not the preflight-attested output",
    )
    _require(
        _validate_directory_inventory(
            checkpoint_dir, CHECKPOINT_FILES, f"{arm} step {step} checkpoint"
        )
        == inventory,
        f"{arm} step {step} checkpoint inventory changed",
    )
    return {
        "path": checkpoint_dir,
        "relative_path": _relative(checkpoint_dir, repo_root),
        "manifest": manifest,
        "manifest_sha256": manifest_snapshot["sha256"],
        "inventory": inventory,
        "adapter_config": adapter_config,
        "adapter_config_sha256": config_destination["sha256"],
        "adapter_weight_sha256": weights_destination["sha256"],
        "adapter_weight_size_bytes": weights_destination["size_bytes"],
    }


def _classify_output(output, allowed_guesses):
    if not isinstance(output, str):
        return "invalid_type"
    if re.fullmatch(r"[a-z]{5}", output) is None:
        return "invalid_format"
    if output not in allowed_guesses:
        return "invalid_lexicon"
    return "valid"


def audit_generation_trace(report, valid_targets, lexicon, label):
    allowed_guesses = lexicon.allowed_guesses
    trace = report.get("generation_trace")
    _require(isinstance(trace, list) and trace, f"{label} generation trace is empty")
    groups = {}
    order = []
    current_target = None
    first_prompt_hashes = set()
    for row_index, row in enumerate(trace):
        _require(isinstance(row, dict) and set(row) == TRACE_KEYS, f"{label} trace schema differs")
        target = row.get("target")
        _require(isinstance(target, str), f"{label} trace target is malformed")
        if target != current_target:
            _require(target not in groups, f"{label} target trace is non-contiguous: {target}")
            groups[target] = []
            order.append(target)
            current_target = target
        game_rows = groups[target]
        expected_index = len(game_rows)
        _require(
            row.get("attempt_index") == expected_index
            and row.get("attempt_number") == expected_index + 1,
            f"{label} attempt numbering differs at trace row {row_index}",
        )
        _require(expected_index < 6, f"{label} target exceeds six attempts: {target}")
        raw_output = row.get("raw_output")
        stripped_output = row.get("stripped_output")
        _require(
            isinstance(raw_output, str)
            and isinstance(stripped_output, str)
            and raw_output.strip() == stripped_output,
            f"{label} raw/stripped output differs at trace row {row_index}",
        )
        expected_status = _classify_output(stripped_output, allowed_guesses)
        _require(row.get("status") in VALID_STATUSES, f"{label} trace status is unknown")
        _require(
            row.get("status") == expected_status,
            f"{label} trace status differs at row {row_index}",
        )
        elapsed = row.get("elapsed_s")
        _require(
            isinstance(elapsed, (int, float))
            and not isinstance(elapsed, bool)
            and math.isfinite(elapsed)
            and elapsed >= 0,
            f"{label} trace elapsed time is invalid",
        )
        _require(_is_sha256(row.get("prompt_sha256")), f"{label} prompt hash is invalid")
        if expected_index == 0:
            first_prompt_hashes.add(row["prompt_sha256"])
        if game_rows:
            prior = game_rows[-1]
            _require(
                not (
                    prior["status"] == "valid"
                    and prior["stripped_output"] == target
                ),
                f"{label} has attempts after solving target {target}",
            )
        game_rows.append(row)

    _require(order == valid_targets, f"{label} target order/set differs from frozen validation")
    _require(
        len(groups) == EXPECTED_VALID_TARGET_COUNT,
        f"{label} target count differs: {len(groups)}",
    )
    _require(
        _sha256_targets(order) == EXPECTED_VALID_TARGETS_SHA256,
        f"{label} target hash differs",
    )
    _require(
        len(first_prompt_hashes) == 1,
        f"{label} first-turn raw-history prompts are not identical",
    )

    solved_targets = []
    unsolved_targets = []
    solved_turns = []
    actual_turns = []
    status_counts = collections.Counter()
    repeated_output_attempts = 0
    repeated_valid_attempts = 0
    games_with_repeated_output = 0
    games_with_repeated_valid_guess = 0
    games_with_valid_attempt = 0
    candidate_guess_count = 0
    game_evidence = {}
    for target in order:
        rows = groups[target]
        actual_turns.append(len(rows))
        candidates = lexicon.sorted_solutions()
        seen_outputs = set()
        seen_valid = set()
        guesses = []
        feedbacks = []
        expected_attempts = []
        game_output_repeat = False
        game_valid_repeat = False
        for row in rows:
            status_counts[row["status"]] += 1
            output = row["stripped_output"]
            output_repeat = output in seen_outputs
            if output_repeat:
                repeated_output_attempts += 1
                game_output_repeat = True
            seen_outputs.add(output)
            repeat = False
            feedback = None
            was_candidate = False
            if row["status"] == "valid":
                repeat = output in seen_valid
                if repeat:
                    repeated_valid_attempts += 1
                    game_valid_repeat = True
                was_candidate = output in candidates
                if was_candidate:
                    candidate_guess_count += 1
                feedback = score(output, target)
                guesses.append(output)
                feedbacks.append(feedback)
                seen_valid.add(output)
                if feedback != "GGGGG":
                    candidates = lexicon.filter_by_score(candidates, output, feedback)
                    _require(
                        candidates,
                        f"{label} valid history eliminated its true target: {target}",
                    )
            expected_attempts.append(
                {
                    "turn": row["attempt_index"],
                    "guess": output,
                    "status": row["status"],
                    "feedback": feedback,
                    "was_candidate": was_candidate,
                    "repeat": repeat,
                    "output_repeat": output_repeat,
                }
            )
        if game_output_repeat:
            games_with_repeated_output += 1
        if game_valid_repeat:
            games_with_repeated_valid_guess += 1
        if seen_valid:
            games_with_valid_attempt += 1
        final = rows[-1]
        solved = final["status"] == "valid" and final["stripped_output"] == target
        if solved:
            solved_targets.append(target)
            solved_turns.append(len(rows))
        else:
            _require(
                len(rows) == EXPECTED_CONFIG["max_turns"],
                f"{label} unsolved target ended before six attempts: {target}",
            )
            unsolved_targets.append(target)
        game_evidence[target] = {
            "target": target,
            "num_turns": len(rows),
            "guesses": guesses,
            "feedbacks": feedbacks,
            "attempts": expected_attempts,
            "solved": solved,
        }

    failures_as_7 = solved_turns + [7] * len(unsolved_targets)
    p95_turns = statistics.quantiles(failures_as_7, n=20)[18]
    total_attempts = len(trace)
    valid_attempts = status_counts["valid"]
    invalid_attempts = total_attempts - valid_attempts
    return {
        "target_order": order,
        "first_prompt_sha256": next(iter(first_prompt_hashes)),
        "total_games": len(order),
        "total_attempts": total_attempts,
        "solved": len(solved_targets),
        "unsolved": len(unsolved_targets),
        "solved_targets": solved_targets,
        "unsolved_targets": unsolved_targets,
        "solved_turns": solved_turns,
        "turns_failures_as_7": failures_as_7,
        "actual_turns": actual_turns,
        "mean_turns_failures_as_7": statistics.mean(failures_as_7),
        "median_turns_failures_as_7": statistics.median(failures_as_7),
        "p95_turns": p95_turns,
        "min_turns": min(failures_as_7),
        "max_turns": max(failures_as_7),
        "status_counts": dict(sorted(status_counts.items())),
        "invalid_attempts_count": invalid_attempts,
        "invalid_format_count": status_counts["invalid_format"],
        "invalid_lexicon_count": status_counts["invalid_lexicon"],
        "invalid_type_count": status_counts["invalid_type"],
        "repeated_output_attempts_count": repeated_output_attempts,
        "repeated_valid_attempts_count": repeated_valid_attempts,
        "games_with_repeated_output_count": games_with_repeated_output,
        "games_with_repeated_valid_guess_count": games_with_repeated_valid_guess,
        "games_with_valid_attempt_count": games_with_valid_attempt,
        "candidate_guess_count": candidate_guess_count,
        "valid_attempts_count": valid_attempts,
        "game_evidence": game_evidence,
    }


def _validate_metrics(report, audit, label):
    metrics = report.get("metrics")
    _require(isinstance(metrics, dict), f"{label} metrics are missing")
    exact = {
        "total_games": audit["total_games"],
        "solved": audit["solved"],
        "unsolved": audit["unsolved"],
        "min_turns": audit["min_turns"],
        "max_turns": audit["max_turns"],
    }
    for key, expected in exact.items():
        _require(metrics.get(key) == expected, f"{label} metric {key} differs")
    numeric = {
        "solve_rate": audit["solved"] / audit["total_games"],
        "mean_turns": audit["mean_turns_failures_as_7"],
        "median_turns": audit["median_turns_failures_as_7"],
        "p95_turns": audit["p95_turns"],
        "mean_turns_all": statistics.mean(audit["actual_turns"]),
        "invalid_attempt_rate": (
            audit["invalid_attempts_count"] / audit["total_attempts"]
        ),
        "invalid_format_rate": audit["invalid_format_count"] / audit["total_attempts"],
        "invalid_lexicon_rate": audit["invalid_lexicon_count"] / audit["total_attempts"],
        "invalid_type_rate": audit["invalid_type_count"] / audit["total_attempts"],
        "repeated_guess_rate": (
            audit["games_with_repeated_valid_guess_count"] / audit["total_games"]
        ),
        "repeated_attempt_rate": (
            audit["repeated_valid_attempts_count"] / audit["valid_attempts_count"]
            if audit["valid_attempts_count"]
            else 0
        ),
        "games_with_repeated_output_rate": (
            audit["games_with_repeated_output_count"] / audit["total_games"]
        ),
        "repeated_output_attempt_rate": (
            audit["repeated_output_attempts_count"] / audit["total_attempts"]
        ),
        "candidate_guess_rate": (
            audit["candidate_guess_count"] / audit["valid_attempts_count"]
            if audit["valid_attempts_count"]
            else 0
        ),
    }
    for key, expected in numeric.items():
        _same_number(metrics.get(key), expected, f"{label} metric {key}")

    reported_unsolved = metrics.get("unsolved_targets", [])
    _require(
        reported_unsolved == sorted(audit["unsolved_targets"]),
        f"{label} unsolved target list differs",
    )
    if audit["unsolved"]:
        unsolved_turns = [
            turns
            for target, turns in zip(
                audit["target_order"], audit["actual_turns"], strict=True
            )
            if target in set(audit["unsolved_targets"])
        ]
        _same_number(
            metrics.get("unsolved_mean_turns"),
            statistics.mean(unsolved_turns),
            f"{label} metric unsolved_mean_turns",
        )

    solved_turns = audit["solved_turns"]
    if solved_turns:
        solved_p95 = (
            statistics.quantiles(solved_turns, n=20)[18]
            if len(solved_turns) >= 20
            else max(solved_turns)
        )
        for key, expected in {
            "solved_mean_turns": statistics.mean(solved_turns),
            "solved_median_turns": statistics.median(solved_turns),
            "solved_p95_turns": solved_p95,
            "solved_max_turns": max(solved_turns),
            "solved_min_turns": min(solved_turns),
        }.items():
            _same_number(metrics.get(key), expected, f"{label} metric {key}")
        expected_distribution = {
            str(turn): count
            for turn, count in sorted(collections.Counter(solved_turns).items())
        }
        _require(
            metrics.get("turn_distribution") == expected_distribution,
            f"{label} solved turn distribution differs",
        )

    _same_number(metrics.get("invalid_feedback_rate"), 0.0, f"{label} invalid feedback")
    for rate_key, denominator_key, expected_denominator in (
        (
            "candidate_consistency_rate",
            "candidate_consistency_denominator_games",
            audit["games_with_valid_attempt_count"],
        ),
        (
            "feedback_integrity_rate",
            "feedback_integrity_denominator_valid_attempts",
            audit["valid_attempts_count"],
        ),
    ):
        denominator = metrics.get(denominator_key)
        _require(denominator == expected_denominator, f"{label} denominator differs")
        expected_rate = None if denominator == 0 else 1.0
        _require(metrics.get(rate_key) == expected_rate, f"{label} {rate_key} differs")
    timing = report.get("timing", {})
    _require(timing.get("total_attempts") == audit["total_attempts"], f"{label} attempt total differs")
    diagnostics = timing.get("per_call_diagnostics_summary")
    _require(
        isinstance(diagnostics, dict)
        and diagnostics.get("count") == audit["total_attempts"],
        f"{label} diagnostics count differs",
    )

    failures = report.get("failures")
    _require(isinstance(failures, list), f"{label} failures are missing")
    expected_failures = []
    for target in audit["target_order"]:
        game = audit["game_evidence"][target]
        if game["solved"]:
            continue
        expected_failures.append(
            {
                "target": target,
                "num_turns": game["num_turns"],
                "guesses": game["guesses"],
                "attempts": game["attempts"],
            }
        )
    _require(
        failures == expected_failures,
        f"{label} failure evidence differs from the generation trace",
    )

    worst_case = report.get("worst_case")
    _require(isinstance(worst_case, dict), f"{label} worst-case evidence is missing")
    actual_max = max(audit["actual_turns"])
    _require(worst_case.get("configured_max_turns") == 6, f"{label} max-turn config differs")
    _require(
        worst_case.get("actual_max_attempts_achieved") == actual_max,
        f"{label} actual worst case differs",
    )
    expected_paths = []
    for target in audit["target_order"]:
        game = audit["game_evidence"][target]
        if game["num_turns"] != actual_max:
            continue
        expected_paths.append(
            {
                "target": target,
                "num_turns": game["num_turns"],
                "guesses": game["guesses"],
                "feedbacks": game["feedbacks"],
                "solved": game["solved"],
            }
        )
    paths = worst_case.get("paths")
    _require(
        paths == expected_paths,
        f"{label} worst-case evidence differs from the generation trace",
    )
    _require(report.get("worst_case_paths") == paths, f"{label} worst-case alias differs")
    return metrics


def validate_raw_report(
    arm,
    step,
    report_path,
    checkpoint,
    repo_root,
    preflight,
    validation,
):
    label = f"{arm} step {step}"
    report, report_snapshot = _load_json_snapshot(
        report_path, f"{label} raw evaluation"
    )
    _require(report.get("config") == EXPECTED_CONFIG, f"{label} evaluation config differs")
    environment = report.get("environment")
    _require(
        isinstance(environment, dict)
        and set(environment) == {"python_version", "platform"}
        and all(isinstance(value, str) and value for value in environment.values()),
        f"{label} evaluation environment differs",
    )

    dataset = report.get("dataset_manifest")
    _require(isinstance(dataset, dict), f"{label} dataset manifest evidence is missing")
    _require(dataset.get("manifest_verified") is True, f"{label} manifest was not verified")
    _require(
        _resolve(repo_root, dataset.get("path", "")) == validation["manifest_path"],
        f"{label} manifest path differs",
    )
    _require(
        dataset.get("sha256") == EXPECTED_DATASET_MANIFEST_SHA256,
        f"{label} manifest hash differs",
    )
    expected_target_hashes = {
        "expected_sha256": EXPECTED_VALID_TARGETS_SHA256,
        "actual_sha256": EXPECTED_VALID_TARGETS_SHA256,
    }
    _require(
        dataset.get("full_split_targets_hash") == expected_target_hashes,
        f"{label} full-split manifest binding differs",
    )
    _require(
        report.get("lexicon_manifest") == validation["lexicon"].manifest(),
        f"{label} lexicon identity differs",
    )

    targets = report.get("targets")
    expected_targets = {
        "full_split_count": EXPECTED_VALID_TARGET_COUNT,
        "full_split_targets_sha256": EXPECTED_VALID_TARGETS_SHA256,
        "evaluated_count": EXPECTED_VALID_TARGET_COUNT,
        "evaluated_subset_targets_sha256": EXPECTED_VALID_TARGETS_SHA256,
        "is_full_split_evaluated": True,
    }
    _require(targets == expected_targets, f"{label} target evidence differs")

    preflight_model = preflight["model_identity"]
    model = report.get("model")
    _require(isinstance(model, dict), f"{label} model declaration is missing")
    _require(
        model.get("model_path") == preflight_model.get("model_path"),
        f"{label} model path differs",
    )
    _require(
        _resolve(repo_root, model.get("adapter_path", "")) == checkpoint["path"],
        f"{label} adapter path differs",
    )
    identity = report.get("model_identity")
    _require(isinstance(identity, dict), f"{label} model identity is missing")
    for key in BASE_IDENTITY_KEYS:
        _require(
            identity.get(key) == preflight_model.get(key),
            f"{label} base model identity differs at {key}",
        )
    _require(
        identity.get("model_path") == preflight_model.get("model_path"),
        f"{label} identity model path differs",
    )
    _require(
        _resolve(repo_root, identity.get("adapter_path", "")) == checkpoint["path"],
        f"{label} identity adapter path differs",
    )
    adapter = identity.get("adapter_identity")
    _require(isinstance(adapter, dict), f"{label} adapter identity is missing")
    _require(
        _resolve(repo_root, adapter.get("adapter_path", "")) == checkpoint["path"],
        f"{label} adapter identity path differs",
    )
    _require(
        adapter.get("adapter_config") == checkpoint["adapter_config"],
        f"{label} adapter config values differ",
    )
    _require(
        adapter.get("adapter_config_sha256") == checkpoint["adapter_config_sha256"],
        f"{label} adapter config hash differs",
    )
    expected_weight_files = [
        {
            "filename": "adapters.safetensors",
            "size_bytes": checkpoint["adapter_weight_size_bytes"],
            "sha256": checkpoint["adapter_weight_sha256"],
        }
    ]
    _require(
        adapter.get("weight_files") == expected_weight_files,
        f"{label} adapter weight identity differs",
    )
    _require(
        adapter.get("file_hashes_sha256")
        == {
            "adapter_config.json": checkpoint["adapter_config_sha256"],
            "adapters.safetensors": checkpoint["adapter_weight_sha256"],
        },
        f"{label} adapter file hash map differs",
    )

    audit = audit_generation_trace(
        report,
        validation["valid_targets"],
        validation["lexicon"],
        label,
    )
    metrics = _validate_metrics(report, audit, label)
    entry = {
        "arm": arm,
        "step": step,
        "report_path": _relative(report_path, repo_root),
        "report_sha256": report_snapshot["sha256"],
        "checkpoint_path": checkpoint["relative_path"],
        "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
        "adapter_config_sha256": checkpoint["adapter_config_sha256"],
        "adapter_weight_sha256": checkpoint["adapter_weight_sha256"],
        "targets_evaluated": audit["total_games"],
        "target_subset_sha256": EXPECTED_VALID_TARGETS_SHA256,
        "total_attempts": audit["total_attempts"],
        "solved": audit["solved"],
        "unsolved": audit["unsolved"],
        "solve_rate": metrics["solve_rate"],
        "mean_turns_failures_as_7": audit["mean_turns_failures_as_7"],
        "median_turns": audit["median_turns_failures_as_7"],
        "p95_turns": audit["p95_turns"],
        "min_turns": audit["min_turns"],
        "max_turns": audit["max_turns"],
        "invalid_attempts_count": audit["invalid_attempts_count"],
        "invalid_format_count": audit["invalid_format_count"],
        "invalid_lexicon_count": audit["invalid_lexicon_count"],
        "invalid_type_count": audit["invalid_type_count"],
        "repeated_output_attempts_count": audit["repeated_output_attempts_count"],
        "games_with_repeated_output_count": audit["games_with_repeated_output_count"],
        "repeated_valid_attempts_count": audit["repeated_valid_attempts_count"],
        "games_with_repeated_valid_guess_count": (
            audit["games_with_repeated_valid_guess_count"]
        ),
        "status_counts": audit["status_counts"],
        "top_raw_outputs": [
            [output, count]
            for output, count in collections.Counter(
                row["raw_output"] for row in report["generation_trace"]
            ).most_common(10)
        ],
        "first_turn_prompt_sha256": audit["first_prompt_sha256"],
        "environment": environment,
    }
    entry["gate"] = gate_check(entry)
    return entry


def rank_key(entry):
    return (
        -entry["solved"],
        entry["invalid_attempts_count"],
        entry["mean_turns_failures_as_7"],
        entry["repeated_output_attempts_count"],
        entry["step"],
    )


def gate_check(entry):
    checks = {
        "solved_ge_341_of_347": (
            entry["solved"] >= GATE["min_solved"]
            and entry["targets_evaluated"] == GATE["total_games"]
        ),
        "zero_invalid_attempts": (
            entry["invalid_attempts_count"] == GATE["max_invalid_attempts"]
        ),
        "zero_repeated_output_attempts": (
            entry["repeated_output_attempts_count"]
            == GATE["max_repeated_output_attempts"]
        ),
        "zero_games_with_repeated_valid_guess": (
            entry["games_with_repeated_valid_guess_count"]
            == GATE["max_games_with_repeated_valid_guess"]
        ),
        "mean_turns_le_3_8": (
            entry["mean_turns_failures_as_7"]
            <= GATE["max_mean_turns_failures_as_7"]
        ),
        "p95_turns_le_5": entry["p95_turns"] <= GATE["max_p95_turns"],
    }
    checks["gate_passed"] = all(checks.values())
    return checks


def _rank_entries(entries):
    ranked = sorted(entries, key=rank_key)
    for rank, entry in enumerate(ranked, 1):
        entry["rank_within_arm"] = rank
        entry["ranking_key"] = list(rank_key(entry))
    return ranked


def _matched_step(contrast, control):
    return {
        "step": contrast["step"],
        "contrast_better_by_ranking_tuple": rank_key(contrast) < rank_key(control),
        "ranking_tuple_tied": rank_key(contrast) == rank_key(control),
        "contrast_minus_control": {
            "solved": contrast["solved"] - control["solved"],
            "invalid_attempts_count": (
                contrast["invalid_attempts_count"] - control["invalid_attempts_count"]
            ),
            "repeated_output_attempts_count": (
                contrast["repeated_output_attempts_count"]
                - control["repeated_output_attempts_count"]
            ),
            "games_with_repeated_valid_guess_count": (
                contrast["games_with_repeated_valid_guess_count"]
                - control["games_with_repeated_valid_guess_count"]
            ),
            "mean_turns_failures_as_7": (
                contrast["mean_turns_failures_as_7"]
                - control["mean_turns_failures_as_7"]
            ),
            "p95_turns": contrast["p95_turns"] - control["p95_turns"],
        },
    }


def build_report(
    repo_root=SCRIPT_REPO_ROOT,
    *,
    expected_preflight_sha256=EXPECTED_PREFLIGHT_SHA256,
):
    repo_root = Path(repo_root).resolve()
    preflight_path = _resolve(repo_root, PREFLIGHT_REPORT)
    preflight = validate_preflight(preflight_path, repo_root, expected_preflight_sha256)
    validation = validate_validation_inputs(repo_root, preflight)

    entries_by_arm = {arm: [] for arm in ARM_ORDER}
    checkpoints = set()
    reports = set()
    for arm in ARM_ORDER:
        for step in STEPS:
            checkpoint = validate_checkpoint(arm, step, repo_root, preflight)
            report_path = _resolve(
                repo_root, ARM_SPECS[arm]["report_template"].format(step=step)
            )
            _require(checkpoint["path"] not in checkpoints, "Duplicate checkpoint path")
            _require(report_path not in reports, "Duplicate raw report path")
            checkpoints.add(checkpoint["path"])
            reports.add(report_path)
            entries_by_arm[arm].append(
                validate_raw_report(
                    arm,
                    step,
                    report_path,
                    checkpoint,
                    repo_root,
                    preflight,
                    validation,
                )
            )

    _require(len(checkpoints) == len(reports) == 8, "Canonical sweep is not eight checkpoints")
    environments = {
        json.dumps(entry["environment"], sort_keys=True)
        for entries in entries_by_arm.values()
        for entry in entries
    }
    _require(len(environments) == 1, "Evaluation environments differ across the sweep")
    first_prompts = {
        entry["first_turn_prompt_sha256"]
        for entries in entries_by_arm.values()
        for entry in entries
    }
    _require(len(first_prompts) == 1, "First-turn prompt hashes differ across the sweep")

    ranked_by_arm = {
        arm: _rank_entries(entries_by_arm[arm]) for arm in ARM_ORDER
    }
    matched_steps = []
    for step in STEPS:
        contrast = next(entry for entry in entries_by_arm["contrast"] if entry["step"] == step)
        control = next(
            entry for entry in entries_by_arm["anchor_control"] if entry["step"] == step
        )
        matched_steps.append(_matched_step(contrast, control))

    arm_index = {arm: index for index, arm in enumerate(ARM_ORDER)}
    all_entries = [entry for arm in ARM_ORDER for entry in entries_by_arm[arm]]
    global_ranked = sorted(
        all_entries,
        key=lambda entry: (*rank_key(entry), arm_index[entry["arm"]]),
    )
    for rank, entry in enumerate(global_ranked, 1):
        entry["global_rank"] = rank
    eligible = [entry for entry in global_ranked if entry["gate"]["gate_passed"]]
    selected = eligible[0] if eligible else None
    overall_winner = global_ranked[0]

    return {
        "sweep_schema_version": 1,
        "experiment": "r2_history_contrast_vs_anchor_control",
        "status": "passed",
        "canonical_steps": list(STEPS),
        "canonical_arms": list(ARM_ORDER),
        "ranking_tuple_order": list(RANK_KEYS),
        "global_tie_breaker": "contrast_before_anchor_control",
        "acceptance_gate_definition": GATE,
        "input_identity": {
            "training_preflight": {
                "path": PREFLIGHT_REPORT,
                "sha256": preflight["sha256"],
                "status": "passed",
                "launch_status": "completed",
            },
            "validation": validation["identity"],
            "raw_report_count": len(reports),
            "checkpoint_count": len(checkpoints),
            "evaluation_environment": json.loads(next(iter(environments))),
            "first_turn_prompt_sha256": next(iter(first_prompts)),
        },
        "test_lock": {
            "split": "valid",
            "test_files_opened": 0,
            "test_examples_evaluated": 0,
            "allow_test_evaluation_used": False,
            "statement": (
                "Only the frozen 347-target validation split affected this sweep; "
                "no test split file was opened or evaluated."
            ),
        },
        "arms": {
            arm: {
                "ranked_checkpoints": ranked_by_arm[arm],
                "winner_step": ranked_by_arm[arm][0]["step"],
                "winner_gate_passed": ranked_by_arm[arm][0]["gate"]["gate_passed"],
            }
            for arm in ARM_ORDER
        },
        "matched_steps": matched_steps,
        "global_ranking": [
            {
                "rank": entry["global_rank"],
                "arm": entry["arm"],
                "step": entry["step"],
                "ranking_key": entry["ranking_key"],
                "gate_passed": entry["gate"]["gate_passed"],
            }
            for entry in global_ranked
        ],
        "overall_winner": {
            "arm": overall_winner["arm"],
            "step": overall_winner["step"],
            "gate_passed": overall_winner["gate"]["gate_passed"],
        },
        "promotion": {
            "model_ready": bool(eligible),
            "eligible_checkpoint_count": len(eligible),
            "eligible_checkpoints": [
                {"arm": entry["arm"], "step": entry["step"]} for entry in eligible
            ],
            "selected_checkpoint": (
                {"arm": selected["arm"], "step": selected["step"]}
                if selected is not None
                else None
            ),
            "decision": (
                "At least one checkpoint passed every frozen-validation promotion gate."
                if eligible
                else "No checkpoint passed every frozen-validation promotion gate."
            ),
        },
        "interpretation_boundary": {
            "matched_single_seed_control": True,
            "bitwise_common_random_numbers": False,
            "paired_deltas_are_descriptive": True,
            "promotion_is_based_only_on_closed_loop_frozen_validation": True,
        },
    }


def atomic_write_fresh_json(output_path, report):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parent = output_path.parent
    name = output_path.name
    _require(
        name not in {"", ".", ".."},
        f"Sweep output filename is malformed: {output_path}",
    )
    try:
        parent_before = os.lstat(parent)
    except OSError as exc:
        raise SweepAuditError(f"Sweep output directory is missing: {parent}") from exc
    _require(
        stat.S_ISDIR(parent_before.st_mode),
        f"Sweep output parent is not a real directory: {parent}",
    )
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        directory_fd = os.open(parent, directory_flags)
    except OSError as exc:
        raise SweepAuditError(f"Cannot open sweep output directory: {parent}") from exc
    temp_name = None
    temp_fd = None
    linked_stat = None
    publication_complete = False
    try:
        parent_opened = os.fstat(directory_fd)
        _require(
            (parent_before.st_dev, parent_before.st_ino)
            == (parent_opened.st_dev, parent_opened.st_ino),
            f"Sweep output directory changed while it was opened: {parent}",
        )
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise SweepAuditError(
                f"Sweep output already exists or is a dangling symlink: {output_path}"
            )

        payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
        for _ in range(100):
            candidate = f".{name}.{secrets.token_hex(8)}.tmp"
            try:
                temp_fd = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o644,
                    dir_fd=directory_fd,
                )
            except FileExistsError:
                continue
            temp_name = candidate
            break
        _require(temp_name is not None, "Could not allocate a fresh sweep temp file")
        remaining = memoryview(payload)
        while remaining:
            written = os.write(temp_fd, remaining)
            _require(written > 0, "Could not write the sweep temp file")
            remaining = remaining[written:]
        os.fsync(temp_fd)
        temp_stat = os.fstat(temp_fd)
        _require(
            stat.S_ISREG(temp_stat.st_mode) and temp_stat.st_size == len(payload),
            "Sweep temp file identity differs after writing",
        )
        try:
            os.link(
                temp_name,
                name,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileExistsError as exc:
            raise SweepAuditError(f"Sweep output appeared concurrently: {output_path}") from exc
        linked_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        temp_after_link = os.fstat(temp_fd)
        _require(
            stat.S_ISREG(linked_stat.st_mode)
            and (linked_stat.st_dev, linked_stat.st_ino)
            == (temp_after_link.st_dev, temp_after_link.st_ino)
            and _stat_signature(linked_stat) == _stat_signature(temp_after_link),
            f"Published sweep output is not the verified temp inode: {output_path}",
        )
        os.unlink(temp_name, dir_fd=directory_fd)
        temp_name = None
        os.fsync(directory_fd)
        parent_after = os.lstat(parent)
        _require(
            (parent_after.st_dev, parent_after.st_ino)
            == (parent_opened.st_dev, parent_opened.st_ino),
            f"Sweep output directory changed during publication: {parent}",
        )

        verify_fd = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=directory_fd,
        )
        verify_hash = hashlib.sha256()
        verify_size = 0
        try:
            verify_before = os.fstat(verify_fd)
            while True:
                chunk = os.read(verify_fd, 1024 * 1024)
                if not chunk:
                    break
                verify_hash.update(chunk)
                verify_size += len(chunk)
            verify_after = os.fstat(verify_fd)
        finally:
            os.close(verify_fd)
        _require(
            (verify_after.st_dev, verify_after.st_ino)
            == (linked_stat.st_dev, linked_stat.st_ino)
            and _stat_signature(verify_before) == _stat_signature(verify_after)
            and verify_size == len(payload)
            and verify_hash.digest() == hashlib.sha256(payload).digest(),
            f"Published sweep output bytes differ from the verified payload: {output_path}",
        )
        linked_stat = verify_after
        publication_complete = True
    finally:
        try:
            if temp_name is not None:
                try:
                    os.unlink(temp_name, dir_fd=directory_fd)
                except FileNotFoundError:
                    pass
            if linked_stat is not None:
                try:
                    output_stat = os.stat(
                        name, dir_fd=directory_fd, follow_symlinks=False
                    )
                except FileNotFoundError as exc:
                    if publication_complete:
                        raise SweepAuditError(
                            f"Published sweep output disappeared: {output_path}"
                        ) from exc
                else:
                    same_output = (
                        output_stat.st_dev,
                        output_stat.st_ino,
                    ) == (linked_stat.st_dev, linked_stat.st_ino)
                    if not publication_complete and same_output:
                        os.unlink(name, dir_fd=directory_fd)
                        os.fsync(directory_fd)
                    elif publication_complete:
                        _require(
                            same_output
                            and stat.S_ISREG(output_stat.st_mode)
                            and _stat_signature(output_stat)
                            == _stat_signature(linked_stat),
                            f"Published sweep output changed: {output_path}",
                        )
        finally:
            if temp_fd is not None:
                os.close(temp_fd)
            os.close(directory_fd)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    return parser.parse_args(argv)


def main(argv=None):
    parse_args(argv)
    try:
        _require(
            Path.cwd().resolve() == SCRIPT_REPO_ROOT,
            "Run the canonical r2 sweep auditor from the repository root",
        )
        report = build_report(SCRIPT_REPO_ROOT)
        output_path = _resolve(SCRIPT_REPO_ROOT, OUTPUT_PATH)
        atomic_write_fresh_json(output_path, report)
        print(
            f"R2 VALID347 AUDIT PASSED: model_ready={report['promotion']['model_ready']}"
        )
        print(f"Report written to: {output_path}")
        return 0
    except (SweepAuditError, OSError, ValueError) as exc:
        print(f"R2 VALID347 AUDIT FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
