#!/usr/bin/env python3
"""Build a fail-closed, offline audit of r1 history conditioning.

This script loads no model and performs no generation.  It binds the
canonical r1 training provenance to the already-recorded full-validation
checkpoint traces, reconstructs each observable game state, and reports how
often the learned policy fails even when that exact state and teacher action
were present in training.  It never opens ``test.jsonl``.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.conditioning_audit import (
    ConditioningAuditError,
    audit_checkpoint_trace,
    build_teacher_index,
    validate_training_package_rows,
)
from wordle_lm.data import sha256_file, sha256_targets
from wordle_lm.lexicon import Lexicon
from wordle_lm.provenance import reconstruct_and_validate_train_targets


AUDIT_SCHEMA_VERSION = 1
EXPECTED_STEPS = list(range(100, 1201, 100))


def _require(condition, message):
    if not condition:
        raise ConditioningAuditError(message)


def _load_json(path, label):
    path = Path(path)
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ConditioningAuditError(f"{label} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConditioningAuditError(f"{label} is invalid JSON: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    return value


def _load_jsonl(path, label):
    path = Path(path)
    records = []
    try:
        with path.open() as handle:
            for line_number, line in enumerate(handle, 1):
                _require(line.strip(), f"Blank line in {label}: {path}:{line_number}")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ConditioningAuditError(
                        f"Invalid JSON in {label}: {path}:{line_number}: {exc}"
                    ) from exc
                _require(
                    isinstance(value, dict),
                    f"Non-object row in {label}: {path}:{line_number}",
                )
                records.append(value)
    except FileNotFoundError as exc:
        raise ConditioningAuditError(f"{label} not found: {path}") from exc
    _require(records, f"{label} is empty: {path}")
    return records


def _resolve_repo_path(repo_root, raw_path):
    path = Path(raw_path)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _portable_path(path, repo_root):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(path)


def _atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temp_name = handle.name
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.lexists(temp_name):
            os.unlink(temp_name)


def _bind_package(preflight, package_manifest, package_dir, provenance_path):
    _require(preflight.get("status") == "passed", "r1 training preflight did not pass")
    preflight_package = preflight.get("dataset_package")
    _require(isinstance(preflight_package, dict), "Preflight lacks dataset package identity")
    _require(
        preflight_package.get("test_examples_read_by_builder") == 0,
        "Preflight says the package builder read test examples",
    )
    _require(
        preflight_package.get("test_examples_read_by_preflight") == 0,
        "Training preflight read test examples",
    )
    _require(
        preflight_package.get("test_jsonl_present_at_preflight") is False,
        "Training preflight observed test.jsonl",
    )
    manifest_path = package_dir / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    _require(
        preflight_package.get("manifest_sha256") == manifest_hash,
        "Package manifest differs from the training preflight binding",
    )
    _require(package_manifest.get("canonical_r1") is True, "Package is not canonical r1")
    _require(package_manifest.get("source_split") == "train", "Package source split is not train")
    _require(package_manifest.get("heldout_targets_count") == 0, "Package contains held-out targets")
    _require(package_manifest.get("test_examples_read") == 0, "Package builder read test examples")
    _require(
        package_manifest.get("outputs", {}).get("test")
        == {"enabled": False, "present": False},
        "Package does not declare test disabled and absent",
    )
    _require(
        not os.path.lexists(package_dir / "test.jsonl"),
        "Locked package test.jsonl must be absent",
    )

    provenance_output = package_manifest.get("outputs", {}).get("train_provenance")
    _require(isinstance(provenance_output, dict), "Package lacks train provenance output")
    _require(
        provenance_output.get("path") == provenance_path.name,
        "Package train provenance path mismatch",
    )
    provenance_hash = sha256_file(provenance_path)
    _require(
        provenance_output.get("sha256") == provenance_hash,
        "Train provenance hash differs from package manifest",
    )
    preflight_output = preflight_package.get("outputs", {}).get("train_provenance", {})
    _require(
        preflight_output.get("sha256") == provenance_hash,
        "Train provenance hash differs from training preflight",
    )
    train_output = package_manifest.get("outputs", {}).get("train")
    _require(isinstance(train_output, dict), "Package lacks train output")
    train_path = package_dir / train_output.get("path", "")
    train_hash = sha256_file(train_path)
    _require(train_output.get("sha256") == train_hash, "Train hash differs from package manifest")
    _require(
        preflight_package.get("outputs", {}).get("train", {}).get("sha256") == train_hash,
        "Train hash differs from training preflight",
    )
    return {
        "package_manifest_path": str(manifest_path),
        "package_manifest_sha256": manifest_hash,
        "train_path": str(train_path),
        "train_sha256": train_hash,
        "train_record_count": train_output.get("record_count"),
        "train_provenance_path": str(provenance_path),
        "train_provenance_sha256": provenance_hash,
        "train_provenance_record_count": provenance_output.get("record_count"),
    }


def _validate_eval_report(
    report,
    sweep_entry,
    *,
    dataset_manifest_path,
    dataset_manifest_sha256,
    lexicon_manifest,
    valid_targets,
    repo_root=None,
):
    config = report.get("config")
    _require(isinstance(config, dict), "Evaluation report lacks config")
    _require(config.get("split") == "valid", "Conditioning audit accepts validation only")
    _require(config.get("prompt_mode") == "raw-history", "Evaluation is not raw-history")
    _require(config.get("limit") is None, "Evaluation report is not a full split")
    _require(config.get("max_turns") == 6, "Evaluation max_turns differs from r1 protocol")
    _require(
        config.get("decode")
        == {
            "temp": 0.0,
            "max_new_tokens": 8,
            "sampler": "greedy",
            "output_postprocess": "strip_outer_whitespace_only",
        },
        "Evaluation decode protocol differs from raw r1 promotion protocol",
    )
    _require(report.get("lexicon_manifest") == lexicon_manifest, "Evaluation lexicon mismatch")
    manifest_record = report.get("dataset_manifest")
    _require(
        isinstance(manifest_record, dict) and manifest_record.get("manifest_verified") is True,
        "Evaluation dataset manifest was not verified",
    )
    recorded_manifest_path = Path(manifest_record.get("path", ""))
    if not recorded_manifest_path.is_absolute():
        recorded_manifest_path = Path(repo_root or Path.cwd()) / recorded_manifest_path
    _require(
        recorded_manifest_path.resolve() == dataset_manifest_path,
        "Evaluation dataset manifest path mismatch",
    )
    _require(
        manifest_record.get("sha256") == dataset_manifest_sha256,
        "Evaluation dataset manifest hash mismatch",
    )
    targets = report.get("targets")
    _require(isinstance(targets, dict), "Evaluation report lacks target identity")
    valid_hash = sha256_targets(valid_targets)
    _require(targets.get("is_full_split_evaluated") is True, "Evaluation is not full split")
    _require(targets.get("evaluated_count") == len(valid_targets), "Validation count mismatch")
    _require(
        targets.get("evaluated_subset_targets_sha256") == valid_hash,
        "Validation target hash mismatch",
    )
    _require(sweep_entry.get("targets_evaluated") == len(valid_targets), "Sweep count mismatch")
    _require(sweep_entry.get("target_subset_sha256") == valid_hash, "Sweep target hash mismatch")
    _require(sweep_entry.get("is_full_split_evaluated") is True, "Sweep entry is not full split")
    _require(sweep_entry.get("dataset_manifest_verified") is True, "Sweep manifest is unverified")
    metrics = report.get("metrics") or {}
    for report_key, sweep_key in (
        ("solved", "solved"),
        ("unsolved", "unsolved"),
        ("solve_rate", "solve_rate"),
    ):
        _require(
            metrics.get(report_key) == sweep_entry.get(sweep_key),
            f"Sweep/evaluation {report_key} mismatch",
        )
    _require(
        (report.get("timing") or {}).get("total_attempts")
        == sweep_entry.get("total_attempts"),
        "Sweep/evaluation attempt count mismatch",
    )
    adapter_hashes = {
        record.get("sha256")
        for record in (
            report.get("model_identity", {})
            .get("adapter_identity", {})
            .get("weight_files", [])
        )
    }
    _require(
        adapter_hashes
        == {sweep_entry.get("adapter_hashes", {}).get("adapters_safetensors_sha256")},
        "Sweep/evaluation adapter identity mismatch",
    )


def _compact_bucket(bucket, *, include_top=False):
    compact = {
        key: bucket[key]
        for key in (
            "attempts",
            "unique_states",
            "seen_state_occurrences",
            "seen_state_occurrence_rate",
            "seen_unique_states",
            "seen_unique_state_rate",
            "teacher_matches_on_seen",
            "teacher_agreement_rate_on_seen",
            "invalid_attempts",
            "repeated_valid_attempts",
            "repeated_output_attempts",
        )
    }
    diversity = bucket["action_diversity_on_seen"]
    compact["action_diversity_on_seen"] = {
        key: diversity[key]
        for key in (
            "unique_model_outputs",
            "unique_teacher_actions",
            "model_to_teacher_unique_ratio",
        )
    }
    if include_top:
        compact["action_diversity_on_seen"]["top_model_outputs"] = diversity[
            "top_model_outputs"
        ][:5]
        compact["action_diversity_on_seen"]["top_teacher_actions"] = diversity[
            "top_teacher_actions"
        ][:5]
    return compact


def _compact_checkpoint(step, report_path, report_sha256, audit):
    by_attempt = {
        key: _compact_bucket(value, include_top=(key == "1"))
        for key, value in audit["by_attempt_index"].items()
    }
    by_depth = {
        key: _compact_bucket(value) for key, value in audit["by_history_depth"].items()
    }
    first_by_depth = {
        key: _compact_bucket(value, include_top=(key == "1"))
        for key, value in audit["first_occurrence_by_history_depth"].items()
    }
    return {
        "step": step,
        "evaluation_report_path": str(report_path),
        "evaluation_report_sha256": report_sha256,
        "games": audit["games"],
        "solved": audit["solved"],
        "status_counts": audit["status_counts"],
        "all_attempts": _compact_bucket(audit["all_attempts"]),
        "nonroot_attempts": _compact_bucket(audit["nonroot_attempts"]),
        "first_post_opener_state": first_by_depth.get("1"),
        "by_attempt_index": by_attempt,
        "by_history_depth": by_depth,
        "first_occurrence_by_history_depth": first_by_depth,
        "equal_states_share_recorded_prompt_hash": audit[
            "equal_states_share_recorded_prompt_hash"
        ],
        "seen_state_mismatch_examples": audit["seen_state_mismatch_examples"]
        if step == 1200
        else [],
    }


def build_report(
    *,
    repo_root,
    preflight_path,
    package_dir,
    sweep_path,
    solutions_path,
    guesses_path,
    dataset_manifest_path,
):
    repo_root = Path(repo_root).resolve()
    preflight_path = Path(preflight_path).resolve()
    package_dir = Path(package_dir).resolve()
    sweep_path = Path(sweep_path).resolve()
    solutions_path = Path(solutions_path).resolve()
    guesses_path = Path(guesses_path).resolve()
    dataset_manifest_path = Path(dataset_manifest_path).resolve()

    preflight = _load_json(preflight_path, "r1 preflight report")
    package_manifest_path = package_dir / "manifest.json"
    package_manifest = _load_json(package_manifest_path, "r1 package manifest")
    provenance_name = package_manifest.get("outputs", {}).get("train_provenance", {}).get(
        "path", "train_provenance.jsonl"
    )
    provenance_path = package_dir / provenance_name
    package_binding = _bind_package(
        preflight, package_manifest, package_dir, provenance_path
    )
    provenance_records = _load_jsonl(provenance_path, "r1 train provenance")
    _require(
        len(provenance_records) == package_binding["train_provenance_record_count"],
        "Train provenance row count differs from package manifest",
    )
    teacher_index, training_signal = build_teacher_index(provenance_records)

    lexicon = Lexicon.from_files(solutions_path, guesses_path)
    split_provenance = reconstruct_and_validate_train_targets(dataset_manifest_path, lexicon)
    _require(
        package_manifest.get("dataset_manifest_input", {}).get("sha256")
        == split_provenance["manifest_sha256"],
        "r1 package and frozen dataset manifest differ",
    )
    train_path = Path(package_binding["train_path"])
    train_records = _load_jsonl(train_path, "r1 train rows")
    _require(
        len(train_records) == package_binding["train_record_count"],
        "Train row count differs from package manifest",
    )
    training_signal["package_row_verification"] = validate_training_package_rows(
        train_records,
        provenance_records,
        lexicon=lexicon,
        train_targets=split_provenance["train_targets"],
    )
    valid_targets = split_provenance["valid_targets"]

    sweep = _load_json(sweep_path, "r1 validation sweep")
    _require(sweep.get("split") == "valid", "Sweep is not validation-only")
    _require(
        sweep.get("test_split_status")
        == "locked; not accessed or evaluated at any point in this sweep",
        "Sweep does not certify the test lock",
    )
    _require(
        sweep.get("target_subset_sha256") == sha256_targets(valid_targets),
        "Sweep validation target hash mismatch",
    )
    entries = sweep.get("checkpoints")
    _require(isinstance(entries, list), "Sweep checkpoints must be a list")
    by_step = {}
    for entry in entries:
        _require(isinstance(entry, dict), "Sweep checkpoint is not an object")
        step = entry.get("step")
        _require(step not in by_step, f"Duplicate sweep step {step!r}")
        by_step[step] = entry
    _require(sorted(by_step) == EXPECTED_STEPS, "Sweep must contain steps 100 through 1200")

    checkpoints = []
    prompt_hash_by_state = {}
    for step in EXPECTED_STEPS:
        entry = by_step[step]
        report_path = _resolve_repo_path(repo_root, entry.get("report_path", ""))
        try:
            report_path.relative_to((repo_root / "reports").resolve())
        except ValueError as exc:
            raise ConditioningAuditError(
                f"Evaluation report is outside tracked reports/: {report_path}"
            ) from exc
        report = _load_json(report_path, f"step {step} evaluation report")
        _validate_eval_report(
            report,
            entry,
            dataset_manifest_path=dataset_manifest_path,
            dataset_manifest_sha256=split_provenance["manifest_sha256"],
            lexicon_manifest=lexicon.manifest(),
            valid_targets=valid_targets,
            repo_root=repo_root,
        )
        audit = audit_checkpoint_trace(
            report,
            teacher_index,
            allowed_guesses=lexicon.allowed_guesses,
            valid_targets=valid_targets,
            prompt_hash_by_state=prompt_hash_by_state,
            expected_max_attempts=report["config"]["max_turns"],
        )
        checkpoints.append(
            _compact_checkpoint(
                step,
                _portable_path(report_path, repo_root),
                sha256_file(report_path),
                audit,
            )
        )

    checkpoint_by_step = {entry["step"]: entry for entry in checkpoints}
    decisive = {}
    for step in (400, 1200):
        checkpoint = checkpoint_by_step[step]
        decisive[f"step_{step}"] = {
            "solved": checkpoint["solved"],
            "first_post_opener_state": checkpoint["first_post_opener_state"],
            "nonroot_attempts": checkpoint["nonroot_attempts"],
        }

    package_binding = {
        key: _portable_path(value, repo_root) if key.endswith("_path") else value
        for key, value in package_binding.items()
    }

    return {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "scope": {
            "training_split": "train",
            "evaluation_split": "valid",
            "test_jsonl_opened": False,
            "model_loaded": False,
            "generation_performed": False,
        },
        "inputs": {
            "preflight_report": {
                "path": _portable_path(preflight_path, repo_root),
                "sha256": sha256_file(preflight_path),
            },
            "validation_sweep": {
                "path": _portable_path(sweep_path, repo_root),
                "sha256": sha256_file(sweep_path),
            },
            "dataset_manifest": {
                "path": _portable_path(dataset_manifest_path, repo_root),
                "sha256": split_provenance["manifest_sha256"],
            },
            "solutions": {
                "path": _portable_path(solutions_path, repo_root),
                "sha256": sha256_file(solutions_path),
            },
            "guesses": {
                "path": _portable_path(guesses_path, repo_root),
                "sha256": sha256_file(guesses_path),
            },
            **package_binding,
        },
        "training_signal": training_signal,
        "unique_reconstructed_prompt_hash_bindings": len(prompt_hash_by_state),
        "checkpoints": checkpoints,
        "decisive_evidence": decisive,
        "conclusion": (
            "r1 failure is not explained by closed-loop state novelty alone: post-opener "
            "validation states are overwhelmingly present in training, while exact teacher "
            "agreement remains low. The r1 package is also dominated by singleton-candidate "
            "states, so r2 must explicitly rebalance early/nonterminal signal and verify "
            "history conditioning before expensive training."
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Audit r1 state coverage and conditioning")
    parser.add_argument("--preflight-report", required=True)
    parser.add_argument("--package-dir", required=True)
    parser.add_argument("--sweep-report", required=True)
    parser.add_argument("--solutions", required=True)
    parser.add_argument("--guesses", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    try:
        report = build_report(
            repo_root=repo_root,
            preflight_path=_resolve_repo_path(repo_root, args.preflight_report),
            package_dir=_resolve_repo_path(repo_root, args.package_dir),
            sweep_path=_resolve_repo_path(repo_root, args.sweep_report),
            solutions_path=_resolve_repo_path(repo_root, args.solutions),
            guesses_path=_resolve_repo_path(repo_root, args.guesses),
            dataset_manifest_path=_resolve_repo_path(repo_root, args.dataset_manifest),
        )
        output_path = _resolve_repo_path(repo_root, args.output)
        _atomic_write_json(output_path, report)
    except (ConditioningAuditError, ValueError, OSError) as exc:
        print(f"AUDIT FAILED: {exc}", file=sys.stderr)
        return 2

    skew = report["training_signal"]["skew"]
    print(
        "Training skew: "
        f"singleton={skew['candidate_count_eq_1_rows']}/{report['training_signal']['rows']} "
        f"early(turn<=1)={skew['turn_le_1_rows']}/{report['training_signal']['rows']}"
    )
    for step in (400, 1200):
        evidence = report["decisive_evidence"][f"step_{step}"][
            "first_post_opener_state"
        ]
        print(
            f"Step {step} post-opener: seen={evidence['seen_state_occurrences']}/"
            f"{evidence['attempts']} teacher_match={evidence['teacher_matches_on_seen']}/"
            f"{evidence['seen_state_occurrences']}"
        )
    print(f"Report written to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
