#!/usr/bin/env python3
"""Fail-closed launch preflight for the canonical r1 MLX-LM run.

This intentionally uses MLX-LM's own tokenizer and dataset loader, while
loading tokenizer assets only (not the 350M model weights).  It proves that
the packaged train/validation rows will not be truncated, that prompt masking
leaves real supervised tokens, and that the locked test split cannot be read
by MLX-LM's eager local-dataset loader.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.data import sha256_file
from wordle_lm.identity import gather_code_identity, gather_model_identity


EXPECTED_MLX_LM_VERSION = "0.31.1"
EXPECTED_MLX_VERSION = "0.31.1"
EXPECTED_CONFIG_SHA256 = "ee0957f04a4599c2b142819d90c0a75cd8b73d12ea85048993b783ece1174df7"
EXPECTED_BASE_WEIGHT_SHA256 = "f17b51362f7aa11a8dffafa6f44c625d5d695b2f76122eed11525104810ae809"
EXPECTED_R0_ADAPTER_WEIGHT_SHA256 = "f4c9ec38e00692cff7bb81568f43d9a9d5fb634e511049ef51090adf093981ce"
SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_CONFIG_PATH = SCRIPT_REPO_ROOT / "configs" / "lfm2_350m_qlora_r1_dagger.yaml"
CANONICAL_CONFIG = {
    "model": "LiquidAI/LFM2.5-350M-MLX-4bit",
    "train": True,
    "test": False,
    "fine_tune_type": "lora",
    "optimizer": "adamw",
    "data": "artifacts/datasets/classic_sft_r1_dagger",
    "adapter_path": "artifacts/adapters/lfm2_350m_qlora_r1_dagger",
    "resume_adapter_file": None,
    "num_layers": -1,
    "lora_parameters": {"rank": 16, "dropout": 0.05, "scale": 16},
    "optimizer_config": {"adamw": {"weight_decay": 0.01, "bias_correction": True}},
    "mask_prompt": True,
    "max_seq_length": 256,
    "seed": 42,
    "batch_size": 8,
    "grad_accumulation_steps": 1,
    "iters": 1200,
    "learning_rate": 5.0e-5,
    "lr_schedule": None,
    "steps_per_report": 10,
    "steps_per_eval": 100,
    "val_batches": 25,
    "save_every": 100,
    "grad_checkpoint": False,
    "report_to": None,
    "project_name": "wordle-lm-r1-dagger",
}


class PreflightError(ValueError):
    """Raised when a launch invariant is not satisfied."""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate the canonical fresh-base r1 MLX-LM launch"
    )
    parser.add_argument("--config", required=True, help="r1 MLX-LM YAML config")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Pinned local MLX model snapshot (never a floating Hugging Face id)",
    )
    parser.add_argument("--output", required=True, help="JSON evidence report")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Immediately exec MLX-LM after the gate passes and is reverified",
    )
    return parser.parse_args()


def _require(condition, message):
    if not condition:
        raise PreflightError(message)


def _load_json_object(path, label):
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise PreflightError(f"{label} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise PreflightError(f"{label} is not valid JSON: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    return value


def _yaml_config(path):
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - exercised only without training extra
        raise PreflightError(
            "PyYAML is required for the training preflight; install the training extra"
        ) from exc

    try:
        value = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        raise PreflightError(f"Training config not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise PreflightError(f"Training config is not valid YAML: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"Training config must be a mapping: {path}")
    return value


def validate_config(config):
    missing = sorted(set(CANONICAL_CONFIG) - set(config))
    extra = sorted(set(config) - set(CANONICAL_CONFIG))
    _require(not missing, f"Canonical config keys are missing: {missing}")
    _require(not extra, f"Unexpected canonical config keys: {extra}")
    for key, expected in CANONICAL_CONFIG.items():
        _require(
            config[key] == expected,
            f"Config {key!r} must be {expected!r}, got {config[key]!r}",
        )
    return config


def _resolve_repo_path(repo_root, raw_path):
    path = Path(raw_path)
    return path if path.is_absolute() else repo_root / path


def validate_runtime_context(config_path, output_path, repo_root):
    _require(repo_root == SCRIPT_REPO_ROOT, "Preflight repo root differs from executed script root")
    _require(Path.cwd().resolve() == repo_root, "Launch must run from the repository root")
    _require(
        config_path == CANONICAL_CONFIG_PATH,
        f"Canonical config path must be {CANONICAL_CONFIG_PATH}, got {config_path}",
    )
    _require(
        sha256_file(config_path) == EXPECTED_CONFIG_SHA256,
        "Canonical r1 config bytes differ from the hard-pinned experiment config",
    )
    reports_root = (repo_root / "reports").resolve()
    try:
        output_path.relative_to(reports_root)
    except ValueError as exc:
        raise PreflightError(f"Evidence output must be inside {reports_root}: {output_path}") from exc
    _require(output_path.suffix == ".json", "Evidence output must be a .json file")
    _require(
        not os.path.lexists(output_path),
        f"Evidence output already exists or is a dangling symlink: {output_path}",
    )


def validate_launch_paths(config, repo_root, model_path):
    data_dir = _resolve_repo_path(repo_root, config["data"])
    adapter_dir = _resolve_repo_path(repo_root, config["adapter_path"])

    _require(data_dir.is_dir(), f"Local dataset directory not found: {data_dir}")
    for split in ("train", "valid"):
        path = data_dir / f"{split}.jsonl"
        _require(path.is_file(), f"Required {split} split not found: {path}")
        _require(path.stat().st_size > 0, f"Required {split} split is empty: {path}")

    # pathlib.Path.exists() is false for dangling symlinks.  lexists catches
    # both those and empty files before MLX-LM eagerly opens the test split.
    test_path = data_dir / "test.jsonl"
    _require(
        not os.path.lexists(test_path),
        f"Locked test split must be absent before MLX-LM dataset loading: {test_path}",
    )
    _require(
        not os.path.lexists(adapter_dir),
        f"Fresh r1 adapter output already exists or is a dangling symlink: {adapter_dir}",
    )
    _require(model_path.is_dir(), f"Pinned model path must be a local directory: {model_path}")

    return data_dir, adapter_dir


def _load_nonblank_jsonl(path):
    records = []
    with path.open("r") as handle:
        for line_number, line in enumerate(handle, 1):
            _require(line.strip(), f"Blank JSONL line at {path}:{line_number}")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PreflightError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            _require(isinstance(value, dict), f"JSONL row must be an object at {path}:{line_number}")
            records.append(value)
    return records


def _safe_package_output(data_dir, output_record, expected_name):
    _require(isinstance(output_record, dict), f"Manifest output {expected_name!r} is missing")
    _require(
        output_record.get("path") == expected_name,
        f"Manifest output path must be {expected_name!r}, got {output_record.get('path')!r}",
    )
    path = data_dir / expected_name
    _require(path.is_file(), f"Manifest-bound package file not found: {path}")
    actual_hash = sha256_file(path)
    _require(
        actual_hash == output_record.get("sha256"),
        f"Package file hash mismatch for {path}: expected {output_record.get('sha256')}, got {actual_hash}",
    )
    records = _load_nonblank_jsonl(path)
    actual_count = len(records)
    _require(
        actual_count == output_record.get("record_count"),
        f"Package row count mismatch for {path}: expected {output_record.get('record_count')}, got {actual_count}",
    )
    return (
        {
            "path": expected_name,
            "record_count": actual_count,
            "sha256": actual_hash,
        },
        records,
    )


def _verify_source_binding(repo_root, manifest, verified_outputs):
    dataset_input = manifest.get("dataset_manifest_input")
    _require(isinstance(dataset_input, dict), "Package lacks source dataset manifest identity")
    source_manifest_path = _resolve_repo_path(repo_root, dataset_input.get("path", ""))
    _require(source_manifest_path.is_file(), f"Source dataset manifest not found: {source_manifest_path}")
    _require(
        sha256_file(source_manifest_path) == dataset_input.get("sha256"),
        "Source dataset manifest hash differs from the package binding",
    )
    source_manifest = _load_json_object(source_manifest_path, "source dataset manifest")

    frozen_valid = manifest.get("frozen_validation_source")
    _require(isinstance(frozen_valid, dict), "Package lacks frozen validation identity")
    source_valid_path = _resolve_repo_path(repo_root, frozen_valid.get("path", ""))
    _require(source_valid_path.is_file(), f"Frozen validation source not found: {source_valid_path}")
    source_valid_hash = sha256_file(source_valid_path)
    _require(
        source_valid_hash == frozen_valid.get("sha256"),
        "Frozen validation source hash differs from the package binding",
    )
    _require(
        source_valid_hash == verified_outputs["valid"]["sha256"],
        "Packaged validation is not byte-identical to the frozen source",
    )

    valid_split = source_manifest.get("splits", {}).get("valid")
    _require(isinstance(valid_split, dict), "Source dataset manifest lacks splits.valid")
    _require(
        valid_split.get("file_sha256") == source_valid_hash,
        "Source dataset manifest validation file hash mismatch",
    )
    _require(
        valid_split.get("example_count") == verified_outputs["valid"]["record_count"],
        "Source dataset manifest validation row count mismatch",
    )


def _require_clean_producer_identity(label, identity):
    _require(isinstance(identity, dict), f"Package lacks {label} code identity")
    _require(identity.get("repository") is True, f"{label} was not run from a Git repository")
    _require(identity.get("dirty") is False, f"{label} was run from a dirty worktree")
    _require(
        isinstance(identity.get("commit"), str) and identity["commit"],
        f"{label} commit identity is missing",
    )


def _canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate_train_provenance(train_records, provenance_records):
    _require(
        len(train_records) == len(provenance_records) == 8192,
        "Canonical train/provenance files must each contain exactly 8192 rows",
    )
    state_counts = Counter()
    source_counts = Counter()
    root_state_counts = Counter()
    for index, (train_record, provenance) in enumerate(
        zip(train_records, provenance_records, strict=True)
    ):
        expected_hash = _canonical_json_sha256(train_record)
        _require(
            provenance.get("chat_record_sha256") == expected_hash,
            f"train/provenance row binding mismatch at index {index}",
        )
        state_hash = provenance.get("state_hash")
        _require(isinstance(state_hash, str) and state_hash, f"Missing state_hash at row {index}")
        source_pool = provenance.get("source_pool")
        _require(source_pool in {"expert", "dagger"}, f"Invalid source_pool at row {index}")
        turn = provenance.get("turn")
        _require(isinstance(turn, int) and turn >= 0, f"Invalid turn at row {index}")
        state_counts[state_hash] += 1
        source_counts[source_pool] += 1
        if turn == 0:
            root_state_counts[state_hash] += 1

    _require(source_counts == {"expert": 4096, "dagger": 4096}, "Canonical source quotas differ")
    _require(
        sum(root_state_counts.values()) == 32 and len(root_state_counts) == 1,
        "Canonical package must contain exactly 32 copies of one root state",
    )
    nonroot_counts = {
        state_hash: count
        for state_hash, count in state_counts.items()
        if state_hash not in root_state_counts
    }
    _require(
        nonroot_counts and max(nonroot_counts.values()) <= 4,
        "Canonical non-root state repetition cap of four was exceeded",
    )


def validate_package(data_dir, repo_root):
    manifest_path = data_dir / "manifest.json"
    manifest = _load_json_object(manifest_path, "r1 package manifest")

    _require(manifest.get("package_schema_version") == 1, "Unsupported r1 package schema")
    _require(manifest.get("state_schema_version") == 2, "Unsupported r1 state schema")
    _require(
        manifest.get("sampling_algorithm_version") == "balanced-repeat-tickets-v1",
        "Unsupported r1 sampling algorithm",
    )
    _require(manifest.get("canonical_r1") is True, "Dataset package is not canonical r1")
    _require(manifest.get("source_split") == "train", "Dataset source_split must be train")
    _require(manifest.get("heldout_targets_count") == 0, "Held-out targets entered r1 packaging")
    _require(manifest.get("test_examples_read") == 0, "r1 builder read test examples")

    outputs = manifest.get("outputs")
    _require(isinstance(outputs, dict), "Dataset manifest outputs must be an object")
    test_output = outputs.get("test")
    _require(
        test_output == {"enabled": False, "present": False},
        f"Dataset manifest must declare test disabled and absent, got {test_output!r}",
    )

    train_output, train_records = _safe_package_output(
        data_dir, outputs.get("train"), "train.jsonl"
    )
    provenance_output, provenance_records = _safe_package_output(
        data_dir, outputs.get("train_provenance"), "train_provenance.jsonl"
    )
    valid_output, _ = _safe_package_output(data_dir, outputs.get("valid"), "valid.jsonl")
    verified_outputs = {
        "train": train_output,
        "train_provenance": provenance_output,
        "valid": valid_output,
    }
    _require(
        verified_outputs["train"]["record_count"]
        == verified_outputs["train_provenance"]["record_count"],
        "train.jsonl and train_provenance.jsonl are not line-aligned",
    )
    _require(
        outputs["valid"].get("byte_identical_to_parent") is True,
        "Validation output is not certified byte-identical to the frozen parent",
    )
    sampling = manifest.get("sampling")
    _require(isinstance(sampling, dict), "Package sampling manifest is missing")
    _require(sampling.get("total_size") == 8192, "Canonical sample size must be 8192")
    _require(
        sampling.get("pool_quotas") == {"expert": 4096, "dagger": 4096},
        "Canonical pool quotas must be exactly 4096 expert / 4096 DAgger",
    )
    _require(sampling.get("max_state_repeats") == 4, "Canonical non-root cap must be four")
    _require(sampling.get("max_root_total") == 32, "Canonical root count must be 32")
    requested = sampling.get("dagger_sampling", {}).get("requested")
    _require(
        requested
        == {
            "invalid_rescue": 1024,
            "repeat_rescue": 1024,
            "novel_legal_disagreement": 1229,
            "agreement_or_other": 819,
        },
        "Canonical requested DAgger strata differ",
    )
    realized = sampling.get("dagger_sampling", {}).get("allocated_after_redistribution")
    _require(
        isinstance(realized, dict) and sum(realized.values()) == 4096,
        "Realized DAgger strata must sum to 4096",
    )
    _validate_train_provenance(train_records, provenance_records)
    _verify_source_binding(repo_root, manifest, verified_outputs)
    _require_clean_producer_identity(
        "collection", manifest.get("dagger_inputs", {}).get("collection_code_identity")
    )
    _require_clean_producer_identity("builder", manifest.get("builder_code_identity"))

    return manifest, {
        "manifest_path": "manifest.json",
        "manifest_sha256": sha256_file(manifest_path),
        "outputs": verified_outputs,
    }


def _identity_file_map(records):
    _require(isinstance(records, list) and records, "Identity file list is empty")
    result = {}
    for record in records:
        _require(isinstance(record, dict), "Identity file record must be an object")
        key = record.get("filename")
        _require(isinstance(key, str) and key, "Identity filename is missing")
        result[key] = {
            "size_bytes": record.get("size_bytes"),
            "sha256": record.get("sha256"),
        }
    return result


def validate_model_identity(model_path, package_manifest):
    identity = gather_model_identity(model_path)
    _require(
        identity.get("mlx_lm_version") == EXPECTED_MLX_LM_VERSION,
        f"mlx-lm must be exactly {EXPECTED_MLX_LM_VERSION}, got {identity.get('mlx_lm_version')!r}",
    )
    _require(
        identity.get("mlx_version") == EXPECTED_MLX_VERSION,
        f"mlx must be exactly {EXPECTED_MLX_VERSION}, got {identity.get('mlx_version')!r}",
    )

    expected = package_manifest.get("dagger_inputs", {}).get("collection_model_identity")
    _require(isinstance(expected, dict), "Package lacks collection model identity")
    current_weight_hashes = {
        record["sha256"] for record in identity.get("weights_files", [])
    }
    collection_weight_hashes = {
        record.get("sha256") for record in expected.get("weights_files", [])
    }
    _require(
        current_weight_hashes == {EXPECTED_BASE_WEIGHT_SHA256},
        "Training base is not the hard-pinned canonical LFM2.5-350M snapshot",
    )
    _require(
        collection_weight_hashes == {EXPECTED_BASE_WEIGHT_SHA256},
        "r1 collection did not use the hard-pinned canonical base",
    )
    collection_adapter = package_manifest.get("dagger_inputs", {}).get(
        "collection_adapter_identity"
    )
    _require(isinstance(collection_adapter, dict), "Package lacks collection adapter identity")
    collection_adapter_hashes = {
        record.get("sha256") for record in collection_adapter.get("weight_files", [])
    }
    _require(
        collection_adapter_hashes == {EXPECTED_R0_ADAPTER_WEIGHT_SHA256},
        "r1 collection did not use the hard-pinned r0 step-600 adapter",
    )
    cli_args = package_manifest.get("cli_args")
    _require(isinstance(cli_args, dict), "Package lacks builder CLI provenance")
    _require(
        cli_args.get("expected_base_weight_sha256") == EXPECTED_BASE_WEIGHT_SHA256,
        "Builder base-weight pin differs from the canonical hard pin",
    )
    _require(
        cli_args.get("expected_adapter_weight_sha256")
        == EXPECTED_R0_ADAPTER_WEIGHT_SHA256,
        "Builder adapter-weight pin differs from the canonical hard pin",
    )
    _require(
        cli_args.get("allow_noncanonical") is False
        and cli_args.get("allow_nonmodel_collection") is False,
        "Testing-only builder escape hatches were enabled",
    )
    _require(
        identity.get("config_sha256") == expected.get("config_sha256"),
        "Training base config hash differs from the model used for r1 collection",
    )
    _require(
        _identity_file_map(identity.get("weights_files"))
        == _identity_file_map(expected.get("weights_files")),
        "Training base weight identity differs from the model used for r1 collection",
    )
    _require(
        _identity_file_map(identity.get("tokenizer_assets"))
        == _identity_file_map(expected.get("tokenizer_assets")),
        "Training tokenizer assets differ from the model used for r1 collection",
    )
    _require(
        expected.get("mlx_lm_version") == EXPECTED_MLX_LM_VERSION
        and expected.get("mlx_version") == EXPECTED_MLX_VERSION,
        "Collection MLX/MLX-LM versions differ from the canonical runtime",
    )
    return identity


def _stats(values):
    ordered = sorted(values)
    count = len(ordered)
    p95 = statistics.quantiles(ordered, n=20)[18] if count >= 20 else ordered[-1]
    return {
        "min": ordered[0],
        "mean": statistics.mean(ordered),
        "p50": statistics.median(ordered),
        "p95": p95,
        "max": ordered[-1],
    }


def inspect_tokenized_split(name, dataset, tokenizer, max_seq_length, batch_size):
    _require(len(dataset) >= batch_size, f"{name} has fewer rows than batch_size={batch_size}")
    _require(dataset.__class__.__name__ == "ChatDataset", f"{name} did not load as MLX ChatDataset")
    _require(getattr(dataset, "mask_prompt", False) is True, f"{name} prompt masking is disabled")

    lengths = []
    offsets = []
    supervised = []
    over_limit = []
    empty_targets = []
    prefix_mismatches = []
    token_stream = hashlib.sha256()

    for index in range(len(dataset)):
        record = dataset[index]
        _require(set(record) == {"messages"}, f"{name}[{index}] must contain only messages")
        messages = record.get(dataset.chat_key)
        _require(isinstance(messages, list) and messages, f"{name}[{index}] has invalid messages")
        _require(
            [message.get("role") for message in messages] == ["system", "user", "assistant"],
            f"{name}[{index}] must have exact system/user/assistant roles",
        )
        _require(
            all(
                isinstance(message, dict)
                and isinstance(message.get("role"), str)
                and isinstance(message.get("content"), str)
                for message in messages
            ),
            f"{name}[{index}] contains a non-string role/content",
        )
        _require(
            re.fullmatch(r"[a-z]{5}", messages[-1]["content"]) is not None,
            f"{name}[{index}] assistant target must be one lowercase five-letter word",
        )

        tokens, offset = dataset.process(record)
        token_count = len(tokens)
        _require(
            isinstance(offset, int) and not isinstance(offset, bool) and 0 < offset <= token_count,
            f"{name}[{index}] has invalid prompt offset {offset!r} for {token_count} tokens",
        )
        capped_count = min(token_count, max_seq_length)
        supervised_count = capped_count - offset
        prompt_tokens = tokenizer.apply_chat_template(
            messages[:-1],
            tools=record.get("tools"),
            add_generation_prompt=True,
            return_dict=False,
        )

        if token_count > max_seq_length:
            over_limit.append(index)
        if supervised_count <= 0:
            empty_targets.append(index)
        if list(tokens[:offset]) != list(prompt_tokens):
            prefix_mismatches.append(index)

        token_payload = json.dumps(
            {"index": index, "offset": offset, "tokens": [int(token) for token in tokens]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        token_stream.update(token_payload)
        token_stream.update(b"\n")

        lengths.append(token_count)
        offsets.append(offset)
        supervised.append(supervised_count)

    _require(
        not over_limit,
        f"{name} has {len(over_limit)} rows over max_seq_length={max_seq_length}; first indices {over_limit[:8]}",
    )
    _require(
        not empty_targets,
        f"{name} has {len(empty_targets)} rows with no supervised tokens after capping; first indices {empty_targets[:8]}",
    )
    _require(
        not prefix_mismatches,
        f"{name} has {len(prefix_mismatches)} prompt/full token prefix mismatches; first indices {prefix_mismatches[:8]}",
    )

    return {
        "record_count": len(dataset),
        "full_sequence_tokens": _stats(lengths),
        "prompt_offset_tokens": _stats(offsets),
        "supervised_tokens_after_cap": _stats(supervised),
        "over_max_seq_length_count": len(over_limit),
        "nonpositive_supervised_count": len(empty_targets),
        "prompt_prefix_mismatch_count": len(prefix_mismatches),
        "processed_tokens_offsets_sha256": token_stream.hexdigest(),
    }


def _load_exact_mlx_data(config, data_dir, model_path):
    try:
        from mlx_lm.tuner.datasets import load_dataset
        from mlx_lm.utils import load_config, load_tokenizer
    except ImportError as exc:  # pragma: no cover - exercised only without training extra
        raise PreflightError(
            f"mlx-lm=={EXPECTED_MLX_LM_VERSION} is required; install the training extra"
        ) from exc

    model_config = load_config(model_path)
    tokenizer = load_tokenizer(
        str(model_path),
        {"trust_remote_code": True},
        eos_token_ids=model_config.get("eos_token_id"),
    )
    runtime_config = dict(config)
    runtime_config["data"] = str(data_dir)
    train, valid, test = load_dataset(SimpleNamespace(**runtime_config), tokenizer)
    _require(len(test) == 0, "MLX-LM unexpectedly loaded test examples")
    return tokenizer, train, valid


def _dependency_versions():
    versions = {}
    for distribution in ("mlx", "mlx-lm", "transformers", "tokenizers"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _atomic_write_json(output_path, report):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=output_path.parent, prefix=f".{output_path.name}.", delete=False
        ) as handle:
            temp_name = handle.name
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, output_path)
    finally:
        if temp_name and os.path.lexists(temp_name):
            os.unlink(temp_name)


def _require_only_report_dirty(repo_root, output_path):
    relative_output = output_path.relative_to(repo_root).as_posix()
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    _require(result.returncode == 0, "Unable to recheck Git worktree state")
    lines = [line for line in result.stdout.splitlines() if line]
    _require(
        lines == [f"?? {relative_output}"],
        f"Worktree changed after attestation; expected only evidence report, got {lines}",
    )


def _reverify_launch_inputs(config_path, config, model_path, repo_root, output_path):
    _require(sha256_file(config_path) == EXPECTED_CONFIG_SHA256, "Config changed after preflight")
    data_dir, adapter_dir = validate_launch_paths(config, repo_root, model_path)
    _require(
        not output_path.is_relative_to(data_dir)
        and not output_path.is_relative_to(adapter_dir)
        and not output_path.is_relative_to(model_path),
        "Evidence report overlaps a protected input/output tree",
    )
    package_manifest, _ = validate_package(data_dir, repo_root)
    validate_model_identity(model_path, package_manifest)
    _require_only_report_dirty(repo_root, output_path)


def run_preflight(config_path, model_path, output_path, repo_root, launch_requested=False):
    validate_runtime_context(config_path, output_path, repo_root)
    config = validate_config(_yaml_config(config_path))
    data_dir, adapter_dir = validate_launch_paths(config, repo_root, model_path)
    package_manifest, package_identity = validate_package(data_dir, repo_root)
    model_identity = validate_model_identity(model_path, package_manifest)

    code_identity = gather_code_identity(repo_root)
    _require(code_identity.get("repository") is True, f"Not a Git repository: {repo_root}")
    _require(code_identity.get("dirty") is False, "Repository must be clean before training preflight")

    tokenizer, train, valid = _load_exact_mlx_data(config, data_dir, model_path)
    split_reports = {
        "train": inspect_tokenized_split(
            "train", train, tokenizer, config["max_seq_length"], config["batch_size"]
        ),
        "valid": inspect_tokenized_split(
            "valid", valid, tokenizer, config["max_seq_length"], config["batch_size"]
        ),
    }

    report = {
        "status": "pending_post_write_reverification",
        "preflight_schema_version": 1,
        "launch_requested": launch_requested,
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "effective_model_path": str(model_path),
            "data": config["data"],
            "adapter_path": config["adapter_path"],
            "adapter_path_absent": not os.path.lexists(adapter_dir),
            "train": config["train"],
            "test": config["test"],
            "mask_prompt": config["mask_prompt"],
            "resume_adapter_file": config["resume_adapter_file"],
            "max_seq_length": config["max_seq_length"],
            "batch_size": config["batch_size"],
            "iters": config.get("iters"),
            "steps_per_eval": config.get("steps_per_eval"),
            "save_every": config.get("save_every"),
            "resolved_data_path": str(data_dir.resolve()),
            "resolved_adapter_path": str(adapter_dir.resolve()),
            "launch_cwd": str(repo_root),
        },
        "code_identity": code_identity,
        "dependency_versions": _dependency_versions(),
        "model_identity": model_identity,
        "dataset_package": {
            **package_identity,
            "canonical_r1": package_manifest["canonical_r1"],
            "source_split": package_manifest["source_split"],
            "heldout_targets_count": package_manifest["heldout_targets_count"],
            "test_examples_read_by_builder": package_manifest["test_examples_read"],
            "test_jsonl_present_at_preflight": False,
            "test_examples_read_by_preflight": 0,
            "pool_quotas": package_manifest.get("sampling", {}).get("pool_quotas"),
            "dagger_requested": package_manifest.get("sampling", {})
            .get("dagger_sampling", {})
            .get("requested"),
            "dagger_realized": package_manifest.get("sampling", {})
            .get("dagger_sampling", {})
            .get("allocated_after_redistribution"),
            "collection_code_identity": package_manifest.get("dagger_inputs", {}).get(
                "collection_code_identity"
            ),
            "builder_code_identity": package_manifest.get("builder_code_identity"),
        },
        "tokenization": {
            "implementation": "mlx_lm.tuner.datasets.ChatDataset.process",
            "mlx_lm_version": EXPECTED_MLX_LM_VERSION,
            "splits": split_reports,
        },
    }

    _atomic_write_json(output_path, report)
    _reverify_launch_inputs(config_path, config, model_path, repo_root, output_path)
    report["status"] = "passed"
    _atomic_write_json(output_path, report)
    return report


def main():
    args = parse_args()
    repo_root = SCRIPT_REPO_ROOT
    config_path = _resolve_repo_path(repo_root, args.config).resolve()
    model_path = Path(args.model_path).resolve()
    output_path = _resolve_repo_path(repo_root, args.output).resolve()
    try:
        report = run_preflight(
            config_path, model_path, output_path, repo_root, launch_requested=args.launch
        )
    except (PreflightError, ValueError, OSError) as exc:
        print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
        return 2

    for split, stats in report["tokenization"]["splits"].items():
        print(
            f"[{split}] records={stats['record_count']} "
            f"tokens(min/p50/p95/max)="
            f"{stats['full_sequence_tokens']['min']}/"
            f"{stats['full_sequence_tokens']['p50']}/"
            f"{stats['full_sequence_tokens']['p95']}/"
            f"{stats['full_sequence_tokens']['max']} "
            f"supervised(min/p50/max)="
            f"{stats['supervised_tokens_after_cap']['min']}/"
            f"{stats['supervised_tokens_after_cap']['p50']}/"
            f"{stats['supervised_tokens_after_cap']['max']}"
        )
    print("PREFLIGHT PASSED: test absent, adapter output absent, no truncation or empty targets")
    print(f"Report written to: {output_path}")
    if args.launch:
        command = [
            sys.executable,
            "-m",
            "mlx_lm.lora",
            "-c",
            str(config_path),
            "--model",
            str(model_path),
        ]
        print(f"Launching: {' '.join(command)}", flush=True)
        os.execv(sys.executable, command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
