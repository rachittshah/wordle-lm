#!/usr/bin/env python3
"""Build the exact, train-only r1 MLX-LM dataset package.

The package contains an 8,192-record mixed ``train.jsonl`` by default, a
byte-identical verified copy of the frozen validation file, aligned training
provenance, and a manifest. It never reads or packages ``test.jsonl``.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.data import (
    STATE_SCHEMA_VERSION,
    generate_expert_trajectories,
    sha256_file,
    sha256_targets,
    system_prompt_sha256,
)
from wordle_lm.expert import ExpertPolicy
from wordle_lm.identity import gather_code_identity, gather_feedback_matrix_identity
from wordle_lm.lexicon import Lexicon
from wordle_lm.mixing import (
    candidate_count_bin,
    dedupe_expert_states,
    dagger_stratum,
    materialize_mixture,
)
from wordle_lm.patterns import load_or_build_matrix
from wordle_lm.prompts import SYSTEM_PROMPT
from wordle_lm.rollouts import (
    REPEAT_POLICY_RESCUE,
    atomic_write_json,
    atomic_write_jsonl,
    load_target_list,
    validate_dagger_states_against_manifest,
    validate_train_targets,
)


PACKAGE_SCHEMA_VERSION = 1
SAMPLING_ALGORITHM_VERSION = "balanced-repeat-tickets-v1"
CANONICAL_TOTAL_SIZE = 8192
CANONICAL_DAGGER_FRACTION = 0.50
CANONICAL_MAX_STATE_REPEATS = 4
CANONICAL_MAX_ROOT_TOTAL = 32
EXPECTED_R0_BASE_WEIGHT_SHA256 = "f17b51362f7aa11a8dffafa6f44c625d5d695b2f76122eed11525104810ae809"
EXPECTED_R0_ADAPTER_WEIGHT_SHA256 = "f4c9ec38e00692cff7bb81568f43d9a9d5fb634e511049ef51090adf093981ce"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build an exact-size, train-only r1 MLX-LM dataset package"
    )
    parser.add_argument("--solutions", required=True)
    parser.add_argument("--guesses", required=True)
    parser.add_argument(
        "--dataset-manifest",
        required=True,
        help="Pinned classic_sft_v1 manifest; sole source of split identity",
    )
    parser.add_argument(
        "--train-targets-file",
        default=None,
        help="Optional equality check; must exactly match reconstructed train targets",
    )
    parser.add_argument(
        "--valid-jsonl",
        default=None,
        help="Frozen validation JSONL (defaults to valid.jsonl beside dataset manifest)",
    )
    parser.add_argument(
        "--matrix-cache",
        required=True,
        help="Pinned feedback-matrix metadata JSON used by the expert",
    )
    parser.add_argument("--endgame-threshold", type=int, default=15)
    parser.add_argument("--dagger-states", required=True)
    parser.add_argument("--dagger-manifest", required=True)
    parser.add_argument("--total-size", type=int, default=8192)
    parser.add_argument("--dagger-fraction", type=float, default=0.50)
    parser.add_argument("--max-state-repeats", type=int, default=4)
    parser.add_argument("--max-root-total", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--expected-base-weight-sha256",
        default=EXPECTED_R0_BASE_WEIGHT_SHA256,
        help="Required base-weight identity for the canonical r1 collection",
    )
    parser.add_argument(
        "--expected-adapter-weight-sha256",
        default=EXPECTED_R0_ADAPTER_WEIGHT_SHA256,
        help="Required r0 collection-adapter identity for canonical r1",
    )
    parser.add_argument(
        "--allow-nonmodel-collection",
        action="store_true",
        help="Testing only: permit fixed-word/expert-mirror collection artifacts",
    )
    parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help="Testing only: permit non-8192 quotas/caps; manifest is marked noncanonical",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def load_jsonl(path):
    records = []
    with open(path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank JSONL line in {path}:{line_number}")
            records.append(json.loads(line))
    return records


def validate_dagger_manifest(manifest, expected_targets_sha256):
    if manifest.get("source_split") != "train":
        raise ValueError("DAgger manifest source_split must be 'train'")
    if manifest.get("heldout_targets_count") != 0:
        raise ValueError("DAgger manifest heldout_targets_count must be zero")
    targets = manifest.get("targets") or {}
    if targets.get("sha256") != expected_targets_sha256:
        raise ValueError("DAgger manifest target hash does not match the train split")


def _validate_collection_identity(manifest, args):
    kind = (manifest.get("student_identity") or {}).get("kind")
    if kind != "model":
        if not args.allow_nonmodel_collection:
            raise ValueError(
                "canonical r1 packaging requires a model-student DAgger collection"
            )
        return False

    model_identity = manifest.get("model_identity") or {}
    adapter_identity = model_identity.get("adapter_identity") or {}
    base_hashes = {
        record.get("sha256") for record in model_identity.get("weights_files", [])
    }
    adapter_hashes = {
        record.get("sha256") for record in adapter_identity.get("weight_files", [])
    }
    if args.expected_base_weight_sha256 not in base_hashes:
        raise ValueError("collection base-model weight hash is not the pinned r1 base")
    if args.expected_adapter_weight_sha256 not in adapter_hashes:
        raise ValueError("collection adapter weight hash is not the pinned r0 step-600 adapter")
    if not model_identity.get("config_sha256") or not model_identity.get("tokenizer_assets"):
        raise ValueError("collection model identity is not a complete local snapshot identity")
    if not adapter_identity.get("adapter_config_sha256"):
        raise ValueError("collection adapter identity is incomplete")
    return True


def _validate_collection_dataset_binding(manifest, dataset_provenance):
    collection_dataset = manifest.get("dataset_manifest") or {}
    if collection_dataset.get("sha256") != dataset_provenance["manifest_sha256"]:
        raise ValueError("collection and builder dataset-manifest hashes differ")
    expected_hashes = {
        name: sha256_targets(dataset_provenance[f"{name}_targets"])
        for name in ("train", "valid", "test")
    }
    if collection_dataset.get("reconstructed_split_hashes") != expected_hashes:
        raise ValueError("collection reconstructed split hashes differ from builder")
    expected_counts = {
        name: len(dataset_provenance[f"{name}_targets"])
        for name in ("train", "valid", "test")
    }
    if collection_dataset.get("reconstructed_split_counts") != expected_counts:
        raise ValueError("collection reconstructed split counts differ from builder")
    if collection_dataset.get("intersections") != dataset_provenance["intersections"]:
        raise ValueError("collection split intersections differ from builder")


def _assert_matrix_identity_compatible(collection_identity, current_identity):
    if collection_identity is None:
        return
    compared_fields = (
        "schema_version",
        "lexicon_hash",
        "matrix_content_sha256",
        "shape",
        "dtype",
    )
    mismatches = {
        field: (collection_identity.get(field), current_identity.get(field))
        for field in compared_fields
        if collection_identity.get(field) != current_identity.get(field)
    }
    if mismatches:
        raise ValueError(f"feedback-matrix identity mismatch: {mismatches}")


def _to_chat_record(prompt, completion):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
    }


def _canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate_chat_record(record, lexicon):
    if set(record) != {"messages"}:
        raise ValueError("training chat record must contain only 'messages'")
    messages = record["messages"]
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("training chat roles must be system,user,assistant")
    if any(set(message) != {"role", "content"} for message in messages):
        raise ValueError("chat messages must contain exactly role and content")
    if any(not isinstance(message["content"], str) for message in messages):
        raise ValueError("every chat message content must be a string")
    if messages[0]["content"] != SYSTEM_PROMPT:
        raise ValueError("training record SYSTEM_PROMPT mismatch")
    if messages[2]["content"] not in lexicon.allowed_guesses:
        raise ValueError("training completion is not a legal Wordle guess")


def _distribution(records, field):
    return dict(sorted(Counter(str(record[field]) for record in records).items()))


def _write_package(
    output_dir,
    train_records,
    provenance_records,
    valid_bytes,
    manifest,
):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            f"output directory already exists; refusing to overwrite: {output_dir}"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        atomic_write_jsonl(train_records, temp_dir / "train.jsonl")
        atomic_write_jsonl(provenance_records, temp_dir / "train_provenance.jsonl")
        (temp_dir / "valid.jsonl").write_bytes(valid_bytes)

        manifest["outputs"] = {
            "train": {
                "path": "train.jsonl",
                "record_count": len(train_records),
                "sha256": sha256_file(temp_dir / "train.jsonl"),
            },
            "train_provenance": {
                "path": "train_provenance.jsonl",
                "record_count": len(provenance_records),
                "sha256": sha256_file(temp_dir / "train_provenance.jsonl"),
                "line_aligned_with_train": len(train_records) == len(provenance_records),
                "alignment_binding": "per-row canonical chat_record_sha256",
            },
            "valid": {
                "path": "valid.jsonl",
                "record_count": sum(1 for line in valid_bytes.splitlines() if line.strip()),
                "sha256": sha256_file(temp_dir / "valid.jsonl"),
                "byte_identical_to_parent": True,
            },
            "test": {
                "present": False,
                "enabled": False,
            },
        }
        atomic_write_json(manifest, temp_dir / "manifest.json")
        if (temp_dir / "test.jsonl").exists():
            raise AssertionError("test.jsonl must never be present in an r1 package")
        os.replace(temp_dir, output_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main(argv=None):
    args = parse_args(argv)
    canonical_shape = (
        args.total_size == CANONICAL_TOTAL_SIZE
        and args.dagger_fraction == CANONICAL_DAGGER_FRACTION
        and args.max_state_repeats == CANONICAL_MAX_STATE_REPEATS
        and args.max_root_total == CANONICAL_MAX_ROOT_TOTAL
    )
    if not canonical_shape and not args.allow_noncanonical:
        raise ValueError(
            "noncanonical r1 quotas/caps require --allow-noncanonical and are testing-only"
        )
    lexicon = Lexicon.from_files(args.solutions, args.guesses)
    supplied_targets = (
        load_target_list(args.train_targets_file) if args.train_targets_file else None
    )
    targets, dataset_provenance = validate_train_targets(
        "train",
        args.dataset_manifest,
        lexicon,
        targets_file_targets=supplied_targets,
    )
    train_target_hash = sha256_targets(targets)
    train_target_set = set(targets)

    dagger_manifest_path = Path(args.dagger_manifest)
    dagger_manifest = json.loads(dagger_manifest_path.read_text())
    validate_dagger_manifest(dagger_manifest, train_target_hash)
    model_collection = _validate_collection_identity(dagger_manifest, args)
    _validate_collection_dataset_binding(dagger_manifest, dataset_provenance)
    if sha256_file(args.dagger_states) != dagger_manifest.get("output_jsonl_sha256"):
        raise ValueError("DAgger states file hash does not match its collection manifest")
    dagger_examples = load_jsonl(args.dagger_states)
    if len(dagger_examples) != dagger_manifest.get("unique_training_examples"):
        raise ValueError("DAgger state count does not match its collection manifest")
    collection_repeat_policy = validate_dagger_states_against_manifest(
        dagger_examples, dagger_manifest, lexicon
    )
    if collection_repeat_policy != REPEAT_POLICY_RESCUE:
        raise ValueError(
            "canonical r1 builder requires repeat_policy='rescue'; execute-mode "
            "collections require the versioned r2 package builder"
        )
    episode_union = set()
    root_records = []
    for record in dagger_examples:
        episodes = set(record.get("episodes") or [])
        if not episodes or not episodes <= train_target_set:
            raise ValueError(
                f"DAgger state {record.get('state_hash')!r} has non-train episode linkage"
            )
        episode_union.update(episodes)
        if record.get("turn") == 0:
            root_records.append(record)
    if episode_union != train_target_set:
        raise ValueError("DAgger episode linkage does not cover the full reconstructed train split")
    if len(root_records) != 1 or set(root_records[0].get("episodes") or []) != train_target_set:
        raise ValueError("DAgger collection must contain one root linked to every train target")
    if dagger_manifest.get("episode_count") != len(targets):
        raise ValueError("DAgger manifest episode_count does not equal full train target count")

    matrix, _ = load_or_build_matrix(lexicon, args.matrix_cache)
    matrix_identity = gather_feedback_matrix_identity(matrix, args.matrix_cache, lexicon)
    _assert_matrix_identity_compatible(
        dagger_manifest.get("feedback_matrix_identity"), matrix_identity
    )
    expert_policy = ExpertPolicy(
        lexicon,
        feedback_matrix=matrix,
        endgame_threshold=args.endgame_threshold,
    )
    expert_examples = generate_expert_trajectories(
        lexicon, policy=expert_policy, targets=targets
    )
    expert_pool = dedupe_expert_states(expert_examples)

    mixture, sampling_manifest = materialize_mixture(
        expert_pool,
        dagger_examples,
        total_size=args.total_size,
        dagger_fraction=args.dagger_fraction,
        seed=args.seed,
        max_state_repeats=args.max_state_repeats,
        max_root_total=args.max_root_total,
    )

    train_records = []
    provenance_records = []
    for item in mixture:
        source_record = item["record"]
        chat_record = _to_chat_record(
            source_record["raw_prompt"], source_record["teacher_action"]
        )
        _validate_chat_record(chat_record, lexicon)
        train_records.append(chat_record)
        provenance_records.append({
            "sample_instance_id": item["sample_instance_id"],
            "sample_repeat_index": item["sample_repeat_index"],
            "source_pool": item["source_pool"],
            "selection_stratum": (
                dagger_stratum(source_record) if item["source_pool"] == "dagger" else "expert"
            ),
            "candidate_count_bin": candidate_count_bin(source_record["candidate_count"]),
            "chat_record_sha256": _canonical_json_sha256(chat_record),
            **source_record,
        })
    if len(train_records) != args.total_size or len(provenance_records) != args.total_size:
        raise AssertionError("r1 package did not materialize the exact requested train size")

    parent_manifest = dataset_provenance["manifest"]
    valid_path = (
        Path(args.valid_jsonl)
        if args.valid_jsonl
        else Path(args.dataset_manifest).parent / "valid.jsonl"
    )
    valid_bytes = valid_path.read_bytes()
    expected_valid_hash = parent_manifest["splits"]["valid"]["file_sha256"]
    actual_valid_hash = sha256_file(valid_path)
    if actual_valid_hash != expected_valid_hash:
        raise ValueError(
            f"frozen valid.jsonl hash mismatch: {actual_valid_hash} != {expected_valid_hash}"
        )
    valid_records = load_jsonl(valid_path)
    for record in valid_records:
        _validate_chat_record(record, lexicon)
    expected_valid_count = parent_manifest["splits"]["valid"]["example_count"]
    if len(valid_records) != expected_valid_count:
        raise ValueError(
            f"frozen valid.jsonl record count mismatch: {len(valid_records)} "
            f"!= {expected_valid_count}"
        )

    state_repetition_counts = Counter(row["state_hash"] for row in provenance_records)
    repetition_histogram = Counter(state_repetition_counts.values())
    manifest = {
        "package_schema_version": PACKAGE_SCHEMA_VERSION,
        "sampling_algorithm_version": SAMPLING_ALGORITHM_VERSION,
        "seed": args.seed,
        "source_split": "train",
        "heldout_targets_count": 0,
        "test_examples_read": 0,
        "canonical_r1": canonical_shape and model_collection,
        "cli_args": vars(args),
        "lexicon_manifest": lexicon.manifest(),
        "train_targets": {"count": len(targets), "sha256": train_target_hash},
        "dataset_manifest_input": {
            "path": dataset_provenance["manifest_path"],
            "sha256": dataset_provenance["manifest_sha256"],
            "split_intersections": dataset_provenance["intersections"],
        },
        "dagger_inputs": {
            "states_path": str(args.dagger_states),
            "states_sha256": sha256_file(args.dagger_states),
            "collection_manifest_path": str(dagger_manifest_path),
            "collection_manifest_sha256": sha256_file(dagger_manifest_path),
            "collection_model_identity": dagger_manifest.get("model_identity"),
            "collection_adapter_identity": (
                (dagger_manifest.get("model_identity") or {}).get("adapter_identity")
            ),
            "collection_code_identity": dagger_manifest.get("code_identity"),
        },
        "feedback_matrix_identity": matrix_identity,
        "builder_code_identity": gather_code_identity(),
        "system_prompt_sha256": system_prompt_sha256(),
        "state_schema_version": STATE_SCHEMA_VERSION,
        "expert": {"endgame_threshold": args.endgame_threshold},
        "sampling_contract": {
            "candidate_count_bins": ["1", "2-4", "5-15", "16-63", "64+"],
            "dagger_stratum_weights": {
                "invalid_rescue": 0.25,
                "repeat_rescue": 0.25,
                "novel_legal_disagreement": 0.30,
                "agreement_or_other": 0.20,
            },
            "redistribution_priority": [
                "repeat_rescue",
                "invalid_rescue",
                "novel_legal_disagreement",
                "agreement_or_other",
            ],
            "root_owner_precedence": ["root", "dagger_nonroot", "expert_nonroot"],
        },
        "sampling": sampling_manifest,
        "final_repetition": {
            "histogram": {str(k): v for k, v in sorted(repetition_histogram.items())},
            "max_state_repeats_observed": max(state_repetition_counts.values()),
            "root_count": sum(1 for row in provenance_records if row["turn"] == 0),
        },
        "final_distributions": {
            "source_pool": _distribution(provenance_records, "source_pool"),
            "selection_stratum": _distribution(provenance_records, "selection_stratum"),
            "turn": _distribution(provenance_records, "turn"),
            "candidate_count_bin": _distribution(
                provenance_records, "candidate_count_bin"
            ),
            "teacher_action": _distribution(provenance_records, "teacher_action"),
        },
        "frozen_validation_source": {
            "path": str(valid_path),
            "sha256": actual_valid_hash,
            "target_count": parent_manifest["splits"]["valid"]["target_count"],
            "example_count": parent_manifest["splits"]["valid"]["example_count"],
            "targets_sha256": parent_manifest["splits"]["valid"]["targets_sha256"],
        },
    }
    _write_package(
        args.output_dir,
        train_records,
        provenance_records,
        valid_bytes,
        manifest,
    )

    print(f"Wrote {len(train_records)} train records to {args.output_dir}")
    print(f"Pool quotas: {sampling_manifest['pool_quotas']}")
    print(
        "DAgger strata: "
        f"{sampling_manifest['dagger_sampling']['allocated_after_redistribution']}"
    )
    print("Test split: absent and unread")
    return 0


if __name__ == "__main__":
    sys.exit(main())
