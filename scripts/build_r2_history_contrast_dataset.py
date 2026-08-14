#!/usr/bin/env python3
"""Build the canonical paired r2 history-contrast training packages.

This is deliberately a pinned, train-only builder.  It accepts named CLI
arguments so the complete invocation is recorded, but canonical execution
rejects path aliases, alternate artifacts, quota changes, dirty builder code,
and every mismatch in the r1/r2 provenance chain before creating output.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import errno
import hashlib
import io
import json
import os
import secrets
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from wordle_lm.conditioning_audit import (  # noqa: E402
    build_teacher_index,
    validate_training_package_rows,
)
from wordle_lm.data import (  # noqa: E402
    STATE_SCHEMA_VERSION,
    sha256_targets,
    system_prompt_sha256,
)
from wordle_lm.expert import ExpertPolicy  # noqa: E402
from wordle_lm.history_contrast import (  # noqa: E402
    CANONICAL_PAIR_COUNT,
    CANONICAL_PAIR_MAX_REPEATS,
    CANONICAL_PAIR_POOL_OCCURRENCES,
    CANONICAL_PAIR_POOL_UNIQUE,
    CANONICAL_PAIR_TICKET_CAPACITY,
    CANONICAL_SEED,
    CANONICAL_SELECTED_UNIQUE_PAIRS,
    CANONICAL_SHARED_CAPS,
    CANONICAL_SHARED_QUOTAS,
    CANONICAL_SHARED_ROWS,
    CANONICAL_SHARED_UNIQUE_POOL,
    CANONICAL_TOTAL_ROWS,
    dedupe_replay_states,
    distribution_report,
    materialize_aligned_arms,
    reconcile_collection,
    sample_pair_tickets,
    sample_shared_replay,
    validate_exact_teacher_actions,
)
from wordle_lm.identity import gather_code_identity  # noqa: E402
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.game import validate_word  # noqa: E402
from wordle_lm.patterns import (  # noqa: E402
    HAS_NUMPY,
    SCHEMA_VERSION as MATRIX_SCHEMA_VERSION,
    FeedbackMatrix,
)
from wordle_lm.rollouts import (  # noqa: E402
    REPEAT_POLICY_EXECUTE,
    validate_dagger_states_against_manifest,
)
from wordle_lm.split import make_stable_split  # noqa: E402


SCRIPT_REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_SCHEMA_VERSION = 1
ARM_PACKAGE_SCHEMA_VERSION = 1
SAMPLING_ALGORITHM_VERSION = "paired-observed-repeat-tickets-v1"
CANONICAL_MAX_TURNS = 6
CANONICAL_ENDGAME_THRESHOLD = 15
CANONICAL_VALID_ROWS = 1206

CANONICAL_PATHS = {
    "solutions": "data/classic/solutions.txt",
    "guesses": "data/classic/allowed_guesses.txt",
    "dataset_manifest": "data/classic_sft_v1/manifest.json",
    "valid_jsonl": "data/classic_sft_v1/valid.jsonl",
    "matrix_cache": "cache/classic_patterns.json",
    "r2_states": "artifacts/dagger/r2/states.jsonl",
    "r2_episodes": "artifacts/dagger/r2/episodes.jsonl",
    "r2_manifest": "artifacts/dagger/r2/manifest.json",
    "r1_package": "artifacts/datasets/classic_sft_r1_dagger",
    "output_dir": "artifacts/datasets/classic_sft_r2_history_ablation",
}

EXPECTED_FILE_SHA256 = {
    "data/classic/solutions.txt": "f40e47975cf360ff9febe7d49c8e285054d8fa3fb9644cea575922060951d6ee",
    "data/classic/allowed_guesses.txt": "feacc549249b5dcb43e2799fbbcda14ebc33d55904fb15d043779104e60c1579",
    "data/classic_sft_v1/manifest.json": "9f063035ff71d8d6d212b43130fd589ecdf3e323d8de22599704c406e10e3f59",
    "data/classic_sft_v1/valid.jsonl": "1e6c61e5fd69025fdd8e5a01b963dd2a1b7ce947609b211a352a81f45bcfd055",
    "cache/classic_patterns.json": "5fca008c222f9199dfa7027944940c844aa9f2af7087f2a74efdea06bdfe5900",
    "cache/classic_patterns.npy": "e9e4d12b3d3eb4fdf1fe65cdf2e9c2cc38f4ff8f1a61a4966f647de9c5328d69",
    "artifacts/dagger/r2/states.jsonl": "f8924c98bcc88630353d9e36c8cbc678303a21bf006b29dda5baaa330c4f27d5",
    "artifacts/dagger/r2/episodes.jsonl": "89402769cdfe8757f9e40d58e19a4f52702ddb74752901bafa3976553d7fcfe3",
    "artifacts/dagger/r2/manifest.json": "cf35239fc985191207a756f3780201c843fd11361c10443921ab00db10abf11e",
    "artifacts/datasets/classic_sft_r1_dagger/manifest.json": "9aaf549a23e94d9378f4e5fbe0d54440058b053bda39cadfaa5603d92906e5f1",
    "artifacts/datasets/classic_sft_r1_dagger/train.jsonl": "8e8a9ffe83b71320bf7746c36d419a9bc96c055fa6ddda119a193c72a56229d0",
    "artifacts/datasets/classic_sft_r1_dagger/train_provenance.jsonl": "152d1244a66d4883e9f2ebe75e4c78914ad501ca684af4c5745201fc4cf3282a",
    "artifacts/datasets/classic_sft_r1_dagger/valid.jsonl": "1e6c61e5fd69025fdd8e5a01b963dd2a1b7ce947609b211a352a81f45bcfd055",
}

EXPECTED_TRAIN_TARGET_SHA256 = "9126c0b32f850daa0141508c1ae80f9c852f2fdaecbc0c6be766ba74fb7927bc"
EXPECTED_VALID_TARGET_SHA256 = "9bb9dc423c0336f2e48bec07d1d6400538b4e2c5f0aa19b3de446e0dfef25376"
EXPECTED_R2_COLLECTION_COMMIT = "aa9cd1ea75ede21e7e4f3ef5a6ff144c961c7e93"
EXPECTED_BASE_WEIGHT_SHA256 = "f17b51362f7aa11a8dffafa6f44c625d5d695b2f76122eed11525104810ae809"
EXPECTED_ADAPTER_WEIGHT_SHA256 = "3282738319eb8ac219763c2f23b2396d59d98a56cfcd7c945ac37aad167dd8fa"
EXPECTED_ADAPTER_CONFIG_SHA256 = "75702087f8e3137ad7a6b78758447a32aa2bbf7558dff559982950de8ea3e7cf"
EXPECTED_MODEL_CONFIG_SHA256 = "9a8d76fffac255e7aeba7f154fd493e5b42c55b8bf150cc3478484adec6a98ed"


class HistoryContrastBuildError(ValueError):
    """Raised when the canonical builder cannot prove its input contract."""


def _require(condition, message):
    if not condition:
        raise HistoryContrastBuildError(message)


@dataclass(frozen=True)
class PinnedFileSnapshot:
    """Immutable bytes and opened-file identity for one canonical input."""

    relative_path: str
    data: bytes
    sha256: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class PublicationGuard:
    """Identity-bound fresh destination captured before package staging."""

    repo_root: Path
    relative_output: str
    output_path: Path
    parent_relative: str
    parent_device: int
    parent_inode: int


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the canonical paired r2 history-contrast packages"
    )
    for name, default in CANONICAL_PATHS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", default=default)
    parser.add_argument("--seed", type=int, default=CANONICAL_SEED)
    parser.add_argument("--rows-per-arm", type=int, default=CANONICAL_TOTAL_ROWS)
    parser.add_argument("--shared-rows", type=int, default=CANONICAL_SHARED_ROWS)
    parser.add_argument("--pair-count", type=int, default=CANONICAL_PAIR_COUNT)
    parser.add_argument(
        "--max-pair-repeats", type=int, default=CANONICAL_PAIR_MAX_REPEATS
    )
    parser.add_argument("--max-turns", type=int, default=CANONICAL_MAX_TURNS)
    parser.add_argument(
        "--endgame-threshold", type=int, default=CANONICAL_ENDGAME_THRESHOLD
    )
    return parser.parse_args(argv)


def validate_canonical_args(args):
    for name, expected in CANONICAL_PATHS.items():
        actual = getattr(args, name)
        _require(
            actual == expected,
            f"Canonical {name} must be the exact path {expected!r}; got {actual!r}",
        )
    exact_numbers = {
        "seed": CANONICAL_SEED,
        "rows_per_arm": CANONICAL_TOTAL_ROWS,
        "shared_rows": CANONICAL_SHARED_ROWS,
        "pair_count": CANONICAL_PAIR_COUNT,
        "max_pair_repeats": CANONICAL_PAIR_MAX_REPEATS,
        "max_turns": CANONICAL_MAX_TURNS,
        "endgame_threshold": CANONICAL_ENDGAME_THRESHOLD,
    }
    for name, expected in exact_numbers.items():
        actual = getattr(args, name)
        _require(actual == expected, f"Canonical {name} must equal {expected}; got {actual!r}")


def _relative_parts(relative_path):
    raw_path = os.fspath(relative_path)
    _require(isinstance(raw_path, str) and raw_path, "Canonical path must be a string")
    path = Path(raw_path)
    _require(not path.is_absolute(), f"Canonical path must be relative: {relative_path!r}")
    _require(
        raw_path == path.as_posix(),
        f"Canonical path uses a normalized alias: {relative_path!r}",
    )
    _require(
        path.parts and all(part not in {"", ".", ".."} for part in path.parts),
        f"Canonical path contains an aliasing component: {relative_path!r}",
    )
    return path.parts


def _secure_existing_path(repo_root, relative_path, *, kind):
    """Resolve an in-repository path while rejecting every symlink component."""

    repo_root = Path(repo_root).resolve(strict=True)
    current = repo_root
    for part in _relative_parts(relative_path):
        current = current / part
        _require(os.path.lexists(current), f"Required input does not exist: {relative_path}")
        _require(not current.is_symlink(), f"Symlinked input component is forbidden: {current}")
    resolved = current.resolve(strict=True)
    try:
        resolved.relative_to(repo_root)
    except ValueError as exc:
        raise HistoryContrastBuildError(
            f"Input escapes repository root: {relative_path!r}"
        ) from exc
    if kind == "file":
        _require(resolved.is_file(), f"Required input is not a regular file: {relative_path}")
    elif kind == "directory":
        _require(resolved.is_dir(), f"Required input is not a directory: {relative_path}")
    else:
        raise AssertionError(f"Unsupported secure-path kind {kind!r}")
    return resolved


def _open_relative_fd(repo_root, relative_path, *, kind):
    """Open through O_NOFOLLOW directory fds so pathname swaps cannot redirect us."""

    repo_root = Path(repo_root).resolve(strict=True)
    parts = _relative_parts(relative_path)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    root_fd = os.open(repo_root, directory_flags)
    current_fd = root_fd
    try:
        for index, part in enumerate(parts):
            final = index == len(parts) - 1
            flags = (
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                if final and kind == "file"
                else directory_flags
            )
            next_fd = os.open(part, flags, dir_fd=current_fd)
            if current_fd != root_fd:
                os.close(current_fd)
            current_fd = next_fd
        opened = os.fstat(current_fd)
        if kind == "file":
            _require(
                stat.S_ISREG(opened.st_mode),
                f"Required input is not a regular file: {relative_path}",
            )
        elif kind == "directory":
            _require(
                stat.S_ISDIR(opened.st_mode),
                f"Required input is not a directory: {relative_path}",
            )
        else:
            raise AssertionError(f"Unsupported secure-path kind {kind!r}")
        result_fd = current_fd
        current_fd = None
        return result_fd
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Secure open failed for {relative_path!r}: {exc}"
        ) from exc
    finally:
        if current_fd is not None and current_fd != root_fd:
            os.close(current_fd)
        os.close(root_fd)


def _read_pinned_snapshot(repo_root, relative_path, expected_sha256):
    fd = _open_relative_fd(repo_root, relative_path, kind="file")
    try:
        before = os.fstat(fd)
        chunks = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    _require(
        identity_before == identity_after,
        f"Pinned input changed while being snapshotted: {relative_path}",
    )
    data = b"".join(chunks)
    actual_sha256 = hashlib.sha256(data).hexdigest()
    _require(
        actual_sha256 == expected_sha256,
        f"Pinned input hash mismatch for {relative_path}: "
        f"{actual_sha256} != {expected_sha256}",
    )
    return PinnedFileSnapshot(
        relative_path=relative_path,
        data=data,
        sha256=actual_sha256,
        device=before.st_dev,
        inode=before.st_ino,
        size=before.st_size,
        mtime_ns=before.st_mtime_ns,
        ctime_ns=before.st_ctime_ns,
    )


def _directory_entry_exists(directory_fd, name):
    try:
        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Could not inspect directory entry {name!r}: {exc}"
        ) from exc
    return True


def _secure_fresh_output(repo_root, relative_path):
    """Reject pre-existing/dangling outputs and symlinked parent components."""

    repo_root = Path(repo_root).resolve(strict=True)
    parts = _relative_parts(relative_path)
    output_path = repo_root.joinpath(*parts)
    _require(
        not os.path.lexists(output_path),
        f"Output already exists (including dangling symlink): {relative_path}",
    )
    current = repo_root
    for part in parts[:-1]:
        current = current / part
        _require(os.path.lexists(current), f"Output parent is missing: {current}")
        _require(not current.is_symlink(), f"Symlinked output parent is forbidden: {current}")
        _require(current.is_dir(), f"Output parent is not a directory: {current}")
    resolved_parent = output_path.parent.resolve(strict=True)
    try:
        resolved_parent.relative_to(repo_root)
    except ValueError as exc:
        raise HistoryContrastBuildError("Output parent escapes repository root") from exc
    return resolved_parent / output_path.name


def _capture_publication_guard(repo_root, relative_output):
    repo_root = Path(repo_root).resolve(strict=True)
    parts = _relative_parts(relative_output)
    parent_relative = Path(*parts[:-1]).as_posix() if parts[:-1] else ""
    if parent_relative:
        parent_fd = _open_relative_fd(repo_root, parent_relative, kind="directory")
    else:
        parent_fd = os.open(
            repo_root,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
    try:
        parent_stat = os.fstat(parent_fd)
        _require(
            not _directory_entry_exists(parent_fd, parts[-1]),
            f"Output already exists (including dangling symlink): {relative_output}",
        )
    finally:
        os.close(parent_fd)
    return PublicationGuard(
        repo_root=repo_root,
        relative_output=relative_output,
        output_path=repo_root.joinpath(*parts),
        parent_relative=parent_relative,
        parent_device=parent_stat.st_dev,
        parent_inode=parent_stat.st_ino,
    )


def _open_guarded_parent(publication_guard):
    try:
        if publication_guard.parent_relative:
            parent_fd = _open_relative_fd(
                publication_guard.repo_root,
                publication_guard.parent_relative,
                kind="directory",
            )
        else:
            parent_fd = os.open(
                publication_guard.repo_root,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
    except (OSError, HistoryContrastBuildError) as exc:
        raise HistoryContrastBuildError(
            f"Output parent cannot be reopened safely: {exc}"
        ) from exc
    parent_stat = os.fstat(parent_fd)
    if (
        parent_stat.st_dev,
        parent_stat.st_ino,
    ) != (
        publication_guard.parent_device,
        publication_guard.parent_inode,
    ):
        os.close(parent_fd)
        raise HistoryContrastBuildError(
            "Output parent inode changed during package construction"
        )
    return parent_fd


def _atomic_rename_directory_noreplace(parent_fd, source_name, destination_name):
    """Atomically rename within one bound parent, refusing destination replacement."""

    for label, name in (("source", source_name), ("destination", destination_name)):
        _require(
            isinstance(name, str)
            and name
            and name not in {".", ".."}
            and "/" not in name,
            f"Atomic rename {label} must be one directory entry",
        )
    libc = ctypes.CDLL(None, use_errno=True)
    operation = None
    flags = None
    if sys.platform == "darwin" and hasattr(libc, "renameatx_np"):
        operation = libc.renameatx_np
        operation.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        operation.restype = ctypes.c_int
        flags = 0x4  # RENAME_EXCL
    elif hasattr(libc, "renameat2"):
        operation = libc.renameat2
        operation.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        operation.restype = ctypes.c_int
        flags = 0x1  # RENAME_NOREPLACE
    else:
        raise HistoryContrastBuildError(
            "Atomic no-replace directory rename is unavailable; refusing publication"
        )

    result = operation(
        parent_fd,
        os.fsencode(source_name),
        parent_fd,
        os.fsencode(destination_name),
        flags,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise HistoryContrastBuildError(
            f"Publication destination appeared concurrently: {destination_name}"
        )
    raise HistoryContrastBuildError(
        f"Atomic no-replace directory rename failed: "
        f"{os.strerror(error_number)} (errno {error_number})"
    )


def _verify_canonical_paths_and_hashes(repo_root, args):
    """Return immutable, descriptor-read snapshots and an inode-bound output guard."""

    snapshots = {}
    for relative_path, expected_hash in EXPECTED_FILE_SHA256.items():
        snapshots[relative_path] = _read_pinned_snapshot(
            repo_root, relative_path, expected_hash
        )

    r1_fd = _open_relative_fd(repo_root, args.r1_package, kind="directory")
    try:
        _require(
            not _directory_entry_exists(r1_fd, "test.jsonl"),
            "The train-only r1 replay package unexpectedly contains test.jsonl",
        )
    finally:
        os.close(r1_fd)
    publication_guard = _capture_publication_guard(repo_root, args.output_dir)
    source_paths = [
        Path(repo_root).resolve(strict=True) / relative_path
        for relative_path in snapshots
    ]
    source_paths.append(Path(repo_root).resolve(strict=True) / args.r1_package)
    for source in source_paths:
        _require(
            publication_guard.output_path not in source.parents
            and source not in publication_guard.output_path.parents,
            f"Output/source nesting is forbidden: output={publication_guard.output_path}, "
            f"source={source}",
        )
    return MappingProxyType(snapshots), publication_guard


def _snapshot_bytes(snapshot, label):
    _require(
        isinstance(snapshot, PinnedFileSnapshot),
        f"{label} must be loaded from a pinned file snapshot",
    )
    _require(
        len(snapshot.data) == snapshot.size
        and hashlib.sha256(snapshot.data).hexdigest() == snapshot.sha256,
        f"Pinned {label} snapshot identity does not match its immutable bytes",
    )
    return snapshot.data


def _load_json_snapshot(snapshot, label):
    """Parse one JSON object directly from already-pinned immutable bytes."""

    try:
        text = _snapshot_bytes(snapshot, label).decode("utf-8")
        value = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoryContrastBuildError(
            f"Invalid {label} JSON: {snapshot.relative_path}: {exc}"
        ) from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _load_jsonl_snapshot(snapshot, label):
    """Parse JSONL only from a pinned byte snapshot, never a copied pathname."""

    records = []
    try:
        text = _snapshot_bytes(snapshot, label).decode("utf-8")
        for line_number, line in enumerate(io.StringIO(text, newline=None), 1):
            _require(line.strip(), f"Blank line in {label}:{line_number}")
            value = json.loads(line)
            _require(
                isinstance(value, dict),
                f"Non-object row in {label}:{line_number}",
            )
            records.append(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HistoryContrastBuildError(
            f"Invalid {label} JSONL: {snapshot.relative_path}: {exc}"
        ) from exc
    _require(records, f"{label} is empty")
    return records


def _load_word_snapshot(snapshot, label):
    """Return the same deduplicated word set as ``Lexicon.from_files``."""

    try:
        text = _snapshot_bytes(snapshot, label).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HistoryContrastBuildError(
            f"Invalid UTF-8 in {label}: {snapshot.relative_path}: {exc}"
        ) from exc
    words = []
    for line_number, line in enumerate(text.splitlines(), 1):
        word = line.strip()
        if not word:
            continue
        _require(
            word.islower(),
            f"Non-lowercase word in {snapshot.relative_path}:{line_number}: {word}",
        )
        try:
            validate_word(word)
        except ValueError as exc:
            raise HistoryContrastBuildError(
                f"Invalid word in {snapshot.relative_path}:{line_number}: {word}"
            ) from exc
        words.append(word)
    return set(words)


def _lexicon_from_snapshots(solution_snapshot, guess_snapshot):
    """Construct the canonical lexicon solely from immutable snapshot bytes."""

    solutions = _load_word_snapshot(solution_snapshot, "solutions word list")
    guesses = _load_word_snapshot(guess_snapshot, "allowed-guesses word list")
    try:
        return Lexicon(
            solutions=sorted(solutions),
            allowed_guesses=sorted(guesses),
        )
    except ValueError as exc:
        raise HistoryContrastBuildError(f"Invalid pinned lexicon: {exc}") from exc


def _reconstruct_dataset_provenance_snapshot(snapshot, lexicon):
    """Reconstruct the frozen split from a manifest parsed from pinned bytes."""

    manifest = _load_json_snapshot(snapshot, "dataset manifest")
    required_manifest_fields = (
        "seed",
        "train_ratio",
        "val_ratio",
        "lexicon_manifest",
        "splits",
    )
    required_lexicon_fields = (
        "solutions_count",
        "guesses_count",
        "solutions_sha256",
        "guesses_sha256",
        "lexicon_sha256",
    )
    required_split_fields = ("target_count", "targets_sha256")
    missing = [field for field in required_manifest_fields if field not in manifest]
    _require(not missing, f"Dataset manifest missing required fields {missing}")
    manifest_lexicon = manifest["lexicon_manifest"]
    _require(
        isinstance(manifest_lexicon, dict),
        "Dataset manifest lexicon_manifest must be an object",
    )
    missing = [field for field in required_lexicon_fields if field not in manifest_lexicon]
    _require(not missing, f"Dataset manifest lexicon_manifest missing fields {missing}")
    splits = manifest["splits"]
    _require(isinstance(splits, dict), "Dataset manifest splits must be an object")
    for split_name in ("train", "valid", "test"):
        entry = splits.get(split_name)
        _require(
            isinstance(entry, dict),
            f"Dataset manifest missing splits.{split_name}",
        )
        missing = [field for field in required_split_fields if field not in entry]
        _require(
            not missing,
            f"Dataset manifest splits.{split_name} missing fields {missing}",
        )
    _require(isinstance(manifest["seed"], int), "Dataset manifest seed must be an int")
    _require(
        isinstance(manifest["train_ratio"], (int, float)),
        "Dataset manifest train_ratio must be numeric",
    )
    _require(
        isinstance(manifest["val_ratio"], (int, float)),
        "Dataset manifest val_ratio must be numeric",
    )

    actual_lexicon = lexicon.manifest()
    for field in required_lexicon_fields:
        _require(
            manifest_lexicon.get(field) == actual_lexicon.get(field),
            f"Dataset manifest lexicon_manifest.{field} mismatch: "
            f"manifest={manifest_lexicon.get(field)!r} vs "
            f"actual={actual_lexicon.get(field)!r}",
        )

    split = make_stable_split(
        [{"target": target} for target in lexicon.sorted_solutions()],
        seed=manifest["seed"],
        train_ratio=manifest["train_ratio"],
        val_ratio=manifest["val_ratio"],
    )
    reconstructed = {
        "train": sorted(record["target"] for record in split["train"]),
        "valid": sorted(record["target"] for record in split["val"]),
        "test": sorted(record["target"] for record in split["test"]),
    }
    for split_name in ("train", "valid", "test"):
        entry = splits[split_name]
        actual_targets = reconstructed[split_name]
        _require(
            entry["target_count"] == len(actual_targets),
            f"Dataset manifest splits.{split_name}.target_count mismatch",
        )
        _require(
            entry["targets_sha256"] == sha256_targets(actual_targets),
            f"Dataset manifest splits.{split_name}.targets_sha256 mismatch",
        )

    train_set = set(reconstructed["train"])
    valid_set = set(reconstructed["valid"])
    test_set = set(reconstructed["test"])
    intersections = {
        "train_valid": sorted(train_set & valid_set),
        "train_test": sorted(train_set & test_set),
        "valid_test": sorted(valid_set & test_set),
    }
    _require(
        not any(intersections.values()),
        f"Reconstructed splits are not pairwise disjoint: {intersections}",
    )
    return {
        "manifest": manifest,
        "manifest_path": snapshot.relative_path,
        "manifest_sha256": snapshot.sha256,
        "train_targets": reconstructed["train"],
        "valid_targets": reconstructed["valid"],
        "test_targets": reconstructed["test"],
        "intersections": intersections,
    }


def _load_feedback_matrix_snapshots(metadata_snapshot, npy_snapshot, lexicon):
    """Load and identify the canonical NumPy matrix only from pinned bytes."""

    metadata = _load_json_snapshot(metadata_snapshot, "feedback matrix metadata")
    npy_bytes = _snapshot_bytes(npy_snapshot, "feedback matrix array")
    _require(
        metadata.get("schema_version") == MATRIX_SCHEMA_VERSION,
        "Feedback matrix schema_version mismatch",
    )
    _require(
        metadata.get("use_numpy") is True and isinstance(metadata.get("matrix_file"), str),
        "Feedback matrix must be NumPy-backed with a named matrix file",
    )
    _require(HAS_NUMPY, "NumPy is required to load the pinned feedback matrix")
    _require(
        metadata["matrix_file"] == Path(npy_snapshot.relative_path).name,
        "Feedback matrix metadata names a different .npy snapshot",
    )
    expected_guesses = lexicon.sorted_guesses()
    expected_solutions = lexicon.sorted_solutions()
    _require(
        metadata.get("allowed_guesses") == expected_guesses,
        "Loaded allowed_guesses do not match the pinned lexicon",
    )
    _require(
        metadata.get("solutions") == expected_solutions,
        "Loaded solutions do not match the pinned lexicon",
    )
    _require(
        metadata.get("allowed_guesses_sha256")
        == hashlib.sha256(",".join(expected_guesses).encode()).hexdigest(),
        "Feedback matrix allowed_guesses_sha256 mismatch",
    )
    _require(
        metadata.get("solutions_sha256")
        == hashlib.sha256(",".join(expected_solutions).encode()).hexdigest(),
        "Feedback matrix solutions_sha256 mismatch",
    )
    current_lexicon_hash = hashlib.sha256(
        "|".join(
            [
                ",".join(expected_guesses),
                ",".join(expected_solutions),
            ]
        ).encode()
    ).hexdigest()
    _require(
        metadata.get("lexicon_hash") == current_lexicon_hash,
        "Feedback matrix lexicon hash differs from the pinned lexicon",
    )

    import numpy as np

    try:
        matrix_array = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise HistoryContrastBuildError(f"Invalid pinned feedback matrix .npy: {exc}") from exc
    _require(
        isinstance(matrix_array, np.ndarray),
        "Pinned feedback matrix did not decode to one NumPy array",
    )
    expected_shape = (len(expected_guesses), len(expected_solutions))
    _require(
        tuple(matrix_array.shape) == tuple(metadata.get("shape", ())) == expected_shape,
        "Feedback matrix shape mismatch",
    )
    _require(
        str(matrix_array.dtype) == metadata.get("dtype") == "uint8",
        "Feedback matrix dtype mismatch",
    )
    matrix_content_sha256 = hashlib.sha256(
        np.asarray(matrix_array).tobytes()
    ).hexdigest()
    _require(
        metadata.get("matrix_sha256") == matrix_content_sha256,
        "Feedback matrix content hash mismatch",
    )
    npy_raw_sha256 = hashlib.sha256(npy_bytes).hexdigest()
    _require(
        npy_raw_sha256 == npy_snapshot.sha256,
        "Feedback matrix raw .npy snapshot hash mismatch",
    )

    matrix = FeedbackMatrix.__new__(FeedbackMatrix)
    matrix.allowed_guesses = expected_guesses
    matrix.solutions = expected_solutions
    matrix.guess_to_idx = {
        word: index for index, word in enumerate(expected_guesses)
    }
    matrix.sol_to_idx = {
        word: index for index, word in enumerate(expected_solutions)
    }
    matrix.lexicon_hash = current_lexicon_hash
    matrix.use_numpy = True
    matrix.matrix = matrix_array
    matrix._dict = None
    identity = {
        "metadata_path": metadata_snapshot.relative_path,
        "metadata_sha256": metadata_snapshot.sha256,
        "schema_version": metadata["schema_version"],
        "lexicon_hash": metadata["lexicon_hash"],
        "allowed_guesses_sha256": metadata.get("allowed_guesses_sha256"),
        "solutions_sha256": metadata.get("solutions_sha256"),
        "npy_path": npy_snapshot.relative_path,
        "npy_filename": metadata["matrix_file"],
        "npy_raw_sha256": npy_raw_sha256,
        "matrix_content_sha256": matrix_content_sha256,
        "shape": metadata["shape"],
        "dtype": metadata["dtype"],
    }
    return matrix, identity


def _hashes(records):
    return [record.get("sha256") for record in records if isinstance(record, dict)]


def _validate_dataset_binding(collection_manifest, dataset_provenance):
    expected = {
        "path": CANONICAL_PATHS["dataset_manifest"],
        "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["dataset_manifest"]],
        "reconstructed_split_counts": {
            "train": len(dataset_provenance["train_targets"]),
            "valid": len(dataset_provenance["valid_targets"]),
            "test": len(dataset_provenance["test_targets"]),
        },
        "reconstructed_split_hashes": {
            "train": sha256_targets(dataset_provenance["train_targets"]),
            "valid": sha256_targets(dataset_provenance["valid_targets"]),
            "test": sha256_targets(dataset_provenance["test_targets"]),
        },
        "intersections": dataset_provenance["intersections"],
    }
    _require(
        collection_manifest.get("dataset_manifest") == expected,
        "r2 collection dataset binding differs from the reconstructed frozen split",
    )


def validate_r2_manifest(manifest, *, lexicon, dataset_provenance):
    """Validate semantic identities not provided by the raw manifest hash alone."""

    exact_top_level = {
        "manifest_schema_version": 2,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "prompt_mode": "raw-history",
        "repeat_policy": REPEAT_POLICY_EXECUTE,
        "seed": CANONICAL_SEED,
        "source_split": "train",
        "heldout_targets_count": 0,
        "episode_count": 1620,
        "unique_training_examples": 3735,
        "total_expert_labels_emitted": 9447,
        "system_prompt_sha256": system_prompt_sha256(),
        "output_jsonl_sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["r2_states"]],
        "episodes_jsonl_sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["r2_episodes"]],
    }
    for field, expected in exact_top_level.items():
        _require(
            manifest.get(field) == expected,
            f"r2 manifest {field} mismatch: {manifest.get(field)!r} != {expected!r}",
        )
    _require(manifest.get("lexicon_manifest") == lexicon.manifest(), "r2 lexicon mismatch")
    _require(
        manifest.get("targets")
        == {"count": 1620, "sha256": EXPECTED_TRAIN_TARGET_SHA256},
        "r2 target identity mismatch",
    )
    _require(
        manifest.get("decode_config") == {"max_new_tokens": 8, "temp": 0.0},
        "r2 decode config must be exactly temperature 0 and max_new_tokens 8",
    )

    cli_args = manifest.get("cli_args")
    _require(isinstance(cli_args, dict), "r2 manifest lacks CLI provenance")
    expected_cli = {
        "solutions": CANONICAL_PATHS["solutions"],
        "guesses": CANONICAL_PATHS["guesses"],
        "dataset_manifest": CANONICAL_PATHS["dataset_manifest"],
        "matrix_cache": CANONICAL_PATHS["matrix_cache"],
        "output": CANONICAL_PATHS["r2_states"],
        "episodes_output": CANONICAL_PATHS["r2_episodes"],
        "manifest_output": CANONICAL_PATHS["r2_manifest"],
        "adapter_path": "artifacts/checkpoints/lfm2_350m_qlora_r1_step_1200",
        "student": "model",
        "source_split": "train",
        "repeat_policy": REPEAT_POLICY_EXECUTE,
        "seed": CANONICAL_SEED,
        "max_turns": CANONICAL_MAX_TURNS,
        "endgame_threshold": CANONICAL_ENDGAME_THRESHOLD,
        "temp": 0.0,
        "max_new_tokens": 8,
        "fixed_word": None,
        "targets_file": None,
    }
    for field, expected in expected_cli.items():
        _require(
            cli_args.get(field) == expected,
            f"r2 collection CLI {field} mismatch: {cli_args.get(field)!r} != {expected!r}",
        )

    student = manifest.get("student_identity") or {}
    _require(student.get("kind") == "model", "r2 collection is not model-generated")
    _require(
        student.get("provenance") == "structured_generation",
        "r2 collection lacks structured generation provenance",
    )
    _require(
        student.get("adapter_path") == expected_cli["adapter_path"],
        "r2 student adapter path mismatch",
    )
    code_identity = manifest.get("code_identity")
    _require(
        code_identity
        == {"repository": True, "commit": EXPECTED_R2_COLLECTION_COMMIT, "dirty": False},
        "r2 collection code identity is not the pinned clean commit",
    )

    model = manifest.get("model_identity") or {}
    adapter = model.get("adapter_identity") or {}
    _require(model.get("config_sha256") == EXPECTED_MODEL_CONFIG_SHA256, "model config mismatch")
    _require(
        _hashes(model.get("weights_files") or []) == [EXPECTED_BASE_WEIGHT_SHA256],
        "r2 base-weight identity mismatch",
    )
    _require(
        adapter.get("adapter_config_sha256") == EXPECTED_ADAPTER_CONFIG_SHA256,
        "r2 adapter config identity mismatch",
    )
    _require(
        _hashes(adapter.get("weight_files") or []) == [EXPECTED_ADAPTER_WEIGHT_SHA256],
        "r2 step-1200 adapter identity mismatch",
    )
    _require(
        adapter.get("adapter_path") == expected_cli["adapter_path"],
        "r2 model adapter path mismatch",
    )
    _validate_dataset_binding(manifest, dataset_provenance)


def validate_r1_manifest(manifest, *, lexicon, dataset_provenance):
    exact = {
        "package_schema_version": 1,
        "sampling_algorithm_version": "balanced-repeat-tickets-v1",
        "canonical_r1": True,
        "source_split": "train",
        "heldout_targets_count": 0,
        "test_examples_read": 0,
        "seed": CANONICAL_SEED,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "system_prompt_sha256": system_prompt_sha256(),
    }
    for field, expected in exact.items():
        _require(manifest.get(field) == expected, f"r1 package {field} mismatch")
    _require(manifest.get("lexicon_manifest") == lexicon.manifest(), "r1 lexicon mismatch")
    _require(
        manifest.get("train_targets")
        == {"count": 1620, "sha256": EXPECTED_TRAIN_TARGET_SHA256},
        "r1 train-target identity mismatch",
    )
    _require(
        manifest.get("expert") == {"endgame_threshold": CANONICAL_ENDGAME_THRESHOLD},
        "r1 expert configuration mismatch",
    )
    expected_dataset = {
        "path": CANONICAL_PATHS["dataset_manifest"],
        "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["dataset_manifest"]],
        "split_intersections": dataset_provenance["intersections"],
    }
    _require(
        manifest.get("dataset_manifest_input") == expected_dataset,
        "r1 dataset-manifest binding mismatch",
    )
    expected_outputs = {
        "train": {
            "path": "train.jsonl",
            "record_count": 8192,
            "sha256": EXPECTED_FILE_SHA256[
                "artifacts/datasets/classic_sft_r1_dagger/train.jsonl"
            ],
        },
        "train_provenance": {
            "path": "train_provenance.jsonl",
            "record_count": 8192,
            "sha256": EXPECTED_FILE_SHA256[
                "artifacts/datasets/classic_sft_r1_dagger/train_provenance.jsonl"
            ],
            "line_aligned_with_train": True,
            "alignment_binding": "per-row canonical chat_record_sha256",
        },
        "valid": {
            "path": "valid.jsonl",
            "record_count": CANONICAL_VALID_ROWS,
            "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["valid_jsonl"]],
            "byte_identical_to_parent": True,
        },
        "test": {"present": False, "enabled": False},
    }
    _require(manifest.get("outputs") == expected_outputs, "r1 output identity mismatch")
    _require(
        manifest.get("frozen_validation_source")
        == {
            "example_count": CANONICAL_VALID_ROWS,
            "path": CANONICAL_PATHS["valid_jsonl"],
            "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["valid_jsonl"]],
            "target_count": 347,
            "targets_sha256": EXPECTED_VALID_TARGET_SHA256,
        },
        "r1 frozen-validation binding mismatch",
    )
    builder_identity = manifest.get("builder_code_identity") or {}
    _require(
        builder_identity.get("repository") is True
        and builder_identity.get("dirty") is False
        and isinstance(builder_identity.get("commit"), str),
        "r1 package was not produced from clean repository code",
    )


def _validate_valid_records(valid_records, lexicon):
    _require(len(valid_records) == CANONICAL_VALID_ROWS, "Frozen validation row count changed")
    allowed = set(lexicon.allowed_guesses)
    for index, record in enumerate(valid_records):
        _require(set(record) == {"messages"}, f"Validation row {index} has extra keys")
        messages = record.get("messages")
        _require(
            isinstance(messages, list)
            and len(messages) == 3
            and [message.get("role") for message in messages]
            == ["system", "user", "assistant"],
            f"Validation row {index} has noncanonical chat schema",
        )
        _require(
            all(
                isinstance(message, dict)
                and set(message) == {"role", "content"}
                and isinstance(message.get("content"), str)
                for message in messages
            ),
            f"Validation row {index} has malformed messages",
        )
        _require(messages[2]["content"] in allowed, f"Validation row {index} label is illegal")


def _entry_name(name, label="directory entry"):
    _require(
        isinstance(name, str)
        and name
        and name not in {".", ".."}
        and "/" not in name,
        f"{label} must be exactly one safe path component",
    )
    return name


def _json_bytes(value):
    return json.dumps(value, indent=2, sort_keys=True).encode("utf-8")


def _jsonl_bytes(records):
    return b"".join(
        (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
        for record in records
    )


def _write_bytes_at(directory_fd, name, data):
    """Exclusively create and durably write one regular file under a held fd."""

    _entry_name(name, "Staged file name")
    _require(isinstance(data, bytes), f"Staged file {name!r} payload must be bytes")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Could not exclusively create staged file {name!r}: {exc}"
        ) from exc
    try:
        opened = os.fstat(fd)
        _require(stat.S_ISREG(opened.st_mode), f"Staged file {name!r} is not regular")
        _require(opened.st_nlink == 1, f"Staged file {name!r} has unexpected links")
        view = memoryview(data)
        written = 0
        while written < len(view):
            try:
                count = os.write(fd, view[written:])
            except InterruptedError:
                continue
            _require(count > 0, f"Short write while staging {name!r}")
            written += count
        os.fsync(fd)
        completed = os.fstat(fd)
        _require(
            stat.S_ISREG(completed.st_mode)
            and completed.st_size == len(data)
            and completed.st_nlink == 1,
            f"Staged file {name!r} identity changed while writing",
        )
    finally:
        os.close(fd)
    try:
        entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Staged file entry {name!r} disappeared after writing: {exc}"
        ) from exc
    _require(
        stat.S_ISREG(entry.st_mode)
        and (entry.st_dev, entry.st_ino) == (completed.st_dev, completed.st_ino),
        f"Staged file entry {name!r} was replaced after writing",
    )
    return hashlib.sha256(data).hexdigest()


def _read_bytes_at(directory_fd, name):
    """Read one regular file through a held directory fd and bind its entry inode."""

    _entry_name(name, "Staged file name")
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=directory_fd,
        )
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Could not open staged file {name!r} safely: {exc}"
        ) from exc
    try:
        before = os.fstat(fd)
        _require(
            stat.S_ISREG(before.st_mode) and before.st_nlink == 1,
            f"Staged file {name!r} is not a singly-linked regular file",
        )
        chunks = []
        while True:
            try:
                chunk = os.read(fd, 1024 * 1024)
            except InterruptedError:
                continue
            if not chunk:
                break
            chunks.append(chunk)
        os.fsync(fd)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    _require(
        (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
            before.st_nlink,
        )
        == (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
            after.st_nlink,
        ),
        f"Staged file {name!r} changed while being verified",
    )
    try:
        entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Staged file entry {name!r} disappeared during verification: {exc}"
        ) from exc
    _require(
        stat.S_ISREG(entry.st_mode)
        and entry.st_nlink == 1
        and (entry.st_dev, entry.st_ino) == (after.st_dev, after.st_ino),
        f"Staged file entry {name!r} was replaced during verification",
    )
    data = b"".join(chunks)
    _require(len(data) == after.st_size, f"Staged file {name!r} read was incomplete")
    return data


def _open_directory_at(parent_fd, name, label):
    _entry_name(name, label)
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise HistoryContrastBuildError(f"Could not open {label} {name!r}: {exc}") from exc
    opened = os.fstat(fd)
    try:
        entry = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        os.close(fd)
        raise HistoryContrastBuildError(
            f"Could not bind {label} entry {name!r}: {exc}"
        ) from exc
    if not (
        stat.S_ISDIR(opened.st_mode)
        and stat.S_ISDIR(entry.st_mode)
        and (opened.st_dev, opened.st_ino) == (entry.st_dev, entry.st_ino)
    ):
        os.close(fd)
        raise HistoryContrastBuildError(f"{label.capitalize()} {name!r} was replaced")
    return fd, opened


def _create_directory_at(parent_fd, name, label):
    _entry_name(name, label)
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
    except OSError as exc:
        raise HistoryContrastBuildError(f"Could not create {label} {name!r}: {exc}") from exc
    return _open_directory_at(parent_fd, name, label)


def _create_staging_directory(parent_fd, prefix):
    """Create and bind an unpredictable staging directory in the held parent."""

    _require(
        isinstance(prefix, str)
        and prefix
        and "/" not in prefix
        and prefix not in {".", ".."},
        "Staging prefix must be one safe path-component prefix",
    )
    for _ in range(128):
        stage_name = f"{prefix}{secrets.token_hex(8)}"
        try:
            os.mkdir(stage_name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        except OSError as exc:
            raise HistoryContrastBuildError(
                f"Could not create staging directory in bound output parent: {exc}"
            ) from exc
        stage_fd, stage_stat = _open_directory_at(
            parent_fd, stage_name, "staging directory"
        )
        try:
            _require(
                not os.listdir(stage_fd),
                "Fresh staging directory is unexpectedly nonempty",
            )
        except BaseException:
            _cleanup_staging(parent_fd, stage_name, stage_fd, stage_stat)
            os.close(stage_fd)
            raise
        return stage_name, stage_fd, stage_stat
    raise HistoryContrastBuildError("Could not allocate a fresh staging directory")


def _verify_stage_binding(parent_fd, stage_name, stage_fd, stage_stat):
    """Require both held descriptors and the parent entry to name one stage inode."""

    held = os.fstat(stage_fd)
    parent = os.fstat(parent_fd)
    try:
        entry = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise HistoryContrastBuildError(
            f"Staging directory entry is no longer bound: {exc}"
        ) from exc
    _require(
        stat.S_ISDIR(held.st_mode)
        and stat.S_ISDIR(entry.st_mode)
        and (held.st_dev, held.st_ino)
        == (entry.st_dev, entry.st_ino)
        == (stage_stat.st_dev, stage_stat.st_ino),
        "Staging directory pathname/inode changed during construction",
    )
    _require(
        parent.st_dev == stage_stat.st_dev,
        "Staging directory moved to a different filesystem",
    )


def _verify_staged_tree(stage_fd, expected_files):
    """Verify the exact recursive package inventory and bytes through held fds."""

    expected_paths = set(expected_files)
    _require(
        expected_paths
        == {
            "manifest.json",
            *{
                f"{arm}/{name}"
                for arm in ("contrast", "anchor_control")
                for name in (
                    "train.jsonl",
                    "train_provenance.jsonl",
                    "valid.jsonl",
                    "manifest.json",
                )
            },
        },
        "Internal staged-file expectation has a noncanonical inventory",
    )
    _require(
        set(os.listdir(stage_fd)) == {"manifest.json", "contrast", "anchor_control"},
        "Staged package root inventory changed",
    )
    verified_hashes = {}
    root_bytes = _read_bytes_at(stage_fd, "manifest.json")
    _require(
        root_bytes == expected_files["manifest.json"],
        "Staged root manifest bytes changed",
    )
    verified_hashes["manifest.json"] = hashlib.sha256(root_bytes).hexdigest()
    for arm in ("contrast", "anchor_control"):
        arm_fd, _ = _open_directory_at(stage_fd, arm, "staged arm directory")
        try:
            expected_names = {
                "train.jsonl",
                "train_provenance.jsonl",
                "valid.jsonl",
                "manifest.json",
            }
            _require(
                set(os.listdir(arm_fd)) == expected_names,
                f"Staged {arm} inventory changed",
            )
            for name in sorted(expected_names):
                relative_path = f"{arm}/{name}"
                data = _read_bytes_at(arm_fd, name)
                _require(
                    data == expected_files[relative_path],
                    f"Staged file bytes changed: {relative_path}",
                )
                verified_hashes[relative_path] = hashlib.sha256(data).hexdigest()
            os.fsync(arm_fd)
        finally:
            os.close(arm_fd)
    os.fsync(stage_fd)
    return verified_hashes


def _clear_directory_fd(directory_fd):
    """Best-effort recursive clearing rooted only at an already-held directory fd."""

    for name in os.listdir(directory_fd):
        _entry_name(name, "Cleanup entry")
        try:
            entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if stat.S_ISDIR(entry.st_mode):
                child_fd, child_stat = _open_directory_at(
                    directory_fd, name, "cleanup directory"
                )
                try:
                    _clear_directory_fd(child_fd)
                finally:
                    os.close(child_fd)
                current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (
                    child_stat.st_dev,
                    child_stat.st_ino,
                ):
                    os.rmdir(name, dir_fd=directory_fd)
            else:
                os.unlink(name, dir_fd=directory_fd)
        except (FileNotFoundError, HistoryContrastBuildError):
            continue


def _cleanup_staging(parent_fd, stage_name, stage_fd, stage_stat):
    """Remove only the held stage inode; never follow reconstructed pathnames."""

    try:
        entry = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError:
        return
    if (entry.st_dev, entry.st_ino) != (stage_stat.st_dev, stage_stat.st_ino):
        return
    try:
        _clear_directory_fd(stage_fd)
    except OSError:
        return
    try:
        current = os.stat(stage_name, dir_fd=parent_fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino) == (
            stage_stat.st_dev,
            stage_stat.st_ino,
        ):
            os.rmdir(stage_name, dir_fd=parent_fd)
    except OSError:
        return


def _arm_output_manifest(train_records, provenance_records, valid_bytes, hashes):
    return {
        "train": {
            "path": "train.jsonl",
            "record_count": len(train_records),
            "sha256": hashes["train.jsonl"],
        },
        "train_provenance": {
            "path": "train_provenance.jsonl",
            "record_count": len(provenance_records),
            "sha256": hashes["train_provenance.jsonl"],
            "line_aligned_with_train": len(train_records) == len(provenance_records),
            "alignment_binding": "per-row canonical chat_record_sha256 plus slot_id",
        },
        "valid": {
            "path": "valid.jsonl",
            "record_count": sum(1 for line in valid_bytes.splitlines() if line.strip()),
            "sha256": hashes["valid.jsonl"],
            "byte_identical_to_frozen_parent": True,
        },
        "test": {"present": False, "enabled": False},
    }


def write_dual_package(
    output_dir,
    arms,
    valid_bytes,
    root_manifest,
    arm_manifests,
    *,
    pre_publish_check=None,
    publication_guard=None,
):
    """Atomically publish both arms under one fresh parent directory."""

    requested_output = Path(output_dir).absolute()
    _require(
        not os.path.lexists(requested_output),
        f"Refusing to overwrite existing or dangling output: {requested_output}",
    )
    _require(
        not requested_output.parent.is_symlink(),
        "Output parent may not be a symlink",
    )
    output_dir = requested_output.resolve(strict=False)
    _require(set(arms) == {"contrast", "anchor_control"}, "Unexpected arm set")
    _require(set(arm_manifests) == set(arms), "Arm manifest set differs from arm data")
    _require(output_dir.parent.is_dir(), f"Output parent is missing: {output_dir.parent}")
    if publication_guard is None:
        publication_guard = _capture_publication_guard(
            output_dir.parent.resolve(strict=True), output_dir.name
        )
    _require(
        publication_guard.output_path == output_dir,
        "Publication guard does not bind the requested output path",
    )
    parent_fd = _open_guarded_parent(publication_guard)
    _require(
        not _directory_entry_exists(parent_fd, output_dir.name),
        f"Refusing to overwrite existing or dangling output: {output_dir}",
    )
    stage_name = None
    stage_fd = None
    stage_stat = None
    published = False
    final_root_manifest = copy.deepcopy(root_manifest)
    try:
        stage_name, stage_fd, stage_stat = _create_staging_directory(
            parent_fd, f".{output_dir.name}."
        )
        expected_files = {}
        arm_outputs = {}
        for arm in ("contrast", "anchor_control"):
            payload = arms[arm]
            train_records = payload.get("train")
            provenance_records = payload.get("provenance")
            _require(
                isinstance(train_records, list)
                and isinstance(provenance_records, list)
                and len(train_records) == len(provenance_records),
                f"{arm} train/provenance rows are not aligned",
            )
            arm_fd, _ = _create_directory_at(stage_fd, arm, "staged arm directory")
            try:
                train_bytes = _jsonl_bytes(train_records)
                provenance_bytes = _jsonl_bytes(provenance_records)
                arm_hashes = {
                    "train.jsonl": _write_bytes_at(
                        arm_fd, "train.jsonl", train_bytes
                    ),
                    "train_provenance.jsonl": _write_bytes_at(
                        arm_fd,
                        "train_provenance.jsonl",
                        provenance_bytes,
                    ),
                    "valid.jsonl": _write_bytes_at(
                        arm_fd, "valid.jsonl", valid_bytes
                    ),
                }
                arm_manifest = copy.deepcopy(arm_manifests[arm])
                arm_manifest["outputs"] = _arm_output_manifest(
                    train_records,
                    provenance_records,
                    valid_bytes,
                    arm_hashes,
                )
                arm_manifest["experiment_manifest"] = "../manifest.json"
                arm_manifest_bytes = _json_bytes(arm_manifest)
                arm_hashes["manifest.json"] = _write_bytes_at(
                    arm_fd, "manifest.json", arm_manifest_bytes
                )
                _require(
                    set(os.listdir(arm_fd))
                    == {
                        "train.jsonl",
                        "train_provenance.jsonl",
                        "valid.jsonl",
                        "manifest.json",
                    },
                    f"{arm} staged inventory is noncanonical",
                )
                os.fsync(arm_fd)
            finally:
                os.close(arm_fd)
            expected_files.update(
                {
                    f"{arm}/train.jsonl": train_bytes,
                    f"{arm}/train_provenance.jsonl": provenance_bytes,
                    f"{arm}/valid.jsonl": valid_bytes,
                    f"{arm}/manifest.json": arm_manifest_bytes,
                }
            )
            arm_outputs[arm] = {
                "path": arm,
                "manifest_path": f"{arm}/manifest.json",
                "manifest_sha256": arm_hashes["manifest.json"],
                "train_sha256": arm_manifest["outputs"]["train"]["sha256"],
                "train_provenance_sha256": arm_manifest["outputs"][
                    "train_provenance"
                ]["sha256"],
                "valid_sha256": arm_manifest["outputs"]["valid"]["sha256"],
            }

        _require(
            expected_files["contrast/valid.jsonl"]
            == expected_files["anchor_control/valid.jsonl"]
            == valid_bytes,
            "Arm validation files are not byte-identical to the frozen source",
        )
        final_root_manifest["outputs"] = {
            "arms": arm_outputs,
            "test": {"present": False, "enabled": False},
        }
        root_manifest_bytes = _json_bytes(final_root_manifest)
        _write_bytes_at(stage_fd, "manifest.json", root_manifest_bytes)
        expected_files["manifest.json"] = root_manifest_bytes
        os.fsync(stage_fd)
        _verify_stage_binding(parent_fd, stage_name, stage_fd, stage_stat)
        _verify_staged_tree(stage_fd, expected_files)
        if pre_publish_check is not None:
            _require(callable(pre_publish_check), "pre_publish_check must be callable")
            pre_publish_check()
        current_parent_fd = _open_guarded_parent(publication_guard)
        os.close(current_parent_fd)
        _verify_stage_binding(parent_fd, stage_name, stage_fd, stage_stat)
        os.fsync(stage_fd)
        _verify_staged_tree(stage_fd, expected_files)
        _require(
            not _directory_entry_exists(parent_fd, output_dir.name),
            f"Output appeared during build; refusing replacement: {output_dir}",
        )
        _verify_stage_binding(parent_fd, stage_name, stage_fd, stage_stat)
        _atomic_rename_directory_noreplace(parent_fd, stage_name, output_dir.name)
        published = True
        os.fsync(parent_fd)
        published_stat = os.stat(
            output_dir.name, dir_fd=parent_fd, follow_symlinks=False
        )
        _require(
            (published_stat.st_dev, published_stat.st_ino)
            == (stage_stat.st_dev, stage_stat.st_ino),
            "Published directory identity differs from the staged package",
        )
        _verify_staged_tree(stage_fd, expected_files)
        current_parent_fd = _open_guarded_parent(publication_guard)
        try:
            current_output_stat = os.stat(
                output_dir.name,
                dir_fd=current_parent_fd,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise HistoryContrastBuildError(
                f"Published package is not reachable through the bound parent: {exc}"
            ) from exc
        finally:
            os.close(current_parent_fd)
        _require(
            (current_output_stat.st_dev, current_output_stat.st_ino)
            == (stage_stat.st_dev, stage_stat.st_ino),
            "Published package pathname does not bind the staged directory inode",
        )
    except BaseException:
        if stage_fd is not None and not published:
            _cleanup_staging(parent_fd, stage_name, stage_fd, stage_stat)
        raise
    finally:
        if stage_fd is not None:
            os.close(stage_fd)
        os.close(parent_fd)
    return final_root_manifest


def _clean_builder_identity(repo_root):
    identity = gather_code_identity(repo_root)
    _require(
        identity.get("repository") is True
        and isinstance(identity.get("commit"), str)
        and identity.get("dirty") is False,
        "Canonical package creation requires committed, clean builder code",
    )
    return identity


def main(argv=None):
    args = parse_args(argv)
    validate_canonical_args(args)
    repo_root = SCRIPT_REPO_ROOT
    _require(
        Path.cwd().resolve(strict=True) == repo_root,
        f"Run this canonical builder from its repository root: {repo_root}",
    )
    input_snapshots, publication_guard = _verify_canonical_paths_and_hashes(
        repo_root, args
    )
    output_path = publication_guard.output_path
    builder_identity = _clean_builder_identity(repo_root)

    def pre_publish_check():
        current_snapshots, current_guard = _verify_canonical_paths_and_hashes(
            repo_root, args
        )
        _require(
            current_snapshots == input_snapshots,
            "Pinned input pathname/inode/bytes changed during package construction",
        )
        _require(
            current_guard == publication_guard,
            "Output destination or parent identity changed during package construction",
        )
        current_identity = _clean_builder_identity(repo_root)
        _require(
            current_identity == builder_identity,
            "Builder commit/worktree identity changed during package construction",
        )

    lexicon = _lexicon_from_snapshots(
        input_snapshots[CANONICAL_PATHS["solutions"]],
        input_snapshots[CANONICAL_PATHS["guesses"]],
    )
    dataset_provenance = _reconstruct_dataset_provenance_snapshot(
        input_snapshots[CANONICAL_PATHS["dataset_manifest"]], lexicon
    )
    train_targets = dataset_provenance["train_targets"]
    _require(len(train_targets) == 1620, "Frozen train split must contain 1620 targets")
    _require(
        sha256_targets(train_targets) == EXPECTED_TRAIN_TARGET_SHA256,
        "Frozen train target hash changed",
    )
    _require(
        sha256_targets(dataset_provenance["valid_targets"])
        == EXPECTED_VALID_TARGET_SHA256,
        "Frozen validation target hash changed",
    )

    r2_manifest = _load_json_snapshot(
        input_snapshots[CANONICAL_PATHS["r2_manifest"]],
        "r2 collection manifest",
    )
    validate_r2_manifest(
        r2_manifest, lexicon=lexicon, dataset_provenance=dataset_provenance
    )
    r1_manifest_path = (
        Path(args.r1_package) / "manifest.json"
    ).as_posix()
    r1_manifest = _load_json_snapshot(
        input_snapshots[r1_manifest_path], "r1 package manifest"
    )
    validate_r1_manifest(
        r1_manifest, lexicon=lexicon, dataset_provenance=dataset_provenance
    )

    matrix, matrix_identity = _load_feedback_matrix_snapshots(
        input_snapshots[CANONICAL_PATHS["matrix_cache"]],
        input_snapshots["cache/classic_patterns.npy"],
        lexicon,
    )
    _require(
        matrix_identity == r2_manifest.get("feedback_matrix_identity"),
        "Current feedback-matrix identity differs from the r2 collection",
    )
    expert_policy = ExpertPolicy(
        lexicon,
        feedback_matrix=matrix,
        endgame_threshold=CANONICAL_ENDGAME_THRESHOLD,
    )

    r2_states = _load_jsonl_snapshot(
        input_snapshots[CANONICAL_PATHS["r2_states"]], "r2 states"
    )
    r2_episodes = _load_jsonl_snapshot(
        input_snapshots[CANONICAL_PATHS["r2_episodes"]], "r2 episodes"
    )
    repeat_policy = validate_dagger_states_against_manifest(
        r2_states, r2_manifest, lexicon
    )
    _require(repeat_policy == REPEAT_POLICY_EXECUTE, "r2 collection is not execute-mode")
    _, eligible_pairs, reconciliation = reconcile_collection(
        r2_states,
        r2_episodes,
        r2_manifest,
        lexicon=lexicon,
        train_targets=train_targets,
        max_turns=CANONICAL_MAX_TURNS,
    )
    r2_teacher_validation = validate_exact_teacher_actions(
        r2_states, lexicon=lexicon, expert_policy=expert_policy
    )

    r1_train_path = (Path(args.r1_package) / "train.jsonl").as_posix()
    r1_provenance_path = (
        Path(args.r1_package) / "train_provenance.jsonl"
    ).as_posix()
    r1_valid_path = (Path(args.r1_package) / "valid.jsonl").as_posix()
    r1_train = _load_jsonl_snapshot(input_snapshots[r1_train_path], "r1 train")
    r1_provenance = _load_jsonl_snapshot(
        input_snapshots[r1_provenance_path], "r1 provenance"
    )
    _, r1_signal = build_teacher_index(r1_provenance)
    r1_row_validation = validate_training_package_rows(
        r1_train,
        r1_provenance,
        lexicon=lexicon,
        train_targets=train_targets,
    )
    replay_states = dedupe_replay_states(r1_provenance)
    r1_teacher_validation = validate_exact_teacher_actions(
        replay_states, lexicon=lexicon, expert_policy=expert_policy
    )
    r1_teacher_validation["provenance_rows_covered"] = len(r1_provenance)
    r1_teacher_validation["duplicate_rows_bound_by_teacher_index"] = (
        len(r1_provenance) - len(replay_states)
    )

    valid_bytes = _snapshot_bytes(
        input_snapshots[CANONICAL_PATHS["valid_jsonl"]], "frozen validation"
    )
    _require(
        _snapshot_bytes(input_snapshots[r1_valid_path], "r1 validation")
        == valid_bytes,
        "r1 and frozen validation bytes differ",
    )
    valid_records = _load_jsonl_snapshot(
        input_snapshots[CANONICAL_PATHS["valid_jsonl"]], "frozen validation"
    )
    _validate_valid_records(valid_records, lexicon)

    shared_tickets, shared_sampling = sample_shared_replay(
        replay_states,
        seed=CANONICAL_SEED,
        quotas=CANONICAL_SHARED_QUOTAS,
        caps=CANONICAL_SHARED_CAPS,
    )
    pair_tickets, pair_sampling = sample_pair_tickets(
        eligible_pairs,
        quota=CANONICAL_PAIR_COUNT,
        max_pair_repeats=CANONICAL_PAIR_MAX_REPEATS,
        seed=CANONICAL_SEED,
    )
    _require(
        pair_sampling["selected_unique_pairs"] == CANONICAL_SELECTED_UNIQUE_PAIRS,
        "Canonical selection must include all 444 unique repeat pairs",
    )
    arms, alignment = materialize_aligned_arms(
        shared_tickets,
        pair_tickets,
        seed=CANONICAL_SEED,
        expected_rows=CANONICAL_TOTAL_ROWS,
        expected_pair_count=CANONICAL_PAIR_COUNT,
    )

    arm_validation = {}
    arm_signal = {}
    arm_distributions = {}
    for arm, payload in arms.items():
        _, arm_signal[arm] = build_teacher_index(payload["provenance"])
        arm_validation[arm] = validate_training_package_rows(
            payload["train"],
            payload["provenance"],
            lexicon=lexicon,
            train_targets=train_targets,
        )
        arm_distributions[arm] = distribution_report(payload["provenance"])

    source_hashes = {
        relative: expected for relative, expected in sorted(EXPECTED_FILE_SHA256.items())
    }
    root_manifest = {
        "experiment_schema_version": EXPERIMENT_SCHEMA_VERSION,
        "sampling_algorithm_version": SAMPLING_ALGORITHM_VERSION,
        "canonical_r2_history_contrast": True,
        "seed": CANONICAL_SEED,
        "source_split": "train",
        "heldout_targets_count": 0,
        "test_examples_read": 0,
        "cli_args": vars(args),
        "builder_code_identity": builder_identity,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "system_prompt_sha256": system_prompt_sha256(),
        "lexicon_manifest": lexicon.manifest(),
        "train_targets": {
            "count": len(train_targets),
            "sha256": EXPECTED_TRAIN_TARGET_SHA256,
        },
        "dataset_manifest_input": {
            "path": CANONICAL_PATHS["dataset_manifest"],
            "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["dataset_manifest"]],
            "split_intersections": dataset_provenance["intersections"],
        },
        "frozen_validation_source": {
            "path": CANONICAL_PATHS["valid_jsonl"],
            "sha256": EXPECTED_FILE_SHA256[CANONICAL_PATHS["valid_jsonl"]],
            "record_count": CANONICAL_VALID_ROWS,
            "byte_identical_between_arms": True,
        },
        "source_file_sha256": source_hashes,
        "input_integrity_checks": {
            "all_paths_exact_and_non_symlinked": True,
            "all_bytes_sha256_pinned_into_immutable_snapshots_before_parse": True,
            "all_parsers_and_matrix_loaders_consume_immutable_snapshot_bytes": True,
            "all_paths_and_bytes_revalidated_immediately_before_atomic_publish": True,
            "clean_builder_identity_revalidated_immediately_before_atomic_publish": True,
            "output_parent_and_freshness_revalidated_before_atomic_publish": True,
            "output_parent_device_and_inode_bound_across_staging": True,
            "atomic_publication_uses_kernel_no_replace_semantics": True,
        },
        "r2_collection": {
            "states_path": CANONICAL_PATHS["r2_states"],
            "episodes_path": CANONICAL_PATHS["r2_episodes"],
            "manifest_path": CANONICAL_PATHS["r2_manifest"],
            "manifest_schema_version": 2,
            "prompt_mode": "raw-history",
            "repeat_policy": REPEAT_POLICY_EXECUTE,
            "decode_config": {"temp": 0.0, "max_new_tokens": 8},
            "max_turns": CANONICAL_MAX_TURNS,
            "episode_count": 1620,
            "code_identity": r2_manifest["code_identity"],
            "model_identity": r2_manifest["model_identity"],
            "feedback_matrix_identity": matrix_identity,
            "reconciliation": reconciliation,
            "teacher_validation": r2_teacher_validation,
        },
        "r1_replay_package": {
            "path": CANONICAL_PATHS["r1_package"],
            "manifest_sha256": EXPECTED_FILE_SHA256[r1_manifest_path],
            "row_validation": r1_row_validation,
            "teacher_signal": r1_signal,
            "teacher_validation": r1_teacher_validation,
        },
        "sampling_contract": {
            "rows_per_arm": CANONICAL_TOTAL_ROWS,
            "shared_rows": CANONICAL_SHARED_ROWS,
            "shared_quotas": CANONICAL_SHARED_QUOTAS,
            "shared_caps": CANONICAL_SHARED_CAPS,
            "shared_unique_pool_census": CANONICAL_SHARED_UNIQUE_POOL,
            "pair_tickets": CANONICAL_PAIR_COUNT,
            "rows_per_pair_ticket": 2,
            "pair_ticket_cap_per_observed_pair": CANONICAL_PAIR_MAX_REPEATS,
            "pair_pool_unique": CANONICAL_PAIR_POOL_UNIQUE,
            "pair_pool_occurrences": CANONICAL_PAIR_POOL_OCCURRENCES,
            "pair_capped_capacity": CANONICAL_PAIR_TICKET_CAPACITY,
            "selected_unique_pairs": CANONICAL_SELECTED_UNIQUE_PAIRS,
            "contrast_slots": ["anchor", "post_repeat_successor"],
            "control_slots": ["anchor", "anchor"],
            "pair_units_adjacent_anchor_first": True,
            "pair_cap_is_not_a_row_or_state_cap": True,
            "control_anchor_rows_possible_at_pair_cap": 10,
            "quota_rows_are_composition_counts_not_contiguous_file_regions": True,
            "silent_redistribution": False,
        },
        "sampling": {"shared": shared_sampling, "pairs": pair_sampling},
        "alignment_validation": alignment,
        "arm_row_validation": arm_validation,
        "arm_teacher_signal": arm_signal,
        "arm_distributions": arm_distributions,
        "optimizer_alignment_boundary": {
            "dataset_slot_stream_is_aligned": True,
            "pinned_mlx_lm_version": "0.31.1",
            "pinned_source_expectation": (
                "CacheDataset.itemlen is len(raw_record); strict chat rows each have one "
                "top-level key, so stable length sorting should preserve JSONL order"
            ),
            "launch_preflight_required": (
                "inspect the installed MLX-LM source and prove identical batch-index and "
                "masked-target streams across arms before causal training"
            ),
        },
    }
    arm_manifests = {
        arm: {
            "package_schema_version": ARM_PACKAGE_SCHEMA_VERSION,
            "experiment_schema_version": EXPERIMENT_SCHEMA_VERSION,
            "canonical_r2_history_contrast": True,
            "arm": arm,
            "seed": CANONICAL_SEED,
            "source_split": "train",
            "heldout_targets_count": 0,
            "test_examples_read": 0,
            "train_targets": {
                "count": len(train_targets),
                "sha256": EXPECTED_TRAIN_TARGET_SHA256,
            },
            "row_count": CANONICAL_TOTAL_ROWS,
            "system_prompt_sha256": system_prompt_sha256(),
            "distribution": arm_distributions[arm],
            "row_validation": arm_validation[arm],
            "alignment_validation": alignment,
            "sampling": {"shared": shared_sampling, "pairs": pair_sampling},
            "test_split_policy": "disabled; no test examples read or packaged",
            "optimizer_alignment_preflight_required": True,
        }
        for arm in ("contrast", "anchor_control")
    }
    write_dual_package(
        output_path,
        arms,
        valid_bytes,
        root_manifest,
        arm_manifests,
        pre_publish_check=pre_publish_check,
        publication_guard=publication_guard,
    )
    print(f"Wrote canonical paired history-contrast packages to {args.output_dir}")


if __name__ == "__main__":
    main()
