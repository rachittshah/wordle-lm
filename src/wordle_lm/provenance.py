"""
Cryptographic/structural provenance reconstruction for the frozen
data/classic_sft_v1 train/valid/test split.

Both DAgger collection and mixed-dataset building must call
`reconstruct_and_validate_train_targets` and use its returned train target
set verbatim. No script may accept an arbitrary/partial/independently
supplied target list as the thing that decides what gets collected on: the
manifest's seed/train_ratio/val_ratio plus the current lexicon are the only
source of truth, and every field checked below fails closed (before any
model load or file write) on any mismatch.
"""
import json
from pathlib import Path

from .split import make_stable_split
from .data import sha256_targets

REQUIRED_MANIFEST_FIELDS = ('seed', 'train_ratio', 'val_ratio', 'lexicon_manifest', 'splits')
REQUIRED_LEXICON_FIELDS = (
    'solutions_count', 'guesses_count', 'solutions_sha256', 'guesses_sha256', 'lexicon_sha256',
)
REQUIRED_SPLIT_NAMES = ('train', 'valid', 'test')
REQUIRED_SPLIT_FIELDS = ('target_count', 'targets_sha256')


def load_dataset_manifest(manifest_path):
    """Load and structurally validate a classic_sft_v1-style manifest.json."""
    path = Path(manifest_path)
    if not path.exists():
        raise ValueError(f"Dataset manifest not found: {path}")
    try:
        with open(path) as f:
            manifest = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dataset manifest is not valid JSON: {path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Dataset manifest must be a JSON object: {path}")

    missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in manifest]
    if missing:
        raise ValueError(f"Dataset manifest missing required fields {missing}: {path}")

    lex_manifest = manifest['lexicon_manifest']
    if not isinstance(lex_manifest, dict):
        raise ValueError(f"Dataset manifest 'lexicon_manifest' must be an object: {path}")
    missing_lex = [k for k in REQUIRED_LEXICON_FIELDS if k not in lex_manifest]
    if missing_lex:
        raise ValueError(f"Dataset manifest 'lexicon_manifest' missing fields {missing_lex}: {path}")

    splits = manifest['splits']
    if not isinstance(splits, dict):
        raise ValueError(f"Dataset manifest 'splits' must be an object: {path}")
    for split_name in REQUIRED_SPLIT_NAMES:
        entry = splits.get(split_name)
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset manifest missing 'splits.{split_name}': {path}")
        missing_split = [k for k in REQUIRED_SPLIT_FIELDS if k not in entry]
        if missing_split:
            raise ValueError(
                f"Dataset manifest 'splits.{split_name}' missing fields {missing_split}: {path}"
            )

    if not isinstance(manifest['seed'], int):
        raise ValueError(f"Dataset manifest 'seed' must be an int: {path}")
    if not isinstance(manifest['train_ratio'], (int, float)):
        raise ValueError(f"Dataset manifest 'train_ratio' must be numeric: {path}")
    if not isinstance(manifest['val_ratio'], (int, float)):
        raise ValueError(f"Dataset manifest 'val_ratio' must be numeric: {path}")

    return manifest


def reconstruct_and_validate_train_targets(manifest_path, lexicon, targets_file_targets=None):
    """
    Reconstruct the frozen train/valid/test target split from `manifest_path`
    (seed/train_ratio/val_ratio) applied to `lexicon`'s full solution set,
    validate every lexicon/split hash and pairwise disjointness, and return
    the reconstructed sorted train target list.

    Fails closed (raises ValueError, before any model load or output write)
    on: missing/malformed manifest, lexicon hash/count mismatch, any split
    count/hash mismatch, any nonempty pairwise split intersection, or (if
    `targets_file_targets` is given) that list not being exactly equal
    (as a set) to the reconstructed full train split.

    Returns:
        dict with keys:
          'manifest': the loaded manifest dict
          'manifest_path': str(manifest_path)
          'manifest_sha256': SHA-256 of the manifest file bytes
          'train_targets': reconstructed sorted train target list
          'valid_targets': reconstructed sorted valid target list
          'test_targets': reconstructed sorted test target list
          'intersections': {'train_valid': [...], 'train_test': [...], 'valid_test': [...]}
              (always empty lists on success; computed, never assumed)
    """
    from .data import sha256_file

    manifest = load_dataset_manifest(manifest_path)

    lex_manifest = lexicon.manifest()
    manifest_lex = manifest['lexicon_manifest']
    for key in REQUIRED_LEXICON_FIELDS:
        if manifest_lex.get(key) != lex_manifest.get(key):
            raise ValueError(
                f"Dataset manifest lexicon_manifest.{key} mismatch: "
                f"manifest={manifest_lex.get(key)!r} vs actual={lex_manifest.get(key)!r}"
            )

    seed = manifest['seed']
    train_ratio = manifest['train_ratio']
    val_ratio = manifest['val_ratio']

    all_targets = lexicon.sorted_solutions()
    split = make_stable_split(
        [{'target': t} for t in all_targets], seed=seed, train_ratio=train_ratio, val_ratio=val_ratio,
    )
    reconstructed = {
        'train': sorted(t['target'] for t in split['train']),
        'valid': sorted(t['target'] for t in split['val']),
        'test': sorted(t['target'] for t in split['test']),
    }

    for split_name in REQUIRED_SPLIT_NAMES:
        entry = manifest['splits'][split_name]
        actual_targets = reconstructed[split_name]
        actual_count = len(actual_targets)
        actual_sha256 = sha256_targets(actual_targets)
        if entry['target_count'] != actual_count:
            raise ValueError(
                f"Dataset manifest splits.{split_name}.target_count mismatch: "
                f"manifest={entry['target_count']!r} vs reconstructed={actual_count!r}"
            )
        if entry['targets_sha256'] != actual_sha256:
            raise ValueError(
                f"Dataset manifest splits.{split_name}.targets_sha256 mismatch: "
                f"manifest={entry['targets_sha256']!r} vs reconstructed={actual_sha256!r}"
            )

    train_set = set(reconstructed['train'])
    valid_set = set(reconstructed['valid'])
    test_set = set(reconstructed['test'])
    intersections = {
        'train_valid': sorted(train_set & valid_set),
        'train_test': sorted(train_set & test_set),
        'valid_test': sorted(valid_set & test_set),
    }
    nonempty = {k: v for k, v in intersections.items() if v}
    if nonempty:
        raise ValueError(f"Reconstructed splits are not pairwise disjoint: {nonempty}")

    if targets_file_targets is not None:
        supplied_set = set(targets_file_targets)
        if len(targets_file_targets) != len(supplied_set):
            raise ValueError("--targets-file contains duplicate targets")
        if supplied_set != train_set:
            missing_from_file = sorted(train_set - supplied_set)
            extra_in_file = sorted(supplied_set - train_set)
            raise ValueError(
                "--targets-file does not exactly equal the reconstructed full train split "
                f"(missing={missing_from_file}, extra/heldout-or-invalid={extra_in_file})"
            )

    manifest_path = Path(manifest_path)
    return {
        'manifest': manifest,
        'manifest_path': str(manifest_path),
        'manifest_sha256': sha256_file(manifest_path),
        'train_targets': reconstructed['train'],
        'valid_targets': reconstructed['valid'],
        'test_targets': reconstructed['test'],
        'intersections': intersections,
    }
