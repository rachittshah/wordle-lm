#!/usr/bin/env python3
"""
Build a deterministic mixed chat-SFT corpus (mlx_lm compatible) combining:
  - root/mechanics examples (turn-0 expert decisions; default ~10%)
  - original expert non-root decision examples (default ~40%)
  - unique TRAIN-ONLY DAgger recovery states (default ~50%, used in full)

All inputs must prove TRAIN-ONLY provenance and a pinned target hash:
the train target list is independently re-validated (source_split='train',
hash-pinned, hard-fails on duplicates/non-solutions/heldout provenance, same
as scripts/collect_dagger.py), and the supplied DAgger manifest must itself
declare source_split='train', heldout_targets_count == 0, and a target hash
matching --expected-train-targets-sha256.

The corpus is composed via deterministic weighted/repeated sampling: the
unique DAgger pool is used in full (never resampled) and sizes the corpus;
the expert non-root pool is resampled with repeats to hit its target
fraction; the root/mechanics pool is resampled too, but capped at
--max-root-item-repeats per unique item specifically to prevent a
root-label monoculture (since the root state before any guess is nearly
identical across targets, its unique-example pool is small).

Output chat records contain ONLY {'messages': [...]} (mlx_lm-compatible
strict schema). All source/occurrence/provenance metadata is written to a
SEPARATE provenance JSONL (same order/line-count as the chat JSONL) plus a
manifest.json, never into the chat records themselves.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.lexicon import Lexicon
from wordle_lm.expert import ExpertPolicy
from wordle_lm.patterns import load_or_build_matrix
from wordle_lm.prompts import SYSTEM_PROMPT
from wordle_lm.data import generate_expert_trajectories, sha256_file, sha256_targets
from wordle_lm.rollouts import (
    load_target_list,
    validate_train_targets,
    validate_dagger_states_against_manifest,
    deterministic_weighted_sample,
    atomic_write_jsonl,
    atomic_write_json,
)
import random


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Build the deterministic mixed chat-SFT corpus')
    parser.add_argument('--solutions', required=True)
    parser.add_argument('--guesses', required=True)
    parser.add_argument('--train-targets-file', default=None,
                         help='Optional EXTRA equality check: if given, must equal exactly the '
                              'full train split reconstructed from --dataset-manifest.')
    parser.add_argument('--dataset-manifest', required=True,
                         help='Required classic_sft_v1-style manifest.json; the train target set '
                              'is reconstructed from it (see wordle_lm.provenance) and is the '
                              'only source of truth for the mixed corpus target set.')
    parser.add_argument('--matrix-cache', default=None)
    parser.add_argument('--endgame-threshold', type=int, default=15)

    parser.add_argument('--dagger-states', required=True,
                         help='JSONL produced by scripts/collect_dagger.py --output')
    parser.add_argument('--dagger-manifest', required=True,
                         help='JSON manifest produced by scripts/collect_dagger.py --manifest-output')

    parser.add_argument('--root-fraction', type=float, default=0.10)
    parser.add_argument('--expert-fraction', type=float, default=0.40)
    parser.add_argument('--dagger-fraction', type=float, default=0.50)
    parser.add_argument('--max-root-item-repeats', type=int, default=1,
                         help='Cap on repeats of any single root/mechanics example, to prevent '
                              'a root-label monoculture (default 1: never duplicate)')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--output', required=True, help='Output chat-SFT JSONL path')
    parser.add_argument('--provenance-output', required=True, help='Output provenance JSONL path')
    parser.add_argument('--manifest-output', required=True, help='Output manifest JSON path')
    return parser.parse_args(argv)


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def validate_dagger_manifest(manifest, expected_targets_sha256):
    if manifest.get('source_split') != 'train':
        raise ValueError(
            f"DAgger manifest source_split must be 'train', got {manifest.get('source_split')!r}"
        )
    if manifest.get('heldout_targets_count') != 0:
        raise ValueError(
            "DAgger manifest heldout_targets_count must be 0, got "
            f"{manifest.get('heldout_targets_count')!r}"
        )
    targets_info = manifest.get('targets', {})
    if targets_info.get('sha256') != expected_targets_sha256:
        raise ValueError(
            "DAgger manifest target hash is not pinned to the expected train target hash: "
            f"manifest={targets_info.get('sha256')!r} vs "
            f"expected={expected_targets_sha256!r}"
        )


def dedupe_expert_examples(examples):
    """Dedupe raw expert decision examples by (state_hash, raw_completion)."""
    agg = {}
    for ex in examples:
        key = (ex['state_hash'], ex['raw_completion'])
        if key not in agg:
            agg[key] = {
                'state_hash': ex['state_hash'],
                'raw_prompt': ex['raw_prompt'],
                'raw_completion': ex['raw_completion'],
                'occurrence_count': 0,
                'targets': set(),
            }
        agg[key]['occurrence_count'] += 1
        agg[key]['targets'].add(ex['target'])

    result = []
    for key in sorted(agg.keys()):
        entry = agg[key]
        result.append({
            'state_hash': entry['state_hash'],
            'raw_prompt': entry['raw_prompt'],
            'raw_completion': entry['raw_completion'],
            'occurrence_count': entry['occurrence_count'],
            'targets': sorted(entry['targets']),
        })
    return result


def to_chat_record(prompt, completion):
    return {
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': completion},
        ]
    }


def main(argv=None):
    args = parse_args(argv)

    lex = Lexicon.from_files(args.solutions, args.guesses)

    targets_file_targets = load_target_list(args.train_targets_file) if args.train_targets_file else None

    targets, dataset_provenance = validate_train_targets(
        'train', args.dataset_manifest, lex, targets_file_targets=targets_file_targets,
    )
    expected_train_targets_sha256 = sha256_targets(targets)

    with open(args.dagger_manifest) as f:
        dagger_manifest = json.load(f)
    validate_dagger_manifest(dagger_manifest, expected_train_targets_sha256)

    # Bind the states file to the collection manifest it was declared to
    # produce: reject a swapped/tampered/mismatched states file outright.
    actual_states_sha256 = sha256_file(args.dagger_states)
    declared_states_sha256 = dagger_manifest.get('output_jsonl_sha256')
    if declared_states_sha256 != actual_states_sha256:
        raise ValueError(
            "DAgger states file SHA-256 does not match dagger_manifest.output_jsonl_sha256: "
            f"file={actual_states_sha256!r} vs manifest={declared_states_sha256!r}"
        )

    dagger_examples = load_jsonl(args.dagger_states)
    declared_unique_count = dagger_manifest.get('unique_training_examples')
    if declared_unique_count != len(dagger_examples):
        raise ValueError(
            "DAgger states file record count does not match "
            f"dagger_manifest.unique_training_examples: file={len(dagger_examples)!r} "
            f"vs manifest={declared_unique_count!r}"
        )

    seen_keys = set()
    for ex in dagger_examples:
        if ex.get('source_split') != 'train':
            raise ValueError(
                f"DAgger state has source_split != 'train': {ex.get('source_split')!r}"
            )
        key = (ex['state_hash'], ex['teacher_action'])
        if key in seen_keys:
            raise ValueError(f"DAgger states file has duplicate (state_hash, teacher_action) key: {key}")
        seen_keys.add(key)
        if ex['teacher_action'] not in lex.allowed_guesses:
            raise ValueError(f"DAgger teacher_action is not a legal guess: {ex['teacher_action']!r}")

    # Deep, fail-closed revalidation of the states file against its own
    # collection manifest, beyond the file-hash/count pinning above: schema
    # version, collection/lexicon/prompt identity, full per-record
    # structural/cryptographic recomputation, and sane counters. Must run
    # before any sampling.
    validate_dagger_states_against_manifest(dagger_examples, dagger_manifest, lex)

    dagger_pool = sorted(dagger_examples, key=lambda e: (e['state_hash'], e['teacher_action']))

    if args.matrix_cache:
        matrix, _ = load_or_build_matrix(lex, args.matrix_cache)
        expert_policy = ExpertPolicy(lex, feedback_matrix=matrix, endgame_threshold=args.endgame_threshold)
    else:
        expert_policy = ExpertPolicy(lex, endgame_threshold=args.endgame_threshold)

    raw_expert_examples = generate_expert_trajectories(lex, policy=expert_policy, targets=targets)
    root_examples = [ex for ex in raw_expert_examples if ex['turn'] == 0]
    non_root_examples = [ex for ex in raw_expert_examples if ex['turn'] > 0]

    root_pool = sorted(dedupe_expert_examples(root_examples), key=lambda e: (e['raw_prompt'], e['raw_completion']))
    expert_pool = sorted(dedupe_expert_examples(non_root_examples), key=lambda e: (e['state_hash'], e['raw_completion']))

    dagger_count = len(dagger_pool)
    if dagger_count == 0:
        raise ValueError("DAgger pool is empty; cannot size the mixed corpus from it")
    if args.dagger_fraction <= 0:
        raise ValueError("--dagger-fraction must be > 0")

    total_size = round(dagger_count / args.dagger_fraction)
    root_quota = round(total_size * args.root_fraction)
    expert_quota = round(total_size * args.expert_fraction)

    root_sampled = deterministic_weighted_sample(
        root_pool, root_quota, seed=args.seed, max_item_repeats=args.max_root_item_repeats
    )
    expert_sampled = deterministic_weighted_sample(
        expert_pool, expert_quota, seed=args.seed + 1, max_item_repeats=None
    )

    combined = []
    for e in root_sampled:
        combined.append((
            to_chat_record(e['raw_prompt'], e['raw_completion']),
            {'source_pool': 'root_mechanics', **e},
        ))
    for e in expert_sampled:
        combined.append((
            to_chat_record(e['raw_prompt'], e['raw_completion']),
            {'source_pool': 'expert_non_root', **e},
        ))
    for e in dagger_pool:
        combined.append((
            to_chat_record(e['raw_prompt'], e['teacher_action']),
            {'source_pool': 'dagger', **e},
        ))

    rng = random.Random(args.seed)
    rng.shuffle(combined)

    chat_records = [c for c, _ in combined]
    provenance_records = [p for _, p in combined]

    atomic_write_jsonl(chat_records, args.output)
    atomic_write_jsonl(provenance_records, args.provenance_output)

    total = len(combined) or 1
    manifest = {
        'seed': args.seed,
        'cli_args': vars(args),
        'lexicon_manifest': lex.manifest(),
        'source_split': 'train',
        'heldout_targets_count': 0,
        'train_targets': {
            'count': len(targets),
            'sha256': expected_train_targets_sha256,
        },
        'dataset_manifest_input': {
            'path': dataset_provenance['manifest_path'],
            'sha256': dataset_provenance['manifest_sha256'],
            'intersections': dataset_provenance['intersections'],
        },
        'dagger_manifest_input': {
            'path': args.dagger_manifest,
            'sha256': sha256_file(args.dagger_manifest),
            'source_split': dagger_manifest.get('source_split'),
            'heldout_targets_count': dagger_manifest.get('heldout_targets_count'),
        },
        'pools': {
            'root_mechanics': {
                'unique_count': len(root_pool),
                'quota': root_quota,
                'sampled_count': len(root_sampled),
                'max_item_repeats': args.max_root_item_repeats,
                'target_fraction': args.root_fraction,
                'achieved_fraction': len(root_sampled) / total,
            },
            'expert_non_root': {
                'unique_count': len(expert_pool),
                'quota': expert_quota,
                'sampled_count': len(expert_sampled),
                'target_fraction': args.expert_fraction,
                'achieved_fraction': len(expert_sampled) / total,
            },
            'dagger_unique': {
                'unique_count': dagger_count,
                'sampled_count': dagger_count,
                'target_fraction': args.dagger_fraction,
                'achieved_fraction': dagger_count / total,
            },
        },
        'total_examples': len(combined),
        'output_chat_jsonl_sha256': sha256_file(args.output),
        'provenance_jsonl_sha256': sha256_file(args.provenance_output),
    }
    atomic_write_json(manifest, args.manifest_output)

    print(f"Total examples: {len(combined)}")
    print(f"Root/mechanics: {len(root_sampled)} ({manifest['pools']['root_mechanics']['achieved_fraction']:.3f})")
    print(f"Expert non-root: {len(expert_sampled)} ({manifest['pools']['expert_non_root']['achieved_fraction']:.3f})")
    print(f"DAgger unique: {dagger_count} ({manifest['pools']['dagger_unique']['achieved_fraction']:.3f})")
    print(f"Chat corpus written to: {args.output}")
    print(f"Provenance written to: {args.provenance_output}")
    print(f"Manifest written to: {args.manifest_output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
