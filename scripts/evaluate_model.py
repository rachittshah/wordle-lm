#!/usr/bin/env python3
"""
Evaluate an MLX Wordle policy closed-loop against a deterministic split of
targets (default: valid).

Reconstructs the same seeded target split used to build data/classic_sft_v1
(via wordle_lm.split.make_stable_split over the full lexicon's sorted
solutions), then runs GameRunner against every target with the model's raw
generation, never salvaging or normalizing invalid output before scoring it
as a legal guess. Writes a tracked JSON report identifying the model,
adapter, decode configuration, target set, timing/throughput, full metrics,
failure/worst-case paths, and per-turn raw generation diagnostics.

The test split is frozen after the already-recorded pre-training reference
baseline: --split test fails closed (before loading the model or writing
any output) unless --allow-test-evaluation is also passed.

If a dataset manifest (default data/classic_sft_v1/manifest.json when
present) is available, the reconstructed split is validated against it
fail-closed: seed, ratios, lexicon hashes/counts, the selected split's
target count, and the selected split's targets hash must all agree, or the
script exits with an error before running any games.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.lexicon import Lexicon
from wordle_lm.evaluate import GameRunner
from wordle_lm.split import make_stable_split
from wordle_lm.model_policy import MlxWordlePolicy, MLX_AVAILABLE
from wordle_lm.identity import gather_model_identity
from wordle_lm.data import sha256_file as _shared_sha256_file

DEFAULT_DATASET_MANIFEST = Path(__file__).parent.parent / 'data' / 'classic_sft_v1' / 'manifest.json'


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate an MLX Wordle policy closed-loop')
    parser.add_argument('--solutions', required=True, help='Solutions file')
    parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    parser.add_argument('--model-path', required=True, help='Local MLX model directory or HF repo id')
    parser.add_argument('--adapter-path', default=None, help='Optional LoRA/QLoRA adapter directory')
    parser.add_argument('--output', required=True, help='Output JSON report path')
    parser.add_argument('--split', choices=['train', 'valid', 'test'], default='valid',
                         help='Which split of targets to evaluate (default: valid). '
                              'The test split is frozen after the recorded pre-training '
                              'reference baseline; evaluating it requires '
                              '--allow-test-evaluation.')
    parser.add_argument(
        '--allow-test-evaluation', action='store_true',
        help='Required in addition to --split test to confirm an intentional, '
             'exceptional test-split evaluation. Without this flag, --split test '
             'fails closed before loading the model or writing any output.'
    )
    parser.add_argument('--seed', type=int, default=42, help='Split seed (must match dataset generation)')
    parser.add_argument('--train-ratio', type=float, default=0.7)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--limit', type=int, default=None, help='Optionally limit number of targets evaluated')
    parser.add_argument('--max-turns', type=int, default=6)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--temp', type=float, default=0.0)
    parser.add_argument('--mode', choices=['raw-history'], default='raw-history',
                         help='Prompt/decode mode; only raw-history is supported by MlxWordlePolicy')
    parser.add_argument(
        '--dataset-manifest', default=None,
        help=(
            'Path to a classic_sft_v1-style manifest.json to validate the '
            'reconstructed split against (seed, ratios, lexicon hashes/counts, '
            'target count, targets hash). Defaults to '
            f'{DEFAULT_DATASET_MANIFEST} when it exists; pass an explicit '
            'empty string to skip validation.'
        )
    )
    return parser.parse_args()


def reconstruct_targets(lexicon, split_name, seed, train_ratio, val_ratio):
    all_targets = lexicon.sorted_solutions()
    split = make_stable_split(
        [{'target': t} for t in all_targets],
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    split_key = {'train': 'train', 'valid': 'val', 'test': 'test'}[split_name]
    return sorted(t['target'] for t in split[split_key])


def sha256_targets(targets):
    return hashlib.sha256(','.join(sorted(targets)).encode()).hexdigest()


def sha256_file(path):
    return _shared_sha256_file(path)


def resolve_dataset_manifest_path(raw_arg):
    """
    Resolve the dataset manifest path to validate against.

    Returns None if validation should be skipped (explicit empty string, or
    the flag was never passed and the default manifest doesn't exist).
    Returns a Path otherwise; a Path that doesn't exist on disk is returned
    as-is so the caller fails closed rather than silently skipping.
    """
    if raw_arg is None:
        return DEFAULT_DATASET_MANIFEST if DEFAULT_DATASET_MANIFEST.exists() else None
    if raw_arg == '':
        return None
    return Path(raw_arg)


def validate_dataset_manifest(manifest_path, lex, split_name, seed, train_ratio, val_ratio, targets):
    """
    Fail closed if the reconstructed split disagrees with the dataset
    manifest in any of: seed, ratios, lexicon hashes/counts, the selected
    split's target count, or the selected split's targets hash.

    Returns the parsed manifest dict on success.
    """
    if not manifest_path.exists():
        raise ValueError(f"Dataset manifest not found: {manifest_path}")

    with open(manifest_path) as f:
        manifest = json.load(f)

    mismatches = []

    if manifest.get('seed') != seed:
        mismatches.append(f"seed: manifest={manifest.get('seed')!r} vs args={seed!r}")
    if manifest.get('train_ratio') != train_ratio:
        mismatches.append(f"train_ratio: manifest={manifest.get('train_ratio')!r} vs args={train_ratio!r}")
    if manifest.get('val_ratio') != val_ratio:
        mismatches.append(f"val_ratio: manifest={manifest.get('val_ratio')!r} vs args={val_ratio!r}")

    expected_test_ratio = 1 - train_ratio - val_ratio
    manifest_test_ratio = manifest.get('test_ratio')
    if manifest_test_ratio is None or abs(manifest_test_ratio - expected_test_ratio) > 1e-9:
        mismatches.append(
            f"test_ratio: manifest={manifest_test_ratio!r} vs expected (1-train-val)={expected_test_ratio!r}"
        )

    lex_manifest = lex.manifest()
    manifest_lex = manifest.get('lexicon_manifest', {})
    for key in ('solutions_count', 'guesses_count', 'solutions_sha256', 'guesses_sha256', 'lexicon_sha256'):
        if manifest_lex.get(key) != lex_manifest.get(key):
            mismatches.append(
                f"lexicon_manifest.{key}: manifest={manifest_lex.get(key)!r} vs actual={lex_manifest.get(key)!r}"
            )

    split_entry = manifest.get('splits', {}).get(split_name)
    if split_entry is None:
        mismatches.append(f"splits.{split_name}: missing from manifest")
    else:
        if split_entry.get('target_count') != len(targets):
            mismatches.append(
                f"splits.{split_name}.target_count: manifest={split_entry.get('target_count')!r} "
                f"vs reconstructed={len(targets)!r}"
            )
        actual_targets_sha256 = sha256_targets(targets)
        if split_entry.get('targets_sha256') != actual_targets_sha256:
            mismatches.append(
                f"splits.{split_name}.targets_sha256: manifest={split_entry.get('targets_sha256')!r} "
                f"vs reconstructed={actual_targets_sha256!r}"
            )

    if mismatches:
        raise ValueError(
            "Dataset manifest validation failed (fail-closed):\n  " + "\n  ".join(mismatches)
        )

    full_split_hashes = None
    if split_entry is not None:
        full_split_hashes = {
            'expected_sha256': split_entry.get('targets_sha256'),
            'actual_sha256': actual_targets_sha256,
        }

    return manifest, full_split_hashes


def main():
    args = parse_args()

    if args.split == 'test' and not args.allow_test_evaluation:
        print(
            "Refusing to evaluate the test split: it is frozen after the "
            "recorded pre-training reference baseline. Pass "
            "--allow-test-evaluation to confirm an intentional, exceptional "
            "test-split evaluation.",
            file=sys.stderr,
        )
        return 1

    if not MLX_AVAILABLE:
        print("mlx_lm is not installed; cannot run model evaluation.", file=sys.stderr)
        return 1

    lex = Lexicon.from_files(args.solutions, args.guesses)

    targets = reconstruct_targets(lex, args.split, args.seed, args.train_ratio, args.val_ratio)
    full_split_count = len(targets)

    full_split_targets_sha256 = sha256_targets(targets)

    dataset_manifest_path = resolve_dataset_manifest_path(args.dataset_manifest)
    dataset_manifest_record = None
    if dataset_manifest_path is not None:
        _, full_split_hashes = validate_dataset_manifest(
            dataset_manifest_path, lex, args.split, args.seed, args.train_ratio, args.val_ratio, targets
        )
        dataset_manifest_record = {
            'path': str(dataset_manifest_path),
            'sha256': sha256_file(dataset_manifest_path),
            'manifest_verified': True,
            # Full split expected (from manifest) vs actual (reconstructed)
            # targets hash, distinct from targets.evaluated_subset_targets_sha256
            # which may reflect a --limit'ed subset of this full split.
            'full_split_targets_hash': full_split_hashes,
        }

    if args.limit is not None:
        targets = targets[:args.limit]

    load_start = time.perf_counter()
    policy = MlxWordlePolicy(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        mode=args.mode,
        max_new_tokens=args.max_new_tokens,
        temp=args.temp,
    )
    load_seconds = time.perf_counter() - load_start

    runner = GameRunner(lex, policy=policy)

    gameplay_start = time.perf_counter()
    results = runner.run_all_games(solutions=targets, max_turns=args.max_turns)
    gameplay_seconds = time.perf_counter() - gameplay_start

    metrics = runner.compute_metrics(results)

    total_attempts = sum(len(r['attempts']) for r in results)
    throughput_attempts_per_s = total_attempts / gameplay_seconds if gameplay_seconds > 0 else None

    diagnostics = policy.diagnostics
    diag_elapsed = [d['elapsed_s'] for d in diagnostics]
    diag_stats = None
    if diag_elapsed:
        diag_stats = {
            'count': len(diag_elapsed),
            'total_seconds': sum(diag_elapsed),
            'mean_seconds': sum(diag_elapsed) / len(diag_elapsed),
            'min_seconds': min(diag_elapsed),
            'max_seconds': max(diag_elapsed),
        }

    total_attempts_recorded = sum(len(r['attempts']) for r in results)
    if len(diagnostics) != total_attempts_recorded:
        raise ValueError(
            "Fail-closed: policy diagnostics count "
            f"({len(diagnostics)}) does not equal total recorded attempts "
            f"({total_attempts_recorded}); generation_trace would misalign."
        )

    # Link every raw generation diagnostic to its target and attempt number
    # in call order: one select_guess() call happens per attempt (valid or
    # not), in the same order results/attempts were produced. attempt_number
    # is 1-based (human-readable turn count); attempt_index is the 0-based
    # index matching attempt['turn'] from GameRunner.
    generation_trace = []
    diag_iter = iter(diagnostics)
    for result in results:
        for attempt in result['attempts']:
            diag = next(diag_iter)
            entry = {
                'target': result['target'],
                'attempt_number': attempt['turn'] + 1,
                'attempt_index': attempt['turn'],
                'status': attempt['status'],
                'raw_output': diag['raw_output'],
                'stripped_output': diag['stripped_output'],
                'elapsed_s': diag['elapsed_s'],
                'prompt_sha256': hashlib.sha256(diag['chat_prompt'].encode()).hexdigest(),
            }
            generation_trace.append(entry)

    failures = [
        {'target': r['target'], 'num_turns': r['num_turns'], 'guesses': r['guesses'],
         'attempts': r['attempts']}
        for r in results if not r['solved']
    ]

    # worst_case_paths reflects the ACTUAL maximum attempts achieved across
    # this run, not the configured --max-turns budget (a model that always
    # fails at turn 3 has an actual worst case of 3, even if max_turns=6).
    actual_max_attempts = max((r['num_turns'] for r in results), default=0)
    worst_paths = [
        {
            'target': r['target'],
            'num_turns': r['num_turns'],
            'guesses': r['guesses'],
            'feedbacks': r['feedbacks'],
            'solved': r['solved'],
        }
        for r in results if r['num_turns'] == actual_max_attempts
    ]

    model_identity = gather_model_identity(args.model_path, args.adapter_path)

    report = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'environment': {
            'python_version': sys.version,
            'platform': platform.platform(),
        },
        'model': {
            'model_path': args.model_path,
            'adapter_path': args.adapter_path,
        },
        'model_identity': model_identity,
        'dataset_manifest': dataset_manifest_record,
        'config': {
            'prompt_mode': args.mode,
            'decode': {
                'temp': args.temp,
                'max_new_tokens': args.max_new_tokens,
                'sampler': 'greedy' if args.temp == 0.0 else 'sampled',
                # The only postprocessing applied to raw model output before
                # scoring is Python str.strip() (outer whitespace only); no
                # lowercasing, truncation, or regex salvage is ever applied.
                # Both raw_output and stripped_output are recorded verbatim
                # in generation_trace so this claim is independently checkable.
                'output_postprocess': 'strip_outer_whitespace_only',
            },
            'max_turns': args.max_turns,
            'split': args.split,
            'split_seed': args.seed,
            'train_ratio': args.train_ratio,
            'val_ratio': args.val_ratio,
            'limit': args.limit,
        },
        'lexicon_manifest': lex.manifest(),
        'targets': {
            'full_split_count': full_split_count,
            'full_split_targets_sha256': full_split_targets_sha256,
            'evaluated_count': len(targets),
            'evaluated_subset_targets_sha256': sha256_targets(targets),
            'is_full_split_evaluated': len(targets) == full_split_count,
        },
        'timing': {
            'model_load_seconds': load_seconds,
            'gameplay_seconds': gameplay_seconds,
            'total_seconds': load_seconds + gameplay_seconds,
            'total_attempts': total_attempts,
            'throughput_attempts_per_second': throughput_attempts_per_s,
            'per_call_diagnostics_summary': diag_stats,
        },
        'metrics': metrics,
        'failures': failures,
        'worst_case': {
            'configured_max_turns': args.max_turns,
            'actual_max_attempts_achieved': actual_max_attempts,
            'paths': worst_paths,
        },
        # Backward-compatible alias: worst_case_paths now reflects the
        # actual-achieved worst case (see 'worst_case' above), not
        # configured max_turns.
        'worst_case_paths': worst_paths,
        'generation_trace': generation_trace,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    if dataset_manifest_record is not None:
        print(f"Dataset manifest validated: {dataset_manifest_record['path']}")
    else:
        print("Dataset manifest validation skipped (no manifest resolved).")
    print(f"Model loaded in {load_seconds:.3f}s from {args.model_path}"
          + (f" (+adapter {args.adapter_path})" if args.adapter_path else ""))
    print(f"Split: {args.split} ({len(targets)}/{full_split_count} targets evaluated)")
    print(f"Gameplay: {len(targets)} targets in {gameplay_seconds:.3f}s "
          f"({throughput_attempts_per_s:.3f} attempts/s)" if throughput_attempts_per_s else "")
    print(f"Solve rate: {metrics['solve_rate']:.4f}")
    print(f"Invalid attempt rate: {metrics['invalid_attempt_rate']:.4f}")
    print(f"Invalid format rate: {metrics['invalid_format_rate']:.4f}")
    print(f"Invalid lexicon rate: {metrics['invalid_lexicon_rate']:.4f}")
    print(f"Mean turns (failures-as-7): {metrics['mean_turns']:.4f}")
    print(f"Failures: {metrics['unsolved']}")
    print(f"Actual max attempts achieved: {actual_max_attempts} "
          f"(configured max_turns: {args.max_turns})")
    print(f"Report written to: {output_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
