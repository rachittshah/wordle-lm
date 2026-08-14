#!/usr/bin/env python3
"""
Collect TRAIN-ONLY DAgger recovery data via closed-loop rollouts against an
explicit, hash-pinned train target list.

Never reads, labels, or persists validation/test states: targets must be
supplied explicitly (--targets-file), their SHA-256 must match
--expected-targets-sha256 exactly, --source-split must be 'train', and
duplicates/non-solutions are hard errors. If --dataset-manifest is given,
the target-list hash is additionally checked against the manifest's
recorded train/valid/test target hashes and fails closed on any
validation/test provenance match.

Writes three deterministic, atomically-renamed outputs:
  --output           unique (state_hash, teacher_action) training examples
  --episodes-output  full per-episode attempt audit trail
  --manifest-output  input/output hashes, counts by behavior, target hashes,
                      collection identity, seed, and CLI config
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.lexicon import Lexicon
from wordle_lm.expert import ExpertPolicy
from wordle_lm.patterns import load_or_build_matrix
from wordle_lm.identity import gather_code_identity, gather_feedback_matrix_identity, gather_model_identity
from wordle_lm.data import DEFAULT_PROMPT_MODE
from wordle_lm.rollouts import (
    REPEAT_POLICY_RESCUE,
    VALID_REPEAT_POLICIES,
    load_target_list,
    validate_train_targets,
    collect_dagger_episodes,
    aggregate_training_examples,
    atomic_write_jsonl,
    atomic_write_json,
    build_collection_manifest,
    make_student_select_fn,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Collect TRAIN-ONLY DAgger recovery data')
    parser.add_argument('--solutions', required=True, help='Solutions file')
    parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    parser.add_argument('--targets-file', default=None,
                         help='Optional EXTRA equality check: if given, must equal exactly the '
                              'full train split reconstructed from --dataset-manifest. It can '
                              'never choose or narrow the collected target set.')
    parser.add_argument('--source-split', default='train',
                         help="Must be 'train'; any other value hard-fails before collection")
    parser.add_argument('--dataset-manifest', required=True,
                         help='Required classic_sft_v1-style manifest.json. The train target set '
                              'is reconstructed from its seed/train_ratio/val_ratio applied to '
                              '--solutions/--guesses via make_stable_split; this is the only '
                              'source of truth for what gets collected on.')
    parser.add_argument('--matrix-cache', default=None, help='Feedback matrix cache path')
    parser.add_argument('--endgame-threshold', type=int, default=15)
    parser.add_argument('--max-turns', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--repeat-policy',
        choices=sorted(VALID_REPEAT_POLICIES),
        default=REPEAT_POLICY_RESCUE,
        help="How to handle a legal repeated student guess: 'rescue' (legacy/default) "
             "executes the expert action; 'execute' appends the repeated guess and "
             "feedback to history. Invalid outputs are always expert-rescued.",
    )

    parser.add_argument('--student', choices=['expert-mirror', 'fixed-word', 'model'],
                         default='expert-mirror',
                         help="Student policy: 'expert-mirror' (deterministic no-rescue baseline), "
                              "'fixed-word' (always emits --fixed-word, exercises repeat handling), "
                              "or 'model' (real MlxWordlePolicy rollout; expensive, not run by default)")
    parser.add_argument('--fixed-word', default=None)
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--adapter-path', default=None)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--temp', type=float, default=0.0)
    parser.add_argument('--diagnostics-retention', choices=['none', 'bounded'], default='bounded',
                         help="Model-student diagnostics retention during collection: 'none' "
                              "(nothing retained) or 'bounded' (default; capped ring buffer) -- "
                              "collection never retains full per-prompt diagnostics for ~10k prompts")
    parser.add_argument('--diagnostics-max-entries', type=int, default=64,
                         help="Ring buffer size when --diagnostics-retention=bounded")

    parser.add_argument('--output', required=True, help='Output states JSONL path')
    parser.add_argument('--episodes-output', required=True, help='Output per-episode audit JSONL path')
    parser.add_argument('--manifest-output', required=True, help='Output manifest JSON path')
    return parser.parse_args(argv)


def build_student(args, lexicon):
    """Returns (student_select_fn, student_identity_dict, model_policy_or_None)."""
    identity = {'kind': args.student}

    if args.student == 'expert-mirror':
        mirror_policy = ExpertPolicy(lexicon, endgame_threshold=args.endgame_threshold)
        identity['provenance'] = 'legacy_string_already_stripped_raw_unavailable'
        return (
            lambda guesses, feedbacks, candidates, allowed: mirror_policy.choose_guess(candidates, allowed),
            identity,
            None,
        )

    if args.student == 'fixed-word':
        if not args.fixed_word:
            raise SystemExit("--fixed-word is required when --student fixed-word")
        word = args.fixed_word
        identity['fixed_word'] = word
        identity['provenance'] = 'legacy_string_already_stripped_raw_unavailable'
        return (lambda guesses, feedbacks, candidates, allowed: word), identity, None

    if args.student == 'model':
        if not args.model_path:
            raise SystemExit("--model-path is required when --student model")
        if args.temp != 0.0:
            raise SystemExit(
                f"--temp must be 0.0 for DAgger model collection (deterministic, reproducible "
                f"decisions required); got --temp {args.temp}"
            )
        if not args.matrix_cache:
            raise SystemExit("--matrix-cache is required when --student model")
        from wordle_lm.model_policy import MlxWordlePolicy
        diagnostics_kwargs = {'diagnostics_retention': args.diagnostics_retention}
        if args.diagnostics_retention == 'bounded':
            diagnostics_kwargs['diagnostics_max_entries'] = args.diagnostics_max_entries
        policy = MlxWordlePolicy(
            model_path=args.model_path,
            adapter_path=args.adapter_path,
            max_new_tokens=args.max_new_tokens,
            temp=args.temp,
            enable_cache=True,
            **diagnostics_kwargs,
        )
        identity.update({
            'model_path': args.model_path,
            'adapter_path': args.adapter_path,
            'cache_enabled': True,
            'diagnostics_retention': args.diagnostics_retention,
            'provenance': 'structured_generation',
        })
        return make_student_select_fn(policy), identity, policy

    raise SystemExit(f"Unknown --student: {args.student}")


def main(argv=None):
    args = parse_args(argv)

    lex = Lexicon.from_files(args.solutions, args.guesses)

    targets_file_targets = load_target_list(args.targets_file) if args.targets_file else None

    targets, dataset_provenance = validate_train_targets(
        args.source_split, args.dataset_manifest, lex,
        targets_file_targets=targets_file_targets,
    )

    matrix = None
    feedback_matrix_identity = None
    if args.matrix_cache:
        matrix, _ = load_or_build_matrix(lex, args.matrix_cache)
        feedback_matrix_identity = gather_feedback_matrix_identity(matrix, args.matrix_cache, lex)
        expert_policy = ExpertPolicy(lex, feedback_matrix=matrix, endgame_threshold=args.endgame_threshold)
    else:
        expert_policy = ExpertPolicy(lex, endgame_threshold=args.endgame_threshold)

    student_select_fn, student_identity, student_policy = build_student(args, lex)

    model_identity = None
    decode_config = None
    if args.student == 'model':
        model_identity = gather_model_identity(args.model_path, args.adapter_path)
        decode_config = {'temp': args.temp, 'max_new_tokens': args.max_new_tokens}

    code_identity = gather_code_identity()

    episodes = collect_dagger_episodes(
        lex, expert_policy, student_select_fn, targets, max_turns=args.max_turns,
        feedback_matrix=matrix, repeat_policy=args.repeat_policy,
    )
    examples = aggregate_training_examples(episodes)

    if student_policy is not None:
        student_identity['cache_stats'] = student_policy.cache_stats
        student_identity['diagnostics_retention_mode'] = student_policy.diagnostics_retention
        student_identity['diagnostics_retained_count'] = len(student_policy.diagnostics)

    atomic_write_jsonl(examples, args.output)

    episode_records = [
        {
            'target': ep['target'],
            'num_turns': ep['num_turns'],
            'attempts': ep['attempts'],
            'repeat_policy': ep['repeat_policy'],
            'intervention_solved': ep['intervention_solved'],
            'rescue_free_solved': ep['rescue_free_solved'],
            'had_rescue': ep['had_rescue'],
            'rescue_count': ep['rescue_count'],
            'terminal_action': ep['terminal_action'],
            'terminal_action_source': ep['terminal_action_source'],
            'intervention_turns': ep['intervention_turns'],
            'raw_counterfactual_solve': ep['raw_counterfactual_solve'],
        }
        for ep in episodes
    ]
    atomic_write_jsonl(episode_records, args.episodes_output)

    manifest = build_collection_manifest(
        seed=args.seed,
        cli_args=vars(args),
        lexicon=lex,
        targets=targets,
        examples=examples,
        episodes=episodes,
        student_identity=student_identity,
        source_split=args.source_split,
        output_jsonl_path=args.output,
        dataset_provenance=dataset_provenance,
        episodes_jsonl_path=args.episodes_output,
        prompt_mode=DEFAULT_PROMPT_MODE,
        decode_config=decode_config,
        model_identity=model_identity,
        feedback_matrix_identity=feedback_matrix_identity,
        code_identity=code_identity,
        repeat_policy=args.repeat_policy,
    )
    atomic_write_json(manifest, args.manifest_output)

    print(f"Targets: {len(targets)} (source_split={args.source_split})")
    print(f"Episodes: {len(episodes)}")
    print(f"Unique training examples: {len(examples)}")
    print(f"Behavior counts: {manifest['behavior_counts']}")
    print(f"States written to: {args.output}")
    print(f"Episodes written to: {args.episodes_output}")
    print(f"Manifest written to: {args.manifest_output}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
