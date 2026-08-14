import argparse
import json
import sys
from pathlib import Path
from .lexicon import Lexicon
from .expert import ExpertPolicy
from .split import make_stable_split, save_split
from .data import generate_expert_trajectories, save_trajectories_jsonl, prepare_dataset
from .evaluate import GameRunner
from .patterns import load_or_build_matrix


def create_parser():
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        description='Wordle language model utilities',
        prog='wordle-lm'
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    engine_demo_parser = subparsers.add_parser('engine-demo', help='Demo expert policy')
    engine_demo_parser.add_argument('--solutions', required=True, help='Solutions file')
    engine_demo_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    engine_demo_parser.add_argument('--target', help='Target word to solve (default: first solution)')

    split_parser = subparsers.add_parser('split', help='Create train/val/test split')
    split_parser.add_argument('--solutions', required=True, help='Solutions file')
    split_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    split_parser.add_argument('--output-dir', required=True, help='Output directory')
    split_parser.add_argument('--seed', type=int, default=42, help='Random seed')
    split_parser.add_argument('--train-ratio', type=float, default=0.7, help='Train ratio')
    split_parser.add_argument('--val-ratio', type=float, default=0.15, help='Val ratio')

    generate_parser = subparsers.add_parser('generate', help='Generate expert decision examples')
    generate_parser.add_argument('--solutions', required=True, help='Solutions file')
    generate_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    generate_parser.add_argument('--output', required=True, help='Output JSONL file')

    prepare_data_parser = subparsers.add_parser('prepare-data', help='Prepare dataset for training')
    prepare_data_parser.add_argument('--solutions', required=True, help='Solutions file')
    prepare_data_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    prepare_data_parser.add_argument('--output-dir', required=True, help='Output directory')
    prepare_data_parser.add_argument('--seed', type=int, default=42, help='Random seed')
    prepare_data_parser.add_argument('--train-ratio', type=float, default=0.7, help='Train ratio')
    prepare_data_parser.add_argument('--val-ratio', type=float, default=0.15, help='Val ratio')
    prepare_data_parser.add_argument(
        '--matrix-cache', help='Path to feedback matrix cache file (load if present, else build+save)'
    )
    prepare_data_parser.add_argument(
        '--endgame-threshold', type=int, default=15,
        help=(
            'Switch the expert to the late-game minimax-first heuristic when '
            '<= this many candidates remain (default 15). 0 disables the switch.'
        )
    )

    build_matrix_parser = subparsers.add_parser(
        'build-matrix', help='Build (or validate/reuse) the classic feedback matrix cache'
    )
    build_matrix_parser.add_argument('--solutions', required=True, help='Solutions file')
    build_matrix_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    build_matrix_parser.add_argument('--matrix-cache', required=True, help='Path to feedback matrix cache file')

    eval_parser = subparsers.add_parser('eval-expert', help='Evaluate expert policy')
    eval_parser.add_argument('--solutions', required=True, help='Solutions file')
    eval_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    eval_parser.add_argument('--output', help='Output JSON file for metrics')
    eval_parser.add_argument(
        '--matrix-cache', help='Path to feedback matrix cache file (load if present, else build+save)'
    )
    eval_parser.add_argument(
        '--endgame-threshold', type=int, default=15,
        help=(
            'Switch the expert to the late-game minimax-first heuristic when '
            '<= this many candidates remain (default 15). 0 disables the switch.'
        )
    )

    eval_random_parser = subparsers.add_parser('eval-random', help='Evaluate random policy')
    eval_random_parser.add_argument('--solutions', required=True, help='Solutions file')
    eval_random_parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    eval_random_parser.add_argument('--seed', type=int, default=42, help='Random seed')
    eval_random_parser.add_argument('--output', help='Output JSON file for metrics')

    return parser


def cmd_engine_demo(args):
    """Run demo of expert policy on target word."""
    lex = Lexicon.from_files(args.solutions, args.guesses)
    policy = ExpertPolicy(lex)

    target = args.target or lex.sorted_solutions()[0]

    if target not in lex.solutions:
        print(f"Error: {target} not in solutions", file=sys.stderr)
        return 1

    result = policy.play_game(target)

    print(f"Target: {target}")
    print(f"Solved: {result['solved']}")
    print(f"Turns: {result['num_turns']}")
    for guess, feedback in zip(result['guesses'], result['feedbacks']):
        print(f"  {guess} -> {feedback}")

    return 0


def cmd_split(args):
    """Create train/val/test split."""
    lex = Lexicon.from_files(args.solutions, args.guesses)

    dummy_trajectories = [
        {'target': sol}
        for sol in lex.sorted_solutions()
    ]

    split_data = make_stable_split(
        dummy_trajectories,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )

    manifest = save_split(
        split_data,
        args.output_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )

    print(f"Split created in {args.output_dir}")
    print(json.dumps(manifest, indent=2))

    return 0


def cmd_generate(args):
    """Generate expert trajectories."""
    lex = Lexicon.from_files(args.solutions, args.guesses)
    trajectories = generate_expert_trajectories(lex)
    save_trajectories_jsonl(trajectories, args.output)

    print(f"Generated {len(trajectories)} decision examples")
    print(f"Saved to {args.output}")

    return 0


def cmd_build_matrix(args):
    """Build (or validate/reuse) the feedback matrix cache."""
    lex = Lexicon.from_files(args.solutions, args.guesses)
    matrix, built = load_or_build_matrix(lex, args.matrix_cache)

    print(f"{'Built' if built else 'Loaded'} feedback matrix: "
          f"{len(matrix.allowed_guesses)} guesses x {len(matrix.solutions)} solutions")
    print(f"Lexicon hash: {matrix.lexicon_hash}")
    print(f"Cache: {args.matrix_cache}")

    return 0


def cmd_prepare_data(args):
    """Prepare dataset for training."""
    lex = Lexicon.from_files(args.solutions, args.guesses)
    if args.matrix_cache:
        matrix, _ = load_or_build_matrix(lex, args.matrix_cache)
        policy = ExpertPolicy(lex, feedback_matrix=matrix, endgame_threshold=args.endgame_threshold)
    else:
        policy = ExpertPolicy(lex, endgame_threshold=args.endgame_threshold)

    result = prepare_dataset(
        lex,
        args.output_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        policy=policy,
    )

    print(f"Dataset prepared in {args.output_dir}")
    print(f"Train: {result['train_count']} examples")
    print(f"Valid: {result['valid_count']} examples")
    print(f"Test: {result['test_count']} examples")
    print(f"Manifest: {result['manifest_path']}")

    return 0


def cmd_eval_expert(args):
    """Evaluate expert policy."""
    lex = Lexicon.from_files(args.solutions, args.guesses)

    if args.matrix_cache:
        matrix, _ = load_or_build_matrix(lex, args.matrix_cache)
        policy = ExpertPolicy(lex, feedback_matrix=matrix, endgame_threshold=args.endgame_threshold)
    else:
        policy = ExpertPolicy(lex, endgame_threshold=args.endgame_threshold)

    runner = GameRunner(lex, policy=policy)

    results = runner.run_all_games()
    metrics = runner.compute_metrics(results)

    print("Metrics:")
    print(json.dumps(metrics, indent=2))

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {args.output}")

    return 0


def cmd_eval_random(args):
    """Evaluate random policy."""
    lex = Lexicon.from_files(args.solutions, args.guesses)

    runner = GameRunner(lex, policy='random', seed=args.seed)

    results = runner.run_all_games()
    metrics = runner.compute_metrics(results)

    print("Metrics (Random Policy):")
    print(json.dumps(metrics, indent=2))

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\nMetrics saved to {args.output}")

    return 0


def main(argv=None):
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 1

    if args.command == 'engine-demo':
        return cmd_engine_demo(args)
    elif args.command == 'split':
        return cmd_split(args)
    elif args.command == 'generate':
        return cmd_generate(args)
    elif args.command == 'prepare-data':
        return cmd_prepare_data(args)
    elif args.command == 'build-matrix':
        return cmd_build_matrix(args)
    elif args.command == 'eval-expert':
        return cmd_eval_expert(args)
    elif args.command == 'eval-random':
        return cmd_eval_random(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(main())
