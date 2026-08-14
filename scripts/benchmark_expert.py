#!/usr/bin/env python3
"""
Benchmark the greedy entropy expert teacher on a full lexicon, closed-loop.

Times feedback-matrix build/load and gameplay separately, reuses a
persistent classic FeedbackMatrix cache across runs, and writes a JSON
report with environment metadata, matrix/lexicon fingerprints and full
solve metrics.

This is NOT an optimality claim: the policy is a greedy entropy-maximizing
teacher, not a solver proven optimal in expected/worst-case turns.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

import numpy

from wordle_lm.lexicon import Lexicon
from wordle_lm.patterns import load_or_build_matrix
from wordle_lm.expert import ExpertPolicy
from wordle_lm.evaluate import GameRunner


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark the expert (greedy entropy) teacher')
    parser.add_argument('--solutions', required=True, help='Solutions file')
    parser.add_argument('--guesses', required=True, help='Allowed guesses file')
    parser.add_argument('--cache', required=True, help='Feedback matrix cache path')
    parser.add_argument('--output', required=True, help='Output JSON report path')
    parser.add_argument('--max-turns', type=int, default=6, help='Max turns per game')
    parser.add_argument(
        '--endgame-threshold', type=int, default=15,
        help=(
            'Switch the expert to the late-game minimax-first heuristic when '
            '<= this many candidates remain (default 15). 0 disables the switch, '
            'always using the entropy-first objective.'
        )
    )
    return parser.parse_args()


def main():
    args = parse_args()

    lex = Lexicon.from_files(args.solutions, args.guesses)

    matrix_start = time.perf_counter()
    matrix, built = load_or_build_matrix(lex, args.cache)
    matrix_seconds = time.perf_counter() - matrix_start

    policy = ExpertPolicy(lex, feedback_matrix=matrix, endgame_threshold=args.endgame_threshold)
    runner = GameRunner(lex, policy=policy)

    targets = lex.sorted_solutions()

    gameplay_start = time.perf_counter()
    results = runner.run_all_games(solutions=targets, max_turns=args.max_turns)
    gameplay_seconds = time.perf_counter() - gameplay_start

    metrics = runner.compute_metrics(results)

    first_guess = results[0]['guesses'][0] if results and results[0]['guesses'] else None

    # max_turns_paths reflects the ACTUAL maximum attempts achieved across
    # this run, not the configured --max-turns budget.
    actual_max_attempts = max((r['num_turns'] for r in results), default=0)

    report = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'environment': {
            'python_version': sys.version,
            'numpy_version': numpy.__version__,
            'platform': platform.platform(),
        },
        'policy': {
            'objective': (
                'Heuristic single-ply teacher, NOT an optimal/exhaustive solver. '
                'Above endgame_threshold candidates remaining: greedy entropy-first '
                'objective, maximizing expected information gain per guess (Shannon '
                'entropy of the feedback-pattern distribution over remaining candidates), '
                'tie-broken by expected survivors, worst-case bucket size, '
                'candidate-membership preference, then lexical order. '
                'At or below endgame_threshold candidates remaining: switches to an '
                'entropy + late-game-minimax heuristic that reorders the same one-ply '
                'signals to rank by smallest worst-case feedback bucket first, then '
                'smallest expected survivors, then highest entropy, then '
                'candidate-membership preference, then lexical order. This late-game '
                'switch is still one-ply-only and not a proof of turn-optimal play.'
            ),
            'endgame_threshold': policy.endgame_threshold,
            'max_turns': args.max_turns,
            'configured_max_turns': args.max_turns,
        },
        'lexicon_manifest': lex.manifest(),
        'matrix': {
            'cache_path': str(args.cache),
            'loaded_from_cache': not built,
            'built_fresh': built,
            'use_numpy': bool(matrix.use_numpy),
            'lexicon_hash': matrix.lexicon_hash,
            'num_guesses': len(matrix.allowed_guesses),
            'num_solutions': len(matrix.solutions),
            'shape': [len(matrix.allowed_guesses), len(matrix.solutions)],
        },
        'timing': {
            'matrix_build_or_load_seconds': matrix_seconds,
            'gameplay_seconds': gameplay_seconds,
            'total_seconds': matrix_seconds + gameplay_seconds,
        },
        'first_guess': first_guess,
        'metrics': metrics,
        'failures': [
            {'target': r['target'], 'num_turns': r['num_turns'], 'guesses': r['guesses']}
            for r in results if not r['solved']
        ],
        'worst_case': {
            'configured_max_turns': args.max_turns,
            'actual_max_attempts_achieved': actual_max_attempts,
            'paths': [
                {
                    'target': r['target'],
                    'num_turns': r['num_turns'],
                    'guesses': r['guesses'],
                    'feedbacks': r['feedbacks'],
                    'solved': r['solved'],
                }
                for r in results if r['num_turns'] == actual_max_attempts
            ],
        },
    }
    # Backward-compatible alias: max_turns_paths now reflects the
    # actual-achieved worst case (see 'worst_case' above), not the
    # configured --max-turns budget.
    report['max_turns_paths'] = report['worst_case']['paths']

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"Matrix {'built' if built else 'loaded'} in {matrix_seconds:.3f}s "
          f"({len(matrix.allowed_guesses)}x{len(matrix.solutions)}, hash={matrix.lexicon_hash[:12]}...)")
    print(f"Gameplay: {len(targets)} targets in {gameplay_seconds:.3f}s")
    print(f"First guess: {first_guess}")
    print(f"Solve rate: {metrics['solve_rate']:.4f}")
    print(f"Mean turns (failures-as-7): {metrics['mean_turns']:.4f}")
    print(f"Solved mean turns: {metrics.get('solved_mean_turns')}")
    print(f"p95 turns: {metrics.get('p95_turns')}, max turns: {metrics.get('max_turns')}")
    print(f"Turn distribution: {metrics.get('turn_distribution')}")
    print(f"Failures: {metrics['unsolved']}")
    print(f"Actual max attempts achieved: {actual_max_attempts} "
          f"(configured max_turns: {args.max_turns})")
    print(f"Games at actual max attempts ({actual_max_attempts}), including worst-case solves: "
          f"{len(report['max_turns_paths'])}")
    print(f"Report written to: {output_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
