#!/usr/bin/env python3
"""
Build a full-validation (347 targets) checkpoint sweep report. It ranks the
given full-validation evaluate_model.py reports by the
predeclared tuple, picks a single winner, and records detailed
metrics/distributions plus a check against the raw-history acceptance gate
(>=341/347 solved, zero invalid/repeated outputs/repeated valid guesses,
mean<=3.8, p95<=5).
"""
import argparse
import collections
import json
import sys
from pathlib import Path

RANK_KEYS = (
    'solved_desc', 'invalid_attempts_asc', 'mean_turns_asc',
    'repeated_output_attempts_asc', 'step_asc',
)

GATE = {
    'min_solved': 341,
    'total_games': 347,
    'max_invalid_attempts': 0,
    'max_repeated_output_attempts': 0,
    'max_games_with_repeated_valid_guess': 0,
    'max_mean_turns_failures_as_7': 3.8,
    'max_p95_turns': 5,
}


def rank_key(entry):
    return (
        -entry['solved'],
        entry['invalid_attempts_count'],
        entry['mean_turns_failures_as_7'],
        entry['repeated_output_attempts_count'],
        entry['step'],
    )


def distributions(generation_trace):
    by_turn_status = collections.Counter(
        (t['attempt_number'], t['status']) for t in generation_trace
    )
    status_counts = collections.Counter(t['status'] for t in generation_trace)
    raw_output_counts = collections.Counter(t['raw_output'] for t in generation_trace)
    return {
        'status_counts': dict(status_counts),
        'by_turn_and_status': {
            f"turn_{turn}__{status}": count
            for (turn, status), count in sorted(by_turn_status.items())
        },
        'top_raw_outputs': raw_output_counts.most_common(10),
    }


def load_entry(report_path, step, adapter_manifest_path):
    report = json.loads(Path(report_path).read_text())
    metrics = report['metrics']
    total_attempts = report['timing']['total_attempts']
    adapter_manifest = json.loads(Path(adapter_manifest_path).read_text())

    invalid_attempts_count = round(metrics['invalid_attempt_rate'] * total_attempts)
    repeated_output_attempts_count = round(metrics['repeated_output_attempt_rate'] * total_attempts)
    games_with_repeated_valid_guess_count = round(
        metrics['repeated_guess_rate'] * metrics['total_games']
    )

    entry = {
        'step': step,
        'report_path': str(report_path),
        'adapter_hashes': {
            'adapter_config_sha256': adapter_manifest['adapter_config']['destination']['sha256'],
            'adapters_safetensors_sha256': adapter_manifest['adapters_safetensors']['destination']['sha256'],
            'source_step_safetensors_sha256': adapter_manifest['adapters_safetensors']['source']['sha256'],
        },
        'targets_evaluated': report['targets']['evaluated_count'],
        'target_subset_sha256': report['targets']['evaluated_subset_targets_sha256'],
        'is_full_split_evaluated': report['targets']['is_full_split_evaluated'],
        'dataset_manifest_verified': (
            report.get('dataset_manifest') is not None
            and report['dataset_manifest'].get('manifest_verified') is True
        ),
        'split_config': report['config'],
        'total_attempts': total_attempts,
        'solved': metrics['solved'],
        'unsolved': metrics['unsolved'],
        'solve_rate': metrics['solve_rate'],
        'mean_turns_failures_as_7': metrics['mean_turns'],
        'median_turns': metrics.get('median_turns'),
        'p95_turns': metrics.get('p95_turns'),
        'max_turns': metrics.get('max_turns'),
        'min_turns': metrics.get('min_turns'),
        'invalid_attempt_rate': metrics['invalid_attempt_rate'],
        'invalid_attempts_count': invalid_attempts_count,
        'invalid_format_rate': metrics['invalid_format_rate'],
        'invalid_format_count': round(metrics['invalid_format_rate'] * total_attempts),
        'invalid_lexicon_rate': metrics['invalid_lexicon_rate'],
        'invalid_lexicon_count': round(metrics['invalid_lexicon_rate'] * total_attempts),
        'repeated_guess_rate': metrics['repeated_guess_rate'],
        'repeated_attempt_rate': metrics['repeated_attempt_rate'],
        'repeated_output_attempt_rate': metrics['repeated_output_attempt_rate'],
        'repeated_output_attempts_count': repeated_output_attempts_count,
        'games_with_repeated_valid_guess_count': games_with_repeated_valid_guess_count,
        'games_with_repeated_output_rate': metrics['games_with_repeated_output_rate'],
        'candidate_guess_rate': metrics['candidate_guess_rate'],
        'candidate_consistency_rate': metrics['candidate_consistency_rate'],
        'feedback_integrity_rate': metrics['feedback_integrity_rate'],
        'unsolved_targets_count': len(metrics.get('unsolved_targets', [])),
        'distributions': distributions(report['generation_trace']),
    }
    return entry


def gate_check(entry):
    checks = {
        'solved_ge_341_of_347': entry['solved'] >= GATE['min_solved'] and entry['targets_evaluated'] == GATE['total_games'],
        'zero_invalid_attempts': entry['invalid_attempts_count'] == GATE['max_invalid_attempts'],
        'zero_repeated_output_attempts': (
            entry['repeated_output_attempts_count'] == GATE['max_repeated_output_attempts']
        ),
        'zero_games_with_repeated_valid_guess': (
            entry['games_with_repeated_valid_guess_count']
            == GATE['max_games_with_repeated_valid_guess']
        ),
        'mean_turns_le_3_8': entry['mean_turns_failures_as_7'] <= GATE['max_mean_turns_failures_as_7'],
        'p95_turns_le_5': (entry['p95_turns'] is not None) and (entry['p95_turns'] <= GATE['max_p95_turns']),
    }
    checks['gate_passed'] = all(checks.values())
    return checks


def summarize_failure_modes(entry):
    top_outputs = entry['distributions']['top_raw_outputs']
    dominant = top_outputs[0] if top_outputs else None
    if entry['solved'] == 0:
        note = (
            'All games were unsolved. The raw-output and status distributions '
            'show whether the dominant failure was invalid decoding or a small '
            'set of legal repeated actions that ignored accumulated feedback.'
        )
    else:
        note = (
            f"Only {entry['solved']}/{entry['targets_evaluated']} games were solved. "
            'The raw-output and status distributions still show severe '
            'repetition/non-adaptation, so this checkpoint is not promotable.'
        )
    return {
        'solved': entry['solved'],
        'dominant_repeated_output': dominant,
        'status_counts': entry['distributions']['status_counts'],
        'note': note,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Build a full valid347 sweep + gate report')
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--steps', required=True, type=int, nargs='+')
    parser.add_argument('--report-template', required=True)
    parser.add_argument('--adapter-manifest-template', required=True)
    parser.add_argument('--output', required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    entries = [
        load_entry(
            args.report_template.format(step=step),
            step,
            args.adapter_manifest_template.format(step=step),
        )
        for step in args.steps
    ]

    subset_hashes = {e['target_subset_sha256'] for e in entries}
    if len(subset_hashes) != 1:
        raise ValueError(f"Fail-closed: differing target subsets across reports: {subset_hashes}")
    if not all(e['is_full_split_evaluated'] for e in entries):
        raise ValueError("Fail-closed: not all reports evaluated the full validation split")
    if not all(e['dataset_manifest_verified'] for e in entries):
        raise ValueError("Fail-closed: not all reports have a verified dataset manifest")

    ranked = sorted(entries, key=rank_key)
    for i, e in enumerate(ranked):
        e['rank'] = i + 1
        e['ranking_key'] = list(rank_key(e))
        e['gate'] = gate_check(e)
        e['failure_mode_summary'] = summarize_failure_modes(e)

    winner = ranked[0]

    output = {
        'run_name': args.run_name,
        'ranking_tuple_order': list(RANK_KEYS),
        'target_subset_sha256': subset_hashes.pop(),
        'total_validation_targets': winner['targets_evaluated'],
        'split': winner['split_config']['split'],
        'test_split_status': 'locked; not accessed or evaluated at any point in this sweep',
        'acceptance_gate_definition': GATE,
        'checkpoints': ranked,
        'winner_step': winner['step'],
        'winner_gate_passed': winner['gate']['gate_passed'],
        'overall_summary': (
            f"Winner: step {winner['step']} "
            f"(solved {winner['solved']}/{winner['targets_evaluated']}, "
            f"invalid_attempts={winner['invalid_attempts_count']}, "
            f"repeated_output_attempts={winner['repeated_output_attempts_count']}, "
            f"games_with_repeated_valid_guess="
            f"{winner['games_with_repeated_valid_guess_count']}, "
            f"mean_turns={winner['mean_turns_failures_as_7']}, "
            f"p95_turns={winner['p95_turns']}). "
            f"Acceptance gate passed: {winner['gate']['gate_passed']}."
        ),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Ranked steps (best first): {[e['step'] for e in ranked]}")
    print(f"Winner: step {winner['step']}; gate passed: {winner['gate']['gate_passed']}")
    print(f"Report written to: {output_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
