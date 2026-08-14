#!/usr/bin/env python3
"""
Build the r0_600_v2 checkpoint-sweep ranking report from a set of already
generated per-checkpoint evaluate_model.py reports (either the valid50
sweep or a valid347 sweep), ranking by the predeclared tuple:

  (solved DESC, invalid_attempts ASC, failures_as_7_mean ASC,
   repeated_output_attempts ASC, step ASC)
"""
import argparse
import json
import sys
from pathlib import Path

RANK_KEYS = (
    'solved_desc', 'invalid_attempts_asc', 'mean_turns_asc',
    'repeated_output_attempts_asc', 'step_asc',
)


def rank_key(entry):
    return (
        -entry['solved'],
        entry['invalid_attempts_count'],
        entry['mean_turns_failures_as_7'],
        entry['repeated_output_attempts_count'],
        entry['step'],
    )


def load_checkpoint_entry(report_path, step, adapter_manifest_path):
    report = json.loads(Path(report_path).read_text())
    metrics = report['metrics']
    total_attempts = report['timing']['total_attempts']

    invalid_attempts_count = round(metrics['invalid_attempt_rate'] * total_attempts)
    repeated_output_attempts_count = round(metrics['repeated_output_attempt_rate'] * total_attempts)

    adapter_manifest = json.loads(Path(adapter_manifest_path).read_text())

    return {
        'step': step,
        'report_path': str(report_path),
        'adapter_manifest_path': str(adapter_manifest_path),
        'adapter_hashes': {
            'adapter_config_sha256': adapter_manifest['adapter_config']['destination']['sha256'],
            'adapters_safetensors_sha256': adapter_manifest['adapters_safetensors']['destination']['sha256'],
            'source_step_safetensors_sha256': adapter_manifest['adapters_safetensors']['source']['sha256'],
        },
        'targets_evaluated': report['targets']['evaluated_count'],
        'target_subset_sha256': report['targets']['evaluated_subset_targets_sha256'],
        'is_full_split_evaluated': report['targets']['is_full_split_evaluated'],
        'solved': metrics['solved'],
        'unsolved': metrics['unsolved'],
        'solve_rate': metrics['solve_rate'],
        'mean_turns_failures_as_7': metrics['mean_turns'],
        'p95_turns': metrics.get('p95_turns'),
        'max_turns': metrics.get('max_turns'),
        'invalid_attempt_rate': metrics['invalid_attempt_rate'],
        'invalid_attempts_count': invalid_attempts_count,
        'invalid_format_rate': metrics['invalid_format_rate'],
        'invalid_lexicon_rate': metrics['invalid_lexicon_rate'],
        'repeated_output_attempt_rate': metrics['repeated_output_attempt_rate'],
        'repeated_output_attempts_count': repeated_output_attempts_count,
        'repeated_guess_rate': metrics['repeated_guess_rate'],
        'repeated_attempt_rate': metrics['repeated_attempt_rate'],
        'games_with_repeated_output_rate': metrics['games_with_repeated_output_rate'],
        'candidate_guess_rate': metrics['candidate_guess_rate'],
        'candidate_consistency_rate': metrics['candidate_consistency_rate'],
        'total_attempts': total_attempts,
        'dataset_manifest_verified': (
            report.get('dataset_manifest') is not None
            and report['dataset_manifest'].get('manifest_verified') is True
        ),
        'split': report['config']['split'],
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Build r0 checkpoint sweep ranking report')
    parser.add_argument('--run-name', required=True, help='e.g. lfm2_350m_qlora_r0_600_v2')
    parser.add_argument('--steps', required=True, type=int, nargs='+')
    parser.add_argument('--report-template', required=True,
                         help='e.g. reports/lfm2_350m_qlora_r0_step_{step:03d}_valid50_raw.json')
    parser.add_argument('--adapter-manifest-template', required=True,
                         help='e.g. artifacts/checkpoints/lfm2_350m_qlora_r0_step_{step:03d}/manifest.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--top-n', type=int, default=3)
    parser.add_argument('--test-split-locked', action='store_true', default=True)
    return parser.parse_args()


def main():
    args = parse_args()

    entries = [
        load_checkpoint_entry(
            args.report_template.format(step=step),
            step,
            args.adapter_manifest_template.format(step=step),
        )
        for step in args.steps
    ]

    subset_hashes = {e['target_subset_sha256'] for e in entries}
    if len(subset_hashes) != 1:
        raise ValueError(
            f"Fail-closed: checkpoints were evaluated on different target subsets: {subset_hashes}"
        )
    if not all(e['dataset_manifest_verified'] for e in entries):
        raise ValueError("Fail-closed: not all reports have a verified dataset manifest")

    ranked = sorted(entries, key=rank_key)
    for i, e in enumerate(ranked):
        e['rank'] = i + 1
        e['ranking_key'] = list(rank_key(e))

    top = ranked[: args.top_n]

    output = {
        'run_name': args.run_name,
        'ranking_tuple_order': list(RANK_KEYS),
        'target_subset_sha256': subset_hashes.pop(),
        'split': entries[0]['split'],
        'test_split_locked': args.test_split_locked,
        'checkpoints': ranked,
        'selected_top_n': args.top_n,
        'selected_steps': [e['step'] for e in top],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Ranked steps (best first): {[e['step'] for e in ranked]}")
    print(f"Selected top {args.top_n}: {output['selected_steps']}")
    print(f"Report written to: {output_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
