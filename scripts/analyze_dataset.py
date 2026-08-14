#!/usr/bin/env python3
"""
Analyze a classic_sft_v1-style chat JSONL dataset using the exact target
tokenizer's chat template.

For every record, applies the tokenizer's chat template directly with
tokenize=True (return_dict=False) twice: once over the full message list
(system + user + assistant) and once over just the prompt portion (system
+ user, with add_generation_prompt=True), so that completion length is
measured as the token delta between the two. This mirrors exactly how
mlx_lm.tuner.datasets.ChatDataset tokenizes records (it never renders text
and re-encodes with tokenizer.encode, which would add a second BOS token
on top of the one already embedded in the chat template). Reports
full-sequence and completion-length token statistics (min/mean/p50/p95/max),
truncation counts at common max_seq_length candidates, duplicate prompt
rate, and label (assistant completion) statistics.
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def parse_args():
    parser = argparse.ArgumentParser(description='Analyze SFT chat dataset token statistics')
    parser.add_argument('--data-dir', required=True, help='Directory with train.jsonl/valid.jsonl/test.jsonl')
    parser.add_argument('--model-path', required=True, help='Local MLX model directory or HF repo id (tokenizer only)')
    parser.add_argument('--output', required=True, help='Output JSON report path')
    parser.add_argument('--truncation-lengths', type=int, nargs='+', default=[128, 256, 512])
    return parser.parse_args()


def load_jsonl(path):
    records = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _quantile_stats(values):
    if not values:
        return None
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    stats = {
        'min': sorted_vals[0],
        'mean': statistics.mean(sorted_vals),
        'p50': statistics.median(sorted_vals),
        'max': sorted_vals[-1],
    }
    if n >= 20:
        stats['p95'] = statistics.quantiles(sorted_vals, n=20)[18]
    else:
        stats['p95'] = sorted_vals[-1]
    return stats


def analyze_split(records, tokenizer, truncation_lengths):
    full_lengths = []
    completion_lengths = []
    prompts = []
    labels = []

    for record in records:
        messages = record['messages']
        assert messages[-1]['role'] == 'assistant'
        prompt_messages = messages[:-1]
        assistant_content = messages[-1]['content']

        full_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, return_dict=False
        )
        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages, add_generation_prompt=True, return_dict=False
        )

        full_len = len(full_ids)
        completion_len = max(full_len - len(prompt_ids), 0)

        full_lengths.append(full_len)
        completion_lengths.append(completion_len)

        user_content = next((m['content'] for m in prompt_messages if m['role'] == 'user'), '')
        prompts.append(user_content)
        labels.append(assistant_content)

    prompt_counts = Counter(prompts)
    duplicate_prompts = sum(count - 1 for count in prompt_counts.values() if count > 1)
    duplicate_prompt_rate = duplicate_prompts / len(prompts) if prompts else 0

    label_counts = Counter(labels)
    truncation_counts = {}
    for length in truncation_lengths:
        truncation_counts[str(length)] = sum(1 for n in full_lengths if n > length)

    return {
        'record_count': len(records),
        'full_sequence_tokens': _quantile_stats(full_lengths),
        'completion_tokens': _quantile_stats(completion_lengths),
        'truncation_counts': truncation_counts,
        'duplicate_prompt_count': duplicate_prompts,
        'duplicate_prompt_rate': duplicate_prompt_rate,
        'unique_prompt_count': len(prompt_counts),
        'unique_label_count': len(label_counts),
        'label_distribution_top10': label_counts.most_common(10),
    }


def main():
    args = parse_args()

    from mlx_lm import load as mlx_load

    _, tokenizer = mlx_load(args.model_path)

    data_dir = Path(args.data_dir)
    splits = {}
    for split_name in ('train', 'valid', 'test'):
        path = data_dir / f'{split_name}.jsonl'
        if not path.exists():
            continue
        records = load_jsonl(path)
        splits[split_name] = analyze_split(records, tokenizer, args.truncation_lengths)

    report = {
        'data_dir': str(data_dir),
        'model_path': args.model_path,
        'truncation_lengths': args.truncation_lengths,
        'splits': splits,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    for split_name, stats in splits.items():
        print(f"[{split_name}] records={stats['record_count']} "
              f"full_tokens(mean/p50/p95/max)="
              f"{stats['full_sequence_tokens']['mean']:.1f}/"
              f"{stats['full_sequence_tokens']['p50']:.1f}/"
              f"{stats['full_sequence_tokens']['p95']:.1f}/"
              f"{stats['full_sequence_tokens']['max']} "
              f"completion_tokens(mean/p50/p95/max)="
              f"{stats['completion_tokens']['mean']:.2f}/"
              f"{stats['completion_tokens']['p50']:.1f}/"
              f"{stats['completion_tokens']['p95']:.1f}/"
              f"{stats['completion_tokens']['max']} "
              f"dup_prompt_rate={stats['duplicate_prompt_rate']:.4f} "
              f"truncation_counts={stats['truncation_counts']}")

    print(f"Report written to: {output_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
