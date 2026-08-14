#!/usr/bin/env python3
"""
Deterministically export the reconstructed train target list for a
classic_sft_v1-style dataset manifest.

Reconstructs train/valid/test from the manifest's seed/train_ratio/val_ratio
applied to the lexicon, validates every lexicon/split hash and pairwise
disjointness (see wordle_lm.provenance), then writes the train targets
(one word per line, sorted) to --output. This is purely a convenience
export: scripts/collect_dagger.py and scripts/build_mixed_dataset.py never
depend on this file's existence and reconstruct the same set internally.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from wordle_lm.lexicon import Lexicon
from wordle_lm.provenance import reconstruct_and_validate_train_targets


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Export the reconstructed train target list')
    parser.add_argument('--solutions', required=True)
    parser.add_argument('--guesses', required=True)
    parser.add_argument('--dataset-manifest', required=True)
    parser.add_argument('--output', required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    lex = Lexicon.from_files(args.solutions, args.guesses)
    provenance = reconstruct_and_validate_train_targets(args.dataset_manifest, lex)
    train_targets = provenance['train_targets']

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text('\n'.join(train_targets) + '\n')

    print(f"Reconstructed train targets: {len(train_targets)}")
    print(f"Written to: {output_path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
