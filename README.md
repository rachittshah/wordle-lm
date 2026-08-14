# Wordle Language Model

A comprehensive Wordle game implementation with expert policy, trajectory generation, and training infrastructure for language models.

## Features

- **Game Engine**: Full Wordle game implementation with accurate scoring and pattern feedback
- **Expert Policy**: Deterministic expert solver using entropy-based guess selection
- **Data Generation**: Automatic trajectory generation for training language models
- **Evaluation Framework**: Closed-loop game runner with comprehensive metrics
- **Training Infrastructure**: Train/validation/test split with manifest tracking
- **Prompt Templates**: Raw-history and candidate-assisted modes for LLM training
- **NumPy Acceleration**: Optional NumPy backend for pattern matrix (with pure-Python fallback)

## Installation

```bash
pip install -e .
```

For development with testing:

```bash
pip install -e ".[dev]"
```

## Lexicon Acquisition

### Classic Profile (MIT-licensed)

The classic Wordle lexicons are available from the MIT-licensed [alex1770/wordle](https://github.com/alex1770/wordle) repository. To fetch and verify them:

```bash
python3 scripts/fetch_classic_lexicon.py
```

This downloads and normalizes:
- **allowed_guesses.txt** (12,972 words): All valid guesses from wordlist_orig_all
- **solutions.txt** (2,315 words): Hidden solutions from wordlist_orig_hidden

All lexicon files are gitignored. The fetch script verifies exact SHA-256 hashes and word counts, failing closed if anything drifts.

**Profile Declaration:** See [profiles/classic.json](profiles/classic.json) for complete provenance including commit SHA, license URL, and verification hashes.

### NYT Profile (Proprietary)

The original New York Times Wordle uses a different lexicon. Instructions for acquiring NYT lexicons are outside the scope of this repository due to licensing constraints.

## Quick Start

### Run Expert Solver Demo

```bash
python -m wordle_lm.cli engine-demo \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --target eerie
```

### Generate Expert Decision Examples

```bash
python -m wordle_lm.cli generate \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --output examples.jsonl
```

### Create Train/Val/Test Split

```bash
python -m wordle_lm.cli split \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --output-dir data/splits
```

### Prepare Dataset for MLX-LM Training

```bash
python -m wordle_lm.cli prepare-data \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --output-dir data/dataset
```

### Evaluate Expert Policy

```bash
python -m wordle_lm.cli eval-expert \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --output metrics.json
```

### Evaluate Random Policy

```bash
python -m wordle_lm.cli eval-random \
  --solutions tests/fixtures/solutions.txt \
  --guesses tests/fixtures/allowed_guesses.txt \
  --output metrics.json
```

## Modules

### `game.py`
Core game logic: word validation, scoring, feedback encoding/decoding.

### `lexicon.py`
Lexicon management with solutions and allowed guesses. Includes filtering by pattern and manifest generation with SHA-256 hashes.

### `patterns.py`
Feedback matrix caching with optional NumPy uint8 backend. Validates lexicon consistency via hash comparison.

### `expert.py`
Deterministic single-ply heuristic expert policy — not an optimal/exhaustive
solver. Above `endgame_threshold` remaining candidates (default 15), it uses
an entropy-first objective:
1. Entropy (information gain)
2. Expected survivors
3. Worst bucket size
4. Candidate preference (prefer solutions over non-solutions)
5. Lexical tie-break

At or below `endgame_threshold` remaining candidates, it switches to an
**entropy + late-game-minimax heuristic** (still one-ply, not a proven
turn-optimal search) that reorders the same signals to bound the worst case:
1. Smallest worst-case feedback bucket
2. Smallest expected survivors
3. Highest entropy
4. Candidate preference
5. Lexical tie-break

Pass `endgame_threshold=None` (or `0` via the CLI/config) to disable the
switch and always use the entropy-first objective.

### `split.py`
Stable train/validation/test split with target-based grouping: no *hidden
target* (the word being solved for) is assigned to more than one split, so
no episode's hidden-target identity leaks across splits. This does **not**
mean heldout target spellings never occur elsewhere in the data: partially
observed prompt/state overlap (e.g. the same early-turn guess/feedback
history appearing in two episodes with different hidden targets) and
completion-vocabulary overlap (a word used as a guess completion in one
split can be a target word in another split) are both expected and
unavoidable, since the guess vocabulary and the solution vocabulary
overlap by design in Wordle. Includes manifest with SHA-256 hashes and counts.

### `prompts.py`
Prompt builders for two modes:
- **raw-history**: Pure game history without target word
- **candidate-assisted**: Includes remaining candidate solutions

### `data.py`
Expert trajectory generation grouped by hidden target. Produces JSONL with prompt/completion pairs and auditable metadata. No target word in prompts.

### `evaluate.py`
Closed-loop game runner (≤6 turns) with metrics:
- Solve rate and failure counts
- Solved-only: mean, median, p95, max turns
- Turn distribution histogram
- Quality checks: invalid feedback, repeated guesses, constraint inconsistency
- Failure target tracking

### `cli.py`
Command-line interface with argparse:
- `engine-demo`: Demonstrate expert solver
- `split`: Create dataset splits
- `generate`: Generate expert trajectories
- `eval-expert`: Evaluate expert policy metrics

## Data Formats

### Decision Example JSONL
```json
{
  "target": "eerie",
  "episode_id": "eerie",
  "turn": 0,
  "state_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "raw_prompt": "# Wordle Game\n\n",
  "raw_completion": "vivid",
  "prompt_mode": "raw-history"
}
```

Each line is a decision example for predicting the next guess given game history.

### MLX-LM Chat Format JSONL (from prepare-data)

This is the actual system+user+assistant record shape written to
`data/classic_sft_v1/{train,valid,test}.jsonl` (SYSTEM_PROMPT text
abbreviated here for readability; the real prompt is verbatim in the data
files and in `wordle_lm/prompts.py`):
```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are playing classic Wordle. The secret target is a single lowercase five-letter English word. [...] Respond with exactly one lowercase five-letter word and nothing else."
    },
    {
      "role": "user",
      "content": "# Wordle Game\n\nTurn 1: vivid -> BBBGB\n"
    },
    {
      "role": "assistant",
      "content": "speed"
    }
  ]
}
```

### Manifest (Split)
```json
{
  "seed": 42,
  "train_ratio": 0.7,
  "val_ratio": 0.15,
  "test_ratio": 0.15,
  "splits": {
    "train": {
      "count": 3500,
      "path": "data/splits/train.jsonl",
      "sha256": "..."
    }
  }
}
```

## Training Strategy

See [docs/TRAINING_STRATEGY.md](docs/TRAINING_STRATEGY.md) for details on:
- Raw-history vs candidate-assisted modes
- Leakage boundaries and data integrity
- Duplicate handling across splits
- Current implementation status

Checkpoint selection uses the **validation** split only. DAgger-style
recovery-data collection (`scripts/collect_dagger.py`,
`scripts/build_mixed_dataset.py`) is **train-only**: it reconstructs and
rolls out against the frozen train split exclusively and never reads or
labels validation/test states. The **test** split stays locked and is
evaluated exactly once, as the single pre-training reference baseline
captured in `reports/lfm2_350m_base_raw.json`; it must not be used for
checkpoint selection, hyperparameter tuning, or repeated evaluation.

## Testing

Run all tests:

```bash
python -m unittest discover -s tests -v
```

Run specific test module:

```bash
python -m unittest tests.test_expert -v
```

## Requirements

- Python >=3.11
- NumPy (optional, for performance)

## License

Apache License 2.0 - See LICENSE file for details.

## Architecture Decisions

1. **Deterministic Expert Policy**: Enables reproducible training data generation and baseline evaluation
2. **Entropy-Based Selection**: Maximizes information gain to minimize worst-case scenarios
3. **Candidate Grouping**: Ensures no target leakage between train/val/test splits
4. **Separate Hashes**: Each component (solutions, guesses) has independent SHA-256 for audit trails
5. **Pure-Python Fallback**: NumPy acceleration optional but all core logic works without it
