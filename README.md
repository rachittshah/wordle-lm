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

## Model Readiness

The core engine and expert teacher are implemented, and the r1 pipeline has
now been exercised end to end. The 350M learned policy is still not ready for
use. Teacher-forced loss is a training health signal only; promotion is
decided by raw, closed-loop games.

| Artifact | Evaluation boundary | Raw closed-loop result | Status |
|---|---|---|---|
| Minimax-15 expert | All 2,315 classic targets; exact candidate engine available | 2,315/2,315 solved, mean 3.466, p95 4, max 5, zero invalid | Teacher/reference, not an LM result |
| Untuned LFM2.5-350M 4-bit | Consumed 348-target test reference; raw-history greedy decoding | 0/348 solved, 100% invalid attempts | Not playable; pretraining reference only |
| r0 QLoRA checkpoints | Full 347-target validation at steps 100/400/600 | 0/347 solved at every checkpoint; repeat collapse | Failed promotion |
| r1 fresh-base DAgger QLoRA | Full 347-target validation at every 100-step checkpoint from 100 through 1,200 | Best was step 1,200: 3/347 solved, 138 invalid attempts, 782 repeated outputs, 293 games with a repeated valid guess, mean 6.963, p95 7 | Failed promotion |

These rows use different evaluation boundaries, and expert performance is
not directly comparable with LM-only inference. Expert interventions during
DAgger collection are never counted as model solves.

The complete r1 checkpoint ranking and gate evidence are recorded in
[`reports/r1_valid347_sweep.json`](reports/r1_valid347_sweep.json). An LM
checkpoint is promotable only after the full 347-target validation
run achieves at least 341 solves, `repeated_output_attempts_count == 0`,
zero repeated valid guesses, zero invalid attempts, failures-as-7 mean at
most 3.8, and p95 at most 5 using raw-history, temperature-zero greedy
decoding, `max_new_tokens=8`, and outer-whitespace stripping only.
No rescue, candidate assistance, lexicon constraint, regex salvage, or test
feedback may influence promotion. Because the test split was consumed for
the base reference, an independent post-training estimate requires a newly
frozen holdout or external profile; this protocol does not repeatedly score
the existing test split.

The offline [r1 conditioning audit](reports/r1_conditioning_audit.json)
shows that this is not just closed-loop state novelty. At the first
post-opener state, 345/347 validation occurrences were represented in the
training package, yet step 1,200 selected the stored teacher action only
80/345 times (step 400: 1/345). The package itself placed 5,784/8,192 rows
on singleton-candidate states and only 503/8,192 at turns 0–1. The next
experiment must rebalance early, nonterminal history signal and measure
exact action conditioning; extending the same r1 objective is not enough.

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
  "state_hash": "<sha256 of versioned prompt/history state>",
  "raw_prompt": "# Wordle Game\n\n",
  "raw_completion": "vivid",
  "prompt_mode": "raw-history",
  "guesses": [],
  "feedbacks": [],
  "candidate_count": 2315,
  "candidate_sha256": "<sha256 of canonical remaining candidates>"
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

Checkpoint selection uses raw closed-loop performance on the **validation**
split only; validation loss can stop a broken run but cannot rank or promote
checkpoints. The DAgger collector rolls out and labels the frozen **train**
split exclusively. The package builder reads frozen validation records only
to verify and byte-copy `valid.jsonl`; it never mixes or relabels them.
Neither component opens `test.jsonl`. The **test** split stays locked and is
evaluated exactly once, as the single pre-training reference baseline
captured in `reports/lfm2_350m_base_raw.json`; it must not be used for
checkpoint selection, hyperparameter tuning, or repeated evaluation.

The completed train-only r1 collection and builder materialized an
exact 8,192-record training package: 32 opener examples, 4,064 balanced
expert non-root examples, and 4,096 train-only DAgger-collected examples. It
copies only the frozen validation JSONL after byte-hash verification and
deliberately omits `test.jsonl`. The realized DAgger allocation was 1,024
invalid-rescue, 1,599 repeat-rescue, 1,229 novel-legal disagreement, and 244
agreement/other records after deterministic capacity redistribution.
Insufficient total capped state capacity still fails closed rather than
changing the 4,096-record pool quota.

The r2 history-contrast builder creates two aligned packages under
`artifacts/datasets/classic_sft_r2_history_ablation`, with exactly 4,096
training rows per arm. Each arm contains 2,048 shared rows: 32 root rows, 512
turn-1 non-singleton rows (cap 5), 992 later non-singleton rows (cap 2), and
512 unique singleton rows. The other 2,048 rows come from 1,024 pair tickets,
each expanded to two adjacent slots: the contrast arm uses `[anchor,
successor]`, while the anchor-control arm uses `[anchor, anchor]`. The cap of
5 applies to pair tickets, not rows, so an anchor may occur 10 times in the
control arm. These are composition counts, not contiguous file regions. Both
packages copy the locked validation split and omit `test.jsonl`. Under pinned
MLX-LM 0.31.1 semantics, every strict chat row has the same one-key item
length and stable length sorting preserves JSONL order. Launch preflight must
still inspect the installed source and prove identical batch-index and
masked-target streams across arms before causal training.

```bash
python3 scripts/build_r2_history_contrast_dataset.py
```

The matched r2 experiment continues both arms from the exact r1 step-1,200
adapter with fresh AdamW state. Each arm runs 400 updates at `1e-5`, saving
every 100 updates and sampling validation loss at MLX-LM's configured
100-iteration cadence. The joint launch gate binds both package and adapter
identities, inspects the installed MLX-LM 0.31.1 source, runs its own
`ChatDataset.process` path, and proves identical batch indices and assistant
target tokens before either arm starts. Each training child repeats the
attestation immediately before MLX-LM loads a private, byte-verified, read-only
snapshot containing only the pinned model, resume weights, and train/validation
files. The evidence report records the snapshot identity plus per-arm
completion, return code, and output hashes:

```bash
python3 scripts/preflight_r2_history_ablation.py \
  --contrast-config configs/lfm2_350m_qlora_r2_history_contrast.yaml \
  --control-config configs/lfm2_350m_qlora_r2_anchor_control.yaml \
  --model-path /path/to/pinned/LFM2.5-350M-MLX-4bit/snapshot \
  --output reports/r2_history_ablation_preflight.json \
  --launch
```

Under the pinned seed-42 schedule, 400 eight-row batches expose 3,200 unique
rows per arm, including 804 treatment-variant/control-variant slots; 896 rows
remain outside this intentionally matched partial epoch. This is a controlled
history-conditioning experiment, not a promotion claim: the r1 checkpoint
failed frozen closed-loop validation, and r2 promotion still depends on the
same full 347-target validation gate with the test split locked.

```bash
python scripts/build_mixed_dataset.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --matrix-cache cache/classic_patterns.json \
  --dagger-states artifacts/dagger/r1/states.jsonl \
  --dagger-manifest artifacts/dagger/r1/manifest.json \
  --output-dir artifacts/datasets/classic_sft_r1_dagger

python scripts/preflight_r1_training.py \
  --config configs/lfm2_350m_qlora_r1_dagger.yaml \
  --model-path /path/to/pinned/LFM2.5-350M-MLX-4bit/snapshot \
  --output reports/r1_train_preflight.json \
  --launch
```

The preflight uses MLX-LM 0.31.1's own `ChatDataset.process` path. It fails
before launch if train/validation files or hashes differ from the canonical
package, `test.jsonl` exists, the base/tokenizer identity differs from the
collection model, any row would be truncated or lose all supervised tokens,
the repository is dirty, or the fresh adapter output path already exists.
`--launch` re-hashes all inputs after atomically writing the evidence report,
then replaces the preflight process with MLX-LM using only the attested config
and local model path; this is the canonical launch path.

The canonical r1 run completed all 1,200 training steps and produced a saved
checkpoint every 100 steps. Every checkpoint then received the same full,
manifest-verified raw-history validation evaluation (`temp=0`, greedy,
`max_new_tokens=8`, six turns, no rescue or candidate assistance). Step 1,200
ranked first with 3/347 solves, but failed every promotion check. The test
split remained locked throughout training and checkpoint evaluation.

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
