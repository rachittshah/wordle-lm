# Wordle LM Training Strategy

## Overview

This document describes the training pipeline for language models to play Wordle, including data generation, mode selection, leakage boundaries, and current status.

## Prompt Modes

### Raw-History Mode (Recommended)

The canonical mode for LM training. Prompts contain only pure game history without revealing the target word.

**Format:**
```
# Wordle Game

Turn 1: abbey -> BYBBB
Turn 2: speed -> GGGGG
```

**Characteristics:**
- No information about target word
- Pure constraint satisfaction problem
- Models must deduce remaining candidates from feedback patterns
- Generalizes to any word list

**Advantages:**
- No accidental target leakage
- Realistic Wordle solving
- Separates guess quality from word list specifics
- Better for transfer learning

### Candidate-Assisted Mode

Alternative mode providing remaining valid candidates. Used for analysis and auxiliary training.

**Format:**
```
# Wordle Game

Turn 1: abbey -> BYBBB

Remaining candidates (234): eerie, speed, vivid, civic, robot, ...
```

**Characteristics:**
- Includes enumerated remaining solutions
- Makes next-guess prediction simpler
- Useful for auxiliary objectives or structured prediction

**Disadvantages:**
- Requires word list at inference time
- Candidate list can be very long
- Not suitable for real-time Wordle bots

## Data Leakage Boundaries

### Target Word Isolation

The hidden target word is **never** included in prompts, even indirectly:
- No mention of target word name
- No character hints specific to target
- Feedback patterns alone determine constraints

### Split Integrity (Target-Grouped)

Train/validation/test splits are created at the **target word level**:
- All trajectories/episodes for a given hidden target word go to the same split
- No hidden target word appears in multiple splits
- This prevents **hidden-target episode overlap**: no episode in val/test has
  a hidden target that was also a hidden target in train

This is a narrower guarantee than "no overlap of any kind." It is
**expected and unavoidable**, not a bug, that:
- **Partially observed prompt/state overlap** occurs: the same early-turn
  guess/feedback history (e.g. `Turn 1: soare -> BBBBB`) can appear as a
  prefix in episodes across different splits, since it says nothing about
  which split's hidden target produced it.
- **Completion-vocabulary overlap** occurs: the guess vocabulary and the
  solution vocabulary overlap by design in Wordle, so a word used as a
  guess completion in one split's episodes can also be the hidden target
  word of an episode in another split. Heldout target spellings are **not**
  guaranteed to be absent as guess/completion tokens elsewhere in the data;
  only their role as a *hidden target being solved for* is split-isolated.

**Example:**
```
Train targets: {abbey, alice, allow, angel, ...} (70%)
Val targets: {amber, apple, apply, arise, ...} (15%)
Test targets: {armor, arrow, artist, bacon, ...} (15%)
```

### Prompt/Completion Structure

- **Prompt**: Game history (guesses + feedbacks) - never includes target
- **Completion**: Next guess word to make (always a valid 5-letter word from allowed_guesses)

## Duplicate Handling

### Across Splits
No duplicates allowed between train/val/test **as hidden targets**:
- If a word is used as a hidden target in training data, it is not used as
  a hidden target in validation/test
- This does not remove prompt/state or completion-vocabulary overlap (see
  Split Integrity above); it isolates only the hidden-target label
- Ensures honest evaluation metrics with respect to hidden-target identity

### Within Splits
Duplicates allowed within a split:
- Same target word may appear multiple times in same trajectory trajectory
- Different guesses lead to different feedback patterns
- Each trajectory is a valid training example

## Implementation Details

### Data Generation Pipeline

1. **Lexicon Loading**: Load solutions (targets) and allowed guesses
2. **Expert Policy Instantiation**: Create deterministic solver
3. **Trajectory Generation**: Run expert policy for each solution
   - Records all guesses and feedbacks
   - Builds raw-history prompt (no target)
   - Determines next action (completion)
4. **Train/Val/Test Split**: Group by target, assign deterministically
5. **Serialization**: Save as JSONL with manifest

### Expert Policy

The expert policy is a deterministic single-ply heuristic, not an
optimal/exhaustive search. Above `endgame_threshold` remaining candidates
(default 15), it scores guesses by:
1. **Entropy**: Information gain from pattern distribution
2. **Expected Survivors**: Sum of squared bucket sizes / candidate count
3. **Worst Bucket Size**: Size of the largest feedback-pattern bucket
4. **Candidate Preference**: Prioritize words that are valid solutions
5. **Lexical Tie-Break**: Alphabetical order for determinism

At or below `endgame_threshold` remaining candidates, it switches to an
**entropy + late-game-minimax heuristic** — still a one-ply heuristic, not
a proof of turn-optimal play — that reorders the same signals to prioritize
bounding the worst case:
1. **Smallest Worst Bucket Size**
2. **Smallest Expected Survivors**
3. **Highest Entropy**
4. **Candidate Preference**
5. **Lexical Tie-Break**

`endgame_threshold` is configurable (`configs/base.yaml: expert.endgame_threshold`,
CLI `--endgame-threshold`, or the `ExpertPolicy(endgame_threshold=...)`
constructor argument); pass `None`/`0` to disable the switch entirely.

This ensures:
- Deterministic, reproducible trajectories
- High quality training data
- Realistic Wordle gameplay
- No randomness that might leak information

### Decision Example Format

Decision examples are training instances that predict the next guess given current game state:

```json
{
  "target": "eerie",
  "episode_id": "eerie",
  "turn": 0,
  "state_hash": "<sha256 of the canonical versioned state payload>",
  "raw_prompt": "# Wordle Game\n\n",
  "raw_completion": "vivid",
  "prompt_mode": "raw-history"
}
```

- **target**: Hidden solution word (for audit only, never in prompts)
- **episode_id**: Unique trajectory identifier
- **turn**: Turn number (0-indexed)
- **state_hash**: SHA-256 of `wordle_lm.data.build_state_payload(guesses, feedbacks, prompt_mode)`
  — a versioned, canonical JSON object containing `schema_version`
  (`wordle_lm.data.STATE_SCHEMA_VERSION`), the explicit `prompt_mode`, the
  SHA-256 of the exact `SYSTEM_PROMPT` in effect, and the ordered full
  `guesses`/`feedbacks` lists. Two states only share a `state_hash` if all
  of those match exactly; `compute_state_hash` fails closed if
  `guesses`/`feedbacks` differ in length or contain malformed entries.
- **raw_prompt**: Game history (turns 0 through turn-1)
- **raw_completion**: Expert's next guess choice
- **prompt_mode**: Explicit; defaults to `"raw-history"` everywhere in this
  codebase (`wordle_lm.data.DEFAULT_PROMPT_MODE`). `"candidate-assisted"`
  produces a different `state_hash` for the same guess/feedback history.

### DAgger Collection: Aggregated States and Episode Outcomes

DAgger-collected training states (`aggregate_training_examples`) are keyed
by `state_hash` alone (not `(state_hash, teacher_action)`): since
`state_hash` is now a canonical hash of the full ordered history, any two
occurrences sharing one MUST agree on prompt, prompt_mode, turn, guesses,
feedbacks, candidate identity (`candidate_sha256`/`candidate_count`), and
`teacher_action` — any mismatch is raised as a hash-collision-grade
integrity failure rather than silently disambiguated. Each aggregated entry
also carries `episodes`, `behavior_counts`, `raw_proposal_counts`,
`executed_action_counts`, `executed_source_counts`, and
`student_expert_agree`/`student_expert_disagree` counters.

Per-episode and manifest outcomes never use a bare `solved`/`solved_count`
field. Episodes report `intervention_solved` (expert had to rescue at least
once during a solve), `rescue_free_solved` (solved with zero rescues),
`had_rescue`, `rescue_count`, `terminal_action`/`terminal_action_source`,
`intervention_turns`, and `raw_counterfactual_solve` (either
`"unobservable_after_intervention"` when a rescue occurred — we do not
claim to know what the student would have done had it not been
intervened on — or `"not_applicable_no_intervention"` when it never was).
The collection manifest's `episode_outcomes` aggregates these same honest
fields (`rescue_free_solved`, `intervention_solved`, `games_with_rescue`,
`total_rescue_count`, `unsolved`).

## Checkpoint Selection and Test-Split Locking

Checkpoint selection uses raw closed-loop performance on the **validation**
split exclusively. Validation loss may stop a broken run, but it cannot rank
or promote checkpoints. `scripts/collect_dagger.py` reconstructs, rolls out,
and labels the frozen **train** split only. `scripts/build_mixed_dataset.py`
reads frozen validation records only to hash-check and byte-copy
`valid.jsonl`; those records are never mixed, relabeled, or used for DAgger.
Neither script opens `test.jsonl`. The existing test split was consumed once
for the pre-training reference in `reports/lfm2_350m_base_raw.json`; it is
not repeatedly evaluated. A final independent post-training estimate needs
a newly frozen holdout or external profile.

## Quality Assurance

### Validation Checks

1. **Feedback Validity**: All feedbacks are valid (B/Y/G only)
2. **Constraint Consistency**: Feedbacks match guesses against targets
3. **No Repeated Guesses**: Each trajectory has unique guesses
4. **Solved Verification**: Terminal feedback is GGGGG if solved
5. **Target Isolation**: Target word never appears in prompts

### Metrics Computed

- **Solve Rate**: Fraction of targets solved within 6 turns
- **Turn Distribution**: Histogram of solving turns
- **Mean/Median/p95/Max Turns**: Statistics for solved targets
- **Failure Analysis**: Targets that couldn't be solved
- **Quality Rates**: Invalid feedback, repeated guesses, inconsistencies

## Current Status

### Implemented ✓

- Core game logic (scoring, pattern encoding)
- Lexicon management with word validation
- Expert policy with entropy-based selection
- Deterministic trajectory generation
- Train/val/test splitting with target grouping
- Raw-history prompt generation
- Closed-loop game evaluation
- Train-only DAgger collection and deterministic r1 package construction
- Fail-closed MLX-LM launch preflight with exact model/data identities
- Full 12-checkpoint r1 closed-loop validation sweep
- Comprehensive test suite
- CLI for all operations
- Apache 2.0 licensing

### Data Integrity Features ✓

- SHA-256 hashes for lexicon components (solutions, guesses)
- Separate hashes for each split (integrity verification)
- Manifest format with complete metadata
- Deterministic sorting (reproducible outputs)
- Lexicon hash validation when loading cached patterns

### Known Limitations

1. **Lexicon Size**: Currently tested on small word lists (<10k words)
2. **Performance**: Pure-Python without NumPy scales to ~5k words reasonably
3. **NumPy Acceleration**: Optional but recommended for larger datasets
4. **Candidate Display**: Candidate-assisted mode may show long lists (>10 words abbreviated)
5. **Learned Policy Readiness**: The best r1 checkpoint solved only 3/347
   validation games and remains dominated by repeated/non-adaptive outputs

## Usage Examples

### Generate Clean Training Data

```bash
# Generate expert trajectories (no target in prompts)
python -m wordle_lm.cli generate \
  --solutions solutions.txt \
  --guesses guesses.txt \
  --output trajectories.jsonl

# Create splits with no target overlap
python -m wordle_lm.cli split \
  --solutions solutions.txt \
  --guesses guesses.txt \
  --output-dir data/splits \
  --seed 42
```

### Evaluate Quality

```bash
# Run expert policy on all targets, compute metrics
python -m wordle_lm.cli eval-expert \
  --solutions solutions.txt \
  --guesses guesses.txt \
  --output metrics.json
```

### Collect TRAIN-ONLY DAgger Recovery Data

`scripts/collect_dagger.py` runs closed-loop rollouts against the **train**
split reconstructed from `--dataset-manifest`'s seed/train_ratio/val_ratio
(via `wordle_lm.provenance.reconstruct_and_validate_train_targets`),
emitting one positive expert label at every observed state and executing
novel legal student actions off-policy while rescuing invalid/repeated
outputs via the expert (never counted as raw student behavior). It never
reads validation/test targets: `--dataset-manifest` is required (not
optional), its lexicon/split hashes and pairwise disjointness are verified
against the current lexicon before any rollout runs, and collection uses
exactly the reconstructed train split — a `--targets-file` is an optional
*extra* equality check, never a way to choose or narrow the collected set.
Use `scripts/export_train_targets.py` to materialize that reconstructed
train list to a file for inspection.

Repeat handling is an explicit collection policy. The default
`--repeat-policy rescue` preserves the r1 behavior above. The opt-in
`--repeat-policy execute` always rescues invalid outputs but executes a legal
repeated guess, appends its feedback to the observable history, and records
`behavior=repeat_output_executed` with
`executed_source=student_repeat`. This produces teacher-labelled states that
actually contain repeated rows for an r2 history-conditioning experiment.
New collection manifests bind this choice under schema v2; schema-v1
manifests remain readable and mean `repeat_policy=rescue`.

```bash
python scripts/export_train_targets.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --output artifacts/dagger/train_targets.txt

python scripts/collect_dagger.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --source-split train \
  --student expert-mirror \
  --output artifacts/dagger/states.jsonl \
  --episodes-output artifacts/dagger/episodes.jsonl \
  --manifest-output artifacts/dagger/manifest.json
```

The expert-mirror command is an integrity smoke only and is rejected by the
production r1 builder. Full r1 collection uses the packaged r0 step-600
model student and writes the paths consumed by the builder:

```bash
python scripts/collect_dagger.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --source-split train \
  --student model \
  --model-path /path/to/pinned/LFM2.5-350M-MLX-4bit \
  --adapter-path artifacts/checkpoints/lfm2_350m_qlora_r0_step_600 \
  --matrix-cache cache/classic_patterns.json \
  --temp 0.0 \
  --output artifacts/dagger/r1/states.jsonl \
  --episodes-output artifacts/dagger/r1/episodes.jsonl \
  --manifest-output artifacts/dagger/r1/manifest.json
```

For the bounded r2 repeat-history variant, run the same command against the
pinned r1 student with `--repeat-policy execute` and distinct `r2` output
paths. Do not reuse or overwrite the canonical r1 artifacts.

For a real model student, collection must use greedy decoding
(`--temp 0.0`, enforced) so runs are reproducible:

```bash
# One-decision smoke of the real model-student path. The collector still
# proves the full train split, but max-turns=1 plus the root decision cache
# means the model generates the identical root decision only once.
python scripts/collect_dagger.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --source-split train \
  --student model \
  --model-path <local-mlx-model-dir> \
  --adapter-path artifacts/checkpoints/lfm2_350m_qlora_r0_step_600 \
  --matrix-cache cache/classic_patterns.json \
  --temp 0.0 \
  --max-turns 1 \
  --output /tmp/dagger_smoke_states.jsonl \
  --episodes-output /tmp/dagger_smoke_episodes.jsonl \
  --manifest-output /tmp/dagger_smoke_manifest.json
```

`scripts/build_mixed_dataset.py` materializes an exact, deterministic r1
package after successful collection. The default 8,192-record training
corpus contains 32 root/opener records, 4,064 expert non-root records, and
4,096 DAgger-collected records.
Every non-root state is capped at four copies. DAgger sampling targets 25%
invalid-rescue, 25% repeat-rescue, 30% novel-legal learner/expert
disagreement, and 20% agreement/other states, then balances across turn and
candidate-count bins. Capacity shortages are deterministically redistributed
and recorded; insufficient total capped capacity fails closed.

The output directory contains strict messages-only `train.jsonl`, aligned
`train_provenance.jsonl`, a byte-identical hash-verified copy of the frozen
`valid.jsonl`, and `manifest.json`. It never opens or packages `test.jsonl`.

```bash
python scripts/build_mixed_dataset.py \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --matrix-cache cache/classic_patterns.json \
  --dagger-states artifacts/dagger/r1/states.jsonl \
  --dagger-manifest artifacts/dagger/r1/manifest.json \
  --output-dir artifacts/datasets/classic_sft_r1_dagger
```

### r2 Paired History-Contrast Package

`scripts/build_r2_history_contrast_dataset.py` writes the paired experiment
to `artifacts/datasets/classic_sft_r2_history_ablation`. Its contrast and
anchor-control arms each contain exactly 4,096 training rows. Of those, 2,048
are shared sampling units with fixed quotas: 32 root rows, 512 turn-1
non-singleton rows capped at 5 copies, 992 later non-singleton rows capped at
2 copies, and 512 singleton rows sampled uniquely. These quotas describe
package composition, not leading or otherwise contiguous row regions.

The remaining 2,048 rows in each arm are generated from 1,024 pair tickets.
Each ticket occupies two adjacent slots: `[anchor, successor]` in the
contrast arm and `[anchor, anchor]` in the control arm. The cap of 5 is a
pair-ticket cap rather than a row or state cap; consequently, the same
control anchor may appear in 10 rows. Both arms byte-copy the frozen
validation data and have no test split. With pinned MLX-LM 0.31.1,
`CacheDataset.itemlen` gives every strict one-key chat record the same length,
so stable length sorting preserves JSONL order. Launch preflight must inspect
the exact installed source and prove identical batch-index and masked-target
streams across arms before causal training.

```bash
python3 scripts/build_r2_history_contrast_dataset.py
```

Both r2 arms resume the exact selected r1 step-1,200 LoRA weights, but MLX-LM
constructs a fresh AdamW optimizer after loading those weights. The two
400-update configs are identical except for their dataset and adapter-output
paths. They use seed 42, batch size 8, prompt masking, a 256-token limit, and
`1e-5` learning rate, with validation-loss health checks and checkpoints every
100 configured iterations. MLX-LM measures validation before updates 0, 99,
199, 299, and 399, while checkpoint files bind updates 100, 200, 300, and 400.

The only canonical launch path is the joint preflight:

```bash
python3 scripts/preflight_r2_history_ablation.py \
  --contrast-config configs/lfm2_350m_qlora_r2_history_contrast.yaml \
  --control-config configs/lfm2_350m_qlora_r2_anchor_control.yaml \
  --model-path /path/to/pinned/LFM2.5-350M-MLX-4bit/snapshot \
  --output reports/r2_history_ablation_preflight.json \
  --launch
```

The gate hashes the installed MLX-LM implementation, proves resume weights
load before fresh optimizer construction, and reconstructs the exact stable
length-sort and NumPy batch permutation. The seed-42 schedule consumes 400 of
512 full eight-row batches: 3,200 unique rows, including 804 aligned
treatment/control variant slots, with 896 rows intentionally unexposed. It
also runs MLX-LM's own chat processing to reject truncation, unmasked prompts,
empty supervision, or any assistant-suffix mismatch between arms. Frozen
validation has 150 full batches plus six dropped rows; each configured loss
check samples 25 batches (200 rows). Loss is only a run-health signal. All
saved checkpoints still require full 347-target raw-history closed-loop
validation, and the test split remains locked.

The parent launcher copies the fully attested model, resume weights, and both
train/validation arms into one private, byte-verified, read-only snapshot with
an exact inventory and no `test.jsonl`. Each child repeats the commit, config,
package, checkpoint, model, runtime, and test-lock checks, rehashes that
snapshot, and then makes MLX-LM load only the snapshot paths. The durable report
transitions through ready, running, failed, or completed states and records the
snapshot identity, each child's return code, and exact adapter-output hashes,
so a partial two-arm run cannot look like a completed launch.

The primary r1 experiment starts a fresh adapter from the 4-bit base using
`configs/lfm2_350m_qlora_r1_dagger.yaml`. This avoids treating r0's repeat
attractor as a useful initialization. Validation loss is monitored during
training, but checkpoints are selected only by raw closed-loop validation.

Before launch, run the exact MLX-LM tokenizer/data gate. It checks the
canonical package hashes, requires `test.jsonl` and the target adapter path
to be absent, binds the pinned local base/tokenizer to collection identity,
and rejects truncation, prompt-mask prefix mismatches, or zero-target rows:

```bash
python scripts/preflight_r1_training.py \
  --config configs/lfm2_350m_qlora_r1_dagger.yaml \
  --model-path /path/to/pinned/LFM2.5-350M-MLX-4bit/snapshot \
  --output reports/r1_train_preflight.json \
  --launch
```

The launch flag atomically records the evidence, re-hashes every protected
input, verifies that the report is the only worktree change, and immediately
executes MLX-LM with the attested config and local model snapshot.

### r1 Execution Result

The canonical r1 experiment completed end to end. Collection covered all
1,620 reconstructed train targets and yielded 7,237 expert labels over 3,006
unique states. The deterministic 8,192-record package contained 4,096 expert
and 4,096 DAgger records; the frozen 1,206-record validation JSONL was copied
byte-for-byte, and no test records were read or packaged.

Fresh-base QLoRA training completed all 1,200 steps. Validation loss fell from
11.417 before training to 1.798 at step 1,200, but loss was used only as a
health signal. All 12 saved checkpoints (steps 100 through 1,200) were ranked
using full 347-target, raw-history, greedy closed-loop validation. Step 1,200
ranked first but solved only 3/347 games, with 138 invalid attempts, 782
repeated output attempts, repeated valid guesses in 293 games, a
failures-as-7 mean of 6.963, and p95 of 7. It failed every promotion check and
is not ready for use. The complete evidence is in
[`reports/r1_valid347_sweep.json`](../reports/r1_valid347_sweep.json); the test
split remained locked and was not used for checkpoint selection.

An offline audit then bound all 8,192 chat rows to their provenance,
independently replayed all 3,373 unique candidate states, verified 68,841
episode-lineage links against the frozen train split, and reconstructed all
12 validation traces. The package was heavily skewed toward easy late
states: 5,784 rows (70.6%) had one candidate left, while only 503 (6.1%)
were at turns 0–1 and only 786 (9.6%) had at least five candidates. At the
first post-opener state, 345/347 validation occurrences were train-seen, but
step 400 matched the stored teacher action on only 1/345 and step 1,200 on
80/345. This isolates inadequate history conditioning and early-state
weighting from simple unseen-state distribution shift.

Reproduce the read-only audit without loading a model or generating new
outputs:

```bash
python scripts/audit_r1_conditioning.py \
  --preflight-report reports/r1_train_preflight.json \
  --package-dir artifacts/datasets/classic_sft_r1_dagger \
  --sweep-report reports/r1_valid347_sweep.json \
  --solutions data/classic/solutions.txt \
  --guesses data/classic/allowed_guesses.txt \
  --dataset-manifest data/classic_sft_v1/manifest.json \
  --output reports/r1_conditioning_audit.json
```

The audit never opens `test.jsonl`. Its result rules out simply extending
the same r1 run: r2 must increase early/nonterminal coverage, preserve
history-sensitive contrast, and gate on exact teacher-action agreement and
closed-loop behavior rather than token loss.

## Future Enhancements

- [ ] Streaming data generation for very large word lists
- [ ] Parallel trajectory generation
- [ ] Candidate compression (show only representative examples)
- [ ] Score distribution analysis
- [ ] Failure mode analysis and categorization
- [ ] LM fine-tuning examples
- [ ] Interactive solver demo

## References

- Wordle game rules: https://www.nytimes.com/games/wordle
- Information theory for game solving: Shannon entropy, mutual information
- Decision tree learning: Information gain and entropy splitting
