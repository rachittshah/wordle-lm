import hashlib
import json
from pathlib import Path
from .expert import ExpertPolicy
from .prompts import PromptBuilder, SYSTEM_PROMPT

# Bump whenever the canonical state payload schema changes shape/semantics.
STATE_SCHEMA_VERSION = 2

DEFAULT_PROMPT_MODE = 'raw-history'
VALID_PROMPT_MODES = ('raw-history', 'candidate-assisted')


def system_prompt_sha256():
    """Public: SHA-256 of the exact SYSTEM_PROMPT bytes currently in effect."""
    return hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()


def build_state_payload(guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE):
    """
    Build the canonical, versioned, structured state-identity payload.

    Fails closed (ValueError) if `guesses`/`feedbacks` differ in length or
    contain non-string entries, or if `prompt_mode` is not a recognized mode.
    """
    if prompt_mode not in VALID_PROMPT_MODES:
        raise ValueError(f"Invalid prompt_mode: {prompt_mode!r}")
    guesses = list(guesses)
    feedbacks = list(feedbacks)
    if len(guesses) != len(feedbacks):
        raise ValueError(
            f"guesses and feedbacks must have the same length "
            f"(got {len(guesses)} guesses vs {len(feedbacks)} feedbacks)"
        )
    for g, fb in zip(guesses, feedbacks):
        if not isinstance(g, str) or not isinstance(fb, str):
            raise ValueError(f"guesses/feedbacks entries must be strings, got {g!r}/{fb!r}")
        if len(g) != 5 or len(fb) != 5:
            raise ValueError(f"guesses/feedbacks entries must be length-5 strings, got {g!r}/{fb!r}")

    return {
        'schema_version': STATE_SCHEMA_VERSION,
        'prompt_mode': prompt_mode,
        'system_prompt_sha256': system_prompt_sha256(),
        'guesses': guesses,
        'feedbacks': feedbacks,
    }


def compute_state_hash(guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE):
    """
    Canonical deterministic hash of a game state, based only on the
    observed guess/feedback history (never the target). Shared by expert
    trajectory generation and DAgger rollout collection so both use the
    exact same state identity.

    Hashes a versioned, canonical structured-JSON payload (schema version,
    explicit prompt_mode, SYSTEM_PROMPT SHA-256, and the ordered full
    guesses/feedbacks) so that state identity is bound to the exact
    schema/prompt-mode/system-prompt in effect, not just a flat string.
    Fails closed if guesses/feedbacks differ in length or are malformed.
    """
    payload = build_state_payload(guesses, feedbacks, prompt_mode=prompt_mode)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def verify_state_hash(guesses, feedbacks, expected_hash, prompt_mode=DEFAULT_PROMPT_MODE):
    """Recompute the canonical state hash and assert it equals `expected_hash`."""
    actual = compute_state_hash(guesses, feedbacks, prompt_mode=prompt_mode)
    if actual != expected_hash:
        raise ValueError(
            f"State hash mismatch: expected={expected_hash!r} actual={actual!r} "
            f"(guesses={guesses!r}, feedbacks={feedbacks!r}, prompt_mode={prompt_mode!r})"
        )
    return True


def generate_expert_trajectories(lexicon, use_numpy=None, policy=None, targets=None, endgame_threshold=None):
    """
    Generate expert decision examples for a set of target solutions.

    Emits one decision example BEFORE every expert guess with the current history only.
    Each example is a decision point where the model chooses the next guess.
    Never emits post-GGGGG/COMPLETE/UNSOLVED labels.

    Args:
        lexicon: Lexicon instance
        use_numpy: Pass to ExpertPolicy for performance (ignored if policy given)
        policy: Optional pre-built ExpertPolicy to reuse across calls/splits
        targets: Optional list of target words to generate examples for
            (default: all lexicon solutions, sorted)
        endgame_threshold: Pass to ExpertPolicy when constructing one here
            (ignored if `policy` is given; default: ExpertPolicy's own
            default of 15 when left as None)

    Returns:
        List of decision example dicts, each with:
        - episode_id: Target word (audit metadata only, never written to training files)
        - target: Solution word (audit metadata only, never written to training files)
        - turn: Turn number (audit metadata only)
        - state_hash: Deterministic hash of current game state (audit metadata only)
        - raw_prompt: Raw history prompt (current game state, no target)
        - raw_completion: Next guess the expert will make
        - prompt_mode: 'raw-history'
        - guesses/feedbacks: Ordered observable history (audit metadata)
        - candidate_count/candidate_sha256: Exact remaining-set identity
    """
    if policy is None:
        kwargs = {} if endgame_threshold is None else {'endgame_threshold': endgame_threshold}
        policy = ExpertPolicy(lexicon, use_numpy=use_numpy, **kwargs)
    if targets is None:
        targets = lexicon.sorted_solutions()

    examples = []
    builder = PromptBuilder(mode='raw-history')

    for solution in targets:
        game_result = policy.play_game(solution)
        guesses = game_result['guesses']
        feedbacks = game_result['feedbacks']
        candidates = lexicon.sorted_solutions()

        for turn in range(len(guesses)):
            current_guesses = guesses[:turn]
            current_feedbacks = feedbacks[:turn]

            prompt = builder.build_raw_history_prompt(
                current_guesses, current_feedbacks, include_next=False
            )

            next_guess = guesses[turn]

            state_hash = compute_state_hash(current_guesses, current_feedbacks, prompt_mode='raw-history')

            example = {
                'episode_id': solution,
                'target': solution,
                'turn': turn,
                'state_hash': state_hash,
                'raw_prompt': prompt,
                'raw_completion': next_guess,
                'prompt_mode': 'raw-history',
                'guesses': list(current_guesses),
                'feedbacks': list(current_feedbacks),
                'candidate_count': len(candidates),
                'candidate_sha256': sha256_targets(candidates),
            }
            examples.append(example)

            if feedbacks[turn] != 'GGGGG':
                candidates = lexicon.filter_by_score(
                    candidates, guesses[turn], feedbacks[turn]
                )

    return examples


def save_trajectories_jsonl(trajectories, path):
    """
    Save trajectories to JSONL file (one JSON per line).

    Args:
        trajectories: List of trajectory dicts
        path: Output file path
    """
    with open(path, 'w') as f:
        for traj in trajectories:
            f.write(json.dumps(traj) + '\n')


def load_trajectories_jsonl(path):
    """
    Load trajectories from JSONL file.

    Args:
        path: Input file path

    Returns:
        List of trajectory dicts
    """
    trajectories = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                trajectories.append(json.loads(line))
    return trajectories


def trajectories_to_training_pairs(trajectories):
    """
    Convert trajectories to (prompt, completion) pairs for training.

    Each pair consists of:
    - prompt: Raw history prompt (no target)
    - completion: Next guess

    Args:
        trajectories: List of trajectory dicts

    Returns:
        List of (prompt, completion) tuples
    """
    pairs = []
    for traj in trajectories:
        prompt = traj['raw_prompt']
        completion = traj['raw_completion']
        pairs.append((prompt, completion))
    return pairs


def sha256_file(path):
    """Public: SHA-256 of a file's raw bytes. Shared across data/rollout tooling."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_targets(targets):
    """Public: canonical SHA-256 of a target list (sorted, comma-joined)."""
    return hashlib.sha256(','.join(sorted(targets)).encode()).hexdigest()


# Backwards-compatible private aliases (internal callers below).
_sha256_file = sha256_file
_sha256_targets = sha256_targets


def _sha256_examples(examples):
    data = '\n'.join(
        json.dumps(
            {'raw_prompt': ex['raw_prompt'], 'raw_completion': ex['raw_completion']},
            sort_keys=True,
        )
        for ex in examples
    )
    return hashlib.sha256(data.encode()).hexdigest()


def prepare_dataset(lexicon, output_dir, seed=42, train_ratio=0.7, val_ratio=0.15, use_numpy=None, policy=None,
                     endgame_threshold=None):
    """
    Generate complete dataset for MLX-LM chat training.

    The sorted target (solution) list is split into train/valid/test FIRST,
    then expert decision examples are generated separately for each split
    using one shared ExpertPolicy instance. Training records use MLX chat
    format with system/user/assistant messages; no target metadata is ever
    written into the training messages or files. A separate audit manifest
    records the lexicon manifest and per-split target/example counts,
    hashes, and file SHA-256 digests.

    Args:
        lexicon: Lexicon instance
        output_dir: Directory to save dataset files
        seed: Random seed for train/val/test split
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        use_numpy: Pass to expert policy for performance (ignored if policy given)
        policy: Optional pre-built ExpertPolicy to reuse instead of constructing one
        endgame_threshold: Pass to ExpertPolicy when constructing one here
            (ignored if `policy` is given; default: ExpertPolicy's own
            default of 15 when left as None)

    Returns:
        dict with paths and manifest info
    """
    from .split import make_stable_split

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_list = lexicon.sorted_solutions()

    split = make_stable_split(
        [{'target': t} for t in target_list],
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    train_targets = sorted(t['target'] for t in split['train'])
    val_targets = sorted(t['target'] for t in split['val'])
    test_targets = sorted(t['target'] for t in split['test'])

    if policy is None:
        kwargs = {} if endgame_threshold is None else {'endgame_threshold': endgame_threshold}
        policy = ExpertPolicy(lexicon, use_numpy=use_numpy, **kwargs)

    result = {}
    manifest_splits = {}

    for split_name, targets in [
        ('train', train_targets),
        ('valid', val_targets),
        ('test', test_targets),
    ]:
        split_examples = generate_expert_trajectories(
            lexicon, policy=policy, targets=targets
        )

        jsonl_path = output_dir / f'{split_name}.jsonl'
        with open(jsonl_path, 'w') as f:
            for ex in split_examples:
                chat_record = {
                    'messages': [
                        {'role': 'system', 'content': SYSTEM_PROMPT},
                        {'role': 'user', 'content': ex['raw_prompt']},
                        {'role': 'assistant', 'content': ex['raw_completion']},
                    ]
                }
                f.write(json.dumps(chat_record) + '\n')

        result[f'{split_name}_path'] = str(jsonl_path)
        result[f'{split_name}_count'] = len(split_examples)

        manifest_splits[split_name] = {
            'target_count': len(targets),
            'example_count': len(split_examples),
            'targets_sha256': _sha256_targets(targets),
            'examples_sha256': _sha256_examples(split_examples),
            'file_sha256': _sha256_file(jsonl_path),
        }

    manifest = {
        'seed': seed,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': 1 - train_ratio - val_ratio,
        'lexicon_manifest': lexicon.manifest(),
        'splits': manifest_splits,
    }

    manifest_path = output_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    result['manifest_path'] = str(manifest_path)
    return result
