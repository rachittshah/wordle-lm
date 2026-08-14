"""
TRAIN-ONLY DAgger recovery-data collection.

This module never touches validation/test targets: every entry point
requires an explicit train target list, an explicit expected SHA-256 for
that list, and an explicit `source_split='train'` declaration, and will
hard-fail (before doing any rollout work) if the supplied targets contain
duplicates, non-solutions, or match a known validation/test provenance
hash from an optional dataset manifest.

At every actually-observed nonterminal state, exactly one positive expert
("teacher") label is recorded, computed purely from observable
guess/feedback history (never the target). A student policy's raw output
is then classified. Novel legal guesses are executed, invalid outputs are
always replaced by the expert's rescue action, and legal repeats are either
rescued (the legacy/default policy) or executed into history (opt-in).
Rescued attempts are never counted as raw student behavior.
"""
import json
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .data import (
    DEFAULT_PROMPT_MODE, STATE_SCHEMA_VERSION, compute_state_hash, sha256_file,
    sha256_targets, system_prompt_sha256,
)
from .game import score, validate_word
from .prompts import PromptBuilder

BEHAVIOR_INVALID_RESCUE = 'invalid_output_rescue'
BEHAVIOR_REPEAT_RESCUE = 'repeat_output_rescue'
BEHAVIOR_REPEAT_EXECUTED = 'repeat_output_executed'
BEHAVIOR_STUDENT_NOVEL = 'student_novel'

RESCUE_BEHAVIORS = frozenset({BEHAVIOR_INVALID_RESCUE, BEHAVIOR_REPEAT_RESCUE})

REPEAT_POLICY_RESCUE = 'rescue'
REPEAT_POLICY_EXECUTE = 'execute'
VALID_REPEAT_POLICIES = frozenset({REPEAT_POLICY_RESCUE, REPEAT_POLICY_EXECUTE})

# Bump whenever the collection manifest's shape/bound-identity-fields change.
COLLECTION_MANIFEST_SCHEMA_VERSION = 2
SUPPORTED_COLLECTION_MANIFEST_SCHEMA_VERSIONS = frozenset({1, COLLECTION_MANIFEST_SCHEMA_VERSION})

# Versioned, explicit intervention/rescue policy semantics bound into every
# collection manifest (see `_classify_student_output` / `_honest_outcome_fields`
# for the actual implementation this describes).
LEGACY_RESCUE_POLICY_VERSION = 1
LEGACY_RESCUE_POLICY_SEMANTICS = (
    "invalid_output_rescue: the student's classified output failed word-format or "
    "allowed-lexicon validation; the expert action is executed instead. "
    "repeat_output_rescue: the student's classified output was a legal guess but "
    "repeated an already-executed guess in this episode; the expert action is executed "
    "instead. student_novel: the student's classified output was a legal, unguessed "
    "word and is executed as-is. A rescue is never counted as raw student behavior, and "
    "exactly one expert-label training example is recorded at every observed "
    "nonterminal state regardless of which behavior occurs."
)
RESCUE_POLICY_VERSION = 2
RESCUE_POLICY_SEMANTICS = (
    "invalid_output_rescue: the student's classified output failed word-format or "
    "allowed-lexicon validation; the expert action is always executed instead. "
    "repeat_output_rescue: the student's classified output was a legal guess but "
    "repeated an already-executed guess and repeat_policy=rescue, so the expert action "
    "is executed instead. repeat_output_executed: the student's classified output was "
    "a legal repeated guess and repeat_policy=execute, so that repeated guess and its "
    "feedback are appended to observable history with executed_source=student_repeat. "
    "student_novel: the student's classified output was a legal, unguessed word and is "
    "executed as-is. A rescue is never counted as raw student behavior, and exactly one "
    "expert-label training example is recorded at every observed nonterminal state "
    "regardless of which behavior occurs."
)

# Honest, non-solved-shaped intervention/rollout outcome enums (section 3).
RAW_COUNTERFACTUAL_UNOBSERVABLE = 'unobservable_after_intervention'
RAW_COUNTERFACTUAL_NOT_APPLICABLE = 'not_applicable_no_intervention'

# Provenance tags for a StudentProposal, honestly distinguishing genuine
# byte-for-byte raw generation capture from legacy policies that only ever
# returned an already-stripped string with no raw form recoverable.
PROPOSAL_SOURCE_STRUCTURED_GENERATION = 'structured_generation'
PROPOSAL_SOURCE_LEGACY_STRIPPED = 'legacy_string_already_stripped_raw_unavailable'


@dataclass
class StudentProposal:
    """
    A student policy's proposed action for one DAgger turn.

    `raw_output` is the byte-for-byte model generation exactly as produced,
    required for `proposal_source=PROPOSAL_SOURCE_STRUCTURED_GENERATION` and
    only ever optional/None for legacy fake/string policies that never had a
    raw form to begin with (`raw_output_available=False`). Classification
    and rollout execution must use only `classified_output` (equivalently
    `stripped_output`), never `raw_output`.
    """
    stripped_output: Any
    classified_output: Any = None
    raw_output: Optional[str] = None
    raw_output_available: bool = True
    outer_whitespace_changed: bool = False
    proposal_source: str = PROPOSAL_SOURCE_STRUCTURED_GENERATION
    generation_record: Optional[dict] = None

    def __post_init__(self):
        if self.classified_output is None:
            self.classified_output = self.stripped_output


def _normalize_student_proposal(raw_result):
    """
    Normalize a student_select_fn return value into a StudentProposal.

    A `StudentProposal` is passed through unchanged. Any other return value
    (the legacy protocol: a plain string, or any malformed value to be
    rescued) is wrapped as an already-stripped proposal with no raw form
    available -- it is never relabeled as "raw" output it never was.
    """
    if isinstance(raw_result, StudentProposal):
        return raw_result
    return StudentProposal(
        stripped_output=raw_result,
        classified_output=raw_result,
        raw_output=None,
        raw_output_available=False,
        outer_whitespace_changed=False,
        proposal_source=PROPOSAL_SOURCE_LEGACY_STRIPPED,
    )


def _stable_generation_record(generation_record):
    """
    Return deterministic generation provenance for a persisted rollout.

    Wall-clock latency remains available through the model policy's bounded
    in-memory diagnostics, but it is not part of model behavior and would make
    otherwise identical episode JSONL differ across reruns.
    """
    if generation_record is None:
        return None
    if not isinstance(generation_record, dict):
        raise ValueError("StudentProposal.generation_record must be a dict or None")
    return {
        key: value for key, value in generation_record.items()
        if key != 'elapsed_s'
    }


def _candidate_sha256(candidates):
    """Public: canonical SHA-256 identity of a candidate set (order-independent)."""
    return sha256_targets(candidates)


def reconstruct_candidates(lexicon, guesses, feedbacks):
    """
    Recompute the surviving candidate set purely by replaying
    `lexicon.filter_by_score` over the full executed (guess, feedback)
    history from the full solution set. Used as an independent check
    against incrementally-maintained candidate state.
    """
    candidates = list(lexicon.sorted_solutions())
    for guess, feedback in zip(guesses, feedbacks):
        candidates = lexicon.filter_by_score(candidates, guess, feedback)
    return candidates


def _verify_feedback(guess, target, feedback, feedback_matrix=None):
    """Verify `feedback` for (guess, target) via FeedbackMatrix when available, else exact score()."""
    if feedback_matrix is not None:
        expected = feedback_matrix.get_pattern_string(guess, target)
    else:
        expected = score(guess, target)
    if expected != feedback:
        raise ValueError(
            f"Feedback verification failed for guess={guess!r} target={target!r}: "
            f"expected={expected!r} actual={feedback!r}"
        )


# --------------------------------------------------------------------------
# Target loading / validation (train-only, hash-pinned, fail-closed)
# --------------------------------------------------------------------------

def load_target_list(path):
    """Load a plain-text word list (one word per line, blank lines ignored)."""
    words = []
    with open(path, 'r') as f:
        for line in f:
            word = line.strip()
            if word:
                words.append(word)
    return words


def validate_train_targets(source_split, dataset_manifest_path, lexicon, targets_file_targets=None):
    """
    Reconstruct the frozen train split from `dataset_manifest_path`
    (seed/train_ratio/val_ratio applied to `lexicon`) and return it verbatim.

    This is the ONLY source of truth for what gets collected on: a supplied
    `targets_file_targets` (e.g. from --targets-file) may only ever be used
    as an extra equality check against the reconstructed full train set,
    never to choose or narrow it. Hard-fails (before any model load or
    output write) on: source_split != 'train', missing/malformed manifest,
    lexicon hash/count mismatch, any split count/hash mismatch, nonempty
    pairwise split intersections, or a supplied targets file not being
    exactly equal to the reconstructed full train split.

    Returns (train_targets, provenance_dict) where provenance_dict is the
    dict returned by `reconstruct_and_validate_train_targets` (manifest,
    hashes, reconstructed splits, intersections).
    """
    from .provenance import reconstruct_and_validate_train_targets

    if source_split != 'train':
        raise ValueError(f"source_split must be 'train', got {source_split!r}")

    provenance = reconstruct_and_validate_train_targets(
        dataset_manifest_path, lexicon, targets_file_targets=targets_file_targets,
    )
    return provenance['train_targets'], provenance


# --------------------------------------------------------------------------
# Single-episode DAgger rollout
# --------------------------------------------------------------------------

def _validate_repeat_policy(repeat_policy):
    if not isinstance(repeat_policy, str) or repeat_policy not in VALID_REPEAT_POLICIES:
        raise ValueError(
            f"repeat_policy must be one of {sorted(VALID_REPEAT_POLICIES)!r}, "
            f"got {repeat_policy!r}"
        )
    return repeat_policy


def _classify_student_output(
    classified_output, lexicon, seen_valid_guesses, expert_action,
    repeat_policy=REPEAT_POLICY_RESCUE,
):
    """
    Classify a student's stripped/classified output and decide what action
    actually executes. Never receives or inspects raw (unstripped) output.

    Returns (behavior, executed_action, diagnostic_or_None).
    """
    _validate_repeat_policy(repeat_policy)
    if not isinstance(classified_output, str):
        return (
            BEHAVIOR_INVALID_RESCUE, expert_action,
            f"non-string student output: {type(classified_output).__name__}",
        )
    try:
        validate_word(classified_output)
    except (TypeError, ValueError) as exc:
        return (
            BEHAVIOR_INVALID_RESCUE, expert_action,
            f"invalid word format {classified_output!r}: {exc}",
        )
    if classified_output not in lexicon.allowed_guesses:
        return (
            BEHAVIOR_INVALID_RESCUE, expert_action,
            f"not in allowed lexicon: {classified_output!r}",
        )
    if classified_output in seen_valid_guesses:
        if repeat_policy == REPEAT_POLICY_EXECUTE:
            return (
                BEHAVIOR_REPEAT_EXECUTED, classified_output,
                f"legal repeat executed under repeat_policy='execute': "
                f"{classified_output!r}",
            )
        return (
            BEHAVIOR_REPEAT_RESCUE, expert_action,
            f"repeat of previous valid guess in this episode: {classified_output!r}",
        )
    return BEHAVIOR_STUDENT_NOVEL, classified_output, None


def run_dagger_episode(
    lexicon, expert_policy, student_select_fn, target, max_turns=6,
    prompt_builder=None, feedback_matrix=None, allowed_guesses_cache=None,
    repeat_policy=REPEAT_POLICY_RESCUE,
):
    """
    Run one closed-loop DAgger episode against `target`.

    `student_select_fn(guesses, feedbacks, candidates, allowed_guesses)` must
    return the student's raw guess output (any type; invalid types/formats
    are rescued, never raised).

    At every actually-observed nonterminal state (before each attempt):
    - the incrementally-maintained candidate set is cross-checked against an
      independent replay of `filter_by_score` over the full executed history
      from scratch (must match exactly);
    - the candidate set must be nonempty and must still contain `target`;
    - the prompt is rebuilt from the full history and must match exactly;
    - the expert's action must be a legal allowed guess and must not already
      have been executed this episode (fail closed otherwise -- an expert
      that repeats itself is a teacher-label integrity bug, not something to
      silently route around).
    One positive expert-label training example is recorded from this
    observable state only. If the student's raw output is a novel, legal,
    unguessed word, it is executed and the episode continues from that
    authentic off-policy state. Invalid outputs always execute the expert's
    rescue. A legal repeat is rescued under the default ``rescue`` policy or
    executed and appended to history under the opt-in ``execute`` policy.
    After every executed action, the resulting feedback is independently
    re-verified (via `feedback_matrix` when supplied, else exact `score()`),
    and the resulting candidate set is independently re-derived and checked
    against the incremental update. Capped at `max_turns` attempts.

    Returns a dict with 'target', 'attempts' (per-attempt audit records),
    'training_examples' (one expert-label example per observed nonterminal
    state), honest outcome fields (see `_honest_outcome_fields`), and
    'num_turns'.
    """
    _validate_repeat_policy(repeat_policy)
    if target not in lexicon.solutions:
        raise ValueError(f"Target not a valid solution: {target}")

    builder = prompt_builder or PromptBuilder(mode=DEFAULT_PROMPT_MODE)
    allowed = allowed_guesses_cache if allowed_guesses_cache is not None else lexicon.sorted_guesses()

    guesses = []
    feedbacks = []
    candidates = list(lexicon.sorted_solutions())
    seen_valid_guesses = set()
    attempts = []
    training_examples = []
    solved = False

    for turn in range(max_turns):
        prompt = builder.build_raw_history_prompt(guesses, feedbacks)
        state_hash = compute_state_hash(guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE)

        # --- pre-action invariants: candidates, prompt, target retention ---
        replayed_candidates = reconstruct_candidates(lexicon, guesses, feedbacks)
        if sorted(replayed_candidates) != sorted(candidates):
            raise ValueError(
                f"Candidate set drift at turn {turn} for target={target!r}: "
                f"incremental={sorted(candidates)!r} vs replayed={sorted(replayed_candidates)!r}"
            )
        if not candidates:
            raise ValueError(f"Candidate set is unexpectedly empty at turn {turn} for target={target!r}")
        if target not in candidates:
            raise ValueError(
                f"Target {target!r} was pruned from its own candidate set at turn {turn}"
            )
        candidate_sha256 = _candidate_sha256(candidates)

        expected_prompt = builder.build_raw_history_prompt(guesses, feedbacks)
        if expected_prompt != prompt:
            raise ValueError(f"Prompt reconstruction mismatch at turn {turn} for target={target!r}")

        expert_action = expert_policy.choose_guess(candidates, allowed)
        if expert_action not in lexicon.allowed_guesses:
            raise ValueError(f"Expert proposed an illegal guess {expert_action!r} at turn {turn}")
        if expert_action in seen_valid_guesses:
            raise ValueError(
                f"Expert proposed a previously-seen guess {expert_action!r} at turn {turn} "
                f"for target={target!r}: teacher label integrity failure, failing closed"
            )

        training_examples.append({
            'state_hash': state_hash,
            'teacher_action': expert_action,
            'raw_prompt': prompt,
            'prompt_mode': DEFAULT_PROMPT_MODE,
            'turn': turn,
            'target': target,
            'guesses': list(guesses),
            'feedbacks': list(feedbacks),
            'candidate_count': len(candidates),
            'candidate_sha256': candidate_sha256,
        })

        proposal = _normalize_student_proposal(
            student_select_fn(guesses, feedbacks, candidates, allowed)
        )

        behavior, executed_action, diagnostic = _classify_student_output(
            proposal.classified_output, lexicon, seen_valid_guesses, expert_action,
            repeat_policy=repeat_policy,
        )

        feedback = score(executed_action, target)
        _verify_feedback(executed_action, target, feedback, feedback_matrix=feedback_matrix)
        if behavior == BEHAVIOR_STUDENT_NOVEL:
            executed_source = 'student'
        elif behavior == BEHAVIOR_REPEAT_EXECUTED:
            executed_source = 'student_repeat'
        else:
            executed_source = 'expert_rescue'

        attempts.append({
            'turn': turn,
            'state_hash': state_hash,
            'raw_student_output': proposal.raw_output if proposal.raw_output_available else None,
            'stripped_student_output': proposal.stripped_output,
            'raw_output_available': proposal.raw_output_available,
            'outer_whitespace_changed': proposal.outer_whitespace_changed,
            'proposal_source': proposal.proposal_source,
            'generation_record': _stable_generation_record(proposal.generation_record),
            'behavior': behavior,
            'repeat_policy': repeat_policy,
            'executed_action': executed_action,
            'executed_source': executed_source,
            'expert_action': expert_action,
            'feedback': feedback,
            'diagnostic': diagnostic,
        })

        guesses.append(executed_action)
        feedbacks.append(feedback)
        seen_valid_guesses.add(executed_action)

        if feedback == 'GGGGG':
            solved = True
            break

        next_candidates = lexicon.filter_by_score(candidates, executed_action, feedback)
        replayed_next = reconstruct_candidates(lexicon, guesses, feedbacks)
        if sorted(next_candidates) != sorted(replayed_next):
            raise ValueError(
                f"Post-action candidate update mismatch at turn {turn} for target={target!r}: "
                f"incremental={sorted(next_candidates)!r} vs replayed={sorted(replayed_next)!r}"
            )
        candidates = next_candidates
        if not candidates:
            break

    result = {
        'target': target,
        'attempts': attempts,
        'training_examples': training_examples,
        'repeat_policy': repeat_policy,
        'solved': solved,
        'num_turns': len(attempts),
    }
    result.update(_honest_outcome_fields(attempts, solved))
    return result


def _honest_outcome_fields(attempts, solved):
    """
    Compute honest, non-euphemistic intervention/outcome fields for an
    episode. Never exposes a bare 'solved'/'solved_count'-shaped aggregate:
    callers must distinguish rescue-free student solves from
    expert-intervened ("rescued") solves, and must not claim knowledge of
    what the student would have done counterfactually after an
    intervention actually changed the trajectory.
    """
    rescue_turns = [a['turn'] for a in attempts if a['executed_source'] == 'expert_rescue']
    had_rescue = len(rescue_turns) > 0
    terminal_action = attempts[-1]['executed_action'] if attempts else None
    terminal_action_source = attempts[-1]['executed_source'] if attempts else None
    return {
        'intervention_solved': solved and had_rescue,
        'rescue_free_solved': solved and not had_rescue,
        'had_rescue': had_rescue,
        'rescue_count': len(rescue_turns),
        'terminal_action': terminal_action,
        'terminal_action_source': terminal_action_source,
        'intervention_turns': rescue_turns,
        'raw_counterfactual_solve': (
            RAW_COUNTERFACTUAL_UNOBSERVABLE if had_rescue else RAW_COUNTERFACTUAL_NOT_APPLICABLE
        ),
    }


def collect_dagger_episodes(
    lexicon, expert_policy, student_select_fn, targets, max_turns=6,
    feedback_matrix=None, repeat_policy=REPEAT_POLICY_RESCUE,
):
    """Run one DAgger episode per target, in the given (already-validated) order."""
    _validate_repeat_policy(repeat_policy)
    builder = PromptBuilder(mode=DEFAULT_PROMPT_MODE)
    allowed_guesses_cache = lexicon.sorted_guesses()
    return [
        run_dagger_episode(
            lexicon, expert_policy, student_select_fn, target,
            max_turns=max_turns, prompt_builder=builder,
            feedback_matrix=feedback_matrix, allowed_guesses_cache=allowed_guesses_cache,
            repeat_policy=repeat_policy,
        )
        for target in targets
    ]


# --------------------------------------------------------------------------
# Aggregation: dedupe by state_hash ALONE (fail closed on any inconsistency)
# --------------------------------------------------------------------------

def aggregate_training_examples(episodes):
    """
    Deduplicate expert-label training examples across episodes keyed by
    `state_hash` alone. Because `state_hash` is a canonical, versioned hash
    of the full ordered guess/feedback history plus prompt_mode and the
    SYSTEM_PROMPT hash (see `data.compute_state_hash`), two examples sharing
    a state_hash MUST agree on every derived field; any disagreement is a
    hash-collision-grade integrity failure and is raised, never silently
    resolved by keying on `(state_hash, teacher_action)` instead.

    Fails closed on: differing raw_prompt, prompt_mode, turn, guesses,
    feedbacks, candidate_sha256/candidate_count, or teacher_action for the
    same state_hash across occurrences.

    Retains occurrence_count, episode links, behavior counts, raw proposal
    counts (only from attempts where raw output was actually available;
    legacy already-stripped attempts never contribute a fake raw count),
    stripped/classified proposal counts, executed-action/source counts, and
    student-expert agreement/disagreement counts.

    Returns a deterministically ordered list of dicts (sorted by
    state_hash), independent of episode iteration order.
    """
    agg = {}

    for episode in episodes:
        target = episode['target']
        attempts_by_turn = {a['turn']: a for a in episode['attempts']}
        for example in episode['training_examples']:
            key = example['state_hash']
            attempt = attempts_by_turn.get(example['turn'])

            invariant_fields = {
                'raw_prompt': example['raw_prompt'],
                'prompt_mode': example['prompt_mode'],
                'turn': example['turn'],
                'guesses': example['guesses'],
                'feedbacks': example['feedbacks'],
                'candidate_sha256': example['candidate_sha256'],
                'candidate_count': example['candidate_count'],
                'teacher_action': example['teacher_action'],
            }

            if key not in agg:
                agg[key] = {
                    'state_hash': key,
                    'invariant_fields': invariant_fields,
                    'occurrence_count': 0,
                    'episodes': set(),
                    'behavior_counts': defaultdict(int),
                    'raw_proposal_counts': defaultdict(int),
                    'stripped_proposal_counts': defaultdict(int),
                    'executed_action_counts': defaultdict(int),
                    'executed_source_counts': defaultdict(int),
                    'student_expert_agree': 0,
                    'student_expert_disagree': 0,
                }

            entry = agg[key]
            for field_name, value in invariant_fields.items():
                if entry['invariant_fields'][field_name] != value:
                    raise ValueError(
                        f"State hash collision with differing {field_name!r} for "
                        f"state_hash={key!r}: {entry['invariant_fields'][field_name]!r} vs {value!r}"
                    )

            entry['occurrence_count'] += 1
            entry['episodes'].add(target)
            if attempt is not None:
                behavior = attempt['behavior']
                entry['behavior_counts'][behavior] += 1
                raw_available = attempt.get('raw_output_available', True)
                raw_value = attempt.get('raw_student_output')
                if raw_available and raw_value is not None:
                    entry['raw_proposal_counts'][repr(raw_value)] += 1
                stripped_value = attempt.get('stripped_student_output', raw_value)
                entry['stripped_proposal_counts'][repr(stripped_value)] += 1
                entry['executed_action_counts'][attempt['executed_action']] += 1
                entry['executed_source_counts'][attempt['executed_source']] += 1
                if behavior == BEHAVIOR_STUDENT_NOVEL:
                    if attempt['executed_action'] == attempt['expert_action']:
                        entry['student_expert_agree'] += 1
                    else:
                        entry['student_expert_disagree'] += 1

    results = []
    for key in sorted(agg.keys()):
        entry = agg[key]
        fields = entry['invariant_fields']
        results.append({
            'state_hash': entry['state_hash'],
            'teacher_action': fields['teacher_action'],
            'raw_prompt': fields['raw_prompt'],
            'prompt_mode': fields['prompt_mode'],
            'turn': fields['turn'],
            'guesses': fields['guesses'],
            'feedbacks': fields['feedbacks'],
            'candidate_sha256': fields['candidate_sha256'],
            'candidate_count': fields['candidate_count'],
            'occurrence_count': entry['occurrence_count'],
            'episodes': sorted(entry['episodes']),
            'behavior_counts': dict(sorted(entry['behavior_counts'].items())),
            'raw_proposal_counts': dict(sorted(entry['raw_proposal_counts'].items())),
            'stripped_proposal_counts': dict(sorted(entry['stripped_proposal_counts'].items())),
            'executed_action_counts': dict(sorted(entry['executed_action_counts'].items())),
            'executed_source_counts': dict(sorted(entry['executed_source_counts'].items())),
            'student_expert_agree': entry['student_expert_agree'],
            'student_expert_disagree': entry['student_expert_disagree'],
            'source_split': 'train',
        })
    return results


# --------------------------------------------------------------------------
# Deterministic weighted/repeated sampling (used by mixed-dataset building)
# --------------------------------------------------------------------------

def deterministic_weighted_sample(pool, quota, seed, max_item_repeats=None):
    """
    Deterministically draw `quota` items (with repeats allowed) from `pool`
    by cycling round-robin through a seed-shuffled visiting order.

    `pool` must already be in a deterministic (e.g. sorted) order; the same
    `pool`/`quota`/`seed`/`max_item_repeats` always produce the same result.
    If `max_item_repeats` bounds how many times any single item may be
    drawn (used to prevent a single item, e.g. a root/mechanics example,
    from dominating the sample / causing a label monoculture), the result
    may be shorter than `quota` when the pool is exhausted under that cap.
    """
    if not pool or quota <= 0:
        return []

    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)

    repeat_counts = [0] * len(pool)
    result = []
    i = 0
    max_guard = (quota + len(pool)) * max(1, len(pool)) + 10

    guard = 0
    while len(result) < quota and guard < max_guard:
        idx = order[i % len(order)]
        if max_item_repeats is None or repeat_counts[idx] < max_item_repeats:
            result.append(pool[idx])
            repeat_counts[idx] += 1
        i += 1
        guard += 1

    return result


# --------------------------------------------------------------------------
# Atomic, crash-safe file writes
# --------------------------------------------------------------------------

def atomic_write_jsonl(records, path):
    """Write records as JSONL via temp-file + atomic rename (crash-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            for record in records:
                f.write(json.dumps(record, sort_keys=True) + '\n')
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_write_json(obj, path):
    """Write a JSON object via temp-file + atomic rename (crash-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# --------------------------------------------------------------------------
# Manifest construction
# --------------------------------------------------------------------------

def build_collection_manifest(*, seed, cli_args, lexicon, targets, examples, episodes,
                               student_identity, source_split, output_jsonl_path,
                               dataset_provenance, episodes_jsonl_path=None,
                               prompt_mode=DEFAULT_PROMPT_MODE, decode_config=None,
                               model_identity=None, feedback_matrix_identity=None,
                               code_identity=None, repeat_policy=REPEAT_POLICY_RESCUE):
    """
    Build the auditable manifest for a completed DAgger collection run.

    Binds, beyond the pre-existing input/output hashes and behavior counts:
    a manifest schema version; the exact SYSTEM_PROMPT SHA-256, state schema
    version, and prompt mode in effect; a versioned, explicit
    intervention/rescue policy description; full local model/adapter
    identity and feedback-matrix-cache identity when supplied (required by
    the caller for a 'model'-student collection); and read-only code (git)
    identity.
    """
    _validate_repeat_policy(repeat_policy)
    manifest_cli_args = dict(cli_args)
    cli_repeat_policy = manifest_cli_args.get('repeat_policy')
    if cli_repeat_policy is None:
        manifest_cli_args['repeat_policy'] = repeat_policy
    elif cli_repeat_policy != repeat_policy:
        raise ValueError(
            "cli_args.repeat_policy disagrees with the collection repeat_policy: "
            f"{cli_repeat_policy!r} vs {repeat_policy!r}"
        )
    behavior_totals = defaultdict(int)
    for episode_index, episode in enumerate(episodes):
        if episode.get('repeat_policy') != repeat_policy:
            raise ValueError(
                f"Episode {episode_index} repeat_policy disagrees with the collection policy: "
                f"{episode.get('repeat_policy')!r} vs {repeat_policy!r}"
            )
        for attempt in episode['attempts']:
            if attempt.get('repeat_policy') != repeat_policy:
                raise ValueError(
                    f"Episode {episode_index} attempt {attempt.get('turn')!r} repeat_policy "
                    f"disagrees with the collection policy: "
                    f"{attempt.get('repeat_policy')!r} vs {repeat_policy!r}"
                )
            behavior_totals[attempt['behavior']] += 1

    rescued_solved = sum(1 for ep in episodes if ep['intervention_solved'])
    rescue_free_solved = sum(1 for ep in episodes if ep['rescue_free_solved'])
    games_with_rescue = sum(1 for ep in episodes if ep['had_rescue'])
    total_rescue_count = sum(ep['rescue_count'] for ep in episodes)

    return {
        'manifest_schema_version': COLLECTION_MANIFEST_SCHEMA_VERSION,
        'seed': seed,
        'source_split': source_split,
        'cli_args': manifest_cli_args,
        'lexicon_manifest': lexicon.manifest(),
        'system_prompt_sha256': system_prompt_sha256(),
        'state_schema_version': STATE_SCHEMA_VERSION,
        'prompt_mode': prompt_mode,
        'decode_config': decode_config,
        'repeat_policy': repeat_policy,
        'rescue_policy': {
            'version': RESCUE_POLICY_VERSION,
            'semantics': RESCUE_POLICY_SEMANTICS,
        },
        'targets': {
            'count': len(targets),
            'sha256': sha256_targets(targets),
        },
        'dataset_manifest': {
            'path': dataset_provenance['manifest_path'],
            'sha256': dataset_provenance['manifest_sha256'],
            'reconstructed_split_counts': {
                'train': len(dataset_provenance['train_targets']),
                'valid': len(dataset_provenance['valid_targets']),
                'test': len(dataset_provenance['test_targets']),
            },
            'reconstructed_split_hashes': {
                'train': sha256_targets(dataset_provenance['train_targets']),
                'valid': sha256_targets(dataset_provenance['valid_targets']),
                'test': sha256_targets(dataset_provenance['test_targets']),
            },
            'intersections': dataset_provenance['intersections'],
        },
        'heldout_targets_count': 0,
        'episode_count': len(episodes),
        'unique_training_examples': len(examples),
        'total_expert_labels_emitted': sum(len(ep['training_examples']) for ep in episodes),
        'behavior_counts': dict(sorted(behavior_totals.items())),
        'episode_outcomes': {
            'rescue_free_solved': rescue_free_solved,
            'intervention_solved': rescued_solved,
            'games_with_rescue': games_with_rescue,
            'total_rescue_count': total_rescue_count,
            'total_executed_repeat_count': behavior_totals[BEHAVIOR_REPEAT_EXECUTED],
            'unsolved': sum(1 for ep in episodes if not ep['solved']),
        },
        'student_identity': student_identity,
        'model_identity': model_identity,
        'feedback_matrix_identity': feedback_matrix_identity,
        'code_identity': code_identity,
        'output_jsonl_sha256': sha256_file(output_jsonl_path),
        'episodes_jsonl_sha256': sha256_file(episodes_jsonl_path) if episodes_jsonl_path else None,
    }


# --------------------------------------------------------------------------
# Downstream states-file <-> manifest deep revalidation (build_mixed_dataset)
# --------------------------------------------------------------------------

def validate_dagger_states_against_manifest(dagger_examples, dagger_manifest, lexicon):
    """
    Deep, fail-closed revalidation of a loaded DAgger states file against its
    own collection manifest, beyond the caller's pre-existing file-hash/count
    pinning (see scripts/build_mixed_dataset.py).

    Checks, all before any sampling:
    - manifest_schema_version is one this code supports
    - collection source_split is 'train'
    - lexicon_manifest, system_prompt_sha256, state_schema_version, and
      prompt_mode in the manifest agree exactly with the current code
    - model_identity and feedback_matrix_identity sections are present when
      the manifest declares a 'model'-student collection
    - for every state record: prompt_mode agrees with the manifest;
      state_hash recomputes exactly from the stored guesses/feedbacks;
      PromptBuilder's raw-history reconstruction exactly equals raw_prompt;
      turn equals history length; the candidate set independently replayed
      from guesses/feedbacks is nonempty and its count/SHA-256 exactly match
      candidate_count/candidate_sha256; teacher_action is a legal allowed
      guess; state_hash is unique (no conflicting/duplicate records); and
      occurrence_count/behavior_counts/student_expert_agree/disagree are
      nonnegative integers that are internally consistent.

    Raises ValueError on the first disagreement found; never mutates its
    inputs.
    """
    schema_version = dagger_manifest.get('manifest_schema_version')
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version not in SUPPORTED_COLLECTION_MANIFEST_SCHEMA_VERSIONS
    ):
        raise ValueError(
            f"Unsupported DAgger collection manifest_schema_version: {schema_version!r} "
            f"(supported: {sorted(SUPPORTED_COLLECTION_MANIFEST_SCHEMA_VERSIONS)})"
        )

    rescue_policy = dagger_manifest.get('rescue_policy') or {}
    if schema_version == 1:
        if rescue_policy.get('version') != LEGACY_RESCUE_POLICY_VERSION:
            raise ValueError(
                "Schema-v1 DAgger manifest rescue_policy version is not the legacy "
                f"repeat-rescue policy: {rescue_policy.get('version')!r}"
            )
        if rescue_policy.get('semantics') != LEGACY_RESCUE_POLICY_SEMANTICS:
            raise ValueError(
                "Schema-v1 DAgger manifest rescue_policy semantics do not match the "
                "legacy repeat-rescue contract"
            )
        repeat_policy = REPEAT_POLICY_RESCUE
    else:
        repeat_policy = _validate_repeat_policy(dagger_manifest.get('repeat_policy'))
        cli_repeat_policy = (dagger_manifest.get('cli_args') or {}).get('repeat_policy')
        if cli_repeat_policy != repeat_policy:
            raise ValueError(
                "DAgger manifest repeat_policy disagrees with cli_args.repeat_policy: "
                f"{repeat_policy!r} vs {cli_repeat_policy!r}"
            )
        if rescue_policy.get('version') != RESCUE_POLICY_VERSION:
            raise ValueError(
                "DAgger manifest rescue_policy version does not match current semantics: "
                f"{rescue_policy.get('version')!r} != {RESCUE_POLICY_VERSION!r}"
            )
        if rescue_policy.get('semantics') != RESCUE_POLICY_SEMANTICS:
            raise ValueError("DAgger manifest rescue_policy semantics do not match current semantics")

    if dagger_manifest.get('source_split') != 'train':
        raise ValueError(
            f"DAgger manifest source_split must be 'train', got {dagger_manifest.get('source_split')!r}"
        )

    current_lexicon_manifest = lexicon.manifest()
    manifest_lexicon_manifest = dagger_manifest.get('lexicon_manifest')
    if manifest_lexicon_manifest != current_lexicon_manifest:
        raise ValueError(
            "DAgger manifest lexicon_manifest does not match the current Lexicon: "
            f"manifest={manifest_lexicon_manifest!r} vs current={current_lexicon_manifest!r}"
        )

    current_system_prompt_sha256 = system_prompt_sha256()
    if dagger_manifest.get('system_prompt_sha256') != current_system_prompt_sha256:
        raise ValueError(
            "DAgger manifest system_prompt_sha256 does not match the current SYSTEM_PROMPT: "
            f"manifest={dagger_manifest.get('system_prompt_sha256')!r} "
            f"vs current={current_system_prompt_sha256!r}"
        )

    if dagger_manifest.get('state_schema_version') != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"DAgger manifest state_schema_version {dagger_manifest.get('state_schema_version')!r} "
            f"does not match the current STATE_SCHEMA_VERSION {STATE_SCHEMA_VERSION!r}"
        )

    manifest_prompt_mode = dagger_manifest.get('prompt_mode')
    if manifest_prompt_mode != DEFAULT_PROMPT_MODE:
        raise ValueError(
            f"DAgger manifest prompt_mode {manifest_prompt_mode!r} does not match the current "
            f"DEFAULT_PROMPT_MODE {DEFAULT_PROMPT_MODE!r}"
        )

    student_identity = dagger_manifest.get('student_identity') or {}
    if student_identity.get('kind') == 'model':
        if not dagger_manifest.get('model_identity'):
            raise ValueError(
                "DAgger manifest declares a 'model'-student collection but is missing "
                "required model_identity"
            )
        if not dagger_manifest.get('feedback_matrix_identity'):
            raise ValueError(
                "DAgger manifest declares a 'model'-student collection but is missing "
                "required feedback_matrix_identity"
            )

    builder = PromptBuilder(mode=DEFAULT_PROMPT_MODE)
    allowed_guesses = set(lexicon.allowed_guesses)

    seen_hashes = set()
    observed_behavior_totals = defaultdict(int)
    for record in dagger_examples:
        state_hash = record.get('state_hash')

        if state_hash in seen_hashes:
            raise ValueError(f"Duplicate/conflicting state_hash in DAgger states file: {state_hash!r}")
        seen_hashes.add(state_hash)

        prompt_mode = record.get('prompt_mode')
        if prompt_mode != manifest_prompt_mode:
            raise ValueError(
                f"State {state_hash!r} prompt_mode {prompt_mode!r} disagrees with "
                f"manifest prompt_mode {manifest_prompt_mode!r}"
            )

        guesses = record.get('guesses')
        feedbacks = record.get('feedbacks')
        if not isinstance(guesses, list) or not isinstance(feedbacks, list):
            raise ValueError(f"State {state_hash!r} has malformed guesses/feedbacks")

        recomputed_hash = compute_state_hash(guesses, feedbacks, prompt_mode=prompt_mode)
        if recomputed_hash != state_hash:
            raise ValueError(
                f"State hash does not recompute from stored guesses/feedbacks: "
                f"declared={state_hash!r} recomputed={recomputed_hash!r}"
            )
        if repeat_policy == REPEAT_POLICY_RESCUE and len(guesses) != len(set(guesses)):
            raise ValueError(
                f"State {state_hash!r} contains duplicate executed guesses under "
                "repeat_policy='rescue'"
            )

        expected_prompt = builder.build_raw_history_prompt(guesses, feedbacks)
        if expected_prompt != record.get('raw_prompt'):
            raise ValueError(
                f"State {state_hash!r} raw_prompt does not exactly equal the PromptBuilder "
                f"reconstruction from its own guesses/feedbacks"
            )

        if record.get('turn') != len(guesses):
            raise ValueError(
                f"State {state_hash!r} turn {record.get('turn')!r} does not equal "
                f"history length {len(guesses)!r}"
            )

        replayed_candidates = reconstruct_candidates(lexicon, guesses, feedbacks)
        if not replayed_candidates:
            raise ValueError(f"State {state_hash!r} replays to an empty candidate set")

        episodes = record.get('episodes')
        if (
            not isinstance(episodes, list)
            or any(not isinstance(target, str) for target in episodes)
            or episodes != sorted(set(episodes))
        ):
            raise ValueError(
                f"State {state_hash!r} episodes must be a sorted, duplicate-free list "
                "of target strings"
            )
        incompatible_targets = sorted(set(episodes) - set(replayed_candidates))
        if incompatible_targets:
            raise ValueError(
                f"State {state_hash!r} links episode targets inconsistent with its "
                f"replayed candidate set: {incompatible_targets!r}"
            )

        expected_candidate_count = len(replayed_candidates)
        expected_candidate_sha256 = _candidate_sha256(replayed_candidates)
        if record.get('candidate_count') != expected_candidate_count:
            raise ValueError(
                f"State {state_hash!r} candidate_count {record.get('candidate_count')!r} "
                f"does not match the replayed candidate set size {expected_candidate_count!r}"
            )
        if record.get('candidate_sha256') != expected_candidate_sha256:
            raise ValueError(
                f"State {state_hash!r} candidate_sha256 does not match the replayed "
                f"candidate set"
            )

        teacher_action = record.get('teacher_action')
        if teacher_action not in allowed_guesses:
            raise ValueError(
                f"State {state_hash!r} teacher_action {teacher_action!r} is not a legal "
                f"allowed guess"
            )
        if teacher_action in guesses:
            raise ValueError(
                f"State {state_hash!r} teacher_action {teacher_action!r} repeats an "
                "already-executed guess"
            )

        occurrence_count = record.get('occurrence_count')
        if not isinstance(occurrence_count, int) or isinstance(occurrence_count, bool) or occurrence_count < 1:
            raise ValueError(f"State {state_hash!r} has an invalid occurrence_count: {occurrence_count!r}")
        if len(episodes) != occurrence_count:
            raise ValueError(
                f"State {state_hash!r} episode linkage count {len(episodes)!r} does not "
                f"equal occurrence_count {occurrence_count!r}"
            )

        behavior_counts = record.get('behavior_counts') or {}
        allowed_behaviors = {
            BEHAVIOR_INVALID_RESCUE,
            BEHAVIOR_REPEAT_RESCUE,
            BEHAVIOR_REPEAT_EXECUTED,
            BEHAVIOR_STUDENT_NOVEL,
        }
        unknown_behaviors = set(behavior_counts) - allowed_behaviors
        if unknown_behaviors:
            raise ValueError(
                f"State {state_hash!r} has unknown behavior keys: "
                f"{sorted(unknown_behaviors)!r}"
            )
        for behavior, count in behavior_counts.items():
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError(
                    f"State {state_hash!r} has an invalid behavior_counts[{behavior!r}]: {count!r}"
                )
            observed_behavior_totals[behavior] += count
        behavior_sum = sum(behavior_counts.values())
        if behavior_sum != occurrence_count:
            raise ValueError(
                f"State {state_hash!r} behavior_counts sum {behavior_sum!r} does not equal "
                f"occurrence_count {occurrence_count!r}"
            )

        repeat_rescue_count = behavior_counts.get(BEHAVIOR_REPEAT_RESCUE, 0)
        repeat_executed_count = behavior_counts.get(BEHAVIOR_REPEAT_EXECUTED, 0)
        if repeat_policy == REPEAT_POLICY_RESCUE and repeat_executed_count:
            raise ValueError(
                f"State {state_hash!r} contains {BEHAVIOR_REPEAT_EXECUTED!r} under "
                "repeat_policy='rescue'"
            )
        if repeat_policy == REPEAT_POLICY_EXECUTE and repeat_rescue_count:
            raise ValueError(
                f"State {state_hash!r} contains {BEHAVIOR_REPEAT_RESCUE!r} under "
                "repeat_policy='execute'"
            )

        executed_source_counts = record.get('executed_source_counts') or {}
        allowed_sources = {'student', 'student_repeat', 'expert_rescue'}
        unknown_sources = set(executed_source_counts) - allowed_sources
        if unknown_sources:
            raise ValueError(
                f"State {state_hash!r} has unknown executed_source keys: "
                f"{sorted(unknown_sources)!r}"
            )
        for source, count in executed_source_counts.items():
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError(
                    f"State {state_hash!r} has an invalid "
                    f"executed_source_counts[{source!r}]: {count!r}"
                )
        if sum(executed_source_counts.values()) != occurrence_count:
            raise ValueError(
                f"State {state_hash!r} executed_source_counts do not sum to "
                f"occurrence_count {occurrence_count!r}"
            )
        expected_source_counts = {
            'student': behavior_counts.get(BEHAVIOR_STUDENT_NOVEL, 0),
            'student_repeat': repeat_executed_count,
            'expert_rescue': (
                behavior_counts.get(BEHAVIOR_INVALID_RESCUE, 0) + repeat_rescue_count
            ),
        }
        actual_source_counts = {
            source: executed_source_counts.get(source, 0) for source in allowed_sources
        }
        if actual_source_counts != expected_source_counts:
            raise ValueError(
                f"State {state_hash!r} behavior/source counts disagree: "
                f"expected={expected_source_counts!r} actual={actual_source_counts!r}"
            )

        executed_action_counts = record.get('executed_action_counts') or {}
        for action, count in executed_action_counts.items():
            if action not in allowed_guesses:
                raise ValueError(
                    f"State {state_hash!r} has illegal executed action {action!r}"
                )
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError(
                    f"State {state_hash!r} has an invalid "
                    f"executed_action_counts[{action!r}]: {count!r}"
                )
        if sum(executed_action_counts.values()) != occurrence_count:
            raise ValueError(
                f"State {state_hash!r} executed_action_counts do not sum to "
                f"occurrence_count {occurrence_count!r}"
            )
        repeated_action_count = sum(
            count for action, count in executed_action_counts.items() if action in guesses
        )
        if repeated_action_count != repeat_executed_count:
            raise ValueError(
                f"State {state_hash!r} executed-action/history semantics disagree: "
                f"seen-action count {repeated_action_count!r} != "
                f"{BEHAVIOR_REPEAT_EXECUTED} count {repeat_executed_count!r}"
            )

        agree = record.get('student_expert_agree', 0)
        disagree = record.get('student_expert_disagree', 0)
        for name, value in (('student_expert_agree', agree), ('student_expert_disagree', disagree)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"State {state_hash!r} has an invalid {name}: {value!r}")

        novel_count = behavior_counts.get(BEHAVIOR_STUDENT_NOVEL, 0)
        if agree + disagree != novel_count:
            raise ValueError(
                f"State {state_hash!r} student_expert_agree+disagree ({agree + disagree}) "
                f"does not equal its {BEHAVIOR_STUDENT_NOVEL} behavior count ({novel_count})"
            )
        expert_rescue_count = (
            behavior_counts.get(BEHAVIOR_INVALID_RESCUE, 0) + repeat_rescue_count
        )
        expected_teacher_action_count = expert_rescue_count + agree
        actual_teacher_action_count = executed_action_counts.get(teacher_action, 0)
        if actual_teacher_action_count != expected_teacher_action_count:
            raise ValueError(
                f"State {state_hash!r} teacher-action execution count disagrees with "
                f"rescues plus student agreement: {actual_teacher_action_count!r} != "
                f"{expected_teacher_action_count!r}"
            )

    manifest_behavior_counts = dagger_manifest.get('behavior_counts')
    expected_behavior_counts = dict(sorted(observed_behavior_totals.items()))
    if manifest_behavior_counts != expected_behavior_counts:
        raise ValueError(
            "DAgger manifest behavior_counts do not match summed state records: "
            f"manifest={manifest_behavior_counts!r} states={expected_behavior_counts!r}"
        )

    episode_outcomes = dagger_manifest.get('episode_outcomes') or {}
    expected_rescue_count = (
        observed_behavior_totals[BEHAVIOR_INVALID_RESCUE]
        + observed_behavior_totals[BEHAVIOR_REPEAT_RESCUE]
    )
    if episode_outcomes.get('total_rescue_count') != expected_rescue_count:
        raise ValueError(
            "DAgger manifest episode_outcomes.total_rescue_count does not match "
            f"summed rescue behaviors: {episode_outcomes.get('total_rescue_count')!r} "
            f"!= {expected_rescue_count!r}"
        )
    if schema_version >= 2:
        expected_executed_repeats = observed_behavior_totals[BEHAVIOR_REPEAT_EXECUTED]
        if (
            episode_outcomes.get('total_executed_repeat_count')
            != expected_executed_repeats
        ):
            raise ValueError(
                "DAgger manifest episode_outcomes.total_executed_repeat_count does not "
                f"match summed executed-repeat behaviors: "
                f"{episode_outcomes.get('total_executed_repeat_count')!r} "
                f"!= {expected_executed_repeats!r}"
            )

    return repeat_policy


def make_student_select_fn(policy):
    """
    Adapt an arbitrary policy object into a
    `select_guess(guesses, feedbacks, candidates, allowed_guesses)` callable,
    reusing the same protocol dispatch conventions as GameRunner: objects
    exposing `propose_guess` (e.g. MlxWordlePolicy) get full history and
    return a `StudentProposal` with genuine raw-output provenance directly;
    objects exposing `select_guess` get full history but only a legacy
    already-stripped string; plain two-arg callables
    `fn(candidates, allowed_guesses)` are also supported.
    """
    if hasattr(policy, 'propose_guess'):
        return lambda guesses, feedbacks, candidates, allowed: policy.propose_guess(
            guesses, feedbacks, candidates, allowed
        )
    if hasattr(policy, 'select_guess'):
        return lambda guesses, feedbacks, candidates, allowed: policy.select_guess(
            guesses, feedbacks, candidates, allowed
        )
    if callable(policy):
        return lambda guesses, feedbacks, candidates, allowed: policy(candidates, allowed)
    raise ValueError(f"Unsupported student policy object: {policy!r}")
