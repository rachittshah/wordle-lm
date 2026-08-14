"""Offline diagnostics for learned-policy history conditioning.

The audit in this module never loads a model.  It reconstructs the exact
observable state before every recorded generation, compares that state with
the teacher labels present in a training-provenance package, and separates
errors on train-seen states from errors caused by closed-loop distribution
shift.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

from .data import DEFAULT_PROMPT_MODE, compute_state_hash, sha256_targets
from .game import score
from .mixing import candidate_count_bin
from .prompts import SYSTEM_PROMPT


class ConditioningAuditError(ValueError):
    """Raised when audit inputs are malformed or internally inconsistent."""


def _require(condition, message):
    if not condition:
        raise ConditioningAuditError(message)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _sorted_counter(counter):
    return {str(key): counter[key] for key in sorted(counter, key=lambda value: str(value))}


def _new_bucket():
    return {
        "attempts": 0,
        "states": set(),
        "seen_attempts": 0,
        "seen_states": set(),
        "teacher_matches": 0,
        "seen_invalid": 0,
        "unseen_invalid": 0,
        "seen_repeated_valid": 0,
        "unseen_repeated_valid": 0,
        "seen_output_repeats": 0,
        "unseen_output_repeats": 0,
        "model_outputs_on_seen": Counter(),
        "teacher_actions_on_seen": Counter(),
    }


def _record_bucket(
    bucket,
    *,
    state_hash,
    seen,
    teacher_match,
    invalid,
    repeated_valid,
    output_repeat,
    model_output,
    teacher_action,
):
    bucket["attempts"] += 1
    bucket["states"].add(state_hash)
    if seen:
        bucket["seen_attempts"] += 1
        bucket["seen_states"].add(state_hash)
        bucket["teacher_matches"] += int(teacher_match)
        bucket["seen_invalid"] += int(invalid)
        bucket["seen_repeated_valid"] += int(repeated_valid)
        bucket["seen_output_repeats"] += int(output_repeat)
        bucket["model_outputs_on_seen"][model_output] += 1
        bucket["teacher_actions_on_seen"][teacher_action] += 1
    else:
        bucket["unseen_invalid"] += int(invalid)
        bucket["unseen_repeated_valid"] += int(repeated_valid)
        bucket["unseen_output_repeats"] += int(output_repeat)


def _top_counts(counter, limit=10):
    return [
        [value, count]
        for value, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _finalize_bucket(bucket):
    attempts = bucket["attempts"]
    state_count = len(bucket["states"])
    seen_attempts = bucket["seen_attempts"]
    seen_state_count = len(bucket["seen_states"])
    model_outputs = bucket["model_outputs_on_seen"]
    teacher_actions = bucket["teacher_actions_on_seen"]
    return {
        "attempts": attempts,
        "unique_states": state_count,
        "seen_state_occurrences": seen_attempts,
        "seen_state_occurrence_rate": _rate(seen_attempts, attempts),
        "seen_unique_states": seen_state_count,
        "seen_unique_state_rate": _rate(seen_state_count, state_count),
        "teacher_matches_on_seen": bucket["teacher_matches"],
        "teacher_agreement_rate_on_seen": _rate(
            bucket["teacher_matches"], seen_attempts
        ),
        "invalid_attempts": {
            "seen": bucket["seen_invalid"],
            "unseen": bucket["unseen_invalid"],
        },
        "repeated_valid_attempts": {
            "seen": bucket["seen_repeated_valid"],
            "unseen": bucket["unseen_repeated_valid"],
        },
        "repeated_output_attempts": {
            "seen": bucket["seen_output_repeats"],
            "unseen": bucket["unseen_output_repeats"],
        },
        "action_diversity_on_seen": {
            "unique_model_outputs": len(model_outputs),
            "unique_teacher_actions": len(teacher_actions),
            "model_to_teacher_unique_ratio": _rate(
                len(model_outputs), len(teacher_actions)
            ),
            "top_model_outputs": _top_counts(model_outputs),
            "top_teacher_actions": _top_counts(teacher_actions),
        },
    }


def build_teacher_index(provenance_records):
    """Validate training provenance and return its teacher index and skew report."""

    _require(isinstance(provenance_records, list) and provenance_records, "Empty provenance")
    teacher_index = {}
    state_payloads = {}
    rows_by_turn = Counter()
    rows_by_source = Counter()
    rows_by_stratum = Counter()
    rows_by_candidate_bin = Counter()
    unique_states_by_turn = {}
    turn_source = {}
    singleton_rows = 0
    early_rows = 0
    hard_rows = 0

    for index, record in enumerate(provenance_records):
        _require(isinstance(record, dict), f"Provenance row {index} is not an object")
        guesses = record.get("guesses")
        feedbacks = record.get("feedbacks")
        _require(isinstance(guesses, list), f"Row {index} guesses must be a list")
        _require(isinstance(feedbacks, list), f"Row {index} feedbacks must be a list")
        _require(len(guesses) == len(feedbacks), f"Row {index} history lengths differ")
        _require(
            all(isinstance(value, str) for value in guesses + feedbacks),
            f"Row {index} history contains a non-string value",
        )
        turn = record.get("turn")
        _require(
            isinstance(turn, int) and not isinstance(turn, bool) and turn == len(guesses),
            f"Row {index} turn does not equal observable history depth",
        )
        prompt_mode = record.get("prompt_mode")
        _require(
            prompt_mode == DEFAULT_PROMPT_MODE,
            f"Row {index} prompt_mode must be {DEFAULT_PROMPT_MODE!r}",
        )
        state_hash = record.get("state_hash")
        expected_hash = compute_state_hash(guesses, feedbacks, prompt_mode=prompt_mode)
        _require(state_hash == expected_hash, f"Row {index} state_hash mismatch")

        teacher_action = record.get("teacher_action")
        _require(
            isinstance(teacher_action, str)
            and re.fullmatch(r"[a-z]{5}", teacher_action) is not None,
            f"Row {index} has an invalid teacher_action",
        )
        source_pool = record.get("source_pool")
        _require(source_pool in {"expert", "dagger"}, f"Row {index} has invalid source_pool")
        stratum = record.get("selection_stratum")
        _require(isinstance(stratum, str) and stratum, f"Row {index} has invalid stratum")
        candidate_count = record.get("candidate_count")
        _require(
            isinstance(candidate_count, int)
            and not isinstance(candidate_count, bool)
            and candidate_count > 0,
            f"Row {index} has invalid candidate_count",
        )
        expected_bin = candidate_count_bin(candidate_count)
        _require(
            record.get("candidate_count_bin") == expected_bin,
            f"Row {index} candidate_count_bin mismatch",
        )

        payload = (
            tuple(guesses),
            tuple(feedbacks),
            teacher_action,
            candidate_count,
            expected_bin,
            record.get("raw_prompt"),
        )
        if state_hash in state_payloads:
            _require(
                state_payloads[state_hash] == payload,
                f"State {state_hash} has conflicting history or teacher labels",
            )
        else:
            state_payloads[state_hash] = payload
            teacher_index[state_hash] = teacher_action

        rows_by_turn[turn] += 1
        rows_by_source[source_pool] += 1
        rows_by_stratum[stratum] += 1
        rows_by_candidate_bin[expected_bin] += 1
        unique_states_by_turn.setdefault(turn, set()).add(state_hash)
        turn_source.setdefault(turn, Counter())[source_pool] += 1
        singleton_rows += int(candidate_count == 1)
        early_rows += int(turn <= 1)
        hard_rows += int(candidate_count >= 5)

    total = len(provenance_records)
    return teacher_index, {
        "rows": total,
        "unique_states": len(teacher_index),
        "rows_by_turn": _sorted_counter(rows_by_turn),
        "unique_states_by_turn": {
            str(turn): len(unique_states_by_turn[turn]) for turn in sorted(unique_states_by_turn)
        },
        "rows_by_source": _sorted_counter(rows_by_source),
        "rows_by_selection_stratum": _sorted_counter(rows_by_stratum),
        "rows_by_candidate_count_bin": _sorted_counter(rows_by_candidate_bin),
        "rows_by_turn_and_source": {
            str(turn): _sorted_counter(turn_source[turn]) for turn in sorted(turn_source)
        },
        "skew": {
            "candidate_count_eq_1_rows": singleton_rows,
            "candidate_count_eq_1_share": singleton_rows / total,
            "turn_le_1_rows": early_rows,
            "turn_le_1_share": early_rows / total,
            "candidate_count_ge_5_rows": hard_rows,
            "candidate_count_ge_5_share": hard_rows / total,
        },
    }


def validate_training_package_rows(
    train_records,
    provenance_records,
    *,
    lexicon,
    train_targets,
):
    """Bind every chat row to provenance and independently replay its state."""

    _require(len(train_records) == len(provenance_records), "Train/provenance row counts differ")
    train_targets = set(train_targets)
    candidate_cache = {}
    verified_episode_links = 0

    for index, (chat_record, provenance) in enumerate(
        zip(train_records, provenance_records, strict=True)
    ):
        _require(isinstance(chat_record, dict), f"Train row {index} is not an object")
        canonical = json.dumps(chat_record, sort_keys=True, separators=(",", ":"))
        chat_hash = hashlib.sha256(canonical.encode()).hexdigest()
        _require(
            provenance.get("chat_record_sha256") == chat_hash,
            f"Train/provenance chat hash mismatch at row {index}",
        )
        messages = chat_record.get("messages")
        _require(
            isinstance(messages, list) and len(messages) == 3,
            f"Train row {index} must contain exactly three messages",
        )
        expected_roles = ("system", "user", "assistant")
        _require(
            tuple(message.get("role") for message in messages) == expected_roles,
            f"Train row {index} has noncanonical message roles",
        )
        _require(
            messages[0].get("content") == SYSTEM_PROMPT,
            f"Train row {index} system prompt differs",
        )
        _require(
            messages[1].get("content") == provenance.get("raw_prompt"),
            f"Train/provenance prompt mismatch at row {index}",
        )
        _require(
            messages[2].get("content") == provenance.get("teacher_action"),
            f"Train/provenance teacher action mismatch at row {index}",
        )
        _require(
            provenance.get("source_split") == "train",
            f"Provenance row {index} is not train-derived",
        )

        guesses = provenance.get("guesses")
        feedbacks = provenance.get("feedbacks")
        state_hash = provenance.get("state_hash")
        if state_hash not in candidate_cache:
            candidates = list(lexicon.sorted_solutions())
            for guess, feedback in zip(guesses, feedbacks, strict=True):
                _require(
                    guess in lexicon.allowed_guesses,
                    f"Provenance row {index} history contains an illegal guess",
                )
                candidates = lexicon.filter_by_score(candidates, guess, feedback)
            candidate_cache[state_hash] = tuple(candidates)
        candidates = candidate_cache[state_hash]
        _require(candidates, f"Provenance row {index} reconstructs an empty candidate set")
        _require(
            provenance.get("candidate_count") == len(candidates),
            f"Provenance row {index} candidate_count mismatch",
        )
        _require(
            provenance.get("candidate_sha256") == sha256_targets(candidates),
            f"Provenance row {index} candidate_sha256 mismatch",
        )
        teacher_action = provenance.get("teacher_action")
        _require(
            teacher_action in lexicon.allowed_guesses,
            f"Provenance row {index} teacher action is outside the lexicon",
        )
        _require(
            teacher_action not in guesses,
            f"Provenance row {index} teacher action repeats its history",
        )
        episodes = provenance.get("episodes")
        _require(
            isinstance(episodes, list) and episodes,
            f"Provenance row {index} has no episode lineage",
        )
        _require(
            all(isinstance(target, str) for target in episodes),
            f"Provenance row {index} has malformed episode lineage",
        )
        _require(
            set(episodes) <= train_targets,
            f"Provenance row {index} contains held-out episode lineage",
        )
        _require(
            set(episodes) <= set(candidates),
            f"Provenance row {index} episode target is inconsistent with its history",
        )
        verified_episode_links += len(episodes)

    return {
        "chat_rows_verified": len(train_records),
        "unique_states_replayed": len(candidate_cache),
        "episode_lineage_links_verified": verified_episode_links,
        "all_source_splits_train": True,
        "all_episode_targets_in_frozen_train": True,
        "all_candidate_sets_independently_replayed": True,
    }


def _expected_status(output, allowed_guesses):
    if re.fullmatch(r"[a-z]{5}", output) is None:
        return "invalid_format"
    if output not in allowed_guesses:
        return "invalid_lexicon"
    return "valid"


def audit_checkpoint_trace(
    report,
    teacher_index,
    *,
    allowed_guesses,
    valid_targets,
    prompt_hash_by_state=None,
    expected_max_attempts=None,
    mismatch_example_limit=12,
):
    """Reconstruct one checkpoint trace and aggregate seen-state behavior."""

    _require(isinstance(report, dict), "Evaluation report must be an object")
    trace = report.get("generation_trace")
    _require(isinstance(trace, list) and trace, "Evaluation report has no generation trace")
    allowed_guesses = set(allowed_guesses)
    valid_targets = set(valid_targets)
    if prompt_hash_by_state is None:
        prompt_hash_by_state = {}

    buckets = {"all": _new_bucket(), "nonroot": _new_bucket()}
    by_attempt = {}
    by_depth = {}
    first_by_depth = {}
    observed_depths = {}
    histories = {}
    seen_outputs = {}
    next_attempt_index = {}
    finished_targets = set()
    current_target = None
    mismatch_examples = []
    status_counts = Counter()
    repeated_output_count = 0
    repeated_valid_count = 0
    solved_count = 0

    def finish_target(target):
        if target is None:
            return
        _, _, solved = histories[target]
        if expected_max_attempts is not None and not solved:
            _require(
                next_attempt_index[target] == expected_max_attempts,
                f"Unsolved trace for {target!r} ended after "
                f"{next_attempt_index[target]} attempts, expected {expected_max_attempts}",
            )

    for trace_index, entry in enumerate(trace):
        _require(isinstance(entry, dict), f"Trace entry {trace_index} is not an object")
        target = entry.get("target")
        _require(target in valid_targets, f"Trace target {target!r} is outside frozen validation")
        if target != current_target:
            if current_target is not None:
                finish_target(current_target)
                finished_targets.add(current_target)
            _require(target not in finished_targets, f"Trace target {target!r} is non-contiguous")
            current_target = target
            histories[target] = ([], [], False)
            seen_outputs[target] = set()
            next_attempt_index[target] = 0
            observed_depths[target] = set()

        guesses, feedbacks, solved = histories[target]
        _require(not solved, f"Trace contains an attempt after {target!r} was solved")
        attempt_index = entry.get("attempt_index")
        _require(
            isinstance(attempt_index, int)
            and not isinstance(attempt_index, bool)
            and attempt_index == next_attempt_index[target],
            f"Trace attempt_index is not contiguous for {target!r}",
        )
        _require(
            entry.get("attempt_number") == attempt_index + 1,
            f"Trace attempt_number mismatch for {target!r}",
        )
        raw_output = entry.get("raw_output")
        output = entry.get("stripped_output")
        _require(isinstance(raw_output, str), f"Trace raw_output is not a string for {target!r}")
        _require(isinstance(output, str), f"Trace stripped_output is not a string for {target!r}")
        _require(raw_output.strip() == output, f"Trace raw/stripped output mismatch for {target!r}")
        status = _expected_status(output, allowed_guesses)
        _require(entry.get("status") == status, f"Trace status mismatch for {target!r}")

        state_hash = compute_state_hash(guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE)
        prompt_hash = entry.get("prompt_sha256")
        _require(
            isinstance(prompt_hash, str)
            and re.fullmatch(r"[0-9a-f]{64}", prompt_hash) is not None,
            f"Trace prompt_sha256 is invalid for {target!r}",
        )
        if state_hash in prompt_hash_by_state:
            _require(
                prompt_hash_by_state[state_hash] == prompt_hash,
                f"Trace prompt hash differs for reconstructed state {state_hash}",
            )
        else:
            prompt_hash_by_state[state_hash] = prompt_hash
        history_depth = len(guesses)
        seen = state_hash in teacher_index
        teacher_action = teacher_index.get(state_hash)
        teacher_match = seen and output == teacher_action
        repeated_valid = status == "valid" and output in guesses
        output_repeat = output in seen_outputs[target]
        invalid = status != "valid"

        for bucket in (
            buckets["all"],
            buckets["nonroot"] if history_depth > 0 else None,
            by_attempt.setdefault(attempt_index, _new_bucket()),
            by_depth.setdefault(history_depth, _new_bucket()),
        ):
            if bucket is not None:
                _record_bucket(
                    bucket,
                    state_hash=state_hash,
                    seen=seen,
                    teacher_match=teacher_match,
                    invalid=invalid,
                    repeated_valid=repeated_valid,
                    output_repeat=output_repeat,
                    model_output=output,
                    teacher_action=teacher_action,
                )

        if history_depth not in observed_depths[target]:
            first_bucket = first_by_depth.setdefault(history_depth, _new_bucket())
            _record_bucket(
                first_bucket,
                state_hash=state_hash,
                seen=seen,
                teacher_match=teacher_match,
                invalid=invalid,
                repeated_valid=repeated_valid,
                output_repeat=output_repeat,
                model_output=output,
                teacher_action=teacher_action,
            )
            observed_depths[target].add(history_depth)

        if seen and not teacher_match and len(mismatch_examples) < mismatch_example_limit:
            mismatch_examples.append(
                {
                    "target": target,
                    "attempt_index": attempt_index,
                    "history_depth": history_depth,
                    "state_hash": state_hash,
                    "model_output": output,
                    "teacher_action": teacher_action,
                    "status": status,
                    "repeated_valid": repeated_valid,
                }
            )

        status_counts[status] += 1
        repeated_output_count += int(output_repeat)
        repeated_valid_count += int(repeated_valid)
        seen_outputs[target].add(output)
        if status == "valid":
            feedback = score(output, target)
            guesses.append(output)
            feedbacks.append(feedback)
            if feedback == "GGGGG":
                solved = True
                solved_count += 1
        histories[target] = (guesses, feedbacks, solved)
        next_attempt_index[target] += 1

    if current_target is not None:
        finish_target(current_target)
        finished_targets.add(current_target)
    _require(
        finished_targets == valid_targets,
        "Generation trace does not cover the exact frozen validation target set",
    )

    timing = report.get("timing") or {}
    metrics = report.get("metrics") or {}
    _require(timing.get("total_attempts") == len(trace), "Trace/timing attempt count mismatch")
    _require(metrics.get("total_games") == len(finished_targets), "Trace/metrics game count mismatch")
    _require(metrics.get("solved") == solved_count, "Trace/metrics solved count mismatch")
    _require(
        metrics.get("unsolved") == len(finished_targets) - solved_count,
        "Trace/metrics unsolved count mismatch",
    )
    expected_repeated_outputs = round(metrics.get("repeated_output_attempt_rate", 0) * len(trace))
    _require(
        expected_repeated_outputs == repeated_output_count,
        "Trace/metrics repeated-output count mismatch",
    )
    valid_attempts = status_counts["valid"]
    expected_repeated_valid = round(metrics.get("repeated_attempt_rate", 0) * valid_attempts)
    _require(
        expected_repeated_valid == repeated_valid_count,
        "Trace/metrics repeated-valid count mismatch",
    )
    invalid_attempts = len(trace) - valid_attempts
    expected_invalid = round(metrics.get("invalid_attempt_rate", 0) * len(trace))
    _require(expected_invalid == invalid_attempts, "Trace/metrics invalid count mismatch")
    for status in ("invalid_format", "invalid_lexicon"):
        expected = round(metrics.get(f"{status}_rate", 0) * len(trace))
        _require(
            expected == status_counts[status],
            f"Trace/metrics {status} count mismatch",
        )

    return {
        "games": len(finished_targets),
        "solved": solved_count,
        "status_counts": _sorted_counter(status_counts),
        "repeated_output_attempts": repeated_output_count,
        "repeated_valid_attempts": repeated_valid_count,
        "equal_states_share_recorded_prompt_hash": True,
        "all_attempts": _finalize_bucket(buckets["all"]),
        "nonroot_attempts": _finalize_bucket(buckets["nonroot"]),
        "by_attempt_index": {
            str(index): _finalize_bucket(by_attempt[index]) for index in sorted(by_attempt)
        },
        "by_history_depth": {
            str(depth): _finalize_bucket(by_depth[depth]) for depth in sorted(by_depth)
        },
        "first_occurrence_by_history_depth": {
            str(depth): _finalize_bucket(first_by_depth[depth])
            for depth in sorted(first_by_depth)
        },
        "seen_state_mismatch_examples": mismatch_examples,
    }
