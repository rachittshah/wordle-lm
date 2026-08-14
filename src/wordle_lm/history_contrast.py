"""Deterministic paired SFT data for the r2 repeat-history experiment.

The treatment and control arms use the same slot order, candidate identities,
and assistant targets.  A treatment pair contains the state immediately before
an executed repeat and its successor; the matched control duplicates the
anchor.  This keeps the intervention in the observable history only and does
not introduce a new loss or negative-label format.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from .data import DEFAULT_PROMPT_MODE, compute_state_hash
from .game import score, validate_word
from .mixing import candidate_count_bin
from .prompts import SYSTEM_PROMPT
from .rollouts import (
    BEHAVIOR_INVALID_RESCUE,
    BEHAVIOR_REPEAT_EXECUTED,
    BEHAVIOR_STUDENT_NOVEL,
    RAW_COUNTERFACTUAL_NOT_APPLICABLE,
    RAW_COUNTERFACTUAL_UNOBSERVABLE,
    REPEAT_POLICY_EXECUTE,
    reconstruct_candidates,
)


CANONICAL_SEED = 42
CANONICAL_TOTAL_ROWS = 4096
CANONICAL_SHARED_ROWS = 2048
CANONICAL_PAIR_COUNT = 1024
CANONICAL_PAIR_MAX_REPEATS = 5
CANONICAL_MIN_UNIQUE_PAIRS = 439
CANONICAL_PAIR_POOL_UNIQUE = 444
CANONICAL_PAIR_POOL_OCCURRENCES = 1199
CANONICAL_PAIR_TICKET_CAPACITY = 1029
CANONICAL_SELECTED_UNIQUE_PAIRS = 444

CANONICAL_SHARED_QUOTAS = {
    "root": 32,
    "turn1_non_singleton": 512,
    "later_non_singleton": 992,
    "singleton": 512,
}
CANONICAL_SHARED_CAPS = {
    "root": 32,
    "turn1_non_singleton": 5,
    "later_non_singleton": 2,
    "singleton": 1,
}
CANONICAL_SHARED_UNIQUE_POOL = {
    "root": 1,
    "turn1_non_singleton": 103,
    "later_non_singleton": 856,
    "singleton": 2413,
}

STATE_FIELDS = (
    "state_hash",
    "raw_prompt",
    "prompt_mode",
    "turn",
    "guesses",
    "feedbacks",
    "candidate_count",
    "candidate_sha256",
    "teacher_action",
    "episodes",
    "source_split",
)


class HistoryContrastError(ValueError):
    """Raised when collection or package invariants do not hold."""


def _require(condition, message):
    if not condition:
        raise HistoryContrastError(message)


def canonical_json_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _stable_digest(seed, *parts):
    return hashlib.sha256(
        "|".join([str(seed), *(repr(part) for part in parts)]).encode()
    ).hexdigest()


def _counter_dict(counter):
    return dict(sorted((str(key), value) for key, value in counter.items()))


def _state_semantics(record):
    return {field: record.get(field) for field in STATE_FIELDS}


def _validate_int(value, label, *, minimum=0):
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{label} must be an integer >= {minimum}, got {value!r}",
    )
    return value


def _expected_behavior(attempt, guesses, allowed_guesses):
    output = attempt.get("stripped_student_output")
    if not isinstance(output, str):
        return BEHAVIOR_INVALID_RESCUE
    try:
        validate_word(output)
    except (TypeError, ValueError):
        return BEHAVIOR_INVALID_RESCUE
    if output not in allowed_guesses:
        return BEHAVIOR_INVALID_RESCUE
    if output in guesses:
        return BEHAVIOR_REPEAT_EXECUTED
    return BEHAVIOR_STUDENT_NOVEL


def _validate_episode_outcomes(episode, attempts, solved):
    rescue_turns = [
        attempt["turn"]
        for attempt in attempts
        if attempt["executed_source"] == "expert_rescue"
    ]
    had_rescue = bool(rescue_turns)
    _require(episode.get("had_rescue") is had_rescue, "Episode had_rescue mismatch")
    _require(episode.get("rescue_count") == len(rescue_turns), "Episode rescue_count mismatch")
    _require(
        episode.get("intervention_turns") == rescue_turns,
        "Episode intervention_turns mismatch",
    )
    _require(
        episode.get("intervention_solved") is (solved and had_rescue),
        "Episode intervention_solved mismatch",
    )
    _require(
        episode.get("rescue_free_solved") is (solved and not had_rescue),
        "Episode rescue_free_solved mismatch",
    )
    expected_counterfactual = (
        RAW_COUNTERFACTUAL_UNOBSERVABLE
        if had_rescue
        else RAW_COUNTERFACTUAL_NOT_APPLICABLE
    )
    _require(
        episode.get("raw_counterfactual_solve") == expected_counterfactual,
        "Episode raw_counterfactual_solve mismatch",
    )
    _require(
        episode.get("terminal_action") == attempts[-1]["executed_action"],
        "Episode terminal_action mismatch",
    )
    _require(
        episode.get("terminal_action_source") == attempts[-1]["executed_source"],
        "Episode terminal_action_source mismatch",
    )


def reconcile_collection(
    state_records,
    episode_records,
    manifest,
    *,
    lexicon,
    train_targets,
    max_turns=6,
):
    """Reconcile every episode attempt against every aggregated state row.

    The caller should first run ``validate_dagger_states_against_manifest``;
    this function adds the episodes-file half of the binding and extracts
    eligible repeat-history transition pairs.
    """

    _require(manifest.get("manifest_schema_version") == 2, "r2 requires schema 2")
    _require(
        manifest.get("repeat_policy") == REPEAT_POLICY_EXECUTE,
        "r2 requires repeat_policy='execute'",
    )
    _require(isinstance(state_records, list) and state_records, "State records are empty")
    _require(isinstance(episode_records, list) and episode_records, "Episode records are empty")
    _validate_int(max_turns, "max_turns", minimum=1)

    state_by_hash = {}
    for record in state_records:
        _require(isinstance(record, dict), "State record is not an object")
        state_hash = record.get("state_hash")
        _require(
            isinstance(state_hash, str) and len(state_hash) == 64,
            f"Invalid state_hash {state_hash!r}",
        )
        _require(state_hash not in state_by_hash, f"Duplicate state_hash {state_hash}")
        _require(
            record.get("source_split") == "train",
            f"State {state_hash} is not train-derived",
        )
        state_by_hash[state_hash] = record

    train_targets = set(train_targets)
    _require(train_targets, "Frozen train targets are empty")
    allowed_guesses = set(lexicon.allowed_guesses)
    observed_targets = set()
    observed = defaultdict(
        lambda: {
            "occurrences": 0,
            "episodes": set(),
            "behaviors": Counter(),
            "actions": Counter(),
            "sources": Counter(),
            "raw": Counter(),
            "stripped": Counter(),
            "agree": 0,
            "disagree": 0,
        }
    )
    pair_occurrences = defaultdict(list)
    exclusion_counts = Counter()
    total_attempts = 0
    solved_count = 0
    rescue_free_solved = 0
    intervention_solved = 0
    games_with_rescue = 0
    total_rescue_count = 0

    for episode_index, episode in enumerate(episode_records):
        _require(isinstance(episode, dict), f"Episode {episode_index} is not an object")
        target = episode.get("target")
        _require(target in train_targets, f"Episode target {target!r} is not frozen train")
        _require(target not in observed_targets, f"Duplicate episode target {target!r}")
        observed_targets.add(target)
        _require(
            episode.get("repeat_policy") == REPEAT_POLICY_EXECUTE,
            f"Episode {target!r} repeat policy mismatch",
        )
        attempts = episode.get("attempts")
        _require(isinstance(attempts, list) and attempts, f"Episode {target!r} has no attempts")
        _require(len(attempts) <= max_turns, f"Episode {target!r} exceeds max_turns")
        _require(
            episode.get("num_turns") == len(attempts),
            f"Episode {target!r} num_turns mismatch",
        )

        guesses = []
        feedbacks = []
        solved = False
        for turn, attempt in enumerate(attempts):
            _require(isinstance(attempt, dict), f"Episode {target!r} attempt is not an object")
            _require(attempt.get("turn") == turn, f"Episode {target!r} turns are not contiguous")
            _require(
                attempt.get("repeat_policy") == REPEAT_POLICY_EXECUTE,
                f"Episode {target!r} attempt repeat policy mismatch",
            )
            state_hash = compute_state_hash(
                guesses, feedbacks, prompt_mode=DEFAULT_PROMPT_MODE
            )
            _require(
                attempt.get("state_hash") == state_hash,
                f"Episode {target!r} turn {turn} state_hash mismatch",
            )
            state = state_by_hash.get(state_hash)
            _require(state is not None, f"Episode references missing state {state_hash}")
            _require(
                state.get("guesses") == guesses and state.get("feedbacks") == feedbacks,
                f"Episode/state history mismatch for {state_hash}",
            )
            _require(target in state.get("episodes", []), f"State {state_hash} omits episode {target}")
            _require(
                attempt.get("expert_action") == state.get("teacher_action"),
                f"Episode/state teacher mismatch for {state_hash}",
            )
            _require(
                state.get("teacher_action") in allowed_guesses,
                f"State {state_hash} teacher action is illegal",
            )
            _require(
                state.get("teacher_action") not in guesses,
                f"State {state_hash} teacher action repeats observed history",
            )

            behavior = attempt.get("behavior")
            expected_behavior = _expected_behavior(attempt, guesses, allowed_guesses)
            _require(
                behavior == expected_behavior,
                f"Episode {target!r} turn {turn} behavior mismatch: "
                f"{behavior!r} != {expected_behavior!r}",
            )
            executed_action = attempt.get("executed_action")
            executed_source = attempt.get("executed_source")
            _require(
                executed_action in allowed_guesses,
                f"Episode {target!r} turn {turn} executed an illegal action",
            )
            expected_source = {
                BEHAVIOR_INVALID_RESCUE: "expert_rescue",
                BEHAVIOR_REPEAT_EXECUTED: "student_repeat",
                BEHAVIOR_STUDENT_NOVEL: "student",
            }[behavior]
            _require(
                executed_source == expected_source,
                f"Episode {target!r} turn {turn} executed_source mismatch",
            )
            if behavior == BEHAVIOR_INVALID_RESCUE:
                _require(
                    executed_action == state["teacher_action"],
                    f"Episode {target!r} invalid output did not execute teacher rescue",
                )
            else:
                _require(
                    executed_action == attempt.get("stripped_student_output"),
                    f"Episode {target!r} student execution differs from stripped output",
                )
            if behavior == BEHAVIOR_REPEAT_EXECUTED:
                _require(
                    executed_action in guesses,
                    f"Episode {target!r} repeat action is absent from prior history",
                )
            elif behavior == BEHAVIOR_STUDENT_NOVEL:
                _require(
                    executed_action not in guesses,
                    f"Episode {target!r} novel action repeats prior history",
                )

            feedback = attempt.get("feedback")
            _require(
                feedback == score(executed_action, target),
                f"Episode {target!r} turn {turn} feedback mismatch",
            )
            if behavior == BEHAVIOR_REPEAT_EXECUTED:
                prior_feedback = feedbacks[len(guesses) - 1 - guesses[::-1].index(executed_action)]
                _require(
                    feedback == prior_feedback,
                    f"Episode {target!r} repeated action changed feedback",
                )

            counters = observed[state_hash]
            counters["occurrences"] += 1
            counters["episodes"].add(target)
            counters["behaviors"][behavior] += 1
            counters["actions"][executed_action] += 1
            counters["sources"][executed_source] += 1
            if (
                attempt.get("raw_output_available") is True
                and attempt.get("raw_student_output") is not None
            ):
                counters["raw"][repr(attempt.get("raw_student_output"))] += 1
            counters["stripped"][repr(attempt.get("stripped_student_output"))] += 1
            if behavior == BEHAVIOR_STUDENT_NOVEL:
                if executed_action == state["teacher_action"]:
                    counters["agree"] += 1
                else:
                    counters["disagree"] += 1

            guesses.append(executed_action)
            feedbacks.append(feedback)
            total_attempts += 1
            if feedback == "GGGGG":
                solved = True
                _require(turn == len(attempts) - 1, f"Episode {target!r} continues after solve")

            if behavior == BEHAVIOR_REPEAT_EXECUTED:
                if turn == len(attempts) - 1:
                    exclusion_counts["no_successor"] += 1
                else:
                    successor_attempt = attempts[turn + 1]
                    successor_hash = successor_attempt.get("state_hash")
                    successor = state_by_hash.get(successor_hash)
                    _require(successor is not None, "Repeat successor state is missing")
                    _require(
                        state.get("turn", max_turns) <= max_turns - 2,
                        f"Repeat pair anchor {state_hash} is past turn {max_turns - 2}",
                    )
                    _require(
                        successor.get("guesses") == guesses
                        and successor.get("feedbacks") == feedbacks,
                        f"Repeat successor history mismatch for {state_hash}",
                    )
                    _require(
                        successor.get("turn") == state.get("turn") + 1,
                        f"Repeat successor turn mismatch for {state_hash}",
                    )
                    _require(
                        successor.get("candidate_count") == state.get("candidate_count")
                        and successor.get("candidate_sha256")
                        == state.get("candidate_sha256"),
                        f"Repeat changed candidate identity for {state_hash}",
                    )
                    _require(
                        successor.get("teacher_action") == state.get("teacher_action"),
                        f"Repeat changed teacher label for {state_hash}",
                    )
                    if state.get("candidate_count", 0) < 2:
                        exclusion_counts["singleton"] += 1
                    else:
                        pair_payload = {
                            "anchor_state_hash": state_hash,
                            "successor_state_hash": successor_hash,
                            "executed_action": executed_action,
                            "feedback": feedback,
                        }
                        pair_id = canonical_json_sha256(pair_payload)
                        pair_occurrences[pair_id].append(
                            {
                                **pair_payload,
                                "target": target,
                                "anchor_turn": state["turn"],
                            }
                        )

        if not solved:
            _require(
                len(attempts) == max_turns,
                f"Unsolved episode {target!r} ended before max_turns",
            )
        solved_count += int(solved)
        _validate_episode_outcomes(episode, attempts, solved)
        rescue_free_solved += int(episode["rescue_free_solved"])
        intervention_solved += int(episode["intervention_solved"])
        games_with_rescue += int(episode["had_rescue"])
        total_rescue_count += episode["rescue_count"]

    _require(
        observed_targets == train_targets,
        "Episodes do not cover the exact frozen train target set",
    )
    _require(
        manifest.get("episode_count") == len(episode_records),
        "Manifest episode_count mismatch",
    )
    _require(
        manifest.get("total_expert_labels_emitted") == total_attempts,
        "Manifest expert-label count mismatch",
    )
    _require(
        manifest.get("unique_training_examples") == len(state_records),
        "Manifest unique state count mismatch",
    )

    for state_hash, state in state_by_hash.items():
        actual = observed.get(state_hash)
        _require(actual is not None, f"Aggregated state {state_hash} has no episode occurrence")
        expected_fields = {
            "occurrence_count": actual["occurrences"],
            "episodes": sorted(actual["episodes"]),
            "behavior_counts": dict(sorted(actual["behaviors"].items())),
            "executed_action_counts": dict(sorted(actual["actions"].items())),
            "executed_source_counts": dict(sorted(actual["sources"].items())),
            "raw_proposal_counts": dict(sorted(actual["raw"].items())),
            "stripped_proposal_counts": dict(sorted(actual["stripped"].items())),
            "student_expert_agree": actual["agree"],
            "student_expert_disagree": actual["disagree"],
        }
        for field, expected in expected_fields.items():
            _require(
                state.get(field) == expected,
                f"State {state_hash} {field} does not reconcile with episodes",
            )

    pairs = []
    for pair_id in sorted(pair_occurrences):
        occurrences = sorted(
            pair_occurrences[pair_id],
            key=lambda item: (item["target"], item["anchor_turn"]),
        )
        invariant = {
            key: occurrences[0][key]
            for key in (
                "anchor_state_hash",
                "successor_state_hash",
                "executed_action",
                "feedback",
                "anchor_turn",
            )
        }
        for occurrence in occurrences[1:]:
            _require(
                all(occurrence[key] == value for key, value in invariant.items()),
                f"Pair {pair_id} has conflicting transition semantics",
            )
        anchor = state_by_hash[invariant["anchor_state_hash"]]
        successor = state_by_hash[invariant["successor_state_hash"]]
        pairs.append(
            {
                "pair_id": pair_id,
                **invariant,
                "occurrence_count": len(occurrences),
                "episodes": [item["target"] for item in occurrences],
                "candidate_count": anchor["candidate_count"],
                "candidate_count_bin": candidate_count_bin(anchor["candidate_count"]),
                "candidate_sha256": anchor["candidate_sha256"],
                "teacher_action": anchor["teacher_action"],
                "anchor": anchor,
                "successor": successor,
            }
        )

    behavior_totals = Counter()
    for values in observed.values():
        behavior_totals.update(values["behaviors"])
    _require(
        manifest.get("behavior_counts") == dict(sorted(behavior_totals.items())),
        "Manifest behavior totals do not reconcile with episodes",
    )
    outcomes = manifest.get("episode_outcomes") or {}
    expected_outcomes = {
        "rescue_free_solved": rescue_free_solved,
        "intervention_solved": intervention_solved,
        "games_with_rescue": games_with_rescue,
        "total_rescue_count": total_rescue_count,
        "total_executed_repeat_count": behavior_totals[BEHAVIOR_REPEAT_EXECUTED],
        "unsolved": len(episode_records) - solved_count,
    }
    _require(
        outcomes == expected_outcomes,
        f"Manifest episode outcomes mismatch: {outcomes!r} != {expected_outcomes!r}",
    )

    return state_by_hash, pairs, {
        "episodes": len(episode_records),
        "attempts": total_attempts,
        "states": len(state_records),
        "solved": solved_count,
        "eligible_pair_occurrences": sum(pair["occurrence_count"] for pair in pairs),
        "eligible_unique_pairs": len(pairs),
        "excluded_repeat_occurrences": _counter_dict(exclusion_counts),
        "behavior_counts": dict(sorted(behavior_totals.items())),
        "all_attempts_reconciled": True,
        "all_states_reconciled": True,
    }


def dedupe_replay_states(provenance_records):
    """Return one semantic record per validated r1 state."""

    _require(isinstance(provenance_records, list) and provenance_records, "Empty r1 provenance")
    by_state = {}
    for index, record in enumerate(provenance_records):
        _require(isinstance(record, dict), f"r1 provenance row {index} is not an object")
        state_hash = record.get("state_hash")
        semantics = _state_semantics(record)
        if state_hash in by_state:
            _require(
                _state_semantics(by_state[state_hash]) == semantics,
                f"r1 state {state_hash} has conflicting semantics",
            )
            continue
        by_state[state_hash] = record
    return [by_state[state_hash] for state_hash in sorted(by_state)]


def validate_exact_teacher_actions(records, *, lexicon, expert_policy):
    """Independently recompute the deterministic expert label for every state."""

    _require(isinstance(records, list) and records, "Teacher-validation records are empty")
    allowed = lexicon.sorted_guesses()
    by_candidate_identity = {}
    verified_states = 0
    for index, record in enumerate(records):
        guesses = record.get("guesses")
        feedbacks = record.get("feedbacks")
        _require(
            isinstance(guesses, list) and isinstance(feedbacks, list),
            f"Teacher-validation row {index} has malformed history",
        )
        candidates = reconstruct_candidates(lexicon, guesses, feedbacks)
        _require(candidates, f"Teacher-validation row {index} has no candidates")
        identity = (record.get("candidate_count"), record.get("candidate_sha256"))
        cached = by_candidate_identity.get(identity)
        if cached is None:
            expected = expert_policy.choose_guess(candidates, allowed)
            by_candidate_identity[identity] = (
                tuple(candidates),
                expected,
            )
        else:
            cached_candidates, expected = cached
            _require(
                cached_candidates == tuple(candidates),
                f"Candidate identity collision at teacher-validation row {index}",
            )
        _require(
            record.get("teacher_action") == expected,
            f"Teacher action mismatch at state {record.get('state_hash')!r}: "
            f"stored={record.get('teacher_action')!r} recomputed={expected!r}",
        )
        verified_states += 1
    return {
        "states_verified": verified_states,
        "unique_candidate_sets_verified": len(by_candidate_identity),
        "exact_expert_actions_recomputed": True,
    }


def _shared_category(record):
    turn = record.get("turn")
    candidate_count = record.get("candidate_count")
    if turn == 0:
        return "root"
    if candidate_count == 1:
        return "singleton"
    if turn == 1 and candidate_count >= 2:
        return "turn1_non_singleton"
    if isinstance(turn, int) and turn >= 2 and candidate_count >= 2:
        return "later_non_singleton"
    raise HistoryContrastError(f"State {record.get('state_hash')!r} has no replay category")


def _balanced_record_order(records, seed, category, repeat_index):
    groups = defaultdict(list)
    for record in records:
        group = (
            record.get("turn"),
            candidate_count_bin(record.get("candidate_count")),
            record.get("teacher_action"),
        )
        groups[group].append(record)
    group_order = sorted(
        groups,
        key=lambda group: _stable_digest(seed, "shared-group", category, repeat_index, group),
    )
    for group in group_order:
        groups[group].sort(
            key=lambda record: _stable_digest(
                seed,
                "shared-state",
                category,
                repeat_index,
                record["state_hash"],
            )
        )

    ordered = []
    offsets = {group: 0 for group in group_order}
    while True:
        progressed = False
        for group in group_order:
            offset = offsets[group]
            if offset < len(groups[group]):
                ordered.append(groups[group][offset])
                offsets[group] += 1
                progressed = True
        if not progressed:
            return ordered


def sample_shared_replay(
    replay_states,
    *,
    seed=CANONICAL_SEED,
    quotas=None,
    caps=None,
):
    """Select the exact shared replay core with explicit, non-redistributing quotas."""

    quotas = dict(CANONICAL_SHARED_QUOTAS if quotas is None else quotas)
    caps = dict(CANONICAL_SHARED_CAPS if caps is None else caps)
    _require(set(quotas) == set(CANONICAL_SHARED_QUOTAS), "Unexpected shared quota categories")
    _require(set(caps) == set(quotas), "Shared caps and quotas have different categories")

    state_hashes = [record.get("state_hash") for record in replay_states]
    _require(
        len(state_hashes) == len(set(state_hashes)),
        "Shared replay sampler requires unique input state hashes",
    )
    by_category = {category: [] for category in quotas}
    for record in replay_states:
        by_category[_shared_category(record)].append(record)
    _require(len(by_category["root"]) == 1, "r1 replay must contain one unique root")
    canonical_contract = (
        quotas == CANONICAL_SHARED_QUOTAS and caps == CANONICAL_SHARED_CAPS
    )
    if canonical_contract:
        actual_pool = {
            category: len(records) for category, records in by_category.items()
        }
        _require(
            actual_pool == CANONICAL_SHARED_UNIQUE_POOL,
            f"Canonical shared pool census mismatch: {actual_pool!r} != "
            f"{CANONICAL_SHARED_UNIQUE_POOL!r}",
        )

    selected = []
    category_stats = {}
    for category in CANONICAL_SHARED_QUOTAS:
        quota = _validate_int(quotas[category], f"{category} quota")
        cap = _validate_int(caps[category], f"{category} cap", minimum=1)
        pool = by_category[category]
        capacity = len(pool) * cap
        _require(
            capacity >= quota,
            f"Shared category {category} capacity {capacity} is below quota {quota}",
        )
        category_selected = []
        for repeat_index in range(cap):
            for record in _balanced_record_order(pool, seed, category, repeat_index):
                category_selected.append(
                    {
                        "category": category,
                        "repeat_index": repeat_index,
                        "state": record,
                    }
                )
                if len(category_selected) == quota:
                    break
            if len(category_selected) == quota:
                break
        _require(len(category_selected) == quota, f"Failed to fill shared category {category}")
        selected.extend(category_selected)
        repetitions = Counter(item["state"]["state_hash"] for item in category_selected)
        category_stats[category] = {
            "quota": quota,
            "cap": cap,
            "unique_pool_states": len(pool),
            "capacity": capacity,
            "selected_unique_states": len(repetitions),
            "selected_repeat_histogram": _counter_dict(Counter(repetitions.values())),
            "max_selected_state_repeats": max(repetitions.values(), default=0),
        }

    _require(
        len(selected) == sum(quotas.values()),
        "Shared replay selection did not meet its exact total",
    )
    return selected, {
        "rows": len(selected),
        "quotas": quotas,
        "categories": category_stats,
        "silent_redistribution": False,
    }


def sample_pair_tickets(
    pairs,
    *,
    quota=CANONICAL_PAIR_COUNT,
    max_pair_repeats=CANONICAL_PAIR_MAX_REPEATS,
    min_unique_pairs=CANONICAL_MIN_UNIQUE_PAIRS,
    seed=CANONICAL_SEED,
):
    """Select observed pair-occurrence tickets, capped without fabrication.

    ``max_pair_repeats`` caps observed tickets selected per *pair*. It is not
    a row/state repetition cap: each ticket emits two rows, and the control
    deliberately uses its anchor in both slots (so five tickets can yield ten
    control rows for an anchor before any cross-pair state overlap).
    """

    quota = _validate_int(quota, "pair quota", minimum=1)
    max_pair_repeats = _validate_int(max_pair_repeats, "pair cap", minimum=1)
    min_unique_pairs = _validate_int(min_unique_pairs, "minimum unique pairs", minimum=1)
    _require(isinstance(pairs, list) and pairs, "Eligible pair pool is empty")
    ids = [pair.get("pair_id") for pair in pairs]
    _require(len(ids) == len(set(ids)), "Pair pool contains duplicate pair IDs")

    for pair in pairs:
        occurrence_count = _validate_int(
            pair.get("occurrence_count"),
            f"pair {pair.get('pair_id')!r} occurrence_count",
            minimum=1,
        )
        episodes = pair.get("episodes")
        _require(
            isinstance(episodes, list)
            and len(episodes) == occurrence_count
            and len(episodes) == len(set(episodes))
            and all(isinstance(target, str) for target in episodes),
            f"Pair {pair.get('pair_id')!r} occurrence/episode linkage mismatch",
        )
        expected_pair_id = canonical_json_sha256(
            {
                "anchor_state_hash": pair.get("anchor_state_hash"),
                "successor_state_hash": pair.get("successor_state_hash"),
                "executed_action": pair.get("executed_action"),
                "feedback": pair.get("feedback"),
            }
        )
        _require(
            pair.get("pair_id") == expected_pair_id,
            f"Pair ID does not bind its transition: {pair.get('pair_id')!r}",
        )
        _require(
            isinstance(pair.get("anchor_turn"), int) and 0 <= pair["anchor_turn"] <= 4,
            f"Pair {pair['pair_id']} anchor_turn is outside 0..4",
        )

    capacity = sum(
        min(pair.get("occurrence_count", 0), max_pair_repeats) for pair in pairs
    )
    _require(capacity >= quota, f"Pair ticket capacity {capacity} is below quota {quota}")

    selected = []
    for repeat_index in range(max_pair_repeats):
        eligible = [
            pair for pair in pairs if pair.get("occurrence_count", 0) > repeat_index
        ]
        eligible.sort(
            key=lambda pair: _stable_digest(
                seed, "pair-ticket", repeat_index, pair["pair_id"]
            )
        )
        for pair in eligible:
            selected.append(
                {
                    "pair": pair,
                    "repeat_index": repeat_index,
                    "source_episode": pair["episodes"][repeat_index],
                }
            )
            if len(selected) == quota:
                break
        if len(selected) == quota:
            break

    _require(len(selected) == quota, "Pair sampler failed to meet its exact quota")
    selected_counts = Counter(item["pair"]["pair_id"] for item in selected)
    _require(
        len(selected_counts) >= min_unique_pairs,
        f"Selected only {len(selected_counts)} unique pairs; require {min_unique_pairs}",
    )
    _require(
        max(selected_counts.values(), default=0) <= max_pair_repeats,
        "Selected pair exceeded its repeat cap",
    )
    _require(
        all(
            count
            <= next(pair["occurrence_count"] for pair in pairs if pair["pair_id"] == pair_id)
            for pair_id, count in selected_counts.items()
        ),
        "Pair sampler fabricated an unobserved occurrence ticket",
    )

    canonical_contract = (
        quota == CANONICAL_PAIR_COUNT
        and max_pair_repeats == CANONICAL_PAIR_MAX_REPEATS
    )
    if canonical_contract:
        _require(
            len(pairs) == CANONICAL_PAIR_POOL_UNIQUE,
            f"Canonical unique-pair census changed: {len(pairs)} != "
            f"{CANONICAL_PAIR_POOL_UNIQUE}",
        )
        _require(
            sum(pair["occurrence_count"] for pair in pairs)
            == CANONICAL_PAIR_POOL_OCCURRENCES,
            "Canonical eligible pair-occurrence census changed",
        )
        _require(
            capacity == CANONICAL_PAIR_TICKET_CAPACITY,
            f"Canonical capped ticket capacity changed: {capacity} != "
            f"{CANONICAL_PAIR_TICKET_CAPACITY}",
        )
        _require(
            len(selected_counts) == CANONICAL_SELECTED_UNIQUE_PAIRS,
            f"Canonical selection must retain all {CANONICAL_SELECTED_UNIQUE_PAIRS} "
            "unique pairs",
        )

    return selected, {
        "quota": quota,
        "max_pair_repeats": max_pair_repeats,
        "minimum_unique_pairs": min_unique_pairs,
        "unique_pair_pool": len(pairs),
        "observed_pair_occurrences": sum(pair["occurrence_count"] for pair in pairs),
        "capped_ticket_capacity": capacity,
        "selected_unique_pairs": len(selected_counts),
        "selected_repeat_histogram": _counter_dict(Counter(selected_counts.values())),
        "max_selected_pair_repeats": max(selected_counts.values(), default=0),
        "fabricated_tickets": 0,
    }


def _chat_record(state):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": state["raw_prompt"]},
            {"role": "assistant", "content": state["teacher_action"]},
        ]
    }


def _provenance_record(
    *,
    arm,
    slot_id,
    component,
    slot_role,
    state,
    source_collection,
    selection_stratum,
    pair=None,
    pair_repeat_index=None,
    source_episode=None,
):
    chat = _chat_record(state)
    provenance = {
        **_state_semantics(state),
        "arm": arm,
        "slot_id": slot_id,
        "component": component,
        "slot_role": slot_role,
        "source_collection": source_collection,
        "source_pool": state.get("source_pool", "dagger"),
        "selection_stratum": selection_stratum,
        "candidate_count_bin": candidate_count_bin(state["candidate_count"]),
        "chat_record_sha256": canonical_json_sha256(chat),
    }
    if pair is not None:
        provenance.update(
            {
                "contrast_pair_id": pair["pair_id"],
                "anchor_state_hash": pair["anchor_state_hash"],
                "successor_state_hash": pair["successor_state_hash"],
                "repeat_executed_action": pair["executed_action"],
                "repeat_feedback": pair["feedback"],
                "pair_teacher_action": pair["teacher_action"],
                "pair_candidate_count": pair["candidate_count"],
                "pair_candidate_sha256": pair["candidate_sha256"],
                "pair_repeat_index": pair_repeat_index,
                "pair_source_episode": source_episode,
            }
        )
    return chat, provenance


def materialize_aligned_arms(
    shared_tickets,
    pair_tickets,
    *,
    seed=CANONICAL_SEED,
    expected_rows=CANONICAL_TOTAL_ROWS,
    expected_pair_count=CANONICAL_PAIR_COUNT,
):
    """Materialize aligned contrast/control chat and provenance rows."""

    units = []
    for item in shared_tickets:
        state = item["state"]
        slot_id = (
            f"shared:{item['category']}:{state['state_hash']}:{item['repeat_index']}"
        )
        units.append(
            {
                "unit_id": slot_id,
                "slots": [
                    {
                        "slot_id": slot_id,
                        "kind": "shared",
                        "shared": item,
                    }
                ],
            }
        )
    for item in pair_tickets:
        pair = item["pair"]
        prefix = f"pair:{pair['pair_id']}:{item['repeat_index']}"
        units.append(
            {
                "unit_id": prefix,
                # Pair adjacency and anchor-first ordering are part of the
                # package contract. MLX may later length-sort minibatches;
                # the package itself must still preserve the auditable pair.
                "slots": [
                    {
                        "slot_id": f"{prefix}:anchor",
                        "kind": "pair_anchor",
                        "pair": item,
                    },
                    {
                        "slot_id": f"{prefix}:variant",
                        "kind": "pair_variant",
                        "pair": item,
                    },
                ],
            }
        )
    units.sort(key=lambda unit: _stable_digest(seed, "package-unit", unit["unit_id"]))
    slots = [slot for unit in units for slot in unit["slots"]]

    arms = {
        "contrast": {"train": [], "provenance": []},
        "anchor_control": {"train": [], "provenance": []},
    }
    for slot in slots:
        if slot["kind"] == "shared":
            item = slot["shared"]
            state = item["state"]
            for arm in arms:
                chat, provenance = _provenance_record(
                    arm=arm,
                    slot_id=slot["slot_id"],
                    component="shared_replay",
                    slot_role=item["category"],
                    state=state,
                    source_collection="r1_package",
                    selection_stratum=state.get("selection_stratum", item["category"]),
                )
                arms[arm]["train"].append(chat)
                arms[arm]["provenance"].append(provenance)
            continue

        item = slot["pair"]
        pair = item["pair"]
        if slot["kind"] == "pair_anchor":
            contrast_state = control_state = pair["anchor"]
            contrast_role = control_role = "repeat_anchor"
        else:
            contrast_state = pair["successor"]
            control_state = pair["anchor"]
            contrast_role = "post_repeat_successor"
            control_role = "anchor_replay_control"
        for arm, state, role in (
            ("contrast", contrast_state, contrast_role),
            ("anchor_control", control_state, control_role),
        ):
            chat, provenance = _provenance_record(
                arm=arm,
                slot_id=slot["slot_id"],
                component="history_contrast_pair",
                slot_role=role,
                state=state,
                source_collection="r2_execute_collection",
                selection_stratum=role,
                pair=pair,
                pair_repeat_index=item["repeat_index"],
                source_episode=item["source_episode"],
            )
            arms[arm]["train"].append(chat)
            arms[arm]["provenance"].append(provenance)

    alignment = validate_aligned_arms(
        arms,
        expected_rows=expected_rows,
        expected_pair_count=expected_pair_count,
    )
    return arms, alignment


def validate_aligned_arms(
    arms,
    *,
    expected_rows=CANONICAL_TOTAL_ROWS,
    expected_pair_count=CANONICAL_PAIR_COUNT,
):
    """Fail closed unless arm differences are exactly the planned history intervention."""

    _require(set(arms) == {"contrast", "anchor_control"}, "Unexpected experiment arms")
    contrast = arms["contrast"]
    control = arms["anchor_control"]
    for arm, payload in arms.items():
        _require(
            len(payload.get("train", [])) == len(payload.get("provenance", [])),
            f"{arm} train/provenance lengths differ",
        )
    _require(
        len(contrast["train"]) == len(control["train"]),
        "Arm row counts differ",
    )
    _require(
        len(contrast["train"]) == expected_rows,
        f"Each arm must contain exactly {expected_rows} rows",
    )

    differing_user_rows = 0
    assistant_stream = []
    slot_stream = []
    seen_slots = set()
    pair_roles = {
        "contrast": defaultdict(list),
        "anchor_control": defaultdict(list),
    }
    for index, (contrast_chat, control_chat, contrast_prov, control_prov) in enumerate(
        zip(
            contrast["train"],
            control["train"],
            contrast["provenance"],
            control["provenance"],
            strict=True,
        )
    ):
        slot_id = contrast_prov.get("slot_id")
        _require(slot_id == control_prov.get("slot_id"), f"Slot {index} IDs differ")
        _require(
            isinstance(slot_id, str) and slot_id and slot_id not in seen_slots,
            f"Slot {index} ID is missing or duplicated: {slot_id!r}",
        )
        seen_slots.add(slot_id)
        slot_stream.append(slot_id)
        for arm, chat, provenance in (
            ("contrast", contrast_chat, contrast_prov),
            ("anchor_control", control_chat, control_prov),
        ):
            _require(
                provenance.get("arm") == arm,
                f"Slot {slot_id} declares the wrong provenance arm for {arm}",
            )
            _require(set(chat) == {"messages"}, f"Slot {slot_id} {arm} chat keys differ")
            messages = chat.get("messages")
            _require(
                isinstance(messages, list)
                and len(messages) == 3
                and [message.get("role") for message in messages]
                == ["system", "user", "assistant"],
                f"Slot {slot_id} {arm} message schema differs",
            )
            _require(
                all(
                    isinstance(message, dict)
                    and set(message) == {"role", "content"}
                    and isinstance(message["content"], str)
                    for message in messages
                ),
                f"Slot {slot_id} {arm} has malformed messages",
            )
            _require(
                messages[0]["content"] == SYSTEM_PROMPT,
                f"Slot {slot_id} {arm} system prompt differs",
            )
            _require(
                provenance.get("chat_record_sha256") == canonical_json_sha256(chat),
                f"Slot {slot_id} {arm} chat/provenance hash differs",
            )
            _require(
                messages[1]["content"] == provenance.get("raw_prompt")
                and messages[2]["content"] == provenance.get("teacher_action"),
                f"Slot {slot_id} {arm} chat/provenance contents differ",
            )
        contrast_messages = contrast_chat["messages"]
        control_messages = control_chat["messages"]
        _require(
            contrast_messages[0] == control_messages[0],
            f"Slot {slot_id} system messages differ",
        )
        _require(
            contrast_messages[2] == control_messages[2],
            f"Slot {slot_id} assistant targets differ",
        )
        assistant_stream.append(contrast_messages[2]["content"])
        _require(
            contrast_prov.get("candidate_count") == control_prov.get("candidate_count")
            and contrast_prov.get("candidate_sha256")
            == control_prov.get("candidate_sha256"),
            f"Slot {slot_id} candidate identities differ",
        )

        is_pair = contrast_prov.get("component") == "history_contrast_pair"
        _require(
            is_pair
            == (control_prov.get("component") == "history_contrast_pair"),
            f"Slot {slot_id} component classification differs",
        )
        if is_pair:
            pair_metadata = (
                "contrast_pair_id",
                "anchor_state_hash",
                "successor_state_hash",
                "repeat_executed_action",
                "repeat_feedback",
                "pair_teacher_action",
                "pair_candidate_count",
                "pair_candidate_sha256",
                "pair_repeat_index",
                "pair_source_episode",
                "source_collection",
            )
            _require(
                all(
                    contrast_prov.get(field) == control_prov.get(field)
                    for field in pair_metadata
                ),
                f"Slot {slot_id} pair-ticket metadata differs",
            )
            _require(
                contrast_prov.get("source_collection") == "r2_execute_collection",
                f"Slot {slot_id} pair source collection differs",
            )
            _require(
                isinstance(contrast_prov.get("pair_repeat_index"), int)
                and not isinstance(contrast_prov.get("pair_repeat_index"), bool)
                and 0
                <= contrast_prov["pair_repeat_index"]
                < CANONICAL_PAIR_MAX_REPEATS,
                f"Slot {slot_id} pair repeat index is outside the canonical cap",
            )
            expected_pair_id = canonical_json_sha256(
                {
                    "anchor_state_hash": contrast_prov.get("anchor_state_hash"),
                    "successor_state_hash": contrast_prov.get("successor_state_hash"),
                    "executed_action": contrast_prov.get("repeat_executed_action"),
                    "feedback": contrast_prov.get("repeat_feedback"),
                }
            )
            _require(
                contrast_prov.get("contrast_pair_id") == expected_pair_id,
                f"Slot {slot_id} pair ID does not bind its declared transition",
            )
            _require(
                contrast_prov.get("teacher_action")
                == control_prov.get("teacher_action")
                == contrast_prov.get("pair_teacher_action"),
                f"Slot {slot_id} teacher label differs from its declared pair label",
            )
            _require(
                contrast_prov.get("candidate_count")
                == control_prov.get("candidate_count")
                == contrast_prov.get("pair_candidate_count")
                and contrast_prov.get("candidate_sha256")
                == control_prov.get("candidate_sha256")
                == contrast_prov.get("pair_candidate_sha256"),
                f"Slot {slot_id} candidate identity differs from its declared pair identity",
            )
            ticket_key = (
                contrast_prov.get("contrast_pair_id"),
                contrast_prov.get("pair_repeat_index"),
            )
            pair_roles["contrast"][ticket_key].append(
                (index, contrast_prov.get("slot_role"), slot_id, contrast_prov)
            )
            pair_roles["anchor_control"][ticket_key].append(
                (index, control_prov.get("slot_role"), slot_id, control_prov)
            )
            for arm, provenance in (
                ("contrast", contrast_prov),
                ("anchor_control", control_prov),
            ):
                source_episode = provenance.get("pair_source_episode")
                _require(
                    isinstance(source_episode, str)
                    and source_episode in (provenance.get("episodes") or []),
                    f"Slot {slot_id} {arm} source episode is absent from state lineage",
                )
            expected_contrast_state = {
                "repeat_anchor": contrast_prov.get("anchor_state_hash"),
                "post_repeat_successor": contrast_prov.get("successor_state_hash"),
            }.get(contrast_prov.get("slot_role"))
            expected_control_state = {
                "repeat_anchor": control_prov.get("anchor_state_hash"),
                "anchor_replay_control": control_prov.get("anchor_state_hash"),
            }.get(control_prov.get("slot_role"))
            _require(
                expected_contrast_state is not None
                and contrast_prov.get("state_hash") == expected_contrast_state,
                f"Slot {slot_id} contrast state does not bind to its pair role",
            )
            _require(
                expected_control_state is not None
                and control_prov.get("state_hash") == expected_control_state,
                f"Slot {slot_id} control state does not bind to its pair role",
            )
        else:
            _require(
                contrast_prov.get("component")
                == control_prov.get("component")
                == "shared_replay",
                f"Slot {slot_id} is not a canonical shared-replay row",
            )
            _require(
                contrast_prov.get("source_collection")
                == control_prov.get("source_collection")
                == "r1_package",
                f"Slot {slot_id} shared source collection differs",
            )

        user_differs = contrast_messages[1] != control_messages[1]
        if user_differs:
            differing_user_rows += 1
            _require(
                contrast_prov.get("slot_role") == "post_repeat_successor"
                and control_prov.get("slot_role") == "anchor_replay_control",
                f"Slot {slot_id} has an unplanned user-prompt difference",
            )
            _require(
                contrast_prov.get("guesses")
                == control_prov.get("guesses")
                + [contrast_prov.get("repeat_executed_action")]
                and contrast_prov.get("feedbacks")
                == control_prov.get("feedbacks")
                + [contrast_prov.get("repeat_feedback")],
                f"Slot {slot_id} is not an exact one-repeat history contrast",
            )
        else:
            _require(
                contrast_messages == control_messages,
                f"Slot {slot_id} differs outside user content",
            )
            semantic_fields = (
                "state_hash",
                "raw_prompt",
                "turn",
                "guesses",
                "feedbacks",
                "candidate_count",
                "candidate_sha256",
                "teacher_action",
            )
            _require(
                all(contrast_prov.get(field) == control_prov.get(field) for field in semantic_fields),
                f"Slot {slot_id} semantic provenance differs unexpectedly",
            )

    pair_variant_rows = sum(
        provenance.get("slot_role") == "post_repeat_successor"
        for provenance in contrast["provenance"]
    )
    _require(
        differing_user_rows == pair_variant_rows == expected_pair_count,
        "Arm prompt differences do not equal the treatment successor count",
    )
    _require(
        len(pair_roles["contrast"])
        == len(pair_roles["anchor_control"])
        == expected_pair_count,
        "Pair-ticket count differs from the exact contract",
    )
    for ticket_key in pair_roles["contrast"]:
        contrast_roles = pair_roles["contrast"][ticket_key]
        control_roles = pair_roles["anchor_control"].get(ticket_key)
        _require(
            len(contrast_roles) == len(control_roles or []) == 2,
            f"Pair ticket {ticket_key!r} does not have exactly two slots per arm",
        )
        _require(
            [role for _, role, _, _ in contrast_roles]
            == ["repeat_anchor", "post_repeat_successor"],
            f"Contrast pair ticket {ticket_key!r} roles/order differ",
        )
        _require(
            [role for _, role, _, _ in control_roles]
            == ["repeat_anchor", "anchor_replay_control"],
            f"Control pair ticket {ticket_key!r} roles/order differ",
        )
        _require(
            contrast_roles[1][0] == contrast_roles[0][0] + 1
            and control_roles[1][0] == control_roles[0][0] + 1,
            f"Pair ticket {ticket_key!r} is not adjacent anchor-first",
        )
        lineage_fields = (
            "contrast_pair_id",
            "anchor_state_hash",
            "successor_state_hash",
            "repeat_executed_action",
            "repeat_feedback",
            "pair_teacher_action",
            "pair_candidate_count",
            "pair_candidate_sha256",
            "pair_repeat_index",
            "pair_source_episode",
            "source_collection",
        )
        lineage_payloads = [
            tuple(provenance.get(field) for field in lineage_fields)
            for rows in (contrast_roles, control_roles)
            for _, _, _, provenance in rows
        ]
        _require(
            len(set(lineage_payloads)) == 1,
            f"Pair ticket {ticket_key!r} has detached anchor/variant lineage",
        )
    return {
        "rows_per_arm": len(contrast["train"]),
        "differing_user_prompt_rows": differing_user_rows,
        "identical_system_message_stream": True,
        "identical_assistant_target_stream": True,
        "identical_candidate_identity_stream": True,
        "slot_id_stream_sha256": canonical_json_sha256(slot_stream),
        "assistant_target_stream_sha256": canonical_json_sha256(assistant_stream),
    }


def distribution_report(provenance_records):
    """Return deterministic package-distribution evidence."""

    by_turn = Counter(record["turn"] for record in provenance_records)
    by_bin = Counter(record["candidate_count_bin"] for record in provenance_records)
    by_component = Counter(record["component"] for record in provenance_records)
    by_role = Counter(record["slot_role"] for record in provenance_records)
    state_counts = Counter(record["state_hash"] for record in provenance_records)
    return {
        "rows": len(provenance_records),
        "unique_states": len(state_counts),
        "by_turn": _counter_dict(by_turn),
        "by_candidate_count_bin": _counter_dict(by_bin),
        "by_component": _counter_dict(by_component),
        "by_slot_role": _counter_dict(by_role),
        "singleton_rows": sum(
            record["candidate_count"] == 1 for record in provenance_records
        ),
        "turn_le_1_rows": sum(record["turn"] <= 1 for record in provenance_records),
        "state_repeat_histogram": _counter_dict(Counter(state_counts.values())),
        "max_state_repeats": max(state_counts.values(), default=0),
    }
