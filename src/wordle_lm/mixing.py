"""Deterministic, auditable sampling for the r1 Wordle DAgger corpus."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict


DAGGER_STRATUM_INVALID = "invalid_rescue"
DAGGER_STRATUM_REPEAT = "repeat_rescue"
DAGGER_STRATUM_DISAGREEMENT = "novel_legal_disagreement"
DAGGER_STRATUM_OTHER = "agreement_or_other"
DAGGER_STRATA = (
    DAGGER_STRATUM_INVALID,
    DAGGER_STRATUM_REPEAT,
    DAGGER_STRATUM_DISAGREEMENT,
    DAGGER_STRATUM_OTHER,
)

DAGGER_REDISTRIBUTION_PRIORITY = (
    DAGGER_STRATUM_REPEAT,
    DAGGER_STRATUM_INVALID,
    DAGGER_STRATUM_DISAGREEMENT,
    DAGGER_STRATUM_OTHER,
)

DEFAULT_DAGGER_STRATUM_WEIGHTS = {
    DAGGER_STRATUM_INVALID: 0.25,
    DAGGER_STRATUM_REPEAT: 0.25,
    DAGGER_STRATUM_DISAGREEMENT: 0.30,
    DAGGER_STRATUM_OTHER: 0.20,
}

ALLOWED_BEHAVIOR_KEYS = frozenset({
    "invalid_output_rescue",
    "repeat_output_rescue",
    "repeat_output_executed",
    "student_novel",
})


def candidate_count_bin(count: int) -> str:
    """Return the fixed candidate-count bin used by r1 balancing."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError(f"candidate_count must be a positive integer, got {count!r}")
    if count == 1:
        return "1"
    if count <= 4:
        return "2-4"
    if count <= 15:
        return "5-15"
    if count <= 63:
        return "16-63"
    return "64+"


def dagger_stratum(record: dict) -> str:
    """Classify one aggregated DAgger state by its most useful recovery signal."""
    behavior_counts = record.get("behavior_counts") or {}
    unknown = set(behavior_counts) - ALLOWED_BEHAVIOR_KEYS
    if unknown:
        raise ValueError(f"unknown DAgger behavior keys: {sorted(unknown)}")
    for key, value in behavior_counts.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"invalid behavior count {key!r}: {value!r}")
    guesses = record.get("guesses") or []
    if not isinstance(guesses, list) or any(not isinstance(guess, str) for guess in guesses):
        raise ValueError("DAgger record guesses must be a list of strings")
    if len(guesses) != len(set(guesses)):
        # Execute-mode behavior is recorded on the predecessor state. The
        # actual history-conditioning example is the following state, whose
        # stored history contains the duplicate.
        return DAGGER_STRATUM_REPEAT
    invalid_count = behavior_counts.get("invalid_output_rescue", 0)
    repeat_count = behavior_counts.get("repeat_output_rescue", 0)
    if invalid_count > 0 and invalid_count >= repeat_count:
        return DAGGER_STRATUM_INVALID
    if repeat_count > 0:
        return DAGGER_STRATUM_REPEAT
    if record.get("student_expert_disagree", 0) > 0:
        return DAGGER_STRATUM_DISAGREEMENT
    return DAGGER_STRATUM_OTHER


def largest_remainder_quotas(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Allocate an integer total deterministically using largest remainders."""
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError(f"total must be a nonnegative integer, got {total!r}")
    if not weights:
        raise ValueError("weights must not be empty")
    for name, weight in weights.items():
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError(f"weight {name!r} must be finite and nonnegative, got {weight!r}")
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("at least one weight must be positive")

    exact = {name: total * weight / weight_sum for name, weight in weights.items()}
    result = {name: math.floor(value) for name, value in exact.items()}
    remaining = total - sum(result.values())
    order = sorted(weights, key=lambda name: (-(exact[name] - result[name]), name))
    for name in order[:remaining]:
        result[name] += 1
    return result


def _stable_digest(seed: int, *parts: object) -> str:
    payload = "|".join([str(seed), *(repr(part) for part in parts)])
    return hashlib.sha256(payload.encode()).hexdigest()


def _state_key(record: dict) -> str:
    state_hash = record.get("state_hash")
    if not isinstance(state_hash, str) or len(state_hash) != 64:
        raise ValueError(f"record has invalid state_hash: {state_hash!r}")
    return state_hash


def balanced_cycle_sample(
    pool: list[dict],
    quota: int,
    *,
    seed: int,
    max_item_repeats: int,
    group_fn,
) -> tuple[list[dict], dict]:
    """
    Sample exactly ``quota`` records while cycling evenly across groups.

    Each unique state may appear at most ``max_item_repeats`` times. Groups
    are deterministic hashes of ``group_fn(record)`` and items are cycled
    within each group, so no input ordering or Python hash randomization can
    affect the output.
    """
    if quota < 0:
        raise ValueError("quota must be nonnegative")
    if max_item_repeats < 1:
        raise ValueError("max_item_repeats must be at least 1")

    unique = {}
    for record in pool:
        key = _state_key(record)
        if key in unique:
            raise ValueError(f"duplicate state_hash in sampling pool: {key}")
        unique[key] = record
    capacity = len(unique) * max_item_repeats
    if quota > capacity:
        raise ValueError(
            f"sampling quota {quota} exceeds capped pool capacity {capacity} "
            f"({len(unique)} unique states x {max_item_repeats} repeats)"
        )
    if quota == 0:
        return [], {
            "quota": 0,
            "capacity": capacity,
            "unique_pool_size": len(unique),
            "by_group": {},
            "repeat_histogram": {},
            "max_observed_repeats": 0,
        }

    grouped = defaultdict(list)
    for record in unique.values():
        group = group_fn(record)
        grouped[group].append(record)

    group_order = sorted(grouped, key=lambda group: _stable_digest(seed, "group", group))
    for group in group_order:
        grouped[group].sort(key=lambda record: _stable_digest(seed, "item", group, _state_key(record)))

    pointers = {group: 0 for group in group_order}
    repeat_counts = Counter()
    selected = []
    group_counts = Counter()

    while len(selected) < quota:
        progressed = False
        for group in group_order:
            records = grouped[group]
            for _ in range(len(records)):
                record = records[pointers[group] % len(records)]
                pointers[group] += 1
                key = _state_key(record)
                if repeat_counts[key] >= max_item_repeats:
                    continue
                selected.append(record)
                repeat_counts[key] += 1
                group_counts[str(group)] += 1
                progressed = True
                break
            if len(selected) == quota:
                break
        if not progressed:
            raise ValueError("sampling exhausted all capped records before reaching quota")

    repeat_histogram = Counter(repeat_counts.values())
    capacity_by_group = {
        str(group): len(grouped[group]) * max_item_repeats for group in group_order
    }
    return selected, {
        "quota": quota,
        "capacity": capacity,
        "unique_pool_size": len(unique),
        "by_group": dict(sorted(group_counts.items())),
        "capacity_by_group": dict(sorted(capacity_by_group.items())),
        "repeat_histogram": {str(k): v for k, v in sorted(repeat_histogram.items())},
        "max_observed_repeats": max(repeat_counts.values(), default=0),
    }


def dedupe_expert_states(examples: list[dict]) -> list[dict]:
    """Dedupe expert examples by state and fail on contradictory labels."""
    aggregated = {}
    invariant_names = (
        "state_hash",
        "raw_prompt",
        "raw_completion",
        "prompt_mode",
        "turn",
        "guesses",
        "feedbacks",
        "candidate_count",
        "candidate_sha256",
    )
    for example in examples:
        state_hash = _state_key(example)
        invariants = {name: example.get(name) for name in invariant_names}
        if state_hash not in aggregated:
            aggregated[state_hash] = {
                **invariants,
                "teacher_action": example["raw_completion"],
                "occurrence_count": 0,
                "episodes": set(),
                "source_split": "train",
            }
        entry = aggregated[state_hash]
        for name, value in invariants.items():
            if entry.get(name) != value:
                raise ValueError(
                    f"expert state {state_hash} has conflicting {name}: "
                    f"{entry.get(name)!r} vs {value!r}"
                )
        entry["occurrence_count"] += 1
        entry["episodes"].add(example["target"])

    result = []
    for state_hash in sorted(aggregated):
        entry = aggregated[state_hash]
        entry["episodes"] = sorted(entry["episodes"])
        result.append(entry)
    return result


def assign_exclusive_pool_ownership(
    expert_pool: list[dict], dagger_pool: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    """Give every state one owner: root, then DAgger, then expert."""
    expert_by_state = {_state_key(record): record for record in expert_pool}
    dagger_by_state = {_state_key(record): record for record in dagger_pool}
    if len(expert_by_state) != len(expert_pool):
        raise ValueError("expert pool contains duplicate state hashes")
    if len(dagger_by_state) != len(dagger_pool):
        raise ValueError("DAgger pool contains duplicate state hashes")

    root_hashes = {
        state_hash for state_hash, record in expert_by_state.items() if record["turn"] == 0
    }
    kept_dagger = []
    root_overlap_removed_from_dagger = []
    nonroot_overlap_removed_from_expert = []
    for record in dagger_pool:
        state_hash = _state_key(record)
        expert = expert_by_state.get(state_hash)
        if expert is None:
            if record.get("turn") == 0:
                raise ValueError(
                    "DAgger contains a turn-zero state with no canonical expert root owner"
                )
            kept_dagger.append(record)
            continue
        if expert["teacher_action"] != record["teacher_action"]:
            raise ValueError(
                f"state {state_hash} has conflicting expert/DAgger teacher labels: "
                f"{expert['teacher_action']!r} vs {record['teacher_action']!r}"
            )
        for field in (
            "raw_prompt",
            "prompt_mode",
            "turn",
            "guesses",
            "feedbacks",
            "candidate_count",
            "candidate_sha256",
        ):
            if expert.get(field) != record.get(field):
                raise ValueError(
                    f"state {state_hash} has conflicting expert/DAgger {field}: "
                    f"{expert.get(field)!r} vs {record.get(field)!r}"
                )
        if state_hash in root_hashes:
            root_overlap_removed_from_dagger.append(state_hash)
        else:
            kept_dagger.append(record)
            nonroot_overlap_removed_from_expert.append(state_hash)

    removed_from_expert = set(nonroot_overlap_removed_from_expert)
    kept_expert = [
        record for record in expert_pool if _state_key(record) not in removed_from_expert
    ]
    return sorted(kept_expert, key=_state_key), sorted(kept_dagger, key=_state_key), {
        "ownership_precedence": ["root", "dagger_nonroot", "expert_nonroot"],
        "input_expert_states": len(expert_pool),
        "input_dagger_states": len(dagger_pool),
        "root_overlap_removed_from_dagger": len(root_overlap_removed_from_dagger),
        "nonroot_overlap_removed_from_expert": len(nonroot_overlap_removed_from_expert),
        "remaining_expert_states": len(kept_expert),
        "remaining_dagger_states": len(kept_dagger),
        "overlap_state_hashes_sha256": hashlib.sha256(
            ",".join(sorted(
                root_overlap_removed_from_dagger + nonroot_overlap_removed_from_expert
            )).encode()
        ).hexdigest(),
    }


def sample_dagger_states(
    pool: list[dict],
    quota: int,
    *,
    seed: int,
    max_state_repeats: int,
    stratum_weights: dict[str, float] | None = None,
) -> tuple[list[dict], dict]:
    """Sample the DAgger half with failure-stratum and state balancing."""
    weights = dict(stratum_weights or DEFAULT_DAGGER_STRATUM_WEIGHTS)
    if set(weights) != set(DAGGER_STRATA):
        raise ValueError(f"stratum weights must have exactly {DAGGER_STRATA!r}")

    by_stratum = {name: [] for name in DAGGER_STRATA}
    for record in pool:
        by_stratum[dagger_stratum(record)].append(record)

    requested = largest_remainder_quotas(quota, weights)
    capacity = {
        name: len(by_stratum[name]) * max_state_repeats for name in DAGGER_STRATA
    }
    allocated = {name: min(requested[name], capacity[name]) for name in DAGGER_STRATA}
    unmet_requested = {name: requested[name] - allocated[name] for name in DAGGER_STRATA}
    shortage = quota - sum(allocated.values())
    deficits = [
        [name, unmet_requested[name]] for name in DAGGER_STRATA if unmet_requested[name]
    ]
    transfers = []

    # Prefer repeat recovery, then invalid recovery, then legal disagreement,
    # then ordinary states whenever a requested stratum lacks capacity.
    for name in DAGGER_REDISTRIBUTION_PRIORITY:
        spare = capacity[name] - allocated[name]
        while spare and deficits:
            source, deficit = deficits[0]
            take = min(spare, deficit)
            allocated[name] += take
            spare -= take
            shortage -= take
            transfers.append({"from_stratum": source, "to_stratum": name, "count": take})
            deficit -= take
            if deficit:
                deficits[0][1] = deficit
            else:
                deficits.pop(0)
    if shortage:
        raise ValueError(
            f"DAgger pool cannot fill quota {quota} under max_state_repeats="
            f"{max_state_repeats}; remaining shortage={shortage}, capacity={capacity}"
        )

    selected = []
    stratum_stats = {}
    for index, name in enumerate(DAGGER_STRATA):
        sample, stats = balanced_cycle_sample(
            by_stratum[name],
            allocated[name],
            seed=seed + 101 * (index + 1),
            max_item_repeats=max_state_repeats,
            group_fn=lambda record: (
                f"turn={record['turn']}",
                f"candidates={candidate_count_bin(record['candidate_count'])}",
            ),
        )
        selected.extend(sample)
        stratum_stats[name] = stats

    return selected, {
        "quota": quota,
        "weights": weights,
        "requested": requested,
        "capacity": capacity,
        "allocated_after_redistribution": allocated,
        "unmet_requested_before_redistribution": unmet_requested,
        "redistributed_in": {
            name: max(0, allocated[name] - requested[name]) for name in DAGGER_STRATA
        },
        "redistribution_transfers": transfers,
        "strata": stratum_stats,
    }


def sample_expert_states(
    pool: list[dict],
    quota: int,
    *,
    seed: int,
    max_state_repeats: int,
    max_root_total: int,
) -> tuple[list[dict], dict]:
    """Sample the expert half with a bounded root and balanced later turns."""
    if max_root_total < 0:
        raise ValueError("max_root_total must be nonnegative")
    roots = [record for record in pool if record["turn"] == 0]
    nonroots = [record for record in pool if record["turn"] > 0]
    if len(roots) != 1:
        raise ValueError(f"expert pool must contain exactly one canonical root, got {len(roots)}")
    if quota < max_root_total:
        raise ValueError("expert quota is smaller than the required root allocation")
    root_quota = max_root_total
    nonroot_quota = quota - root_quota

    root_sample, root_stats = balanced_cycle_sample(
        roots,
        root_quota,
        seed=seed + 1,
        max_item_repeats=max(1, max_root_total),
        group_fn=lambda record: "root",
    )
    nonroot_sample, nonroot_stats = balanced_cycle_sample(
        nonroots,
        nonroot_quota,
        seed=seed + 2,
        max_item_repeats=max_state_repeats,
        group_fn=lambda record: (
            f"turn={record['turn']}",
            f"candidates={candidate_count_bin(record['candidate_count'])}",
        ),
    )
    return root_sample + nonroot_sample, {
        "quota": quota,
        "root_quota": root_quota,
        "nonroot_quota": nonroot_quota,
        "max_root_total": max_root_total,
        "max_state_repeats": max_state_repeats,
        "root": root_stats,
        "nonroot": nonroot_stats,
    }


def materialize_mixture(
    expert_pool: list[dict],
    dagger_pool: list[dict],
    *,
    total_size: int = 8192,
    dagger_fraction: float = 0.50,
    seed: int = 42,
    max_state_repeats: int = 4,
    max_root_total: int = 32,
) -> tuple[list[dict], dict]:
    """Create the exact-size, deterministically ordered r1 mixture."""
    if not isinstance(total_size, int) or isinstance(total_size, bool) or total_size < 2:
        raise ValueError("total_size must be an integer of at least 2")
    if not isinstance(dagger_fraction, (int, float)) or not 0 < dagger_fraction < 1:
        raise ValueError("dagger_fraction must be strictly between 0 and 1")

    pool_quotas = largest_remainder_quotas(
        total_size, {"dagger": dagger_fraction, "expert": 1 - dagger_fraction}
    )
    owned_expert, owned_dagger, cross_stats = assign_exclusive_pool_ownership(
        expert_pool, dagger_pool
    )
    expert_selected, expert_stats = sample_expert_states(
        owned_expert,
        pool_quotas["expert"],
        seed=seed,
        max_state_repeats=max_state_repeats,
        max_root_total=max_root_total,
    )
    dagger_selected, dagger_stats = sample_dagger_states(
        owned_dagger,
        pool_quotas["dagger"],
        seed=seed + 10_000,
        max_state_repeats=max_state_repeats,
    )

    staged = []
    repeat_indices = Counter()
    for source_pool, records in (("expert", expert_selected), ("dagger", dagger_selected)):
        for record in records:
            state_hash = _state_key(record)
            repeat_index = repeat_indices[(source_pool, state_hash)]
            repeat_indices[(source_pool, state_hash)] += 1
            instance_id = f"{source_pool}:{state_hash}:{repeat_index}"
            staged.append({
                "source_pool": source_pool,
                "sample_instance_id": instance_id,
                "sample_repeat_index": repeat_index,
                "record": record,
            })
    staged.sort(key=lambda item: _stable_digest(seed, "mixture", item["sample_instance_id"]))

    if len(staged) != total_size:
        raise AssertionError(f"internal mixture size error: {len(staged)} != {total_size}")
    root_count = sum(1 for item in staged if item["record"]["turn"] == 0)
    if root_count != max_root_total:
        raise AssertionError(f"root allocation mismatch: {root_count} != {max_root_total}")
    return staged, {
        "total_size": total_size,
        "pool_quotas": pool_quotas,
        "max_state_repeats": max_state_repeats,
        "max_root_total": max_root_total,
        "cross_dedupe": cross_stats,
        "expert_sampling": expert_stats,
        "dagger_sampling": dagger_stats,
    }
