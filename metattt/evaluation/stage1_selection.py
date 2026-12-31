"""Outcome-blind experience-pool contracts for the Stage 1 selection study.

Stage 1 changes only *which source videos* are used.  Phase localization,
masked loss, optimizer settings, and update budget must remain fixed.  This
module intentionally keeps these source-selection controls separate from the
M5 phase-token controls, where ``same_count_random`` randomizes tokens inside
already selected videos.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence


class Stage1PoolRole(str, Enum):
    RELEVANT = "relevant"
    IRRELEVANT = "irrelevant"
    MISLEADING = "misleading"


class Stage1SelectionCondition(str, Enum):
    NO_TTT = "no_ttt"
    ALL_DATA = "all_data"
    RANDOM_K = "random_k"
    ORACLE_K = "oracle_k"
    IRRELEVANT_K = "irrelevant_k"
    MIXED = "mixed"


STAGE1_SELECTION_CONDITIONS = tuple(item.value for item in Stage1SelectionCondition)
STAGE1_POOL_ROLES = tuple(item.value for item in Stage1PoolRole)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class Stage1PoolAudit:
    passed: bool
    paper_ready: bool
    pool_id: str | None
    distinct_shift_count: int
    counts_by_shift: Mapping[str, Mapping[str, int]]
    violations: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Stage1SelectionPlan:
    shift_id: str
    k: int
    random_seed: int
    mixed_counts: Mapping[str, int]
    selections: Mapping[str, tuple[str, ...]]
    validation_video_ids: tuple[str, ...]
    pool_manifest_sha256: str
    plan_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _labels_by_shift(
    manifest: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Mapping[str, Any]]], list[str]]:
    violations: list[str] = []
    labels = manifest.get("labels")
    if not isinstance(labels, list) or not labels:
        return {}, ["pool: labels must be a non-empty list"]

    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    ranks: dict[tuple[str, str], set[int]] = {}
    for index, raw in enumerate(labels):
        prefix = f"pool.labels[{index}]"
        if not isinstance(raw, Mapping):
            violations.append(f"{prefix}: label must be an object")
            continue
        shift_id = raw.get("shift_id")
        video_id = raw.get("video_id")
        role = raw.get("role")
        rank = raw.get("rank")
        if not _nonempty_string(shift_id):
            violations.append(f"{prefix}: shift_id must be a non-empty string")
            continue
        if not _nonempty_string(video_id):
            violations.append(f"{prefix}: video_id must be a non-empty string")
            continue
        if role not in STAGE1_POOL_ROLES:
            violations.append(f"{prefix}: role must be one of {STAGE1_POOL_ROLES}")
            continue
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            violations.append(f"{prefix}: rank must be a positive integer")
            continue
        if not _nonempty_string(raw.get("rationale")):
            violations.append(f"{prefix}: rationale must be recorded before outcomes")
        if raw.get("label_source") != "independent_blind_relevance_review":
            violations.append(
                f"{prefix}: label_source must be 'independent_blind_relevance_review'"
            )
        if raw.get("outcome_blind") is not True:
            violations.append(f"{prefix}: outcome_blind must be true")

        shift_labels = grouped.setdefault(str(shift_id), {})
        if str(video_id) in shift_labels:
            violations.append(
                f"{prefix}: duplicate video_id {video_id!r} for shift {shift_id!r}"
            )
        else:
            shift_labels[str(video_id)] = raw
        role_ranks = ranks.setdefault((str(shift_id), str(role)), set())
        if rank in role_ranks:
            violations.append(
                f"{prefix}: duplicate rank {rank} for shift {shift_id!r} role {role!r}"
            )
        role_ranks.add(rank)
    return grouped, violations


def audit_stage1_pool_manifest(
    manifest: Mapping[str, Any],
    *,
    k: int,
    mixed_counts: Mapping[str, int],
    minimum_distinct_shifts: int,
) -> Stage1PoolAudit:
    """Validate that a relevance-labelled pool can instantiate all controls."""

    violations: list[str] = []
    if manifest.get("schema_version") != 1:
        violations.append("pool: schema_version must be 1")
    pool_id = manifest.get("pool_id")
    if not _nonempty_string(pool_id):
        violations.append("pool: pool_id must be a non-empty string")
        pool_id = None
    source_digest = manifest.get("source_phase_manifest_sha256")
    if not isinstance(source_digest, str) or not _SHA256_RE.fullmatch(source_digest):
        violations.append("pool: source_phase_manifest_sha256 must be a SHA-256 digest")
    if manifest.get("selection_provenance") != "preregistered_outcome_blind":
        violations.append(
            "pool: selection_provenance must be 'preregistered_outcome_blind'"
        )
    if manifest.get("post_selected") is not False:
        violations.append("pool: post_selected must be false")
    review = manifest.get("relevance_review")
    if not isinstance(review, Mapping):
        violations.append("pool: relevance_review must record an independent blind review")
        review = {}
    for field in ("bundle_id", "reviewer_id", "reviewed_at"):
        if not _nonempty_string(review.get(field)):
            violations.append(f"pool.relevance_review: {field} must be non-empty")
    for field in ("public_manifest_sha256", "annotations_sha256"):
        value = review.get(field)
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            violations.append(f"pool.relevance_review: {field} must be a SHA-256 digest")
    for field in (
        "independent_blind_review",
        "reviewer_is_not_pool_builder",
        "reviewer_did_not_view_stage1_outcomes",
        "reviewer_used_only_public_bundle",
        "reviewer_was_not_shown_proposed_roles",
    ):
        if review.get(field) is not True:
            violations.append(f"pool.relevance_review: {field} must be true")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(minimum_distinct_shifts, int) or minimum_distinct_shifts < 2:
        raise ValueError("minimum_distinct_shifts must be at least 2")

    mixed = {role: mixed_counts.get(role) for role in STAGE1_POOL_ROLES}
    invalid_mixed_count = any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in mixed.values()
    )
    if invalid_mixed_count:
        raise ValueError("mixed_counts must contain non-negative integer counts for every role")
    if sum(mixed.values()) != k:
        raise ValueError("mixed_counts must sum to k")
    if any(value < 1 for value in mixed.values()):
        raise ValueError("mixed must contain relevant, irrelevant, and misleading videos")

    grouped, label_violations = _labels_by_shift(manifest)
    violations.extend(label_violations)
    reviewer_id = review.get("reviewer_id")
    raw_labels = manifest.get("labels")
    if isinstance(raw_labels, list):
        for index, raw in enumerate(raw_labels):
            if isinstance(raw, Mapping) and raw.get("reviewer_id") != reviewer_id:
                violations.append(
                    f"pool.labels[{index}]: reviewer_id differs from review provenance"
                )
    validation_by_shift = manifest.get("validation_video_ids_by_shift")
    if not isinstance(validation_by_shift, Mapping):
        violations.append("pool: validation_video_ids_by_shift must be an object")
        validation_by_shift = {}
    counts_by_shift: dict[str, dict[str, int]] = {}
    for shift_id, labels in sorted(grouped.items()):
        counts = {
            role: sum(label.get("role") == role for label in labels.values())
            for role in STAGE1_POOL_ROLES
        }
        counts_by_shift[shift_id] = counts
        if counts[Stage1PoolRole.RELEVANT.value] < k:
            violations.append(f"{shift_id}: fewer than k relevant videos")
        if counts[Stage1PoolRole.IRRELEVANT.value] < k:
            violations.append(f"{shift_id}: fewer than k irrelevant videos")
        for role, required in mixed.items():
            if counts[role] < required:
                violations.append(
                    f"{shift_id}: mixed requires {required} {role} videos but has {counts[role]}"
                )
        validation_ids = validation_by_shift.get(shift_id)
        if (
            not isinstance(validation_ids, list)
            or not validation_ids
            or any(not _nonempty_string(item) for item in validation_ids)
        ):
            violations.append(f"{shift_id}: validation videos must be a non-empty list")
        else:
            if len(validation_ids) != len(set(validation_ids)):
                violations.append(f"{shift_id}: validation videos contain duplicates")
            overlap = set(validation_ids) & set(labels)
            if overlap:
                violations.append(
                    f"{shift_id}: validation videos overlap the adaptation pool: {sorted(overlap)}"
                )
    if len(grouped) < minimum_distinct_shifts:
        violations.append(
            "pool: distinct shift count is below the preregistered minimum "
            f"({len(grouped)} < {minimum_distinct_shifts})"
        )

    passed = not violations
    paper_ready = passed and manifest.get("paper_statistics_eligible") is True
    if manifest.get("paper_statistics_eligible") is True and not passed:
        violations.append("pool: paper_statistics_eligible cannot be true when gates fail")
        paper_ready = False
    return Stage1PoolAudit(
        passed=not violations,
        paper_ready=paper_ready,
        pool_id=pool_id,
        distinct_shift_count=len(grouped),
        counts_by_shift=counts_by_shift,
        violations=tuple(violations),
    )


def _ranked_ids(
    labels: Mapping[str, Mapping[str, Any]], role: Stage1PoolRole
) -> tuple[str, ...]:
    rows = [row for row in labels.values() if row.get("role") == role.value]
    rows.sort(key=lambda row: (int(row["rank"]), str(row["video_id"])))
    return tuple(str(row["video_id"]) for row in rows)


def build_stage1_selection_plan(
    manifest: Mapping[str, Any],
    *,
    shift_id: str,
    k: int,
    random_seed: int,
    mixed_counts: Mapping[str, int],
    minimum_distinct_shifts: int,
) -> Stage1SelectionPlan:
    """Build all six frozen source-video selections for one shift."""

    audit = audit_stage1_pool_manifest(
        manifest,
        k=k,
        mixed_counts=mixed_counts,
        minimum_distinct_shifts=minimum_distinct_shifts,
    )
    if not audit.passed:
        raise ValueError("Stage 1 pool is not ready: " + "; ".join(audit.violations))
    grouped, _ = _labels_by_shift(manifest)
    if shift_id not in grouped:
        raise KeyError(f"unknown shift_id {shift_id!r}")
    labels = grouped[shift_id]
    validation_video_ids = tuple(manifest["validation_video_ids_by_shift"][shift_id])
    all_ids = tuple(sorted(labels))
    if len(all_ids) < k:
        raise ValueError("pool contains fewer than k videos")

    relevant = _ranked_ids(labels, Stage1PoolRole.RELEVANT)[:k]
    irrelevant = _ranked_ids(labels, Stage1PoolRole.IRRELEVANT)[:k]
    mixed: list[str] = []
    for role in Stage1PoolRole:
        mixed.extend(_ranked_ids(labels, role)[: int(mixed_counts[role.value])])
    random_ids = tuple(random.Random(random_seed).sample(list(all_ids), k))
    fixed_sets = {frozenset(relevant), frozenset(irrelevant), frozenset(mixed)}
    if frozenset(random_ids) in fixed_sets:
        raise ValueError(
            "random_k is identical to oracle_k, irrelevant_k, or mixed; "
            "preregister a different seed"
        )

    selections: dict[str, tuple[str, ...]] = {
        Stage1SelectionCondition.NO_TTT.value: (),
        Stage1SelectionCondition.ALL_DATA.value: all_ids,
        Stage1SelectionCondition.RANDOM_K.value: random_ids,
        Stage1SelectionCondition.ORACLE_K.value: relevant,
        Stage1SelectionCondition.IRRELEVANT_K.value: irrelevant,
        Stage1SelectionCondition.MIXED.value: tuple(mixed),
    }
    pool_digest = canonical_json_sha256(manifest)
    plan_payload = {
        "schema_version": 1,
        "shift_id": shift_id,
        "k": k,
        "random_seed": random_seed,
        "mixed_counts": dict(mixed_counts),
        "selections": {key: list(value) for key, value in selections.items()},
        "validation_video_ids": list(validation_video_ids),
        "pool_manifest_sha256": pool_digest,
    }
    return Stage1SelectionPlan(
        shift_id=shift_id,
        k=k,
        random_seed=random_seed,
        mixed_counts=dict(mixed_counts),
        selections=selections,
        validation_video_ids=validation_video_ids,
        pool_manifest_sha256=pool_digest,
        plan_sha256=canonical_json_sha256(plan_payload),
    )


def audit_stage1_selection_plan(
    plan: Mapping[str, Any], expected: Stage1SelectionPlan
) -> tuple[str, ...]:
    """Return exact-lock violations for a serialized selection plan."""

    violations: list[str] = []
    for field, expected_value in (
        ("shift_id", expected.shift_id),
        ("k", expected.k),
        ("random_seed", expected.random_seed),
        ("pool_manifest_sha256", expected.pool_manifest_sha256),
        ("plan_sha256", expected.plan_sha256),
    ):
        if plan.get(field) != expected_value:
            violations.append(f"plan: {field} differs from the frozen value")
    if tuple(plan.get("validation_video_ids", ())) != expected.validation_video_ids:
        violations.append("plan: validation videos differ from the frozen plan")
    raw = plan.get("selections")
    if not isinstance(raw, Mapping):
        return tuple(violations + ["plan: selections must be an object"])
    if set(raw) != set(STAGE1_SELECTION_CONDITIONS):
        violations.append("plan: condition set differs from the required six conditions")
    for condition, expected_ids in expected.selections.items():
        value = raw.get(condition)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            violations.append(f"plan: {condition} selection must be a list")
            continue
        if tuple(value) != expected_ids:
            violations.append(f"plan: {condition} selected videos differ from the frozen plan")
        if len(value) != len(set(value)):
            violations.append(f"plan: {condition} contains duplicate videos")
    return tuple(violations)
