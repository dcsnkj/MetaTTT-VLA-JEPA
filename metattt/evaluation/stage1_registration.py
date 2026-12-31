"""Content-addressed registration for the Stage 1 six-condition study."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

from metattt.evaluation.stage1_misleading import sha256_file
from metattt.evaluation.stage1_selection import (
    STAGE1_SELECTION_CONDITIONS,
    Stage1SelectionPlan,
    audit_stage1_pool_manifest,
    audit_stage1_selection_plan,
    build_stage1_selection_plan,
)
from metattt.evaluation.stage1_shifts import (
    canonical_shift_catalog_sha256,
    validate_stage1_shift_catalog,
)


def stage1_plan_from_mapping(raw: Mapping[str, Any]) -> Stage1SelectionPlan:
    required = {field.name for field in fields(Stage1SelectionPlan)}
    if set(raw) != required:
        raise ValueError("serialized Stage 1 plan fields differ from the schema")
    selections = raw.get("selections")
    if not isinstance(selections, Mapping):
        raise ValueError("serialized Stage 1 selections must be an object")
    return Stage1SelectionPlan(
        shift_id=str(raw["shift_id"]),
        k=int(raw["k"]),
        random_seed=int(raw["random_seed"]),
        mixed_counts={key: int(value) for key, value in raw["mixed_counts"].items()},
        selections={key: tuple(value) for key, value in selections.items()},
        validation_video_ids=tuple(raw["validation_video_ids"]),
        pool_manifest_sha256=str(raw["pool_manifest_sha256"]),
        plan_sha256=str(raw["plan_sha256"]),
    )


def compute_stage1_registration_sha256(registration: Mapping[str, Any]) -> str:
    payload = dict(registration)
    payload.pop("registration_sha256", None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_stage1_registration(
    pool_manifest_path: str | Path,
    phase_manifest_path: str | Path,
    shift_catalog_path: str | Path,
    unit_template_path: str | Path,
    model_load_preflight_path: str | Path,
    shift_preflight_path: str | Path,
    *,
    study_id: str,
    registered_at: str,
    expected_project_revision: str,
    k: int = 3,
    mixed_counts: Mapping[str, int] | None = None,
    random_seeds_by_shift: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build, but do not write, an outcome-blind immutable registration."""

    mixed_counts = mixed_counts or {
        "relevant": 1,
        "irrelevant": 1,
        "misleading": 1,
    }
    pool_path = Path(pool_manifest_path).resolve(strict=True)
    phase_path = Path(phase_manifest_path).resolve(strict=True)
    shift_path = Path(shift_catalog_path).resolve(strict=True)
    unit_path = Path(unit_template_path).resolve(strict=True)
    model_preflight_path = Path(model_load_preflight_path).resolve(strict=True)
    shift_preflight_path = Path(shift_preflight_path).resolve(strict=True)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    shifts = json.loads(shift_path.read_text(encoding="utf-8"))
    units_payload = json.loads(unit_path.read_text(encoding="utf-8"))
    model_preflight = json.loads(model_preflight_path.read_text(encoding="utf-8"))
    shift_preflight = json.loads(shift_preflight_path.read_text(encoding="utf-8"))
    shift_violations = validate_stage1_shift_catalog(shifts)
    if shift_violations:
        raise ValueError("invalid shift catalog: " + "; ".join(shift_violations))
    shift_rows = {row["shift_id"]: row for row in shifts["shifts"]}
    audit = audit_stage1_pool_manifest(
        pool,
        k=k,
        mixed_counts=mixed_counts,
        minimum_distinct_shifts=len(shift_rows),
    )
    if not audit.paper_ready:
        raise ValueError("Stage 1 pool is not paper ready: " + "; ".join(audit.violations))
    if sha256_file(phase_path) != pool.get("source_phase_manifest_sha256"):
        raise ValueError("pool is not bound to the supplied phase manifest")
    if pool.get("shift_catalog_sha256") != canonical_shift_catalog_sha256(shifts):
        raise ValueError("pool is not bound to the supplied shift catalog")
    if not isinstance(units_payload, Mapping) or not isinstance(
        units_payload.get("units"), list
    ):
        raise ValueError("unit template must contain units")
    if units_payload.get("outcome_blind") is not True or units_payload.get("post_selected") is not False:
        raise ValueError("unit template must be outcome-blind and not post-selected")
    if random_seeds_by_shift is None or set(random_seeds_by_shift) != set(shift_rows):
        raise ValueError("random_seeds_by_shift must cover every frozen shift")
    runtime = units_payload.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("unit template must contain a runtime object")
    if (
        model_preflight.get("run_kind") != "real_checkpoint_stage1_model_load_preflight"
        or model_preflight.get("validation_passed") is not True
    ):
        raise ValueError("a passed real-checkpoint model-load preflight is required")
    if model_preflight.get("project_revision") != expected_project_revision:
        raise ValueError("model-load preflight revision differs from the registration")
    checkpoint_identity = model_preflight.get("checkpoint")
    runtime_identity = model_preflight.get("runtime_config")
    model_identity = model_preflight.get("model")
    if not isinstance(checkpoint_identity, Mapping) or not isinstance(
        runtime_identity, Mapping
    ) or not isinstance(model_identity, Mapping):
        raise ValueError("model-load preflight lacks frozen runtime identity")
    if checkpoint_identity.get("path") != runtime.get("checkpoint_path"):
        raise ValueError("model-load preflight used a different logical checkpoint path")
    action_stats_key = runtime.get("action_stats_key")
    if not isinstance(action_stats_key, str) or not action_stats_key:
        raise ValueError("unit runtime must freeze a non-empty action_stats_key")
    if model_identity.get("action_stats_key") != action_stats_key:
        raise ValueError("model-load preflight action statistics differ from runtime")
    if (
        shift_preflight.get("run_kind") != "real_libero_stage1_shift_preflight"
        or shift_preflight.get("validation_passed") is not True
    ):
        raise ValueError("a passed real-LIBERO shift preflight is required")
    if shift_preflight.get("project_revision") != expected_project_revision:
        raise ValueError("shift preflight revision differs from the registration")
    if shift_preflight.get("shift_catalog_sha256") != canonical_shift_catalog_sha256(
        shifts
    ):
        raise ValueError("shift preflight is not bound to the supplied shift catalog")

    plans = {
        shift_id: build_stage1_selection_plan(
            pool,
            shift_id=shift_id,
            k=k,
            random_seed=int(random_seeds_by_shift[shift_id]),
            mixed_counts=mixed_counts,
            minimum_distinct_shifts=len(shift_rows),
        ).as_dict()
        for shift_id in shift_rows
    }
    units: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(units_payload["units"]):
        if not isinstance(raw, Mapping):
            raise ValueError(f"units[{index}] must be an object")
        unit_id = raw.get("unit_id")
        shift_id = raw.get("shift_id")
        if not isinstance(unit_id, str) or not unit_id or unit_id in seen:
            raise ValueError(f"units[{index}] has an invalid or duplicate unit_id")
        if shift_id not in shift_rows:
            raise ValueError(f"units[{index}] names an unknown shift")
        seen.add(unit_id)
        required = ("suite", "task_id", "init_state_id", "action_seed")
        if any(field not in raw for field in required):
            raise ValueError(f"units[{index}] is missing environment identity")
        unit = dict(raw)
        unit["plan_sha256"] = plans[str(shift_id)]["plan_sha256"]
        unit["reports"] = {
            condition: f".runtime/{study_id}/{unit_id}/{condition}/report.json"
            for condition in STAGE1_SELECTION_CONDITIONS
        }
        units.append(unit)
    counts = {
        shift_id: sum(unit["shift_id"] == shift_id for unit in units)
        for shift_id in shift_rows
    }
    if any(count < int(units_payload.get("minimum_units_per_shift", 1)) for count in counts.values()):
        raise ValueError("unit template has too few units for a shift")
    registration = {
        "schema_version": 1,
        "study_id": study_id,
        "registered_at": registered_at,
        "selection_provenance": "preregistered_outcome_blind",
        "post_selected": False,
        "paper_statistics_eligible": True,
        "study_complete": False,
        "expected_project_revision": expected_project_revision,
        "conditions": list(STAGE1_SELECTION_CONDITIONS),
        "pool_manifest_path": str(pool_path),
        "pool_manifest_sha256": plans[next(iter(plans))]["pool_manifest_sha256"],
        "pool_file_sha256": sha256_file(pool_path),
        "phase_manifest_path": str(phase_path),
        "phase_manifest_sha256": sha256_file(phase_path),
        "shift_catalog_path": str(shift_path),
        "shift_catalog_sha256": canonical_shift_catalog_sha256(shifts),
        "unit_template_path": str(unit_path),
        "unit_template_sha256": sha256_file(unit_path),
        "model_load_preflight_path": str(model_preflight_path),
        "model_load_preflight_sha256": sha256_file(model_preflight_path),
        "shift_preflight_path": str(shift_preflight_path),
        "shift_preflight_sha256": sha256_file(shift_preflight_path),
        "checkpoint_identity": dict(checkpoint_identity),
        "runtime_config_identity": dict(runtime_identity),
        "model_identity": dict(model_identity),
        "k": k,
        "mixed_counts": dict(mixed_counts),
        "plans": plans,
        "minimum_distinct_shifts": len(shift_rows),
        "minimum_units_per_shift": int(units_payload.get("minimum_units_per_shift", 1)),
        "minimum_delta_select": float(units_payload.get("minimum_delta_select", 0.0)),
        "require_each_shift_positive": True,
        "require_aggregate_ci_lower_positive": bool(
            units_payload.get("require_aggregate_ci_lower_positive", False)
        ),
        "bootstrap_samples": int(units_payload.get("bootstrap_samples", 20000)),
        "bootstrap_seed": int(units_payload.get("bootstrap_seed", 0)),
        "runtime": dict(runtime),
        "units": units,
    }
    registration["registration_sha256"] = compute_stage1_registration_sha256(
        registration
    )
    return registration


def validate_stage1_registration(registration: Mapping[str, Any]) -> tuple[str, ...]:
    violations: list[str] = []
    if registration.get("registration_sha256") != compute_stage1_registration_sha256(
        registration
    ):
        violations.append("registration: canonical digest mismatch")
    if tuple(registration.get("conditions", ())) != STAGE1_SELECTION_CONDITIONS:
        violations.append("registration: condition order differs from the canonical six")
    checkpoint_identity = registration.get("checkpoint_identity")
    runtime = registration.get("runtime")
    if not isinstance(checkpoint_identity, Mapping) or not isinstance(runtime, Mapping):
        violations.append("registration: frozen runtime identity is missing")
    elif checkpoint_identity.get("path") != runtime.get("checkpoint_path"):
        violations.append("registration: logical checkpoint identity mismatch")
    if not isinstance(registration.get("runtime_config_identity"), Mapping):
        violations.append("registration: runtime config identity is missing")
    model_identity = registration.get("model_identity")
    if not isinstance(model_identity, Mapping):
        violations.append("registration: model identity is missing")
    elif isinstance(runtime, Mapping) and model_identity.get(
        "action_stats_key"
    ) != runtime.get("action_stats_key"):
        violations.append("registration: action statistics identity mismatch")
    if isinstance(runtime, Mapping):
        if not isinstance(runtime.get("action_stats_key"), str) or not runtime.get(
            "action_stats_key"
        ):
            violations.append("registration: action_stats_key is missing")
        if not isinstance(runtime.get("update_steps"), int) or runtime.get(
            "update_steps", 0
        ) <= 0:
            violations.append("registration: update_steps must be positive")
    for prefix in ("model_load_preflight", "shift_preflight"):
        if not isinstance(registration.get(f"{prefix}_path"), str) or not isinstance(
            registration.get(f"{prefix}_sha256"), str
        ):
            violations.append(f"registration: {prefix} binding is missing")
    raw_plans = registration.get("plans")
    if not isinstance(raw_plans, Mapping) or len(raw_plans) < 2:
        violations.append("registration: at least two frozen shift plans are required")
        raw_plans = {}
    plan_digests: dict[str, str] = {}
    for shift_id, raw in raw_plans.items():
        try:
            plan = stage1_plan_from_mapping(raw)
        except (TypeError, ValueError) as error:
            violations.append(f"registration.plan[{shift_id}]: {error}")
            continue
        plan_digests[str(shift_id)] = plan.plan_sha256
        if plan.shift_id != shift_id:
            violations.append(f"registration.plan[{shift_id}]: shift_id mismatch")
    units = registration.get("units")
    if not isinstance(units, list) or not units:
        violations.append("registration: units must be non-empty")
        units = []
    seen: set[str] = set()
    counts = {shift_id: 0 for shift_id in raw_plans}
    for index, unit in enumerate(units):
        if not isinstance(unit, Mapping):
            violations.append(f"registration.units[{index}]: must be an object")
            continue
        unit_id = unit.get("unit_id")
        shift_id = unit.get("shift_id")
        if not isinstance(unit_id, str) or not unit_id or unit_id in seen:
            violations.append(f"registration.units[{index}]: invalid or duplicate unit_id")
        else:
            seen.add(unit_id)
        if shift_id not in plan_digests:
            violations.append(f"registration.units[{index}]: unknown shift_id")
        else:
            counts[str(shift_id)] += 1
            if unit.get("plan_sha256") != plan_digests[str(shift_id)]:
                violations.append(f"registration.units[{index}]: plan digest mismatch")
        reports = unit.get("reports")
        if not isinstance(reports, Mapping) or tuple(reports) != STAGE1_SELECTION_CONDITIONS:
            violations.append(f"registration.units[{index}]: report set mismatch")
    minimum = registration.get("minimum_units_per_shift")
    if isinstance(minimum, int) and any(value < minimum for value in counts.values()):
        violations.append("registration: a shift has fewer than minimum units")
    return tuple(violations)
