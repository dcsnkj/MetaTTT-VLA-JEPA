"""Frozen, auditable shift definitions used by the Stage 1 LIBERO study."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np


STAGE1_SHIFT_FAMILIES = (
    "dynamics_contact_friction",
    "camera_viewpoint",
)
STAGE1_VISUAL_SHIFT_MODES = (
    "none",
    "wrist_darken_25",
    "wrist_darken_50",
    "wrist_darken_60",
    "wrist_darken_65",
    "wrist_darken_70",
    "wrist_darken_72",
    "wrist_darken_73",
    "wrist_darken_74",
    "wrist_darken_75",
    "wrist_darken_76",
    "wrist_darken_77",
    "wrist_darken_78",
    "wrist_blackout",
)
WRIST_DARKEN_KEEP_PERCENT = {
    "wrist_darken_25": 75,
    "wrist_darken_50": 50,
    "wrist_darken_60": 40,
    "wrist_darken_65": 35,
    "wrist_darken_70": 30,
    "wrist_darken_72": 28,
    "wrist_darken_73": 27,
    "wrist_darken_74": 26,
    "wrist_darken_75": 25,
    "wrist_darken_76": 24,
    "wrist_darken_77": 23,
    "wrist_darken_78": 22,
}


def canonical_shift_catalog_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def validate_stage1_shift_catalog(payload: Mapping[str, Any]) -> tuple[str, ...]:
    violations: list[str] = []
    if payload.get("schema_version") != 1:
        violations.append("shift catalog: schema_version must be 1")
    if payload.get("outcome_blind") is not True:
        violations.append("shift catalog: outcome_blind must be true")
    shifts = payload.get("shifts")
    if not isinstance(shifts, list) or len(shifts) < 2:
        return tuple(violations + ["shift catalog: at least two shifts are required"])
    seen_ids: set[str] = set()
    seen_families: set[str] = set()
    for index, raw in enumerate(shifts):
        prefix = f"shift catalog.shifts[{index}]"
        if not isinstance(raw, Mapping):
            violations.append(f"{prefix}: must be an object")
            continue
        shift_id = raw.get("shift_id")
        family = raw.get("family")
        if not isinstance(shift_id, str) or not shift_id.strip():
            violations.append(f"{prefix}: shift_id must be non-empty")
        elif shift_id in seen_ids:
            violations.append(f"{prefix}: duplicate shift_id")
        else:
            seen_ids.add(shift_id)
        if family not in STAGE1_SHIFT_FAMILIES:
            violations.append(f"{prefix}: unsupported family")
        else:
            seen_families.add(str(family))
        for field in ("description", "causal_hypothesis", "application_rule"):
            if not isinstance(raw.get(field), str) or not raw[field].strip():
                violations.append(f"{prefix}: {field} must be non-empty")
        if raw.get("applies_identically_to_all_conditions") is not True:
            violations.append(
                f"{prefix}: applies_identically_to_all_conditions must be true"
            )
        action = raw.get("contact_action_perturbation")
        visual = raw.get("visual_shift")
        if not isinstance(action, Mapping) or not isinstance(visual, Mapping):
            violations.append(f"{prefix}: action and visual shift objects are required")
            continue
        action_mode = action.get("mode")
        action_steps = action.get("steps")
        visual_mode = visual.get("mode")
        if action_mode not in {
            "none",
            "hold_closed_after_contact",
            "hold_open_after_contact",
            "hold_open_after_contact_and_stable_grasp",
        }:
            violations.append(f"{prefix}: unsupported contact perturbation")
        if not isinstance(action_steps, int) or isinstance(action_steps, bool) or action_steps < 0:
            violations.append(f"{prefix}: action perturbation steps must be non-negative")
        elif (action_mode == "none") != (action_steps == 0):
            violations.append(f"{prefix}: action mode/steps are inconsistent")
        if visual_mode not in STAGE1_VISUAL_SHIFT_MODES:
            violations.append(f"{prefix}: unsupported visual shift")
        if family == "dynamics_contact_friction" and not (
            action_mode in {
                "hold_open_after_contact",
                "hold_open_after_contact_and_stable_grasp",
            }
            and action_steps > 0
            and visual_mode == "none"
        ):
            violations.append(f"{prefix}: dynamics shift must be the frozen open-hold intervention")
        if family == "camera_viewpoint" and not (
            action_mode == "none"
            and action_steps == 0
            and visual_mode in set(STAGE1_VISUAL_SHIFT_MODES) - {"none"}
        ):
            violations.append(f"{prefix}: camera shift must alter the wrist image")
    if len(seen_families) < 2:
        violations.append("shift catalog: two distinct shift families are required")
    return tuple(violations)


@dataclass(frozen=True, slots=True)
class Stage1VisualShiftResult:
    agent_image: np.ndarray
    wrist_image: np.ndarray
    mode: str
    applied: bool
    input_wrist_sha256: str
    output_wrist_sha256: str

    def report(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("agent_image")
        payload.pop("wrist_image")
        return payload


def apply_stage1_visual_shift(
    agent_image: np.ndarray,
    wrist_image: np.ndarray,
    *,
    mode: str,
) -> Stage1VisualShiftResult:
    """Apply the preregistered visual shift without mutating simulator RGB."""

    if mode not in STAGE1_VISUAL_SHIFT_MODES:
        raise ValueError(f"unsupported Stage 1 visual shift: {mode!r}")
    agent = np.asarray(agent_image)
    wrist = np.asarray(wrist_image)
    if agent.ndim != 3 or wrist.ndim != 3 or agent.shape[-1] != 3 or wrist.shape[-1] != 3:
        raise ValueError("Stage 1 visual shifts require HxWx3 RGB arrays")
    if agent.dtype != np.uint8 or wrist.dtype != np.uint8:
        raise ValueError("Stage 1 visual shifts require uint8 RGB arrays")
    shifted_agent = agent.copy()
    shifted_wrist = wrist.copy()
    if mode == "wrist_blackout":
        shifted_wrist.fill(0)
    elif mode in WRIST_DARKEN_KEEP_PERCENT:
        shifted_wrist[...] = (
            wrist.astype(np.uint16) * WRIST_DARKEN_KEEP_PERCENT[mode] // 100
        ).astype(np.uint8)
    return Stage1VisualShiftResult(
        agent_image=shifted_agent,
        wrist_image=shifted_wrist,
        mode=mode,
        applied=mode != "none",
        input_wrist_sha256=hashlib.sha256(wrist.tobytes()).hexdigest(),
        output_wrist_sha256=hashlib.sha256(shifted_wrist.tobytes()).hexdigest(),
    )


def shift_by_id(payload: Mapping[str, Any], shift_id: str) -> Mapping[str, Any]:
    violations = validate_stage1_shift_catalog(payload)
    if violations:
        raise ValueError("invalid Stage 1 shift catalog: " + "; ".join(violations))
    shifts: Sequence[Mapping[str, Any]] = payload["shifts"]
    matches = [shift for shift in shifts if shift["shift_id"] == shift_id]
    if not matches:
        raise KeyError(f"unknown Stage 1 shift_id {shift_id!r}")
    return matches[0]
