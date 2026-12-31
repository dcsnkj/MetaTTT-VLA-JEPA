from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from metattt.evaluation.stage1_shifts import (
    apply_stage1_visual_shift,
    canonical_shift_catalog_sha256,
    shift_by_id,
    validate_stage1_shift_catalog,
)


def _catalog() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "stage1_shifts_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_catalog() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "stage1_shifts_v2.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _calibrated_catalog() -> dict:
    path = Path(__file__).resolve().parents[1] / "configs" / "stage1_shifts_v3.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_frozen_catalog_contains_two_real_shift_families() -> None:
    catalog = _catalog()
    assert validate_stage1_shift_catalog(catalog) == ()
    assert len(canonical_shift_catalog_sha256(catalog)) == 64
    assert shift_by_id(catalog, "dynamics-contact-open-hold-v1")["expected_phase"] == "engage"
    assert shift_by_id(catalog, "camera-wrist-blackout-v1")["expected_phase"] == "any"


def test_calibrated_candidate_uses_stable_grasp_gate_and_manipulate_trigger() -> None:
    catalog = _candidate_catalog()
    assert validate_stage1_shift_catalog(catalog) == ()
    shift = shift_by_id(catalog, "dynamics-stable-grasp-open-hold-20-v1")
    assert shift["expected_phase"] == "manipulate"
    assert shift["contact_action_perturbation"] == {
        "mode": "hold_open_after_contact_and_stable_grasp",
        "steps": 20,
    }
    assert shift["evaluation_horizon_policy_steps"] == 120


def test_final_calibrated_catalog_freezes_camera_darkening_candidate() -> None:
    catalog = _calibrated_catalog()
    assert validate_stage1_shift_catalog(catalog) == ()
    shift = shift_by_id(catalog, "camera-wrist-darken-76-v1")
    assert shift["expected_phase"] == "any"
    assert shift["visual_shift"] == {"mode": "wrist_darken_76"}
    assert shift["evaluation_horizon_policy_steps"] == 120
    assert shift["calibration_provenance"]["study_id"] == (
        "stage1_camera_shift_trigger_calibration_v1f"
    )


def test_wrist_blackout_is_deterministic_and_does_not_mutate_inputs() -> None:
    agent = np.full((4, 5, 3), 17, dtype=np.uint8)
    wrist = np.full((4, 5, 3), 29, dtype=np.uint8)
    result = apply_stage1_visual_shift(agent, wrist, mode="wrist_blackout")
    assert np.array_equal(result.agent_image, agent)
    assert np.count_nonzero(result.wrist_image) == 0
    assert np.all(wrist == 29)
    assert result.input_wrist_sha256 != result.output_wrist_sha256
    assert result.report()["applied"] is True


def test_wrist_darken_ladder_is_deterministic_monotonic_and_non_mutating() -> None:
    agent = np.full((4, 5, 3), 17, dtype=np.uint8)
    wrist = np.full((4, 5, 3), 200, dtype=np.uint8)
    results = [
        apply_stage1_visual_shift(agent, wrist, mode=mode)
        for mode in (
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
    ]
    assert [int(result.wrist_image.sum()) for result in results] == [
        12000,
        9000,
        6000,
        4800,
        4200,
        3600,
        3360,
        3240,
        3120,
        3000,
        2880,
        2760,
        2640,
        0,
    ]
    assert all(np.array_equal(result.agent_image, agent) for result in results)
    assert np.all(wrist == 200)


def test_catalog_rejects_two_ids_from_only_one_family() -> None:
    catalog = _catalog()
    catalog["shifts"][1]["family"] = "dynamics_contact_friction"
    assert any("distinct shift families" in item for item in validate_stage1_shift_catalog(catalog))
