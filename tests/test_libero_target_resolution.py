import pytest

from metattt.diagnostics import resolve_libero_target_object


def _problem(*goals):
    return {
        "objects": {
            "akita_black_bowl": ["akita_black_bowl_1", "akita_black_bowl_2"],
            "plate": ["plate_1"],
            "cream_cheese": ["cream_cheese_1"],
        },
        "fixtures": {"wooden_cabinet": ["wooden_cabinet_1"]},
        "regions": {
            "wooden_cabinet_1_middle_region": {"target": "wooden_cabinet_1"},
        },
        "goal_state": list(goals),
    }


def test_goal_subject_selects_manipulated_instance_not_destination_or_same_type() -> None:
    resolution = resolve_libero_target_object(
        _problem(("on", "akita_black_bowl_1", "plate_1")),
        observation_keys=("akita_black_bowl_1_pos", "plate_1_pos"),
    )

    assert resolution.target_object == "akita_black_bowl_1"
    assert resolution.object_label == "akita black bowl"
    assert resolution.source == "goal_state"
    assert resolution.goal_index == 0
    assert resolution.goal_predicate == ("on", "akita_black_bowl_1", "plate_1")
    assert resolution.candidate_objects == ("akita_black_bowl_1",)
    assert resolution.position_key == "akita_black_bowl_1_pos"


def test_unary_region_goal_maps_back_to_owning_fixture() -> None:
    resolution = resolve_libero_target_object(
        _problem(("open", "wooden_cabinet_1_middle_region"))
    )

    assert resolution.target_object == "wooden_cabinet_1"
    assert resolution.object_label == "wooden cabinet"
    assert resolution.goal_predicate == ("open", "wooden_cabinet_1_middle_region")
    assert resolution.position_key is None


def test_multi_target_task_requires_active_subgoal() -> None:
    problem = _problem(
        ("in", "cream_cheese_1", "wooden_cabinet_1_middle_region"),
        ("on", "akita_black_bowl_1", "plate_1"),
    )

    with pytest.raises(ValueError, match="multiple manipulated target candidates"):
        resolve_libero_target_object(problem)

    resolution = resolve_libero_target_object(problem, active_goal_index=1)
    assert resolution.target_object == "akita_black_bowl_1"
    assert resolution.source == "active_goal_state"
    assert resolution.goal_index == 1


def test_repeated_multi_goal_subject_is_unambiguous() -> None:
    resolution = resolve_libero_target_object(
        _problem(
            ("on", "akita_black_bowl_1", "plate_1"),
            ("in", "akita_black_bowl_1", "wooden_cabinet_1_middle_region"),
        )
    )
    assert resolution.target_object == "akita_black_bowl_1"
    assert resolution.candidate_objects == ("akita_black_bowl_1",)


def test_override_is_explicit_validated_and_not_combined_with_goal_index() -> None:
    problem = _problem(("on", "akita_black_bowl_1", "plate_1"))
    resolution = resolve_libero_target_object(problem, target_override="plate_1")
    assert resolution.target_object == "plate_1"
    assert resolution.source == "override"
    assert resolution.goal_predicate is None

    with pytest.raises(ValueError, match="not a known LIBERO task entity"):
        resolve_libero_target_object(problem, target_override="invented_object_1")
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve_libero_target_object(
            problem,
            active_goal_index=0,
            target_override="akita_black_bowl_1",
        )


def test_invalid_goal_metadata_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_libero_target_object({"goal_state": []})
    with pytest.raises(ValueError, match="has no subject"):
        resolve_libero_target_object({"goal_state": [("on",)]})
    with pytest.raises(IndexError, match="out of range"):
        resolve_libero_target_object(
            _problem(("on", "akita_black_bowl_1", "plate_1")),
            active_goal_index=2,
        )
