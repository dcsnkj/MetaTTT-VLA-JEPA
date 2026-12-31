from types import SimpleNamespace

import numpy as np
import pytest

from metattt.diagnostics import (
    LiberoTargetResolution,
    resolve_libero_interaction_target,
)


class _Model:
    def __init__(self) -> None:
        self._joint_ids = {"cabinet_middle_joint": 0, "cabinet_top_joint": 1}
        self.jnt_bodyid = [1, 2]
        self._geom_ids = {
            "cabinet_base": 0,
            "middle_front": 1,
            "middle_handle": 2,
            "top_handle": 3,
        }
        self.geom_bodyid = [0, 1, 1, 2]
        self.body_names = ("cabinet_root", "cabinet_middle", "cabinet_top")

    def joint_name2id(self, name: str) -> int:
        return self._joint_ids[name]

    def geom_name2id(self, name: str) -> int:
        return self._geom_ids[name]

    def body_id2name(self, body_id: int) -> str:
        return self.body_names[body_id]


def _resolution(goal: tuple[str, ...]) -> LiberoTargetResolution:
    return LiberoTargetResolution(
        target_object="cabinet",
        object_label="cabinet",
        source="goal_state",
        goal_index=0,
        goal_predicate=goal,
        candidate_objects=("cabinet",),
        position_key=None,
    )


def _environment(*, fixture_joints: tuple[str, ...]) -> SimpleNamespace:
    fixture = SimpleNamespace(
        joints=fixture_joints,
        contact_geoms=(
            "cabinet_base",
            "middle_front",
            "middle_handle",
            "top_handle",
        ),
    )
    site = SimpleNamespace(
        parent_name="cabinet",
        joints=("cabinet_middle_joint",),
    )
    return SimpleNamespace(
        fixtures_dict={"cabinet": fixture},
        object_sites_dict={"cabinet_middle_region": site},
        sim=SimpleNamespace(model=_Model()),
    )


def test_region_goal_selects_only_its_joint_body_contact_geometries() -> None:
    target = resolve_libero_interaction_target(
        SimpleNamespace(env=_environment(fixture_joints=("cabinet_top_joint",))),
        _resolution(("open", "cabinet_middle_region")),
    )

    assert target.target_object == "cabinet"
    assert target.goal_site_name == "cabinet_middle_region"
    assert target.joint_names == ("cabinet_middle_joint",)
    assert target.body_names == ("cabinet_middle",)
    assert target.contact_geometries == ("middle_front", "middle_handle")
    assert target.position_geometry_name == "middle_front"
    assert target.position_source == "first_joint_contact_geometry"
    assert target.is_articulated


def test_direct_unary_fixture_goal_requires_one_unambiguous_joint() -> None:
    target = resolve_libero_interaction_target(
        _environment(fixture_joints=("cabinet_top_joint",)),
        _resolution(("open", "cabinet")),
    )
    assert target.goal_site_name is None
    assert target.joint_names == ("cabinet_top_joint",)
    assert target.contact_geometries == ("top_handle",)
    assert target.position_geometry_name == "top_handle"

    with pytest.raises(ValueError, match="does not identify one joint"):
        resolve_libero_interaction_target(
            _environment(
                fixture_joints=("cabinet_middle_joint", "cabinet_top_joint")
            ),
            _resolution(("open", "cabinet")),
        )


def test_non_articulated_goal_keeps_object_position_path() -> None:
    resolution = LiberoTargetResolution(
        target_object="cup",
        object_label="cup",
        source="goal_state",
        goal_index=0,
        goal_predicate=("on", "cup", "plate"),
        candidate_objects=("cup",),
        position_key="cup_pos",
    )

    target = resolve_libero_interaction_target(object(), resolution)

    assert not target.is_articulated
    assert target.contact_geometries == ()
    assert target.position_geometry_name is None
    assert target.position_source == "observation_position"


def test_articulated_goal_rejects_wrong_site_parent_and_missing_contact_geoms() -> None:
    env = _environment(fixture_joints=("cabinet_top_joint",))
    env.object_sites_dict["cabinet_middle_region"].parent_name = "other_fixture"
    with pytest.raises(ValueError, match="belongs to"):
        resolve_libero_interaction_target(
            env,
            _resolution(("open", "cabinet_middle_region")),
        )


def test_real_shape_arrays_prefer_graspable_slide_handle_over_mounting_part() -> None:
    class SlideModel:
        jnt_bodyid = np.array([1])
        jnt_type = np.array([2])
        jnt_axis = np.array([[0.0, 1.0, 0.0]])
        jnt_qposadr = np.array([0])
        jnt_range = np.array([[-0.16, 0.01]])
        geom_bodyid = np.array([1, 1, 1])
        geom_size = np.array(
            [
                [0.006, 0.010, 0.006],
                [0.050, 0.006, 0.008],
                [0.120, 0.002, 0.100],
            ]
        )
        geom_type = np.array([6, 6, 6])

        def joint_name2id(self, name: str) -> int:
            assert name == "drawer_joint"
            return 0

        def geom_name2id(self, name: str) -> int:
            return {"mount": 0, "handle": 1, "panel": 2}[name]

        def body_id2name(self, body_id: int) -> str:
            assert body_id == 1
            return "drawer_body"

    model = SlideModel()
    data = SimpleNamespace(
        body_xmat=np.array([np.eye(3), np.eye(3)]),
        qpos=np.array([0.0]),
        geom_xpos=np.array(
            [
                [0.0, -0.98, 0.0],
                [0.0, -1.00, 0.0],
                [0.0, -0.96, 0.0],
            ]
        ),
        geom_xmat=np.array([np.eye(3), np.eye(3), np.eye(3)]),
    )
    fixture = SimpleNamespace(joints=("drawer_joint",), contact_geoms=("mount", "handle", "panel"))
    site = SimpleNamespace(parent_name="cabinet", joints=("drawer_joint",))
    env = SimpleNamespace(
        fixtures_dict={"cabinet": fixture},
        object_sites_dict={"cabinet_middle_region": site},
        sim=SimpleNamespace(model=model, data=data),
    )

    target = resolve_libero_interaction_target(
        env,
        _resolution(("open", "cabinet_middle_region")),
    )

    assert target.position_geometry_name == "handle"
    assert target.position_source == "front_elongated_slide_handle_geometry"

    env = _environment(fixture_joints=("cabinet_top_joint",))
    env.fixtures_dict["cabinet"].contact_geoms = ("cabinet_base",)
    with pytest.raises(ValueError, match="has no fixture contact geometries"):
        resolve_libero_interaction_target(
            env,
            _resolution(("open", "cabinet_middle_region")),
        )
