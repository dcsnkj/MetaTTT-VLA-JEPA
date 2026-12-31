from types import SimpleNamespace

import pytest
import torch

from metattt.diagnostics import (
    LiberoOracleAdapter,
    OraclePhaseMonitor,
    RoboCasaOracleAdapter,
    SimulatorOracleAdapterConfig,
)


class _Object:
    contact_geoms = ("cup_geom",)


class _Environment:
    def __init__(self) -> None:
        self.objects = {"cup": _Object(), "distractor": _Object()}
        self.robots = [SimpleNamespace(gripper={"right": object()})]
        self.control_freq = 1.0
        self.contact = False
        self.grasped = False
        self.success = False

    def check_contact(self, gripper, obj) -> bool:
        del gripper
        return self.contact and obj is self.objects["cup"]

    def _check_grasp(self, gripper, geoms) -> bool:
        del gripper
        return self.grasped and geoms == self.objects["cup"].contact_geoms

    def _check_success(self) -> bool:
        return self.success


@pytest.mark.parametrize("adapter_cls", [LiberoOracleAdapter, RoboCasaOracleAdapter])
def test_adapters_extract_shared_robosuite_state_contract(adapter_cls) -> None:
    env = _Environment()
    adapter = adapter_cls(
        SimulatorOracleAdapterConfig(
            target_object="cup",
            object_label="mug",
            action_semantics=("grasp", "lift"),
        )
    )
    observation = {
        "robot0_eef_pos": [0.0, 0.0, 0.10],
        "cup_pos": [0.0, 0.0, 0.0],
        "cup_vel": [0.0, 0.0, 0.02],
        "robot0_gripper_qpos": [0.01, -0.01],
    }
    env.contact = True
    env.grasped = True

    result = adapter.observe(
        env,
        observation,
        episode_id="episode-1",
        step_index=2,
        action=torch.tensor([0.0, 0.0, 0.0, -1.0]),
        info={
            "task_progress": 0.4,
            "task_predicates": {"object_lifted": True, "object_placed": False},
        },
    )

    assert result.eef_object_distance == pytest.approx(0.10)
    assert result.object_speed == pytest.approx(0.02)
    assert result.target_contact is True
    assert result.gripper_closed is True
    assert result.stable_grasp is True
    assert result.task_success is False
    assert result.task_progress == pytest.approx(0.4)
    assert result.object_labels == ("mug",)
    assert result.action_semantics == ("grasp", "lift")
    assert result.predicate_violations == ("object_placed",)
    assert result.action == (0.0, 0.0, 0.0, -1.0)


def test_info_events_override_environment_and_preserve_target_specific_contact() -> None:
    env = _Environment()
    env.contact = True
    adapter = LiberoOracleAdapter(SimulatorOracleAdapterConfig(target_object="cup"))

    result = adapter.observe(
        SimpleNamespace(env=env),
        {
            "robot0_eef_pos": [0.0, 0.0, 0.02],
            "cup_pos": [0.0, 0.0, 0.0],
            "robot0_gripper_qpos": [0.04, -0.04],
        },
        episode_id="episode-1",
        step_index=0,
        info={
            "target_contact": False,
            "stable_grasp": False,
            "task_success": False,
            "predicate_violations": ["wrong_object_contact"],
        },
    )

    assert result.target_contact is False
    assert result.stable_grasp is False
    assert result.gripper_closed is False
    assert result.predicate_violations == ("wrong_object_contact",)

    diagnosis = OraclePhaseMonitor(
        episode_id="episode-1",
        instruction="grasp the cup",
    ).update(result)
    assert diagnosis.phase_name == "pre_contact"
    assert not diagnosis.should_adapt
    assert diagnosis.retrieval_phases == ()


def test_position_difference_supplies_speed_when_velocity_is_unavailable() -> None:
    adapter = RoboCasaOracleAdapter(SimulatorOracleAdapterConfig(target_object="cup"))
    env = _Environment()
    base = {
        "robot0_eef_pos": [0.0, 0.0, 0.1],
        "robot0_gripper_qpos": [0.04, -0.04],
    }

    first = adapter.observe(
        env,
        {**base, "cup_pos": [0.0, 0.0, 0.0]},
        episode_id="episode-1",
        step_index=0,
    )
    second = adapter.observe(
        env,
        {**base, "cup_pos": [0.0, 0.0, 0.04]},
        episode_id="episode-1",
        step_index=2,
    )

    assert first.object_speed is None
    assert second.object_speed == pytest.approx(0.02)


def test_unknown_adapter_phase_hint_is_rejected() -> None:
    adapter = LiberoOracleAdapter(SimulatorOracleAdapterConfig(target_object="cup"))
    with pytest.raises(ValueError, match="unknown phase_hint"):
        adapter.observe(
            _Environment(),
            {
                "robot0_eef_pos": [0.0, 0.0, 0.1],
                "cup_pos": [0.0, 0.0, 0.0],
            },
            episode_id="episode-1",
            step_index=0,
            info={"phase_hint": "transport"},
        )


class _GeometryModel:
    geom_bodyid = [1, 1]

    @staticmethod
    def geom_name2id(name: str) -> int:
        return {"handle_near": 0, "handle_far": 1}[name]


class _GeometryData:
    cvel = [[0.0] * 6, [0.0, 0.0, 0.0, 0.0, 0.0, 0.02]]

    @staticmethod
    def get_geom_xpos(name: str):
        return {
            "handle_near": [0.1, 0.0, 0.0],
            "handle_far": [1.0, 0.0, 0.0],
        }[name]


class _GeometryEnvironment:
    def __init__(self) -> None:
        self.fixtures_dict = {"cabinet": _Object()}
        self.robots = [SimpleNamespace(gripper={"right": object()})]
        self.sim = SimpleNamespace(model=_GeometryModel(), data=_GeometryData())

    @staticmethod
    def check_contact(gripper, target) -> bool:
        del gripper
        return target == ("handle_near", "handle_far")

    @staticmethod
    def _check_grasp(gripper, target) -> bool:
        del gripper
        return target == ("handle_near", "handle_far")

    @staticmethod
    def _check_success() -> bool:
        return False


def test_goal_specific_geometries_drive_position_motion_contact_and_grasp() -> None:
    env = _GeometryEnvironment()
    adapter = LiberoOracleAdapter(
        SimulatorOracleAdapterConfig(
            target_object="cabinet",
            target_geometry_names=("handle_near", "handle_far"),
            target_position_geometry_name="handle_near",
        )
    )
    observation = {
        "robot0_eef_pos": [0.0, 0.0, 0.0],
        "robot0_gripper_qpos": [0.01, -0.01],
    }

    assert adapter.target_position(env, observation) == pytest.approx((0.1, 0.0, 0.0))
    result = adapter.observe(
        env,
        observation,
        episode_id="fixture-episode",
        step_index=0,
    )

    assert result.eef_object_distance == pytest.approx(0.1)
    assert result.object_speed == pytest.approx(0.02)
    assert result.target_contact is True
    assert result.stable_grasp is True


def test_target_geometry_names_are_validated() -> None:
    with pytest.raises(TypeError, match="sequence"):
        SimulatorOracleAdapterConfig(
            target_object="cabinet",
            target_geometry_names="handle",
        )
    with pytest.raises(ValueError, match="unique"):
        SimulatorOracleAdapterConfig(
            target_object="cabinet",
            target_geometry_names=("handle", "handle"),
        )
    with pytest.raises(ValueError, match="must be in"):
        SimulatorOracleAdapterConfig(
            target_object="cabinet",
            target_geometry_names=("handle",),
            target_position_geometry_name="other",
        )
