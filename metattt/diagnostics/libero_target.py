"""Resolve the active manipulated entity from parsed LIBERO task metadata.

This module deliberately has no LIBERO import.  Callers can pass the mapping
returned by ``libero.libero.envs.bddl_utils.robosuite_parse_problem`` while the
core MetaTTT package remains usable without a simulator installation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class LiberoTargetResolution:
    """Auditable target selected for one active LIBERO goal predicate."""

    target_object: str
    object_label: str
    source: str
    goal_index: int | None
    goal_predicate: tuple[str, ...] | None
    candidate_objects: tuple[str, ...]
    position_key: str | None


def _strings(values: Any, *, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of strings")
    result = tuple(str(value) for value in values)
    if not result or any(not value for value in result):
        raise ValueError(f"{name} must contain non-empty strings")
    return result


def _entity_types(problem_info: Mapping[str, Any]) -> dict[str, str]:
    entity_types: dict[str, str] = {}
    for registry_name in ("objects", "fixtures"):
        registry = problem_info.get(registry_name, {})
        if registry is None:
            continue
        if not isinstance(registry, Mapping):
            raise TypeError(f"problem_info[{registry_name!r}] must be a mapping")
        for entity_type, instances in registry.items():
            for instance in _strings(
                instances,
                name=f"problem_info[{registry_name!r}][{entity_type!r}]",
            ):
                previous = entity_types.setdefault(instance, str(entity_type))
                if previous != str(entity_type):
                    raise ValueError(
                        f"LIBERO entity {instance!r} has conflicting types: "
                        f"{previous!r} and {entity_type!r}"
                    )
    return entity_types


def _region_targets(problem_info: Mapping[str, Any]) -> dict[str, str]:
    regions = problem_info.get("regions", {})
    if regions is None:
        return {}
    if not isinstance(regions, Mapping):
        raise TypeError("problem_info['regions'] must be a mapping")
    result: dict[str, str] = {}
    for name, metadata in regions.items():
        if not isinstance(metadata, Mapping):
            continue
        target = metadata.get("target")
        if target is not None and str(target):
            result[str(name)] = str(target)
    return result


def _goals(problem_info: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    raw_goals = problem_info.get("goal_state")
    if isinstance(raw_goals, (str, bytes)) or not isinstance(raw_goals, Sequence):
        raise TypeError("problem_info['goal_state'] must be a sequence")
    if not raw_goals:
        raise ValueError("LIBERO goal_state must not be empty")
    return tuple(
        _strings(goal, name=f"problem_info['goal_state'][{index}]")
        for index, goal in enumerate(raw_goals)
    )


def _canonical_goal_subject(
    goal: tuple[str, ...],
    *,
    region_targets: Mapping[str, str],
) -> str:
    if len(goal) < 2:
        raise ValueError(f"LIBERO goal predicate has no subject: {goal!r}")
    subject = goal[1]
    return region_targets.get(subject, subject)


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _position_entities(observation_keys: Iterable[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw_key in observation_keys:
        key = str(raw_key)
        if not key.endswith("_pos") or "_to_robot" in key:
            continue
        entity = key[:-4]
        if entity.startswith("robot"):
            continue
        result[entity] = key
    return result


def _label_for(entity: str, entity_types: Mapping[str, str]) -> str:
    entity_type = entity_types.get(entity)
    if entity_type is None:
        entity_type = re.sub(r"_\d+$", "", entity)
    return entity_type.replace("_", " ")


def resolve_libero_target_object(
    problem_info: Mapping[str, Any],
    *,
    active_goal_index: int | None = None,
    target_override: str | None = None,
    observation_keys: Iterable[str] = (),
) -> LiberoTargetResolution:
    """Resolve the manipulated entity for the current LIBERO subgoal.

    For relational predicates such as ``on`` or ``in``, the first predicate
    argument is the manipulated object.  Unary predicates such as ``open`` or
    ``turnon`` use their only argument; when that argument is a BDDL region it
    is mapped back to the owning fixture.  Multi-goal tasks require an explicit
    ``active_goal_index`` unless all predicates manipulate the same entity.

    ``target_override`` is retained as an auditable escape hatch.  It must name
    a known task entity (or an entity with an observation position key) and is
    never used as a silent ambiguity fallback.
    """

    if not isinstance(problem_info, Mapping):
        raise TypeError("problem_info must be a mapping")
    if active_goal_index is not None and target_override is not None:
        raise ValueError("active_goal_index and target_override are mutually exclusive")

    goals = _goals(problem_info)
    region_targets = _region_targets(problem_info)
    entity_types = _entity_types(problem_info)
    position_entities = _position_entities(observation_keys)
    goal_subjects = tuple(
        _canonical_goal_subject(goal, region_targets=region_targets) for goal in goals
    )
    candidates = _unique(goal_subjects)

    goal_index: int | None
    goal_predicate: tuple[str, ...] | None
    if target_override is not None:
        if not str(target_override):
            raise ValueError("target_override must be non-empty")
        selected = region_targets.get(str(target_override), str(target_override))
        known_entities = set(entity_types) | set(position_entities)
        if known_entities and selected not in known_entities:
            raise ValueError(
                f"target_override {selected!r} is not a known LIBERO task entity"
            )
        source = "override"
        goal_index = None
        goal_predicate = None
    elif active_goal_index is not None:
        if isinstance(active_goal_index, bool) or not isinstance(active_goal_index, int):
            raise TypeError("active_goal_index must be an integer")
        if not 0 <= active_goal_index < len(goals):
            raise IndexError("active_goal_index is out of range")
        selected = goal_subjects[active_goal_index]
        source = "active_goal_state"
        goal_index = active_goal_index
        goal_predicate = goals[active_goal_index]
    else:
        if len(candidates) != 1:
            raise ValueError(
                "LIBERO task has multiple manipulated target candidates "
                f"{candidates!r}; provide active_goal_index or target_override"
            )
        selected = candidates[0]
        source = "goal_state"
        matching_index = goal_subjects.index(selected)
        goal_index = matching_index
        goal_predicate = goals[matching_index]

    known_entities = set(entity_types) | set(position_entities)
    if known_entities and selected not in known_entities:
        raise ValueError(
            f"resolved LIBERO target {selected!r} is not a known task entity"
        )
    return LiberoTargetResolution(
        target_object=selected,
        object_label=_label_for(selected, entity_types),
        source=source,
        goal_index=goal_index,
        goal_predicate=goal_predicate,
        candidate_objects=candidates,
        position_key=position_entities.get(selected),
    )
