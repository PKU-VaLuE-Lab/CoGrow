"""Pluggable spec-mode registry and shared dispatch."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, Dict, Mapping, Tuple, TYPE_CHECKING

from . import chain, tree

if TYPE_CHECKING:
    from ...config.models import SpecModesConfig


_MODES: Dict[str, ModuleType] = {"chain": chain, "tree": tree}


def configure_spec_modes(config: "SpecModesConfig") -> None:
    """Replace the registry using the implementations selected in YAML."""

    _MODES.clear()
    _MODES.update({
        str(name): importlib.import_module(module_path)
        for name, module_path in config.implementations.items()
    })


def resolve_spec_mode(
    spec: Mapping[str, Any],
) -> str:
    """Resolve an explicit spec mode and reject requested mode drift."""

    mode = str(spec["spec_mode"])
    _MODES[mode]
    return mode


def executable_phase_order(
    spec: Mapping[str, Any],
) -> Tuple[str, ...]:
    mode = resolve_spec_mode(spec)
    return tuple(_MODES[mode].validate_structure(spec))


def phase_paths(
    spec: Mapping[str, Any],
) -> Dict[str, Tuple[str, ...]]:
    mode = resolve_spec_mode(spec)
    return dict(_MODES[mode].phase_paths(spec))


def revision_resume_phase(
    parent: Mapping[str, Any],
    candidate: Mapping[str, Any],
    bottleneck_phase: str,
) -> str:
    """Return the earliest executable leaf invalidated by a revision."""

    parent_phases = list(executable_phase_order(parent))
    candidate_phases = list(executable_phase_order(candidate))
    if resolve_spec_mode(parent) == tree.MODE:
        from .tree.model import build_tree_index, changed_node_ids

        old_tree = build_tree_index(parent)
        new_tree = build_tree_index(candidate)
        changed = changed_node_ids(old_tree, new_tree)
        affected: set[str] = set()
        for node_id in changed:
            if node_id in old_tree.nodes:
                affected.update(old_tree.descendant_phases(node_id))
            if node_id in new_tree.nodes:
                affected.update(new_tree.descendant_phases(node_id))
        indices = [candidate_phases.index(phase) for phase in affected if phase in candidate_phases]
        if bottleneck_phase in candidate_phases:
            indices.append(candidate_phases.index(bottleneck_phase))
        return candidate_phases[min(indices) if indices else 0]
    parent_by_name = {str(item["name"]): item for item in parent["phases"]}
    candidate_by_name = {str(item["name"]): item for item in candidate["phases"]}
    runtime_fields = (
        "policy_init",
        "success_condition",
        "timeout_steps",
        "reward",
    )
    common_prefix = 0
    for old_name, new_name in zip(parent_phases, candidate_phases):
        if old_name != new_name:
            break
        old = parent_by_name[old_name]
        new = candidate_by_name[new_name]
        if any(old.get(field) != new.get(field) for field in runtime_fields):
            break
        common_prefix += 1
    changed_index = min(common_prefix, len(candidate_phases) - 1)
    if bottleneck_phase in candidate_phases:
        changed_index = min(changed_index, candidate_phases.index(bottleneck_phase))
    elif bottleneck_phase in parent_phases:
        changed_index = min(
            changed_index,
            min(parent_phases.index(bottleneck_phase), len(candidate_phases) - 1),
        )
    return candidate_phases[changed_index]
