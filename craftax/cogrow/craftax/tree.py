"""CoGrow tree controller for a single mixed PPO batch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Sequence

import jax
import jax.numpy as jnp

from cogrow.craftax.train import CompiledSkillRuntime, compile_skill_runtime


class AdaptiveTarget(NamedTuple):
    start: Any
    end: Any
    entry_routes: Any


@dataclass(frozen=True)
class TreeIndex:
    nodes: dict[str, dict[str, Any]]
    parent: dict[str, str]
    children: dict[str, tuple[str, ...]]
    leaf_order: tuple[str, ...]
    leaf_node_by_phase: dict[str, str]

    def descendant_phases(self, node_id: str) -> tuple[str, ...]:
        node = self.nodes[node_id]
        if node["type"] == "phase":
            return (str(node["phase"]),)
        return tuple(
            phase
            for child in self.children[node_id]
            for phase in self.descendant_phases(child)
        )


@dataclass(frozen=True)
class CompiledTreeRuntime:
    skills: tuple[dict[str, Any], ...]
    skill_runtime: CompiledSkillRuntime
    selector_count: int
    root_routes: Any
    next_routes: Any
    entry_routes: dict[str, Any]
    advance: Any
    advance_with_events: Any
    root_skill: Any
    target_entry_skill: Any
    crossed_target_entry: Any
    goal_complete: Any

    def target(self, curriculum: Mapping[str, Any], stage_node_id: str) -> AdaptiveTarget:
        index = index_tree(curriculum["tree"])
        phase_indices = {name: i for i, name in enumerate(index.leaf_order)}
        indices = [
            phase_indices[name]
            for name in index.descendant_phases(stage_node_id)
        ]
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"non-contiguous target subtree: {stage_node_id}")
        return AdaptiveTarget(
            jnp.asarray(indices[0], dtype=jnp.int32),
            jnp.asarray(indices[-1], dtype=jnp.int32),
            self.entry_routes[stage_node_id],
        )


def make_initial_curriculum(skills: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    skills = [deepcopy(dict(skill)) for skill in skills]
    stage_node_ids = [f"cogrow_stage_{index:02d}" for index in range(len(skills))]
    return {
        "format": "cogrow_tree",
        "format_version": 1,
        "revision": 0,
        "skills": skills,
        "tree": {
            "type": "seqand",
            "node_id": "cogrow_root",
            "children": [
                {
                    "type": "phase",
                    "node_id": node_id,
                    "phase": str(skill["name"]),
                }
                for node_id, skill in zip(stage_node_ids, skills, strict=True)
            ],
        },
        "stage_node_ids": stage_node_ids,
        "stage_names": [str(skill["name"]) for skill in skills],
        "final_goal_condition": deepcopy(skills[-1]["success_condition"]),
    }


def index_tree(tree: Mapping[str, Any]) -> TreeIndex:
    nodes: dict[str, dict[str, Any]] = {}
    parent: dict[str, str] = {}
    children: dict[str, tuple[str, ...]] = {}
    leaf_order: list[str] = []
    leaf_node_by_phase: dict[str, str] = {}

    def walk(raw: Mapping[str, Any], parent_id: str = "") -> None:
        node = deepcopy(dict(raw))
        node_id = str(node["node_id"])
        if node_id in nodes:
            raise ValueError(f"duplicate node_id: {node_id}")
        kind = str(node["type"])
        if kind not in {"phase", "seqand", "xor"}:
            raise ValueError(f"unsupported tree node type: {kind}")
        nodes[node_id] = node
        if parent_id:
            parent[node_id] = parent_id
        if kind == "phase":
            phase = str(node["phase"])
            if phase in leaf_node_by_phase:
                raise ValueError(f"duplicate phase leaf: {phase}")
            children[node_id] = ()
            leaf_order.append(phase)
            leaf_node_by_phase[phase] = node_id
            return
        child_nodes = tuple(str(child["node_id"]) for child in node["children"])
        if kind == "xor" and len(child_nodes) != 2:
            raise ValueError("xor nodes require exactly two children")
        if not child_nodes:
            raise ValueError(f"empty {kind} node: {node_id}")
        children[node_id] = child_nodes
        for child in node["children"]:
            walk(child, node_id)

    walk(tree)
    return TreeIndex(
        nodes,
        parent,
        children,
        tuple(leaf_order),
        leaf_node_by_phase,
    )


def _route_tables(
    tree: Mapping[str, Any],
) -> tuple[Any, Any, dict[str, Any], tuple[dict[str, Any], ...]]:
    index = index_tree(tree)
    phase_indices = {name: i for i, name in enumerate(index.leaf_order)}
    xor_nodes = [
        node_id
        for node_id in index.nodes
        if index.nodes[node_id]["type"] == "xor"
    ]
    selector_index = {node_id: i for i, node_id in enumerate(xor_nodes)}
    combinations = 1 << len(xor_nodes)

    def descend(node_id: str, mask: int) -> int:
        node = index.nodes[node_id]
        if node["type"] == "phase":
            return phase_indices[str(node["phase"])]
        children = index.children[node_id]
        if node["type"] == "seqand":
            return descend(children[0], mask)
        selected = children[0] if mask & (1 << selector_index[node_id]) else children[1]
        return descend(selected, mask)

    def successor(node_id: str, mask: int) -> int:
        current = node_id
        while current in index.parent:
            parent_id = index.parent[current]
            parent = index.nodes[parent_id]
            if parent["type"] == "seqand":
                siblings = index.children[parent_id]
                position = siblings.index(current)
                if position + 1 < len(siblings):
                    return descend(siblings[position + 1], mask)
            current = parent_id
        return len(index.leaf_order)

    root_id = str(tree["node_id"])
    root_routes = [descend(root_id, mask) for mask in range(combinations)]
    next_routes = [
        [
            successor(index.leaf_node_by_phase[phase], mask)
            for phase in index.leaf_order
        ]
        for mask in range(combinations)
    ]
    entry_routes = {
        node_id: jnp.asarray(
            [descend(node_id, mask) for mask in range(combinations)],
            dtype=jnp.int32,
        )
        for node_id in index.nodes
    }
    conditions = tuple(
        deepcopy(index.nodes[node_id]["selector"])
        for node_id in xor_nodes
    )
    return (
        jnp.asarray(root_routes, dtype=jnp.int32),
        jnp.asarray(next_routes, dtype=jnp.int32),
        entry_routes,
        conditions,
    )


def compile_tree_runtime(
    curriculum: Mapping[str, Any],
    *,
    radius: int,
    dense_reward_scale: float,
    health_penalty_scale: float,
    reward_clip: float | None = 1.0,
    kill_progress_scale: float = 1.0,
) -> CompiledTreeRuntime:
    index = index_tree(curriculum["tree"])
    skills_by_name = {
        str(skill["name"]): deepcopy(dict(skill))
        for skill in curriculum["skills"]
    }
    if set(skills_by_name) != set(index.leaf_order):
        raise ValueError("tree leaves and skill definitions differ")
    skills = tuple(skills_by_name[name] for name in index.leaf_order)
    root_routes, next_routes, entry_routes, selectors = _route_tables(
        curriculum["tree"]
    )
    # A rewritten tree need not end in a goal leaf: the original goal remains
    # an independent condition, even when no skill uses its predicate.
    final_goal_condition = deepcopy(curriculum["final_goal_condition"])
    goal_phase_index = next(
        (
            index
            for index, skill in enumerate(skills)
            if skill["success_condition"] == final_goal_condition
        ),
        None,
    )
    auxiliary_conditions = (
        selectors
        if goal_phase_index is not None
        else (*selectors, final_goal_condition)
    )
    skill_runtime = compile_skill_runtime(
        skills,
        radius=radius,
        dense_reward_scale=dense_reward_scale,
        health_penalty_scale=health_penalty_scale,
        reward_clip=reward_clip,
        kill_progress_scale=kill_progress_scale,
        auxiliary_conditions=auxiliary_conditions,
    )
    selector_count = len(selectors)

    def selector_mask_from_values(values: Any) -> Any:
        if not selector_count:
            return jnp.zeros(values.shape[:-1], dtype=jnp.int32)
        selectors = values[..., len(skills) : len(skills) + selector_count]
        weights = 1 << jnp.arange(selector_count, dtype=jnp.int32)
        return jnp.sum(selectors.astype(jnp.int32) * weights, axis=-1)

    def selector_mask(state: Any) -> Any:
        if not selector_count:
            return jnp.zeros_like(state.player_health, dtype=jnp.int32)
        return selector_mask_from_values(skill_runtime.condition_values(state))

    def root_skill(state: Any) -> Any:
        return root_routes[selector_mask(state)]

    def target_entry_skill(state: Any, routes: Any) -> Any:
        return routes[selector_mask(state)]

    def advance(state: Any, phase_ids: Any, target_end: Any) -> Any:
        values = skill_runtime.condition_values(state)
        satisfied = values[..., : len(skills)]
        masks = selector_mask_from_values(values)
        for _ in skills:
            clipped = jnp.minimum(phase_ids, len(skills) - 1)
            complete = jnp.take_along_axis(
                satisfied,
                clipped[..., None],
                axis=-1,
            )[..., 0]
            successor = next_routes[masks, clipped]
            phase_ids = jnp.where(
                jnp.logical_and(phase_ids <= target_end, complete),
                successor,
                phase_ids,
            )
        return phase_ids

    def advance_with_events(
        state: Any,
        phase_ids: Any,
        target_end: Any,
    ) -> tuple[Any, Any, Any]:
        values = skill_runtime.condition_values(state)
        satisfied = values[..., : len(skills)]
        masks = selector_mask_from_values(values)
        event_shape = phase_ids.shape + (len(skills),)
        attempts = jnp.zeros(event_shape, dtype=bool)
        successes = jnp.zeros(event_shape, dtype=bool)
        for _ in skills:
            valid = phase_ids <= target_end
            clipped = jnp.minimum(phase_ids, len(skills) - 1)
            one_hot = jax.nn.one_hot(
                clipped,
                len(skills),
                dtype=jnp.bool_,
            )
            complete = jnp.take_along_axis(
                satisfied,
                clipped[..., None],
                axis=-1,
            )[..., 0]
            attempts = jnp.logical_or(attempts, one_hot & valid[..., None])
            successes = jnp.logical_or(
                successes,
                one_hot & jnp.logical_and(valid, complete)[..., None],
            )
            successor = next_routes[masks, clipped]
            phase_ids = jnp.where(
                jnp.logical_and(valid, complete),
                successor,
                phase_ids,
            )
        return phase_ids, attempts, successes

    def crossed_target_entry(
        phase_ids: Any,
        stepped_phase_ids: Any,
        target_start: Any,
        target_end: Any,
    ) -> Any:
        return jnp.logical_and(
            phase_ids < target_start,
            jnp.logical_and(
                stepped_phase_ids >= target_start,
                stepped_phase_ids <= target_end,
            ),
        )

    def goal_complete(state: Any) -> Any:
        values = skill_runtime.condition_values(state)
        if goal_phase_index is not None:
            return values[..., goal_phase_index]
        return values[..., len(skills) + selector_count]

    return CompiledTreeRuntime(
        skills,
        skill_runtime,
        selector_count,
        root_routes,
        next_routes,
        entry_routes,
        advance,
        advance_with_events,
        root_skill,
        target_entry_skill,
        crossed_target_entry,
        goal_complete,
    )


def apply_revision(
    curriculum: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Replace a complete tree and return explicit head sources in leaf order.

    Decision schema::

        {"tree": <phase/seqand/xor tree>, "skills": [<skill>, ...],
         "head_sources": {<new phase name>: <old phase name>, ...},
         "focus_node_ids": [<new tree node ID>, ...]}

    Every new leaf needs a skill and a source, including retained names. A
    merge selects one old head; a split can reuse one source for several heads.
    Pass the returned indices to ``remap_phase_heads`` for parameters and Adam
    state. The final goal is immutable and need not be a leaf predicate.

    Focus IDs are a training queue, not evaluation stages. The runner appends
    root if the queue is empty or its last focus excludes the final leaf. Fresh
    evaluation always uses the single root stage and the original final goal.
    """

    if (
        "final_goal_condition" in decision
        and decision["final_goal_condition"] != curriculum["final_goal_condition"]
    ):
        raise ValueError("final_goal_condition is immutable")

    old_index = index_tree(curriculum["tree"])
    tree = deepcopy(dict(decision["tree"]))
    new_index = index_tree(tree)
    skills = [deepcopy(dict(skill)) for skill in decision["skills"]]
    skills_by_name = {str(skill["name"]): skill for skill in skills}
    if len(skills_by_name) != len(skills):
        raise ValueError("skill names must be unique")
    if set(skills_by_name) != set(new_index.leaf_order):
        raise ValueError("tree leaves and skill definitions differ")
    for node in new_index.nodes.values():
        if node["type"] == "xor" and not isinstance(node.get("selector"), Mapping):
            raise ValueError("xor nodes require a selector condition")

    head_sources = decision["head_sources"]
    if set(head_sources) != set(new_index.leaf_order):
        raise ValueError("head_sources must specify exactly every new phase")
    old_phase_indices = {
        name: index for index, name in enumerate(old_index.leaf_order)
    }
    if set(head_sources.values()) - set(old_phase_indices):
        raise ValueError("head_sources references an unknown old phase")
    source_indices = tuple(
        old_phase_indices[head_sources[name]] for name in new_index.leaf_order
    )

    focus_node_ids = [str(node_id) for node_id in decision["focus_node_ids"]]
    if set(focus_node_ids) - set(new_index.nodes):
        raise ValueError("focus_node_ids references an unknown new tree node")
    updated = deepcopy(dict(curriculum))
    updated.update(
        tree=tree,
        skills=[skills_by_name[name] for name in new_index.leaf_order],
        revision=int(curriculum["revision"]) + 1,
        stage_node_ids=[str(tree["node_id"])],
        stage_names=[str(curriculum["stage_names"][-1])],
        focus_node_ids=focus_node_ids,
    )
    return updated, source_indices


def apply_split(
    curriculum: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Replace one leaf with two children and return head source indices."""

    updated = deepcopy(dict(curriculum))
    old_index = index_tree(updated["tree"])
    target_phase = str(decision["target_phase"])
    if target_phase not in old_index.leaf_node_by_phase:
        raise ValueError(f"unknown target phase: {target_phase}")
    composition = str(decision["composition"]).lower()
    if composition not in {"seqand", "xor"}:
        raise ValueError(f"unsupported split composition: {composition}")
    child_skills = [deepcopy(dict(skill)) for skill in decision["children"]]
    if len(child_skills) != 2:
        raise ValueError("a split requires exactly two child skills")
    child_names = [str(skill["name"]) for skill in child_skills]
    if len(set(child_names)) != 2:
        raise ValueError("split child names must be unique")
    retained_names = set(old_index.leaf_order) - {target_phase}
    if retained_names.intersection(child_names):
        raise ValueError("split child names collide with existing phases")
    if composition == "xor" and not isinstance(decision.get("selector"), Mapping):
        raise ValueError("xor split requires a selector condition")

    target_node_id = old_index.leaf_node_by_phase[target_phase]
    revision = int(updated.get("revision", 0)) + 1
    replacement: dict[str, Any] = {
        "type": composition,
        "node_id": target_node_id,
        "children": [
            {
                "type": "phase",
                "node_id": f"{target_node_id}_r{revision}_{position}",
                "phase": name,
            }
            for position, name in enumerate(child_names)
        ],
    }
    if composition == "xor":
        replacement["selector"] = deepcopy(dict(decision["selector"]))

    def replace(node: dict[str, Any]) -> dict[str, Any]:
        if str(node["node_id"]) == target_node_id:
            return replacement
        if node["type"] != "phase":
            node["children"] = [replace(child) for child in node["children"]]
        return node

    updated["tree"] = replace(deepcopy(updated["tree"]))
    old_skills = {str(skill["name"]): skill for skill in updated["skills"]}
    del old_skills[target_phase]
    old_skills.update({str(skill["name"]): skill for skill in child_skills})
    new_index = index_tree(updated["tree"])
    updated["skills"] = [old_skills[name] for name in new_index.leaf_order]
    updated["revision"] = revision

    old_phase_indices = {
        name: index for index, name in enumerate(old_index.leaf_order)
    }
    parent_index = old_phase_indices[target_phase]
    source_indices = tuple(
        old_phase_indices.get(name, parent_index)
        for name in new_index.leaf_order
    )
    return updated, source_indices


_PHASE_PARAMETER_LAYERS = {
    "actor_expert_0",
    "actor_expert_1",
    "actor_expert_2",
    "actor_output",
    "critic_expert_0",
    "critic_expert_1",
    "critic_expert_2",
    "critic_output",
}


def remap_phase_heads(tree: Any, old_count: int, source_indices: Sequence[int]) -> Any:
    """Reorder phase-shaped parameter and Adam leaves after a tree revision."""

    indices = jnp.asarray(source_indices, dtype=jnp.int32)

    def remap(path: Any, value: Any) -> Any:
        names = {
            str(getattr(component, "key", getattr(component, "name", "")))
            for component in path
        }
        if (
            names.intersection(_PHASE_PARAMETER_LAYERS)
            and hasattr(value, "ndim")
            and value.ndim
            and value.shape[0] == old_count
        ):
            return value[indices]
        return value

    return jax.tree_util.tree_map_with_path(remap, tree)
