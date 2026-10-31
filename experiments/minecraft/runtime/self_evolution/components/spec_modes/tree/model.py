"""Tree indexing used by routing, training and revision tracking."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple


@dataclass(frozen=True)
class TreeIndex:
    root_id: str
    nodes: Dict[str, Dict[str, Any]]
    parent: Dict[str, str]
    children: Dict[str, Tuple[str, ...]]
    leaf_order: Tuple[str, ...]
    leaf_node_by_phase: Dict[str, str]
    node_paths: Dict[str, Tuple[str, ...]]

    def node(self, node_id: str) -> Dict[str, Any]:
        return self.nodes[str(node_id)]

    def phase_path(self, phase: str) -> Tuple[str, ...]:
        return self.node_paths[self.leaf_node_by_phase[str(phase)]]

    def descendant_phases(self, node_id: str) -> Tuple[str, ...]:
        node = self.node(node_id)
        if node["type"] == "phase":
            return (str(node["phase"]),)
        return tuple(
            phase
            for child in self.children[node_id]
            for phase in self.descendant_phases(child)
        )

    def descendant_nodes(self, node_id: str) -> Tuple[str, ...]:
        return (
            node_id,
            *(
                descendant
                for child in self.children[node_id]
                for descendant in self.descendant_nodes(child)
            ),
        )

    def terminal_phases(self, node_id: str) -> Tuple[str, ...]:
        node = self.node(node_id)
        if node["type"] == "phase":
            return (str(node["phase"]),)
        children = self.children[node_id]
        if node["type"] == "seqand":
            return self.terminal_phases(children[-1])
        if node["type"] == "repeat_until":
            return self.terminal_phases(children[0])
        return tuple(
            phase
            for child in children
            for phase in self.terminal_phases(child)
        )

    def entry_phases(self, node_id: str) -> Tuple[str, ...]:
        node = self.node(node_id)
        if node["type"] == "phase":
            return (str(node["phase"]),)
        children = self.children[node_id]
        if node["type"] == "seqand":
            return self.entry_phases(children[0])
        if node["type"] == "repeat_until":
            return self.entry_phases(children[0])
        return tuple(
            phase
            for child in children
            for phase in self.entry_phases(child)
        )


def build_tree_index(spec: Mapping[str, Any]) -> TreeIndex:
    nodes: Dict[str, Dict[str, Any]] = {}
    parent: Dict[str, str] = {}
    children: Dict[str, Tuple[str, ...]] = {}
    paths: Dict[str, Tuple[str, ...]] = {}
    leaves: list[str] = []
    leaf_nodes: Dict[str, str] = {}
    seen_node_ids: set[str] = set()

    def walk(raw: Mapping[str, Any], parent_id: str, path: Tuple[str, ...]) -> str:
        node_id = str(raw["node_id"])
        if node_id in seen_node_ids:
            raise ValueError(f"duplicate tree node_id: {node_id!r}")
        seen_node_ids.add(node_id)
        kind = str(raw["type"] or "")
        if parent_id:
            parent[node_id] = parent_id
        paths[node_id] = (*path, node_id)
        if kind == "phase":
            phase = str(raw["phase"])
            nodes[node_id] = {
                "type": kind,
                "node_id": node_id,
                "phase": phase,
                "executor": dict(raw["executor"]),
            }
            children[node_id] = ()
            leaves.append(phase)
            leaf_nodes[phase] = node_id
            return node_id

        child_ids = tuple(
            walk(child, node_id, (*path, node_id))
            for child in raw["children"]
        )
        node = {
            "type": kind,
            "node_id": node_id,
            "name": str(raw["name"]),
            "description": str(raw["description"]),
        }
        if "selector" in raw:
            node["selector"] = dict(raw["selector"])
        if kind == "repeat_until":
            node.update(
                {
                    "until_condition": deepcopy(raw["until_condition"]),
                    "progress_condition": deepcopy(
                        raw["progress_condition"]
                    ),
                    "max_repeats": int(raw["max_repeats"]),
                }
            )
        nodes[node_id] = node
        children[node_id] = child_ids
        return node_id

    root_id = walk(spec["tree"], "", ())
    return TreeIndex(
        root_id=root_id,
        nodes=nodes,
        parent=parent,
        children=children,
        leaf_order=tuple(leaves),
        leaf_node_by_phase=leaf_nodes,
        node_paths=paths,
    )


def apply_tree_revision(
    spec: Mapping[str, Any],
    target_node_id: str,
    decision: Mapping[str, Any],
) -> Dict[str, Any]:
    """Replace one selected leaf with one or two leaves."""

    updated = deepcopy(dict(spec))
    old_index = build_tree_index(spec)
    target_node_id = str(target_node_id)
    old_index.node(target_node_id)
    replacement = dict(decision["replacement"])
    replacement_type = str(replacement["type"])
    phases = [deepcopy(dict(phase)) for phase in replacement["phases"]]
    phase_names = [str(phase["name"]) for phase in phases]
    old_phase_names = list(old_index.descendant_phases(target_node_id))
    phase_order = [str(phase["name"]) for phase in updated["phases"]]
    first_phase = phase_order.index(old_phase_names[0])
    if phase_order[first_phase:first_phase + len(old_phase_names)] != old_phase_names:
        raise ValueError("target leaf phase is not at its tree position")
    updated["phases"][first_phase:first_phase + len(old_phase_names)] = phases

    if replacement_type == "phase":
        if len(phases) != 1:
            raise ValueError("phase replacement requires exactly one phase")
        replacement_tree = {
            "type": "phase",
            "node_id": target_node_id,
            "phase": phase_names[0],
            "executor": {"type": "rl", **({"head_id": int(phases[0]["head_id"])} if "head_id" in phases[0] else {})},
        }
    else:
        if replacement_type not in {"seqand", "xor"} or len(phases) != 2:
            raise ValueError(
                "seqand/xor replacement requires exactly two phases"
            )
        replacement_tree = {
            "type": replacement_type,
            "node_id": target_node_id,
            "name": str(replacement["name"]),
            "description": str(replacement["description"]),
            "children": [
                {
                    "type": "phase",
                    "node_id": f"{phase_name}_leaf",
                    "phase": phase_name,
                    "executor": {"type": "rl", **({"head_id": int(phase["head_id"])} if "head_id" in phase else {})},
                }
                for phase_name, phase in zip(phase_names, phases)
            ],
        }
        if replacement_type == "xor":
            replacement_tree["selector"] = deepcopy(
                replacement["selector"]
            )

    def replace(node: Dict[str, Any]) -> Dict[str, Any]:
        if str(node["node_id"]) == target_node_id:
            return replacement_tree
        if node["type"] != "phase":
            node["children"] = [replace(child) for child in node["children"]]
        return node

    updated["tree"] = replace(updated["tree"])
    updated["curriculum_id"] = str(decision["new_curriculum_id"])
    updated["parent_version"] = str(spec["curriculum_id"])
    updated["created_by"] = "codex_revision"
    updated["change_reason"] = str(decision["change_reason"])
    if "episode_memory" in decision:
        if decision["episode_memory"] is None:
            updated.pop("episode_memory", None)
        else:
            updated["episode_memory"] = deepcopy(decision["episode_memory"])
    return updated


def subtree_timeout_steps(spec: Mapping[str, Any], node_id: str) -> int:
    """Return the maximum environment-step budget of one tree subtree."""

    index = build_tree_index(spec)
    phase_timeouts = {
        str(phase["name"]): int(phase["timeout_steps"])
        for phase in spec["phases"]
    }

    def visit(current: str) -> int:
        node = index.node(current)
        if node["type"] == "phase":
            return phase_timeouts[str(node["phase"])]
        child_timeouts = [visit(child) for child in index.children[current]]
        if node["type"] == "seqand":
            return sum(child_timeouts)
        if node["type"] == "repeat_until":
            return int(node["max_repeats"]) * child_timeouts[0]
        return max(child_timeouts)

    return visit(str(node_id))


def rebalance_tree_timeouts(
    spec: Mapping[str, Any],
    phase_results: Mapping[str, Mapping[str, Any]],
    target_phase: str,
    requested_timeout_steps: int,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Cap a requested timeout by empirically unused phase slack."""

    updated = deepcopy(dict(spec))
    phases = {
        str(phase["name"]): phase
        for phase in updated["phases"]
    }
    requested_timeout_steps = int(requested_timeout_steps)
    if requested_timeout_steps <= 0:
        raise ValueError("requested_timeout_steps must be positive")

    def path_timeout() -> int:
        return tree_timeout_steps(updated)

    root_timeout = path_timeout()
    donors = []
    for name, phase in phases.items():
        result = phase_results.get(name)
        if (
            name == target_phase
            or not result
            or int(result.get("success_step_p95", 0)) <= 0
        ):
            continue
        old_timeout = int(phase["timeout_steps"])
        success_step_p95 = int(result["success_step_p95"])
        new_timeout = min(
            old_timeout,
            max(1, math.ceil(success_step_p95 * 1.25)),
        )
        if new_timeout == old_timeout:
            continue
        phase["timeout_steps"] = new_timeout
        donors.append(
            {
                "phase": name,
                "success_step_p95": success_step_p95,
                "success_step_p95_source": str(
                    result["success_step_p95_source"]
                ),
                "old_timeout_steps": old_timeout,
                "new_timeout_steps": new_timeout,
            }
        )

    target = phases[target_phase]
    target_timeout_before = int(target["timeout_steps"])
    low = 1
    high = root_timeout
    while low < high:
        middle = (low + high + 1) // 2
        target["timeout_steps"] = middle
        if path_timeout() <= root_timeout:
            low = middle
        else:
            high = middle - 1
    dynamic_timeout_limit = low
    target["timeout_steps"] = min(
        requested_timeout_steps,
        dynamic_timeout_limit,
    )

    for donor in reversed(donors):
        phase = phases[str(donor["phase"])]
        low = int(phase["timeout_steps"])
        high = int(donor["old_timeout_steps"])
        while low < high:
            middle = (low + high + 1) // 2
            phase["timeout_steps"] = middle
            if path_timeout() <= root_timeout:
                low = middle
            else:
                high = middle - 1
        phase["timeout_steps"] = low
        donor["new_timeout_steps"] = low
    donors = [
        donor
        for donor in donors
        if donor["new_timeout_steps"] < donor["old_timeout_steps"]
    ]
    current_timeout = path_timeout()
    if current_timeout > root_timeout:
        raise ValueError(
            f"dynamic timeout allocation exceeded root path budget "
            f"{root_timeout}: {current_timeout}"
        )
    target_timeout_after = int(target["timeout_steps"])
    return updated, {
        "method": "successful_rollout_step_p95_x1.25",
        "target_phase": target_phase,
        "root_timeout_steps_before": root_timeout,
        "root_timeout_steps_after": current_timeout,
        "requested_timeout_steps": requested_timeout_steps,
        "dynamic_timeout_limit": dynamic_timeout_limit,
        "target_timeout_steps_before": target_timeout_before,
        "target_timeout_steps_after": target_timeout_after,
        "donors": donors,
        "allocations": (
            [
                {
                    "phase": target_phase,
                    "old_timeout_steps": target_timeout_before,
                    "new_timeout_steps": target_timeout_after,
                }
            ]
            if target_timeout_after != target_timeout_before
            else []
        ),
    }


def tree_timeout_steps(spec: Mapping[str, Any]) -> int:
    phases = {
        str(phase["name"]): int(phase["timeout_steps"])
        for phase in spec["phases"]
    }

    def walk(node: Mapping[str, Any]) -> int:
        if node["type"] == "phase":
            return phases[str(node["phase"])]
        child_timeouts = [walk(child) for child in node["children"]]
        if node["type"] == "seqand":
            return sum(child_timeouts)
        if node["type"] == "repeat_until":
            return int(node["max_repeats"]) * child_timeouts[0]
        return max(child_timeouts)

    return walk(spec["tree"])


def phase_entry_source_phases(index: TreeIndex, phase: str) -> Tuple[str, ...]:
    node_id = index.leaf_node_by_phase[str(phase)]
    while node_id in index.parent:
        parent_id = index.parent[node_id]
        siblings = index.children[parent_id]
        position = siblings.index(node_id)
        if index.node(parent_id)["type"] == "seqand" and position:
            return index.terminal_phases(siblings[position - 1])
        node_id = parent_id
    return ()


def phase_predecessor_phases(index: TreeIndex, phase: str) -> Tuple[str, ...]:
    """Return every policy whose rollout can influence a phase entry."""

    node_id = index.leaf_node_by_phase[str(phase)]
    predecessors = set()
    while node_id in index.parent:
        parent_id = index.parent[node_id]
        siblings = index.children[parent_id]
        position = siblings.index(node_id)
        if index.node(parent_id)["type"] == "seqand":
            for sibling in siblings[:position]:
                predecessors.update(index.descendant_phases(sibling))
        node_id = parent_id
    return tuple(
        candidate
        for candidate in index.leaf_order
        if candidate in predecessors
    )


def phase_entry_source_nodes(index: TreeIndex, phase: str) -> Tuple[str, ...]:
    """Return stable predecessor boundaries for a leaf phase."""

    node_id = index.leaf_node_by_phase[str(phase)]
    while node_id in index.parent:
        parent_id = index.parent[node_id]
        siblings = index.children[parent_id]
        position = siblings.index(node_id)
        if index.node(parent_id)["type"] == "seqand" and position:
            return (siblings[position - 1],)
        node_id = parent_id
    return ()


def xor_ancestors(index: TreeIndex, phase: str) -> Tuple[Tuple[str, str], ...]:
    node_id = index.leaf_node_by_phase[str(phase)]
    result: list[Tuple[str, str]] = []
    while node_id in index.parent:
        parent_id = index.parent[node_id]
        if index.node(parent_id)["type"] == "xor":
            result.append((parent_id, node_id))
        node_id = parent_id
    return tuple(reversed(result))


def repeat_ancestors(index: TreeIndex, phase: str) -> Tuple[str, ...]:
    """Return enclosing repeat nodes from outermost to innermost."""

    node_id = index.leaf_node_by_phase[str(phase)]
    result = []
    while node_id in index.parent:
        node_id = index.parent[node_id]
        if index.node(node_id)["type"] == "repeat_until":
            result.append(node_id)
    return tuple(reversed(result))


def repeat_ancestor(index: TreeIndex, phase: str) -> str:
    """Return the innermost enclosing repeat node, if present."""

    ancestors = repeat_ancestors(index, phase)
    return ancestors[-1] if ancestors else ""


def repeat_body_entry_phases(
    index: TreeIndex,
    node_id: str,
) -> Tuple[str, ...]:
    return index.entry_phases(index.children[str(node_id)][0])


def node_fingerprints(index: TreeIndex) -> Dict[str, Tuple[Any, ...]]:
    return {
        node_id: (
            node["type"],
            node.get("phase"),
            node.get("description"),
            index.children[node_id],
            tuple(sorted(dict(node.get("selector") or {}).items())),
            tuple(sorted(dict(node.get("executor") or {}).items())),
            repr(node.get("until_condition")),
            repr(node.get("progress_condition")),
            node.get("max_repeats"),
        )
        for node_id, node in index.nodes.items()
    }


def changed_node_ids(parent: TreeIndex, candidate: TreeIndex) -> frozenset[str]:
    old, new = node_fingerprints(parent), node_fingerprints(candidate)
    return frozenset(
        node_id
        for node_id in old.keys() | new.keys()
        if old.get(node_id) != new.get(node_id)
    )
