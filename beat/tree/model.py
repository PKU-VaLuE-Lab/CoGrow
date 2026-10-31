"""Tree indexing used by routing, training and revision tracking."""

from __future__ import annotations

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
