"""Per-rollout cursor for dynamic seqand/xor execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from .functions import FunctionRegistry, selector_decision
from .model import TreeIndex, build_tree_index


@dataclass(frozen=True)
class SelectorContext:
    task_name: str = ""
    obs: Any = None
    env_info: Mapping[str, Any] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)
    memory: Mapping[str, Any] = field(default_factory=dict)


def select_xor_child(
    index: TreeIndex,
    node_id: str,
    context: SelectorContext,
    *,
    functions: FunctionRegistry,
    env: Any = None,
) -> tuple[str, str]:
    node = index.node(node_id)
    reference = dict(node["selector"])
    if reference.get("type") == "task_field":
        case = dict(context.env_info.get("benchmark_case") or {})
        value = reference["value"] if "value" in reference else case[str(reference["field"])]
        cases = reference["cases"]
        child = cases[str(value)] if str(value) in cases else reference["default"]
        return str(child), f"task_field:{reference['field']}={value}"
    if reference.get("type") == "minestudio_condition":
        from cogrow.minecraft.backend.tasks.dynamic_phase import condition_satisfied

        matched = condition_satisfied(reference["condition"], context.env_info, context.env_info, context.state)
        return index.children[node_id][0 if matched else 1], "condition_true" if matched else "condition_false"
    if reference.get("type") == "task_name":
        matched = context.task_name == str(reference["equals"])
        return (
            index.children[node_id][0 if matched else 1],
            "task_name_match" if matched else "task_name_other",
        )
    function = functions.load(reference)
    child, reason = selector_decision(
        function(
            context.task_name,
            context.obs,
            dict(context.env_info),
            dict(context.state),
            dict(context.memory),
        )
    )
    return child, reason


class TreeCursor:
    """Resolve one active leaf and advance only on terminal success.

    XOR selectors are reevaluated at node entry or every step as declared.
    A changed decision switches the active child without marking the previous
    child failed; the caller is responsible for checkpoint/state handoff.
    """

    def __init__(
        self,
        spec: Mapping[str, Any],
        *,
        functions: Optional[FunctionRegistry] = None,
        env: Any = None,
    ) -> None:
        self.index: TreeIndex = build_tree_index(spec)
        self.functions = functions or FunctionRegistry()
        self.env = env
        self.completed: set[str] = set()
        self.selected: Dict[str, str] = {}
        self.active_phase: str = ""
        self.route_trace: list[Dict[str, Any]] = []

    def _context_args(self, context: SelectorContext) -> tuple[Any, ...]:
        return (context.task_name, context.obs, dict(context.env_info), dict(context.state), dict(context.memory))

    def _selected_child(self, node_id: str, context: SelectorContext, *, observation_update: bool) -> str:
        node = self.index.node(node_id)
        reference = dict(node["selector"])
        previous = self.selected.get(node_id)
        if previous and (reference.get("reevaluate") != "each_step" or not observation_update):
            return previous
        child, reason = select_xor_child(
            self.index,
            node_id,
            context,
            functions=self.functions,
            env=self.env,
        )
        if child != previous:
            self.route_trace.append(
                {
                    "xor_node_id": node_id,
                    "previous_child": previous or None,
                    "selected_child": child,
                    "reason": reason,
                    "task_name": context.task_name,
                }
            )
        self.selected[node_id] = child
        return child

    def _resolve(self, node_id: str, context: SelectorContext, *, observation_update: bool) -> Optional[str]:
        if node_id in self.completed:
            return None
        node = self.index.node(node_id)
        if node["type"] == "phase":
            return str(node["phase"])
        if node["type"] == "xor":
            child = self._selected_child(node_id, context, observation_update=observation_update)
            phase = self._resolve(
                child,
                context,
                observation_update=observation_update,
            )
            if phase is None and child in self.completed:
                self.completed.add(node_id)
            return phase
        for child in self.index.children[node_id]:
            if child not in self.completed:
                phase = self._resolve(
                    child,
                    context,
                    observation_update=observation_update,
                )
                if phase is not None or child not in self.completed:
                    return phase
        self.completed.add(node_id)
        return None

    def current_phase(self, context: SelectorContext, *, observation_update: bool = False) -> Optional[str]:
        phase = self._resolve(self.index.root_id, context, observation_update=observation_update)
        self.active_phase = str(phase or "")
        return phase

    def executor(self, phase: str) -> Mapping[str, Any]:
        leaf_id = self.index.leaf_node_by_phase[str(phase)]
        return dict(self.index.node(leaf_id)["executor"])

    def script_action(self, phase: str, context: SelectorContext) -> tuple[Dict[str, int], Dict[str, Any]]:
        executor = dict(self.executor(phase))
        if executor.get("skill"):
            from cogrow.minecraft.backend.gui_skills import (
                skill_action,
            )

            return skill_action(
                str(executor["skill"]),
                dict(executor.get("arguments") or {}),
                str(phase),
                context,
            )
        function = self.functions.load(executor)
        raw = function(*self._context_args(context))
        action = raw["action"]
        raw_memory = raw["memory"]
        return {
            "buttons": int(action["buttons"]),
            "camera": int(action["camera"]),
        }, dict(raw_memory)

    def script_complete(self, phase: str, context: SelectorContext) -> bool:
        executor = dict(self.executor(phase))
        if not executor.get("skill"):
            return True
        skills = context.memory.get("minestudio_gui_skills")
        if not isinstance(skills, Mapping):
            return False
        state = skills.get(str(phase))
        return isinstance(state, Mapping) and bool(state.get("done"))

    def mark_phase_success(self, phase: str, context: SelectorContext) -> Optional[str]:
        leaf_id = self.index.leaf_node_by_phase[str(phase)]
        self.completed.add(leaf_id)
        node_id = leaf_id
        while node_id in self.index.parent:
            parent_id = self.index.parent[node_id]
            parent = self.index.node(parent_id)
            if parent["type"] == "xor":
                self.completed.add(parent_id)
                node_id = parent_id
                continue
            if all(child in self.completed for child in self.index.children[parent_id]):
                self.completed.add(parent_id)
                node_id = parent_id
                continue
            break
        return self.current_phase(context, observation_update=False)
