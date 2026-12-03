"""Frozen Codex-written skill controller for the Minecraft structure ablation."""

from __future__ import annotations

import ast
from copy import deepcopy
from typing import Any, Callable

from .methods import Subgoal, canonical_item


KINDS = {"mine", "craft", "smelt", "equip", "inspect_chest"}
SAFE_BUILTINS = {
    "all": all,
    "any": any,
    "bool": bool,
    "float": float,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "str": str,
    "sum": sum,
}
FORBIDDEN_NODES = (
    ast.AsyncFunctionDef,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.For,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Nonlocal,
    ast.Raise,
    ast.Try,
    ast.While,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
)


def compile_controller(source: str) -> Callable[[dict], dict | None]:
    """Compile one terminating, side-effect-free ``next_skill(state)`` function."""
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(tree.body) != 1 or len(functions) != 1:
        raise ValueError("controller source must contain exactly one function")
    function = functions[0]
    if function.name != "next_skill" or [arg.arg for arg in function.args.args] != ["state"]:
        raise ValueError("controller must define next_skill(state)")
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"unsupported controller syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder names are forbidden")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("dunder attributes are forbidden")
    namespace: dict[str, Any] = {}
    exec(compile(tree, "<codex-controller>", "exec"), {"__builtins__": SAFE_BUILTINS}, namespace)
    controller = namespace["next_skill"]
    probe = controller({
        "task": "probe", "target": "probe", "inventory": {},
        "visible_blocks": [], "nearby_mobs": [], "history": [],
        "last_error": {}, "episode_steps": 0, "max_steps": 100,
    })
    if probe is not None and not isinstance(probe, dict):
        raise ValueError("next_skill must return a dict or None")
    return controller


def _names(rows: Any) -> list[str]:
    if isinstance(rows, dict):
        rows = rows.get("mobs", rows.get("blocks", []))
    result = []
    for row in rows or []:
        if isinstance(row, dict):
            value = row.get("name", row.get("type", row.get("block", "")))
        else:
            value = row
        value = str(value).removeprefix("minecraft:")
        if value and value != "None":
            result.append(value)
    return sorted(set(result))


class CodeAgent:
    """Run a frozen pure-Python skill selector over CoGrow's observable state."""

    def __init__(self, task: str, artifact: dict, case: dict):
        self.task = task
        self.target = str(case.get("target_item", task))
        self.max_steps = int(case["max_steps"])
        self.controller = compile_controller(str(artifact["source"]))
        self.artifact = artifact
        self.active: Subgoal | None = None
        self.history: list[dict] = []
        self.last_error: dict = {}
        self.env_info: dict = {}
        self.episode_steps = 0
        self.failure_reason = ""
        self.decision_count = 0

    def current(self, inventory: dict, frame: Any = None) -> Subgoal | None:
        if self.active is not None:
            return self.active
        if self.decision_count >= 32:
            self.failure_reason = "code_decision_budget_exhausted"
            return None
        state = {
            "task": self.task,
            "target": self.target,
            "inventory": deepcopy(inventory),
            "visible_blocks": _names(self.env_info.get("visible_world_blocks")),
            "nearby_mobs": _names(self.env_info.get("mobs")),
            "history": deepcopy(self.history),
            "last_error": deepcopy(self.last_error),
            "episode_steps": int(self.episode_steps),
            "max_steps": self.max_steps,
        }
        raw = self.controller(state)
        self.decision_count += 1
        if raw is None:
            self.failure_reason = "code_returned_done"
            return None
        kind = str(raw["kind"])
        if kind not in KINDS:
            raise ValueError(f"unsupported code skill kind: {kind}")
        item = canonical_item(str(raw["item"]))
        count = int(raw["count"])
        if count <= 0:
            raise ValueError("code skill count must be positive")
        timeout = int(raw["timeout"])
        if timeout <= 0:
            raise ValueError("code skill timeout must be positive")
        timeout = min(self.max_steps, timeout)
        prompt = str(raw["prompt"])
        self.active = Subgoal(kind, item, count, prompt, timeout)
        return self.active

    def succeeded(self, step: Subgoal) -> None:
        self.history.append({**vars(step), "result": "success"})
        self.last_error = {}
        self.active = None

    def failed(
        self,
        step: Subgoal,
        inventory: dict,
        frame: Any = None,
        error: dict | None = None,
    ) -> None:
        self.last_error = error or {"reason": "timeout"}
        self.history.append({
            **vars(step), "result": "failure",
            "inventory": deepcopy(inventory), "error": deepcopy(self.last_error),
        })
        self.active = None
