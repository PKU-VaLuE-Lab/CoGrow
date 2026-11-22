"""Shared-controller adaptations; no language-model calls in test policies.

Plan4MC's consume/require/obtain search and progressive inventory replanning
inspire GraphAgent. This is not its original MineDojo skill controller.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy

from .code_agent import CodeAgent, compile_controller
from .methods import Subgoal, canonical_item


EMPTY_SOURCE = "def next_skill(state):\n    return None\n"


class SelectorAgent(CodeAgent):
    def __init__(self, task, artifact, case):
        super().__init__(task, {"source": EMPTY_SOURCE}, case)
        self.artifact = artifact
        self.memory = {}
        self.controller = self.select

    def current(self, inventory, frame=None):
        if self.artifact.get("compile_error"):
            self.failure_reason = "artifact_error: " + self.artifact["compile_error"]
            return None
        step = super().current(inventory, frame)
        if step is None and self.memory.get("policy_error"):
            self.failure_reason = "policy_error: " + self.memory["policy_error"]
        return step


def graph_search(target, inventory, skills, blocked=()):
    """Regress the goal through a fixed graph, accounting for consumed resources.

    Each producer has consume/require maps and an output yield. Alternative
    producers are compared by resulting plan length, with graph order as tie
    breaker. Cyclic recipes are usable when their input is already in inventory.
    """
    def obtain(item, count, stock, ancestors):
        if stock.get(item, 0) >= count:
            return [], stock
        if item in ancestors:
            return None
        choices = []
        for skill in skills:
            if skill["item"] != item or skill["id"] in blocked:
                continue
            state, plan = dict(stock), []
            batches = math.ceil((count - state.get(item, 0)) / skill["yield"])
            possible = True
            for dependency, amount in skill.get("consume", {}).items():
                amount *= batches
                found = obtain(dependency, amount, state, ancestors | {item})
                if found is None:
                    possible = False
                    break
                prefix, state = found
                plan.extend(prefix)
                state[dependency] -= amount
            if not possible:
                continue
            for dependency, amount in skill.get("require", {}).items():
                found = obtain(dependency, amount, state, ancestors | {item})
                if found is None:
                    possible = False
                    break
                prefix, state = found
                plan.extend(prefix)
            if not possible:
                continue
            state[item] = state.get(item, 0) + batches * skill["yield"]
            plan.append({**skill, "count": state[item]})
            choices.append((plan, state))
        return min(choices, key=lambda pair: len(pair[0])) if choices else None

    result = obtain(target, 1, dict(inventory), set())
    return None if result is None else result[0]


class GraphAgent(SelectorAgent):
    def __init__(self, task, artifact, case):
        super().__init__(task, artifact, case)
        self.equipped = ""
        self.selected_id = ""
        self.failures = {}

    def select(self, state):
        entry = self.artifact.get("entry_steps", [])
        inspected = sum(row["kind"] == "inspect_chest" for row in self.history)
        if inspected < len(entry):
            return entry[inspected]
        # Two failed attempts disable that producer for the remainder of the
        # episode, allowing another fixed graph route rather than an LLM repair.
        blocked = {key for key, count in self.failures.items() if count >= 2}
        plan = graph_search(self.target, state["inventory"], self.artifact["skills"], blocked)
        if not plan:
            self.memory["search_status"] = "goal_satisfied" if plan == [] else "no_feasible_graph_route"
            return None
        skill = plan[0]
        self.selected_id = skill["id"]
        tool = skill.get("equip", "")
        if tool and self.equipped != tool and state["inventory"].get(tool, 0):
            return {"kind": "equip", "item": tool, "count": 1,
                    "prompt": "equip " + tool, "timeout": 240}
        return {key: skill[key] for key in ("kind", "item", "count", "prompt", "timeout")}

    def succeeded(self, step):
        if step.kind == "equip":
            self.equipped = step.item
        elif step.kind in {"craft", "smelt", "inspect_chest"}:
            # GUI station placement/recovery can change the selected hotbar slot.
            self.equipped = ""
        super().succeeded(step)

    def failed(self, step, inventory, frame=None, error=None):
        if self.selected_id:
            self.failures[self.selected_id] = self.failures.get(self.selected_id, 0) + 1
        super().failed(step, inventory, frame, error)


class FrozenProgramAgent(SelectorAgent):
    """Generated-code failures are policy outcomes, not launcher exceptions."""
    def __init__(self, task, artifact, case):
        super().__init__(task, artifact, case)
        self.program = None if artifact.get("compile_error") else compile_controller(artifact["source"])

    def select(self, state):
        try:
            return self.program(state)
        except Exception as exc:
            self.memory["policy_error"] = f"{type(exc).__name__}: {exc}"
            return None


class LibraryAgent(SelectorAgent):
    """Frozen task entry program selecting reusable, separately compiled skills."""
    def __init__(self, task, artifact, case):
        super().__init__(task, artifact, case)
        self.programs = {}
        if not artifact.get("compile_error"):
            self.selector = compile_controller(artifact["source"])
            self.programs = {row["name"]: compile_controller(row["source"])
                             for row in artifact["library"]}

    def select(self, state):
        try:
            chosen = self.selector(state)
            if chosen is None:
                return None
            name = chosen["skill"]
            self.memory.setdefault("skill_calls", []).append(name)
            return self.programs[name](state)
        except Exception as exc:
            self.memory["policy_error"] = f"{type(exc).__name__}: {exc}"
            return None


class ReActDevelopmentAgent(SelectorAgent):
    """Actual observation/action interaction, restricted to development seeds."""
    def __init__(self, task, artifact, case, planner):
        super().__init__(task, artifact, case)
        self.planner = planner
        self.memory["react_trace"] = []

    def select(self, state):
        answer = self.planner.ask(
            self.artifact["context"]
            + "\nYou are ReAct during DEVELOPMENT. Inspect the current observation and action outcomes, "
            "give a brief decision rationale, then select ONE skill. Do not simulate an observation. "
            "You can make at most 16 decisions in this episode. No hidden scenario or seed is provided. "
            "Use mine/craft/smelt/equip/inspect_chest with absolute inventory count. "
            "Typical per-attempt timeout: mine=600, craft/smelt/equip=240, inspect_chest=120; "
            "all are subject to the unchanged task horizon. Return "
            '{"reason":"brief rationale","action":{"kind":"mine|craft|smelt|equip|inspect_chest",'
            '"item":"name","count":1,"prompt":"short STEVE instruction","timeout":600}} '
            'or {"reason":"done or cannot proceed","action":null}. '
            + "Observed state: " + json.dumps(state)
        )
        self.memory["react_trace"].append({"observation": deepcopy(state), "decision": answer})
        return None if answer is None else answer["action"]


def normalized_step(row, horizon):
    kind = str(row["kind"])
    if kind not in {"mine", "craft", "smelt", "equip", "inspect_chest"}:
        raise ValueError("unsupported skill: " + kind)
    return {"kind": kind, "item": canonical_item(str(row["item"])),
            "count": max(1, int(row.get("count", 1))), "prompt": str(row["prompt"]),
            "timeout": min(horizon, int(row.get("timeout", 600 if kind == "mine" else 240)))}
