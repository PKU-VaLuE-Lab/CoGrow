"""Training-free ROOT: feedback-driven SeqAND/XOR skill organization."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from self_evolution.components.spec_modes.tree.model import build_tree_index
from self_evolution.components.spec_modes.tree.runtime import SelectorContext, TreeCursor

from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1.plans import _patterns
from self_evolution.components.rl.backends.minestudio.gui_skills import missing_materials
from self_evolution.components.rl.backends.minestudio.tasks.dynamic_phase import inventory_count

from .methods import COUNT_RULE, SKILL_RULES, CodexPlanner, Subgoal, canonical_item, skill_timeout


# Paper: https://arxiv.org/html/2306.00937v3 (Sections 3.4, B.1, D.3; Tables 3-4).
STEVE_PROMPT_GUIDANCE = (
    "STEVE-1 controller guidance: text conditions a sampled MineCLIP visual goal, not a symbolic planner. "
    "Choose ONE coherent observable behavior per STEVE leaf. Short instructions are useful, but there is "
    "no fixed word limit: related phrases describing the SAME behavior can improve conditioning. "
    "Do not concatenate a multi-step plan, recipes, button presses or reasoning into the instruction. "
    "Paper examples to consider, not guaranteed skills: wood='chop down the tree, gather wood, "
    "pick up wood, chop it down, break tree'; stone='mine stone, go mining, get cobblestone'. "
    "The paper's cobblestone example assumes a pickaxe in the hotbar; animal attacks assume a nearby "
    "animal in view. It also reports wrong-target generalization and looking up while punching empty air. "
    "Executor-specific design rules: put exact quantities in count and verify success from inventory, "
    "rather than assuming STEVE obeys counting or precise spatial language. Use GUI leaves for crafting, "
    "smelting and equipment; do not claim STEVE has no crafting ability, but use our available tools. "
    "An attached feedback image is ONE development episode's FINAL frame, not the starting view of "
    "every seed. Do not specialize a reusable instruction to an overhead/left/right target from that frame. "
    "Compare successes and failures across the supplied episodes before rewriting a working skill. "
    "A split should change the behavior or address an observed unmet precondition, not merely rename "
    "the same instruction at successive item counts. Do not add look/approach stages without an executable "
    "completion condition; this executor supports inventory-conditioned routing, not a new visual detector. "
    "If you introduce XOR, justify distinct routes using supported state, not guessed geometry. "
    "These are controller-use hints, not a task dependency graph or a mandatory prompt whitelist. "
)


def single_leaf(task: str, horizon: int) -> dict:
    return {
        "schema_version": 4,
        "spec_mode": "tree",
        "curriculum_id": f"{task}_single_leaf",
        "max_steps": horizon,
        "phases": [{"name": "goal", "kind": "mine", "item": task, "count": 1,
                    "prompt": f"get {task.replace('_', ' ')}", "timeout_steps": horizon}],
        "tree": {"type": "phase", "node_id": "goal_leaf", "phase": "goal",
                 "executor": {"type": "rl"}},
    }


def plan_to_spec(task: str, horizon: int, plan: list[dict]) -> dict:
    spec = single_leaf(task, horizon)
    spec["curriculum_id"] = f"{task}_goal_only_initial_plan"
    spec["phases"] = [
        {"name": f"initial_{index}", "kind": row["kind"], "item": row["item"],
         "count": int(row["count"]), "prompt": row["prompt"],
         "timeout_steps": min(horizon, int(row.get("timeout", 1800)))}
        for index, row in enumerate(plan)
    ]
    spec["tree"] = {
        "type": "seqand", "node_id": "initial_plan", "name": "initial_plan",
        "description": "One-shot goal-only decomposition shared with the fixed baseline",
        "children": [
            {"type": "phase", "node_id": f"initial_{index}_leaf", "phase": f"initial_{index}",
             "executor": (
                 {"type": "script", "skill": row["kind"],
                  "arguments": {"item": row["item"], "count": int(row["count"])}}
                 if row["kind"] in {"craft", "smelt", "equip", "inspect_chest"} else {"type": "rl"}
             )}
            for index, row in enumerate(plan)
        ],
    }
    build_tree_index(spec)
    return spec


def revise_spec(task: str, spec: dict, feedback: list[dict], planner: CodexPlanner,
                *, horizon: int, prior: str = "", frame: Any = None, design_rules: str = "") -> dict:
    result = planner.ask(
        f"You are ROOT's feedback-driven skill organizer for Minecraft goal {task}. "
        + SKILL_RULES +
        "The same frozen STEVE-1 controller runs every RL leaf. Use GUI script leaves for craft/smelt/equip. "
        "If the spec is a single unsupported goal leaf, replace it with an executable tree. "
        "Otherwise preserve working structure; an unchanged spec is a valid decision. "
        + STEVE_PROMPT_GUIDANCE +
        "You may revise the existing tree using nested SeqAND or XOR and may rewrite leaf text. "
        "Use lowercase tree types seqand, xor, phase. Every seqand/xor node needs node_id, name, description, children. "
        "XOR selectors may use minestudio_condition with inventory_count_at_least "
        "or all/any/not compositions of inventory conditions; "
        "the selector chooses child 0 when true, child 1 otherwise. "
        'For example selector={"type":"minestudio_condition","condition":'
        '{"type":"inventory_count_at_least","items":["logs"],"count":3}}. '
        "Every leaf needs a unique phase name and node_id. The tree's leaf order must match phases. "
        "Each phase is {name,kind,item,count,prompt,timeout_steps}; kind is mine|craft|smelt|equip. "
        + COUNT_RULE +
        "Script leaves use executor {type:'script',skill:kind,arguments:{item:item,count:count}}; "
        "STEVE leaves use executor {type:'rl'}. "
        f"The TOTAL episode budget is {horizon} environment steps, NOT any individual leaf timeout. "
        "Leaf timeouts are per attempt, not subdivisions whose sum must fit the episode. "
        "Use at least 1200 steps for gathering/navigation and 3200 for iron mining. "
        "GUI budgets must cover full execution and station recovery: craft 1800, equip 300, "
        "smelt at least 1800+200*count steps. Successful leaves advance immediately. "
        "A timed-out STEVE leaf is retried with fresh condition sampling. Missing-material errors "
        "may invoke producer leaves already present in your tree, then resume the interrupted leaf. "
        "Use SeqAND for dependencies and inventory-conditioned XOR for genuinely different routes. "
        + design_rules +
        f"External dependency prior: {prior or 'NONE; infer structure from the goal and feedback only.'}. "
        f"Current spec: {json.dumps(spec)}. Development feedback: {json.dumps(feedback[-8:])}. "
        'Return {"phases":[...],"tree":{...},"reason":"..."}. '
        "Keep the total episode budget unchanged.", frame,
    )
    if result is None:
        return spec
    def normalize_tree(node: dict) -> None:
        node["type"] = str(node["type"]).lower()
        if node["type"] in {"seqand", "xor"}:
            node.setdefault("name", node["node_id"])
            node.setdefault("description", node["name"])
            for child in node["children"]:
                normalize_tree(child)
        elif node["executor"]["type"] == "script":
            arguments = node["executor"]["arguments"]
            arguments["item"] = canonical_item(arguments["item"])

    updated = deepcopy(spec)
    updated["phases"] = result["phases"]
    updated["tree"] = result["tree"]
    updated["max_steps"] = horizon
    for phase in updated["phases"]:
        phase["item"] = canonical_item(phase["item"])
        floor = ((3200 if phase["item"] == "iron_ore" else 1200) if phase["kind"] == "mine" else
                 skill_timeout(phase["kind"], phase["item"], int(phase["count"])))
        phase["timeout_steps"] = min(horizon, max(floor, int(phase["timeout_steps"])))
    normalize_tree(updated["tree"])
    updated["parent_version"] = spec["curriculum_id"]
    updated["curriculum_id"] = f"{task}_revision_{planner.calls}"
    updated["change_reason"] = result["reason"]
    build_tree_index(updated)
    return updated


def validation_score(rows: list[dict]) -> tuple:
    """Final success first; distinct completed skills break zero-success ties."""
    successes = sum(row["success"] for row in rows)
    progress = sum(len({(event["phase"].split("_", 2)[1], event["phase"].split("_", 2)[2])
                        for event in row["events"]
                        if event["result"] == "success" and "_equip_" not in event["phase"]})
                   for row in rows)
    success_steps = sum(row["steps"] for row in rows if row["success"])
    return successes, progress, -success_steps


class RootAgent:
    def __init__(self, task: str, spec: dict, case: dict):
        self.task, self.spec, self.case = task, spec, case
        self.cursor = TreeCursor(spec)
        self.phase = {row["name"]: row for row in spec["phases"]}
        self.active_phase = ""
        self.failure_reason = ""
        self.repairs: list[tuple[str, Subgoal]] = []
        self.repair_count = 0
        self.retry_count = 0
        self.name = "root"
        self.env_info: dict = {}

    def _context(self, inventory: dict, frame: Any = None) -> SelectorContext:
        return SelectorContext(
            task_name=self.task,
            obs=frame,
            env_info={**self.env_info, "benchmark_case": self.case, "inventory": inventory},
            memory={},
        )

    def current(self, inventory: dict, frame: Any = None) -> Subgoal | None:
        if self.failure_reason:
            return None
        if self.repairs:
            self.active_phase, step = self.repairs[-1]
            return step
        self.active_phase = self.cursor.current_phase(self._context(inventory, frame), observation_update=True) or ""
        if not self.active_phase:
            return None
        phase = self.phase[self.active_phase]
        return Subgoal(str(phase["kind"]), canonical_item(str(phase["item"])), int(phase["count"]),
                       str(phase["prompt"]), int(phase["timeout_steps"]))

    def succeeded(self, step: Subgoal, inventory: dict) -> None:
        if self.repairs:
            self.repairs.pop()
            return
        self.cursor.mark_phase_success(self.active_phase, self._context(inventory))

    def failed(self, step: Subgoal, inventory: dict, frame: Any = None, error: dict | None = None) -> None:
        self.retry_count += 1
        if error and error.get("reason") == "unsupported_skill":
            self.failure_reason = "unsupported_skill"
            return
        pending = []
        for material, shortage in (error or {}).get("missing", {}).items():
            material = material.lstrip("#")
            material = {"stone": "cobblestone", "coals": "coal"}.get(material, material)
            patterns = _patterns(material)
            producers = [phase for phase in self.phase.values()
                         if phase["kind"] not in {"equip", "inspect_chest"}
                         and phase["name"] not in {self.active_phase, *(name for name, _ in self.repairs)}
                         and (phase["item"] == material or
                              inventory_count({"inventory": {phase["item"]: 1}}, patterns))]
            if not producers:
                self.failure_reason = f"missing_producer:{material}"
                return
            info = {"inventory": {index: {"type": item, "quantity": count}
                                  for index, (item, count) in enumerate(inventory.items())}}
            # Prefer an existing producer whose symbolic prerequisites hold.
            # If none is ready, retain recursive material collection.
            producer = next((phase for phase in producers if phase["kind"] == "mine" or
                             not missing_materials(phase["kind"], canonical_item(phase["item"]),
                                                   int(shortage), info)), producers[0])
            target = inventory_count({"inventory": inventory}, patterns) + int(shortage)
            item = canonical_item(producer["item"])
            pending.append((producer["name"], Subgoal(producer["kind"], item, target,
                           producer["prompt"], max(int(producer["timeout_steps"]),
                           skill_timeout(producer["kind"], item, target)))))
        self.repairs.extend(reversed(pending))
        self.repair_count += len(pending)
