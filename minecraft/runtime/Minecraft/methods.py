"""Four high-level policies over the same STEVE-1 and GUI-tool interface."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from self_evolution.core.codex import run_codex_json
from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1.plans import (
    _prompt as jarvis_skill_prompt,
    public_plan,
)
from self_evolution.components.rl.backends.minestudio.gui_skills import _recipe, _smelting_recipe

COUNT_RULE = (
    "Each count is an absolute target for total inventory after that subgoal, not an additional amount. "
    "A subgoal whose count is already met is skipped. Make collection targets high enough to supply "
    "later crafting subgoals; check quantities against the current inventory and earlier steps. "
)
SKILL_RULES = (
    "Minecraft version is 1.16.5: mine iron_ore, not raw_iron. "
    "Starting inventory is empty. Use generic logs and planks when any wood works; "
    "do not require oak when birch/spruce/other logs can supply the same recipe. "
    "STEVE understands short visual skills such as 'chop down the tree' or 'dig down'. "
    "GUI tools execute craft/smelt/equip and report missing materials or station recovery failures. "
)


def canonical_item(item: str) -> str:
    item = item.removeprefix("minecraft:").replace(" ", "_")
    return {"sticks": "stick", "log": "logs", "wood": "logs", "coals": "coal",
            "raw_iron": "iron_ore", "raw_gold": "gold_ore"}.get(item, item)


def skill_timeout(kind: str, item: str, count: int = 1) -> int:
    if kind == "equip":
        return 300
    if kind == "craft":
        return 1800 if _recipe(item)["grid"] == 3 else 600
    if kind == "smelt":
        return int(_smelting_recipe(item)["cookingtime"]) * count + 1800
    return 7000 if item in {"diamond", "gold_ore", "redstone"} else (3200 if item == "iron_ore" else 1800)


def matches_waypoint(item: str, waypoint: str) -> bool:
    return (item == waypoint
            or waypoint == "logs" and item.endswith("_log")
            or waypoint == "planks" and item.endswith("_planks")
            or waypoint == "coals" and item == "coal")


@dataclass(frozen=True)
class Subgoal:
    kind: str
    item: str
    count: int
    prompt: str
    timeout: int = 1800


def from_step(step: dict) -> Subgoal:
    item, count = next(iter(step["goal"].items()))
    kind = str(step["type"])
    prompt = jarvis_skill_prompt(item) if kind == "mine" else f"{kind} {item.replace('_', ' ')}"
    timeout = skill_timeout(kind, item, int(count))
    return Subgoal(kind, str(item), int(count), prompt, timeout)


def from_planner_step(step: dict) -> Subgoal:
    kind, item = str(step["kind"]), canonical_item(str(step["item"]))
    prompt = jarvis_skill_prompt(item) if kind == "mine" else str(step["prompt"])
    return Subgoal(kind, item, int(step["count"]), prompt, skill_timeout(kind, item, int(step["count"])))


def _load_graph(source: Path, filename: str):
    path = source / "src/optimus1/memories" / filename
    module_spec = importlib.util.spec_from_file_location(f"minecraft_{filename[:-3]}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.KnowledgeGraph._recipe_dir = str(source / "src/optimus1/helper/recipes")
    if filename == "relative_graph.py":
        # The upstream implementation indexes sub_graph[cur] during Kahn's
        # algorithm even when ``cur`` is a leaf that only appeared as an edge
        # target (for example cobblestone).  Treat such nodes as leaves.
        def _safe_topo_sort(_self, sub_graph, in_degree):
            pending = [key for key, degree in in_degree.items() if degree == 0 and key != ""]
            result = []
            while pending:
                current = pending.pop(0)
                result.append(current)
                for child in sub_graph.get(current, {}):
                    in_degree[child] -= 1
                    if in_degree[child] == 0 and child != "":
                        pending.append(child)
            return result

        module.KnowledgeGraph._topo_sort = _safe_topo_sort
    return module.KnowledgeGraph()


class CodexPlanner:
    def __init__(self, output: Path, *, limit: int = 16, proxy: str = "http://127.0.0.1:17891"):
        self.output = output
        self.limit = limit
        self.proxy = proxy
        self.calls = 0
        self.exhausted = False

    def ask(self, prompt: str, frame: Any = None) -> dict | None:
        if self.calls >= self.limit:
            self.exhausted = True
            return None
        self.calls += 1
        call_dir = self.output / f"call_{self.calls:02d}"
        evidence = call_dir / "evidence"
        evidence.mkdir(parents=True, exist_ok=True)
        stdout = call_dir / "codex_stdout.log"
        if stdout.is_file():
            try:
                cached = json.loads(stdout.read_text())
                print(f"codex_reuse call={self.calls} path={stdout}", flush=True)
                return cached
            except json.JSONDecodeError:
                pass
        if frame is not None:
            Image.fromarray(frame).save(evidence / "observation.png")
            prompt += "\nCurrent first-person image: /tmp/codex-workspace/evidence/observation.png. Inspect it before deciding."
        for attempt in range(3):
            try:
                return run_codex_json(
                    prompt + "\nReturn only one JSON object.",
                    repo_root=Path(__file__).resolve().parents[1],
                    output_dir=call_dir,
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                    proxy=self.proxy,
                    timeout_seconds=int(os.environ.get("MINECRAFT_CODEX_TIMEOUT_SECONDS", "300")),
                )
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
                if attempt == 2:
                    raise
                print(
                    f"codex_retry call={self.calls} attempt={attempt + 1} error={type(exc).__name__}",
                    flush=True,
                )
                time.sleep(5 * (attempt + 1))


class FixedJarvis:
    def __init__(self, task: str, initial_plan: list[dict] | None = None):
        self.plan = ([Subgoal(**step) for step in initial_plan] if initial_plan is not None
                     else [from_step(step) for step in public_plan(task)])
        self.index = 0
        self.name = "jarvis_fixed"

    def current(self, inventory: dict, frame: Any = None) -> Subgoal | None:
        return self.plan[self.index] if self.index < len(self.plan) else None

    def succeeded(self, step: Subgoal) -> None:
        self.index += 1

    def failed(self, step: Subgoal, inventory: dict, frame: Any = None, error: dict | None = None) -> None:
        self.index = len(self.plan)


class Optimus1:
    """HDKG whole-plan generation, AMEP experience, and periodic reflection."""

    def __init__(self, task: str, planner: CodexPlanner, source: Path, memory: dict, *, external_prior: bool):
        self.task, self.planner, self.memory = task, planner, memory
        self.graph = _load_graph(source, "graph.py") if external_prior else None
        self.plan: list[Subgoal] = []
        self.index = 0
        self.name = "optimus1"
        self.last_error: dict = {}

    def _plan(self, inventory: dict, frame: Any = None) -> None:
        graph = self.graph.compile(self.task) if self.graph is not None else "No externally supplied dependency graph."
        result = self.planner.ask(
            f"You are Optimus-1's Knowledge-Guided Planner. Goal: obtain 1 {self.task}. "
            f"Inventory: {json.dumps(inventory)}. HDKG: {graph}. "
            f"AMEP past experience: {json.dumps(self.memory.get('episodes', [])[-4:])}. "
            f"Last execution error: {json.dumps(self.last_error)}. "
            + SKILL_RULES + COUNT_RULE +
            "Produce the full ordered subgoal plan as JSON: "
            '{"steps":[{"kind":"mine|craft|smelt|equip","item":"name","count":1,"prompt":"short STEVE instruction"}]}',
            frame,
        )
        if result is not None:
            self.plan = [from_planner_step(s) for s in result["steps"]]
            self.index = 0

    def current(self, inventory: dict, frame: Any = None) -> Subgoal | None:
        if not self.plan and self.planner.calls == 0:
            self._plan(inventory, frame)
        return self.plan[self.index] if self.index < len(self.plan) else None

    def succeeded(self, step: Subgoal) -> None:
        self.memory.setdefault("episodes", []).append({"step": step.item, "result": "success"})
        self.index += 1

    def failed(self, step: Subgoal, inventory: dict, frame: Any = None, error: dict | None = None) -> None:
        self.last_error = error or {"reason": "timeout"}
        self.memory.setdefault("episodes", []).append({"step": step.item, "result": "failure", "error": self.last_error})
        self._plan(inventory, frame)

    def reflect(self, step: Subgoal, inventory: dict, frame: Any = None) -> bool:
        result = self.planner.ask(
            f"You are Optimus-1's Experience-Driven Reflector. Goal: {self.task}. "
            f"Current subgoal: {step}. Inventory: {json.dumps(inventory)}. "
            f"Past experience: {json.dumps(self.memory.get('episodes', [])[-4:])}. "
            'Return {"decision":"CONTINUE|COMPLETE|REPLAN","reason":"..."}.', frame,
        )
        if result is not None and result["decision"] == "REPLAN":
            self._plan(inventory, frame)
            return True
        return False


class XenonStar:
    """Oracle waypoints, FAM success/failure actions, and CRe reprompting."""

    def __init__(self, task: str, planner: CodexPlanner, source: Path, memory: dict, *, external_prior: bool):
        self.task, self.planner, self.memory = task, planner, memory
        self.graph = _load_graph(source, "relative_graph.py") if external_prior else None
        self.name = "xenon_star" if external_prior else "xenon_epr"
        self.active: Subgoal | None = None
        self.active_waypoint: str | None = None
        self.waypoints: list[tuple[str, int]] = []
        self.waypoint_index = 0

    def _waypoint(self, inventory: dict) -> tuple[str, int] | None:
        if self.graph is not None:
            _text, _rows, items, _quantities = self.graph.compile(self.task, 1, inventory)
            # The relative graph recomputes unmet requirements from inventory.
            # An item may remain first even after one unit has been obtained.
            return (items[0], int(inventory.get(items[0], 0)) + 1) if items else None
        if not self.waypoints:
            result = self.planner.ask(
                f"Predict prerequisites for obtaining {self.task} from an empty inventory. "
                + SKILL_RULES + COUNT_RULE +
                "No human recipe graph is supplied. Return "
                '{"waypoints":[{"item":"name","count":1},...]}.')
            if result is None:
                return None
            self.waypoints = [(canonical_item(str(row["item"])), int(row["count"])) for row in result["waypoints"]]
        while self.waypoint_index < len(self.waypoints):
            item, count = self.waypoints[self.waypoint_index]
            if int(inventory.get(item, 0)) < count:
                return item, count
            self.waypoint_index += 1
        return None

    def current(self, inventory: dict, frame: Any = None) -> Subgoal | None:
        if self.active is not None:
            return self.active
        target = self._waypoint(inventory)
        if target is None:
            return None
        item, count = target
        remembered = self.memory.get("success", {}).get(item)
        if remembered:
            step = Subgoal(**remembered)
            self.active = Subgoal(step.kind, step.item,
                                  max(step.count, int(inventory.get(step.item, 0)) + 1),
                                  step.prompt, step.timeout)
            self.active_waypoint = item
            return self.active
        result = self.planner.ask(
            f"XENON step-by-step action selection. Final goal: {self.task}; current waypoint: "
            f"{count} {item}; inventory: {json.dumps(inventory)}. "
            f"FAM failed actions: {json.dumps(self.memory.get('failure', {}).get(item, []))}. "
            f"Completed support actions that did not acquire this waypoint: "
            f"{json.dumps(self.memory.get('support', {}).get(item, [])[-4:])}. "
            + SKILL_RULES + COUNT_RULE +
            "Choose one executable action that advances the waypoint; do not repeat a completed support action. Return "
            '{"kind":"mine|craft|smelt|equip","item":"name","count":1,"prompt":"short STEVE instruction"}.',
            frame,
        )
        if result is not None:
            step = from_planner_step(result)
            self.active = Subgoal(step.kind, step.item,
                                  max(step.count, int(inventory.get(step.item, 0)) + 1),
                                  step.prompt, step.timeout)
            self.active_waypoint = item
        return self.active

    def succeeded(self, step: Subgoal) -> None:
        waypoint = self.active_waypoint or step.item
        if step.kind != "equip" and matches_waypoint(step.item, waypoint):
            self.memory.setdefault("success", {})[waypoint] = vars(step)
        else:
            self.memory.setdefault("support", {}).setdefault(waypoint, []).append(vars(step))
        self.active = None
        self.active_waypoint = None

    def failed(self, step: Subgoal, inventory: dict, frame: Any = None, error: dict | None = None) -> None:
        waypoint = self.active_waypoint or step.item
        failures = self.memory.setdefault("failure", {}).setdefault(waypoint, [])
        failures.append({**vars(step), "error": error or {"reason": "timeout"}})
        self.memory.setdefault("success", {}).pop(waypoint, None)
        if step.kind == "mine" and len(failures) % 2 == 1 and self.reflect(step, inventory, frame):
            return
        self.active = None
        self.active_waypoint = None

    def reflect(self, step: Subgoal, inventory: dict, frame: Any = None) -> bool:
        result = self.planner.ask(
            f"XENON Context-aware Reprompting: the STEVE controller stalled on {step.item}. "
            f"Inventory: {json.dumps(inventory)}. "
            f"FAM failed actions: {json.dumps(self.memory.get('failure', {}).get(self.active_waypoint or step.item, [])[-2:])}. "
            "Describe a new short visual instruction that avoids the observed failure. "
            'Return {"prompt":"..."}.', frame,
        )
        if result is not None:
            self.active = Subgoal(step.kind, step.item, step.count, str(result["prompt"]), step.timeout)
            return True
        return False
