"""Planner adapter and shared skill interface for Minecraft experiments."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from cogrow import ROOT
from typing import Any

from PIL import Image

from cogrow.planner import run_codex_json
from cogrow.minecraft.backend.gui_skills import _recipe, _smelting_recipe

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


@dataclass(frozen=True)
class Subgoal:
    kind: str
    item: str
    count: int
    prompt: str
    timeout: int = 1800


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
    def __init__(self, output: Path, *, limit: int = 16, proxy: str = ""):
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
                    repo_root=ROOT,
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
