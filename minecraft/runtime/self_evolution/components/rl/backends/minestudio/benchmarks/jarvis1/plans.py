"""Compile the released JARVIS plans into dynamic MineStudio curricula."""

from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping
from Minecraft.paths import JARVIS_ASSETS as BUNDLED_JARVIS_ASSETS


JARVIS_ASSETS = Path(
    os.environ.get(
        "JARVIS1_ASSETS",
        BUNDLED_JARVIS_ASSETS,
    )
)


def _step(kind: str, item: str, count: int = 1) -> dict[str, Any]:
    return {"goal": {item: int(count)}, "type": kind, "text": item}


@lru_cache(maxsize=1)
def _memory() -> dict[str, Any]:
    return json.loads((JARVIS_ASSETS / "memory.json").read_text())


@lru_cache(maxsize=1)
def _skills() -> dict[str, Any]:
    return json.loads((JARVIS_ASSETS / "skill.json").read_text())


@lru_cache(maxsize=1)
def _tags() -> dict[str, tuple[str, ...]]:
    raw = json.loads((JARVIS_ASSETS / "tag_items.json").read_text())
    return {
        str(tag).replace("minecraft:", ""): tuple(
            str(item).replace("minecraft:", "") for item in items
        )
        for tag, items in raw.items()
    }


def _memory_plan(task: str) -> list[dict[str, Any]]:
    return copy.deepcopy(_memory()[task]["plan"])


def _wood_variant_plan(task: str) -> list[dict[str, Any]]:
    species = "dark_oak" if task.startswith("dark_oak_") else "spruce"
    source = task.replace(species + "_", "acacia_", 1)
    encoded = json.dumps(_memory_plan(source))
    return json.loads(encoded.replace("acacia_", species + "_"))


def _wooden_pickaxe_prefix() -> list[dict[str, Any]]:
    return _memory_plan("wooden_pickaxe")


def _stone_pickaxe_prefix() -> list[dict[str, Any]]:
    return _memory_plan("stone_pickaxe")


def _iron_pickaxe_prefix() -> list[dict[str, Any]]:
    return _memory_plan("iron_pickaxe")


def _missing_plan(task: str) -> list[dict[str, Any]]:
    if task.startswith(("dark_oak_", "spruce_")):
        return _wood_variant_plan(task)
    if task == "torch":
        return _wooden_pickaxe_prefix() + [_step("mine", "coal"), _step("craft", "torch")]
    if task == "iron_axe":
        plan = _iron_pickaxe_prefix()
        plan[-1] = _step("craft", "iron_axe")
        return plan
    if task == "blast_furnace":
        return [
            _step("mine", "logs", 6),
            _step("craft", "planks", 20),
            _step("craft", "crafting_table"),
            _step("craft", "stick", 8),
            _step("craft", "wooden_pickaxe"),
            _step("mine", "cobblestone", 14),
            _step("craft", "furnace"),
            _step("craft", "stone_pickaxe"),
            _step("mine", "iron_ore", 5),
            _step("smelt", "iron_ingot", 5),
            _step("smelt", "stone", 3),
            _step("smelt", "smooth_stone", 3),
            _step("craft", "blast_furnace"),
        ]
    if task == "stonecutter":
        return [
            _step("mine", "logs", 5),
            _step("craft", "planks", 16),
            _step("craft", "crafting_table"),
            _step("craft", "stick", 8),
            _step("craft", "wooden_pickaxe"),
            _step("mine", "cobblestone", 14),
            _step("craft", "furnace"),
            _step("craft", "stone_pickaxe"),
            _step("mine", "iron_ore"),
            _step("smelt", "iron_ingot"),
            _step("smelt", "stone", 3),
            _step("craft", "stonecutter"),
        ]
    if task in {"diorite", "andesite", "granite", "coal", "cobblestone"}:
        return _wooden_pickaxe_prefix() + [_step("mine", task)]
    if task == "lapis_lazuli":
        return _stone_pickaxe_prefix() + [_step("mine", task)]
    if task == "gold_ore":
        return _iron_pickaxe_prefix() + [_step("mine", task)]
    if task in {"gravel", "apple", "chicken", "beef", "mutton", "porkchop"}:
        return [_step("mine", task)]
    raise KeyError(f"no public JARVIS plan for {task}")


def public_plan(task: str) -> list[dict[str, Any]]:
    task = str(task)
    if task == "item_frame":
        plan = _memory_plan(task)
        plan[0] = _step("mine", "leather")
        return plan
    return _memory_plan(task) if task in _memory() else _missing_plan(task)


def _patterns(item: str) -> list[str]:
    item = str(item).replace("minecraft:", "")
    if item in _tags():
        return list(_tags()[item])
    if item == "logs":
        return ["*_log", "*_wood", "*_stem", "*_hyphae"]
    if item == "planks":
        return ["*_planks"]
    return [item]


def _prompt(item: str) -> str:
    candidates = [
        str(row["text"])
        for row in _skills().get(str(item), ())
        if str(row.get("type")) == "mine"
    ]
    if candidates:
        return max(candidates, key=len)
    if str(item).endswith("_log"):
        return f"chop down a {str(item)[:-4].replace('_', ' ')} tree"
    if item in {"chicken", "beef", "mutton", "porkchop", "leather", "wool", "white_wool", "string"}:
        return f"find and collect {str(item).replace('_', ' ')}"
    return f"find and collect {str(item).replace('_', ' ')}"


def initial_skill_templates(plan: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    templates: dict[str, dict[str, Any]] = {}
    for step in plan:
        if str(step["type"]) != "mine":
            continue
        item = str(step["text"])
        templates.setdefault(
            item,
            {
                "stages": [
                    {
                        "suffix": "collect",
                        "prompt": _prompt(item),
                        "timeout_steps": _mine_timeout(item),
                        "success_condition": "goal",
                        "shaping_budget": 0.1,
                        "signals": [],
                    }
                ]
            },
        )
    return templates


def initial_templates_for_tasks(tasks: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    templates: dict[str, dict[str, Any]] = {}
    for task in tasks:
        target = str(task.get("target_item") or task["target"])
        plan = list(task.get("plan_template") or public_plan(target))
        templates.update(initial_skill_templates(plan))
    return templates


def _mine_timeout(item: str) -> int:
    if item in {"diamond", "gold_ore", "redstone", "lapis_lazuli"}:
        return 7000
    if item in {"iron_ore", "diorite", "andesite", "granite", "coal"}:
        return 3200
    if item in {"cobblestone", "stone", "gravel"}:
        return 2200
    return 1800


def _safe(value: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")


def _phase(
    step: Mapping[str, Any],
    index: int,
    templates: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kind = str(step["type"])
    item, count = next(iter(dict(step["goal"]).items()))
    item = str(item)
    count = int(count)
    name = f"{kind}_{_safe(item)}_{index}"
    success: dict[str, Any] = {
        "type": "inventory_count_at_least",
        "items": _patterns(item),
        "count": count,
    }
    if kind in {"craft", "smelt"}:
        success = {
            "type": "all",
            "conditions": [success, {"type": "gui_closed"}],
        }
        timeout = 1200 if kind == "craft" else 2400
        phase = {
            "name": name,
            "description": f"{kind} {count} {item}",
            "success_condition": success,
            "timeout_steps": timeout,
            "policy_init": {"type": "base_model"},
            "reward": {
                "type": "phase_reward",
                "success_reward": 1.0,
                "shaping_budget": 0.0,
                "signals": [],
            },
        }
        node = {
            "type": "phase",
            "node_id": name + "_leaf",
            "phase": name,
            "executor": {
                "type": "script",
                "skill": kind,
                "arguments": {"item": str(step["text"]), "count": count},
            },
        }
        return [phase], [node]

    template = dict(templates[str(step["text"])])
    stages = list(template.get("stages") or [template])
    phases: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    for stage_index, raw_stage in enumerate(stages):
        stage = dict(raw_stage)
        stage_name = f"{name}_{_safe(str(stage['suffix']))}"
        stage_success = stage.get("success_condition", "goal")
        if stage_success == "goal":
            stage_success = success
        signals = list(stage.get("signals") or [])
        if not signals and stage_success == success:
            signals = [
                {
                    "type": "inventory_increase",
                    "items": _patterns(item),
                    "weight": 1.0,
                }
            ]
        phases.append(
            {
                "name": stage_name,
                "description": f"collect {count} {item}: {stage['suffix']}",
                "success_condition": stage_success,
                "timeout_steps": int(stage["timeout_steps"]),
                "policy_init": {"type": "base_model"},
                "reward": {
                    "type": "phase_reward",
                    "success_reward": 0.9,
                    "shaping_budget": float(stage.get("shaping_budget", 0.1)),
                    "signals": signals,
                },
                "policy_condition": {
                    "text": str(stage["prompt"]),
                    "cond_scale": 6.0,
                },
                "action_profile": "jarvis_low_level",
            }
        )
        nodes.append(
            {
                "type": "phase",
                "node_id": stage_name + "_leaf",
                "phase": stage_name,
                "executor": {"type": "rl"},
            }
        )
    return phases, nodes


def _equip_phase(item: str, index: int) -> tuple[dict[str, Any], dict[str, Any]]:
    name = f"equip_{_safe(item)}_{index}"
    return (
        {
            "name": name,
            "description": f"equip {item}",
            "success_condition": {
                "type": "mainhand_item_matches",
                "items": [item],
            },
            "timeout_steps": 100,
            "policy_init": {"type": "base_model"},
            "reward": {
                "type": "phase_reward",
                "success_reward": 1.0,
                "shaping_budget": 0.0,
                "signals": [],
            },
        },
        {
            "type": "phase",
            "node_id": name + "_leaf",
            "phase": name,
            "executor": {
                "type": "script",
                "skill": "equip",
                "arguments": {"item": item},
            },
        },
    )


def build_task_spec(
    task: Mapping[str, Any],
    templates: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    target = str(task.get("target_item") or task["target"])
    plan = copy.deepcopy(task.get("plan_template") or public_plan(target))
    resolved_templates = initial_skill_templates(plan)
    if templates:
        resolved_templates.update(
            {
                str(name): dict(value)
                for name, value in templates.items()
                if name in resolved_templates
            }
        )
    phases: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    initial_inventory = dict(task.get("initial_inventory") or {})
    if int(initial_inventory.get("iron_axe", 0)) > 0:
        phase, node = _equip_phase("iron_axe", 0)
        phases.append(phase)
        nodes.append(node)
    for index, step in enumerate(plan, start=1):
        step_phases, step_nodes = _phase(step, index, resolved_templates)
        phases.extend(step_phases)
        nodes.extend(step_nodes)
        item = str(step["text"])
        if str(step["type"]) == "craft" and item.endswith("_pickaxe"):
            equip_phase, equip_node = _equip_phase(item, index)
            phases.append(equip_phase)
            nodes.append(equip_node)
    task_id = str(task["task_id"])
    task_index = int(
        task["task_index"] if "task_index" in task else task["stable_index"]
    )
    return {
        "schema_version": 4,
        "spec_mode": "tree",
        "adapter": {"name": "dynamic_phase_v2"},
        "curriculum_id": "jarvis1_table2_" + _safe(task_id),
        "parent_version": None,
        "created_by": "jarvis1_public_plan",
        "change_reason": "Compile the released JARVIS plan for mixed-task RL.",
        "benchmark": {
            "name": "jarvis1",
            "suite": "jarvis1_table2_public_reconstruction_191",
            "task_id": task_id,
            "task_index": task_index,
            "fresh_stream_speed_mode": True,
        },
        "final_goal": {
            "description": str(task["instruction"]),
            "immutable": True,
            "success_condition": {"type": "task_reward_positive"},
        },
        "phases": phases,
        "tree": {
            "type": "seqand",
            "node_id": "task_path",
            "name": "task_path",
            "description": "JARVIS public plan with scripted GUI operations and STEVE control.",
            "children": nodes,
        },
        "split_constraints": [],
    }
