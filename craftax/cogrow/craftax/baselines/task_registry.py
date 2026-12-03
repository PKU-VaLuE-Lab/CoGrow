"""Immutable task facts and small typed initial curricula for method adapters.

This is intentionally not a new environment or reward implementation.  Every
condition and reward below is compiled by the existing ``cogrow.craftax``
runtime.  The final predicate is copied verbatim into each run manifest and is
checked before a learner starts.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve()


TASKS: dict[str, dict[str, Any]] = {
    "collect_diamond": {
        "title": "CollectDiamond",
        "description": "Collect one diamond from a fresh Full Craftax world.",
        "goal": {"type": "inventory_at_least", "field": "diamond", "target": 1},
    },
    "enter_dungeon": {
        "title": "EnterDungeon",
        "description": "Enter absolute floor 1 from a fresh Full Craftax world.",
        "goal": {"type": "player_level_at_least", "level": 1},
    },
    "unlock_gnomish_ladder": {
        "title": "UnlockGnomishLadder",
        "description": (
            "On absolute floor 1, kill eight hostile monsters so its down ladder "
            "is unlocked; descent is not required."
        ),
        "goal": {
            "type": "all",
            "conditions": [
                {"type": "player_level_equals", "level": 1},
                {"type": "current_level_kills_at_least", "kills": 8},
            ],
        },
    },
    "enter_gnomish_mines": {
        "title": "EnterGnomishMines",
        "description": "Enter absolute floor 2 from a fresh Full Craftax world.",
        "goal": {"type": "player_level_at_least", "level": 2},
    },
}


def task_names() -> tuple[str, ...]:
    return tuple(TASKS)


def task(task_name: str) -> dict[str, Any]:
    if task_name not in TASKS:
        raise KeyError(f"unknown Full Craftax task: {task_name}")
    return deepcopy(TASKS[task_name])


def _reward(
    progress: Mapping[str, Any],
    *,
    dense_blocks: tuple[str, ...] = (),
    dense_items: tuple[str, ...] = (),
    achievements: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "progress": deepcopy(dict(progress)),
        "dense_blocks": list(dense_blocks),
        "dense_items": list(dense_items),
        "achievements": list(achievements),
    }


def _skill(
    name: str,
    success_condition: Mapping[str, Any],
    reward: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "success_condition": deepcopy(dict(success_condition)),
        "reward": deepcopy(dict(reward)),
    }


def broad_initial_skills(task_name: str) -> list[dict[str, Any]]:
    """Return 1--3 typed, broad task cards for the SkillRL adapter.

    These are fixed bootstrap records, not hand-authored dense stage chains:
    no card represents a scripted action and the final card remains the exact
    benchmark predicate.  Online SkillBank proposals can only add a typed card
    through the guarded adapter.
    """
    final_goal = task(task_name)["goal"]
    if task_name == "collect_diamond":
        return [
            _skill(
                "prepare_stone_pickaxe",
                {"type": "tool_tier_at_least", "tool": "pickaxe", "tier": 2},
                _reward(
                    {"type": "tool", "field": "pickaxe", "target": 2},
                    dense_blocks=("TREE", "STONE", "CRAFTING_TABLE"),
                    achievements=("COLLECT_WOOD", "MAKE_WOOD_PICKAXE"),
                ),
            ),
            _skill(
                "reach_diamond_bearing_floor",
                {
                    "type": "all",
                    "conditions": [
                        {"type": "player_health_at_least", "health": 2},
                        {"type": "current_floor_has_diamond"},
                    ],
                },
                _reward(
                    {"type": "player_level", "target": 1},
                    dense_blocks=("DIAMOND",),
                    achievements=("ENTER_DUNGEON", "ENTER_GNOMISH_MINES"),
                ),
            ),
            _skill(
                "collect_diamond",
                final_goal,
                _reward(
                    {"type": "inventory", "field": "diamond", "target": 1},
                    dense_blocks=("DIAMOND",),
                ),
            ),
        ]
    if task_name == "enter_dungeon":
        return [
            _skill(
                "enter_first_dungeon",
                final_goal,
                _reward(
                    {"type": "player_level", "target": 1},
                    dense_items=("LADDER_DOWN",),
                    achievements=("ENTER_DUNGEON",),
                ),
            ),
        ]
    if task_name == "unlock_gnomish_ladder":
        return [
            _skill(
                "prepare_stone_sword_in_dungeon",
                {
                    "type": "all",
                    "conditions": [
                        {"type": "player_level_equals", "level": 1},
                        {"type": "tool_tier_at_least", "tool": "sword", "tier": 2},
                    ],
                },
                _reward(
                    {"type": "tool", "field": "sword", "target": 2},
                    dense_blocks=("TREE", "STONE", "CRAFTING_TABLE"),
                    achievements=("ENTER_DUNGEON", "MAKE_STONE_SWORD"),
                ),
            ),
            _skill(
                "unlock_gnomish_ladder",
                final_goal,
                _reward(
                    {"type": "current_level_kills", "target": 8},
                    dense_items=("LADDER_DOWN",),
                    achievements=("DEFEAT_ORC_SOLIDER", "DEFEAT_ORC_MAGE"),
                ),
            ),
        ]
    if task_name == "enter_gnomish_mines":
        return [
            _skill(
                "prepare_stone_sword_in_dungeon",
                {
                    "type": "all",
                    "conditions": [
                        {"type": "player_level_equals", "level": 1},
                        {"type": "tool_tier_at_least", "tool": "sword", "tier": 2},
                    ],
                },
                _reward(
                    {"type": "tool", "field": "sword", "target": 2},
                    dense_blocks=("TREE", "STONE", "CRAFTING_TABLE"),
                    achievements=("ENTER_DUNGEON", "MAKE_STONE_SWORD"),
                ),
            ),
            _skill(
                "enter_gnomish_mines",
                final_goal,
                _reward(
                    {"type": "player_level", "target": 2},
                    dense_items=("LADDER_DOWN",),
                    achievements=("DEFEAT_ORC_SOLIDER", "DEFEAT_ORC_MAGE", "ENTER_GNOMISH_MINES"),
                ),
            ),
        ]
    raise AssertionError(task_name)


def phase_spec(task_name: str, *, source: str) -> dict[str, Any]:
    return {"source": source, "skills": broad_initial_skills(task_name)}
