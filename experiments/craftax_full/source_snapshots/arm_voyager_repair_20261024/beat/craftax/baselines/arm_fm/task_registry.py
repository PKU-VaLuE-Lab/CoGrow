"""Immutable Full Craftax task definitions used by the ARM-FM adapter."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


TASKS: dict[str, dict[str, Any]] = {
    "collect_diamond": {
        "title": "CollectDiamond",
        "description": (
            "Collect at least one diamond from a fresh Full Craftax world. "
            "The final objective is inventory diamond >= 1."
        ),
        "terminal_condition": {
            "type": "inventory_at_least",
            "field": "diamond",
            "target": 1,
        },
    },
    "enter_dungeon": {
        "title": "EnterDungeon",
        "description": (
            "Reach absolute floor 1 from a fresh Full Craftax world. "
            "The surface down ladder is already unlocked; no dungeon combat is "
            "required for this task."
        ),
        "terminal_condition": {
            "type": "player_level_at_least",
            "level": 1,
        },
    },
    "unlock_gnomish_ladder": {
        "title": "UnlockGnomishLadder",
        "description": (
            "On absolute floor 1, kill eight hostile monsters to unlock the "
            "down ladder. Entering floor 2 is not required."
        ),
        "terminal_condition": {
            "type": "all",
            "conditions": [
                {"type": "player_level_equals", "level": 1},
                {"type": "current_level_kills_at_least", "kills": 8},
            ],
        },
    },
    "enter_gnomish_mines": {
        "title": "EnterGnomishMines",
        "description": (
            "Reach absolute floor 2 from a fresh Full Craftax world. This "
            "requires unlocking and descending the floor-1 down ladder."
        ),
        "terminal_condition": {
            "type": "player_level_at_least",
            "level": 2,
        },
    },
}


def task_definition(task: str) -> dict[str, Any]:
    """Return an isolated immutable definition for one benchmark task."""

    try:
        return deepcopy(TASKS[task])
    except KeyError as error:
        raise ValueError(f"unknown Full Craftax task: {task}") from error
