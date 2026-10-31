"""The 67 Optimus-1/XENON goals and one paired MineStudio setting."""

from __future__ import annotations


GOALS = {
    "wood": "bowl crafting_table chest ladder stick wooden_axe wooden_hoe wooden_pickaxe wooden_shovel wooden_sword".split(),
    "stone": "charcoal furnace smoker stone_axe stone_hoe stone_pickaxe stone_shovel stone_sword torch".split(),
    "iron": "blast_furnace bucket chain hopper iron_axe iron_bars iron_hoe iron_nugget iron_pickaxe iron_shovel iron_sword rail shears smithing_table stonecutter tripwire_hook".split(),
    "gold": "gold_ingot golden_axe golden_hoe golden_pickaxe golden_shovel golden_sword".split(),
    "redstone": "activator_rail compass dropper note_block piston redstone_torch".split(),
    "diamond": "diamond diamond_axe diamond_hoe diamond_pickaxe diamond_shovel diamond_sword jukebox".split(),
    "armor": "diamond_boots diamond_chestplate diamond_helmet diamond_leggings golden_boots golden_chestplate golden_helmet golden_leggings iron_boots iron_chestplate iron_helmet iron_leggings shield".split(),
}
HORIZONS = {"wood": 3600, "stone": 7200, "iron": 12000,
            "gold": 36000, "redstone": 36000, "diamond": 36000, "armor": 36000}
PILOT_TASKS = ("stone_pickaxe", "bucket")
REPRESENTATIVE_TASKS = (
    "wooden_axe", "stone_pickaxe", "bucket", "golden_pickaxe",
    "piston", "diamond_pickaxe", "iron_helmet",
)
SPLIT_SEEDS = {
    "development": tuple(range(51001, 51009)),
    "validation": tuple(range(52001, 52009)),
    "test": tuple(range(53001, 53017)),
}
from .paths import RUNS_ROOT

OUTPUT = str(RUNS_ROOT / "minecraft_compare_v5_execution_fixes")


def group_for(task: str) -> str:
    return next(group for group, goals in GOALS.items() if task in goals)


def case_for(task: str, seed: int) -> dict:
    group = group_for(task)
    return {
        "benchmark": "optimus_shared",
        "setting_profile": "optimus_shared",
        "task_name": task,
        "task_id": task,
        "task_type": group,
        "group": group,
        "target_item": task,
        "target_count": 1,
        "instruction": f"get {task.replace('_', ' ')}",
        "cond_scale": 6.0,
        "max_steps": HORIZONS[group],
        "world_seed": int(seed),
        "config_seed": int(seed),
        "initial_inventory": {},
        "preferred_spawn_biome": "plains",
    }
