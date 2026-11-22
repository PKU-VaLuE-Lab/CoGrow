"""JARVIS-1 paper task manifests and deterministic benchmark cases."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml
from Minecraft.paths import JARVIS_ASSETS


TABLE2_SUITE = "jarvis1_table2_public_reconstruction_191"
TABLE2_MANIFEST_PATH = Path(__file__).with_name(
    "table2_public_reconstruction_191.json"
)
JARVIS1_ASSETS = JARVIS_ASSETS

# Table 1 says 43 Wood-Variants tasks, while the v1 source contains 44 rows.
# The current appendix discloses the other 147 rows.  Keep all public rows and
# report the unambiguous 147-task subset separately.
TABLE2_GROUP_ORDER = (
    "wood",
    "wood_variants",
    "stone",
    "iron",
    "gold",
    "diamond",
    "redstone",
    "blocks",
    "armor",
    "decoration",
    "food",
)
TABLE2_EVAL_EPISODES_PER_TASK = 30
TABLE2_EVAL_EPISODES = 191 * TABLE2_EVAL_EPISODES_PER_TASK


def _instruction(group: str, task: str) -> str:
    if group == "wood":
        if task.startswith("oak_") or task.startswith("birch_"):
            return f"Pick up a {task} in Forest."
        return f"Pick up a {task} given nothing."
    if group == "wood_variants":
        biomes = {
            "acacia": "Savanna",
            "jungle": "Jungle",
            "dark_oak": "Dark Forest",
            "spruce": "Taiga",
        }
        prefix = next(name for name in biomes if task.startswith(name))
        return f"Pick up a {task} in {biomes[prefix]}."
    if group == "stone":
        return f"Craft a {task} given an iron_axe."
    if group == "iron":
        article = "an" if task[0] in "aeiou" else "a"
        return f"Smelt and craft {article} {task}."
    if group == "gold":
        return f"Smelt and craft a {task}."
    if group == "diamond":
        return f"Dig down to mine diamond and craft {task}."
    if group == "redstone":
        return f"Mine redstone and make {task}."
    if group == "blocks":
        if task.endswith("_log"):
            return f"Chop down tree and mine {task} block."
        return f"Dig down to mine {task} block."
    if group == "armor":
        return f"Craft {task} and equip it."
    if group == "decoration":
        return f"Obtain the {task}."
    return {
        "apple": "Chop down tree to obtain apple.",
        "cooked_chicken": "Kill chicken to obtain chicken and cook it.",
        "cooked_mutton": "Kill sheep to obtain mutton and cook it.",
        "cooked_porkchop": "Kill pig to obtain porkchop and cook it.",
        "cooked_beef": "Kill cow to obtain beef and cook it.",
        "chicken": "Kill chicken to obtain chicken.",
        "beef": "Kill cow to obtain beef.",
        "mutton": "Kill sheep to obtain mutton.",
        "porkchop": "Kill pig to obtain porkchop.",
    }[task]


def _biomes(group: str, task: str) -> list[str]:
    if group == "wood":
        if task.startswith("oak_"):
            return ["oak_forest"]
        if task.startswith("birch_"):
            return ["birch_forest"]
        return ["plains", "forest"]
    if group == "wood_variants":
        families = {
            "acacia": "savanna",
            "jungle": "jungle",
            "dark_oak": "dark_forest",
            "spruce": "taiga",
        }
        return [families[next(name for name in families if task.startswith(name))]]
    if group == "decoration":
        return ["flower_forest"]
    if group == "food":
        return ["plains"]
    return ["plains", "forest"]


def _max_steps(group: str, task: str) -> int:
    if group in {"gold", "diamond", "redstone"}:
        return 36000
    if group == "blocks" and task == "gold_ore":
        return 36000
    if group == "armor" and task.startswith(("diamond_", "golden_")):
        return 36000
    return 12000


@lru_cache(maxsize=None)
def _raw_manifest(path: str) -> Mapping[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _released_tasks(path: str) -> Mapping[str, Mapping[str, Any]]:
    rows = json.loads((Path(path) / "tasks.json").read_text(encoding="utf-8"))
    by_task: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        by_task.setdefault(str(row["task"]), row)
    return by_task


@lru_cache(maxsize=None)
def _public_release_defaults(assets_dir: str) -> Mapping[str, Any]:
    path = Path(assets_dir).parent / "global_configs" / "envs" / "jarvis.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def public_release_task_settings(
    task: Mapping[str, Any], *, assets_dir: str | Path = JARVIS1_ASSETS,
) -> dict[str, Any]:
    """Apply the release's task row on top of its actual default environment."""
    source = str(Path(assets_dir).resolve())
    released = _released_tasks(source)[str(task["task_name"])]
    default = _public_release_defaults(source)
    env = released["env"]
    slots = {
        int(slot): dict(item)
        for inventory in (default["init_inventory"], env["init_inventory"])
        for slot, item in inventory.items()
    }
    inventory: dict[str, int] = {}
    for item in slots.values():
        name = str(item["type"])
        inventory[name] = inventory.get(name, 0) + int(item["quantity"])
    target_count = int(released["task_obj"][str(task["target_item"])])
    return {
        **dict(task),
        "setting_profile": "public_release",
        "initial_inventory_slots": slots,
        "initial_inventory": inventory,
        "biomes": [str(env["biome"])] if env["biome"] else list(default["candidate_preferred_spawn_biome"]),
        "summon_mobs": [
            {"name": str(mob["mob_name"]), "number": int(mob["number"]),
             "range_x": list(mob["range_x"]), "range_z": list(mob["range_z"])}
            for mob in env["mobs"]
        ],
        "target_count": target_count,
        "instruction": f"Obtain {target_count} {task['target_item']}.",
    }


def load_table2_manifest(
    path: str | Path | None = None,
    *,
    assets_dir: str | Path = JARVIS1_ASSETS,
) -> tuple[dict[str, Any], ...]:
    """Expand the 191 paper rows, using release data only for mob settings."""

    raw = _raw_manifest(str(Path(path or TABLE2_MANIFEST_PATH).resolve()))
    released = _released_tasks(str(Path(assets_dir).resolve()))
    tasks = []
    for group in TABLE2_GROUP_ORDER:
        group_data = raw["groups"][group]
        for task, paper_rate, paper_episodes in group_data["tasks"]:
            released_env = released.get(task, {}).get("env", {})
            raw_mobs = released_env.get("mobs", [])
            if not raw_mobs and task in {"chicken", "mutton", "porkchop", "beef"}:
                raw_mobs = released[f"cooked_{task}"]["env"]["mobs"]
            mobs = [
                {
                    "name": str(mob["mob_name"]),
                    "number": int(mob["number"]),
                    "range_x": list(mob["range_x"]),
                    "range_z": list(mob["range_z"]),
                }
                for mob in raw_mobs
            ]
            task_index = len(tasks)
            tasks.append(
                {
                    "task_id": f"{group}/{task}",
                    "task_index": task_index,
                    "group": group,
                    "task_name": task,
                    "target_item": task,
                    "target_count": 1,
                    "instruction": _instruction(group, task),
                    "max_steps": _max_steps(group, task),
                    "initial_inventory": (
                        {}
                        if group in {"wood", "wood_variants"} or task == "iron_axe"
                        else {"iron_axe": 1}
                    ),
                    "biomes": _biomes(group, task),
                    "summon_mobs": mobs,
                    "paper_success_rate": paper_rate,
                    "paper_eval_episodes": paper_episodes,
                    "paper_v3_disclosed": group != "wood_variants",
                    "jarvis1_group_mean": float(group_data["jarvis1_mean"]),
                    "jarvis1_group_std": float(group_data["jarvis1_std"]),
                }
            )
    return tuple(tasks)


@lru_cache(maxsize=None)
def _official_spawns(path: str) -> tuple[dict[str, Any], ...]:
    return tuple(json.loads(Path(path).read_text(encoding="utf-8")))


def official_spawn_cases(
    path: str,
    task_name: str,
    *,
    assets_dir: str | Path = JARVIS1_ASSETS,
) -> list[dict[str, Any]]:
    if "/" in task_name:
        task = next(
            row
            for row in load_table2_manifest(assets_dir=assets_dir)
            if row["task_id"] == task_name
        )
        biomes = set(task["biomes"])
    else:
        biomes = {TASK_BIOMES[str(task_name)]}
    return [
        dict(spawn)
        for spawn in _official_spawns(str(Path(path).resolve()))
        if str(spawn["biome"]).lower() in biomes
    ]


def _table2_task(config: Mapping[str, Any], episode_index: int) -> dict[str, Any]:
    tasks = load_table2_manifest(
        config.get("manifest_file"),
        assets_dir=config.get("assets_dir", JARVIS1_ASSETS),
    )
    if config.get("task_id"):
        return deepcopy(
            next(row for row in tasks if row["task_id"] == config["task_id"])
        )
    return deepcopy(tasks[int(episode_index) % len(tasks)])


def select_case(
    config: Mapping[str, Any],
    *,
    episode_index: int,
    episode_seed: int,
) -> Dict[str, Any]:
    suite = str(config["suite"])
    if suite == TABLE2_SUITE:
        task = _table2_task(config, episode_index)
        public_release = config.get("setting_profile") == "public_release"
        if public_release:
            task = public_release_task_settings(task, assets_dir=config.get("assets_dir", JARVIS1_ASSETS))
        spawn_file = str(Path(config["spawn_file"]).resolve())
        rng = random.Random(f"{task['task_id']}:{int(episode_seed)}")
        biome = rng.choice(task["biomes"])
        spawns = [
            row
            for row in _official_spawns(spawn_file)
            if str(row["biome"]).lower() == biome
        ]
        if spawns and public_release:
            # assembly.env chooses from the biome's seed list (duplicates
            # retained), then stark_tech.entry chooses a matching position.
            world_seed = rng.choice([int(row["seed"]) for row in spawns])
            spawn = rng.choice([row for row in spawns if int(row["seed"]) == world_seed])
        else:
            spawn = rng.choice(spawns) if spawns else None
        case = {
            **task,
            "benchmark": "jarvis1",
            "suite": suite,
            "task_type": task["group"],
            "episode_seed": int(episode_seed),
            "config_seed": int(episode_seed),
            # JARVIS only enters its close-ended path when the requested
            # biome has a released spawn-pool row.  Its open-ended fallback
            # does not pin a seed or forward the task's biome label to the
            # Minecraft engine.
            "close_ended": spawn is not None,
            "spawn_mode": (
                "official_fixed" if spawn is not None else "open_ended_random"
            ),
            "world_seed": int(spawn["seed"]) if spawn else None,
            "preferred_spawn_biome": None,
            "biome": biome,
            "cond_scale": float(config.get("cond_scale", 6.0)),
            "spawn_file": spawn_file,
        }
        if "task_horizon_override" in config:
            case["max_steps"] = int(config["task_horizon_override"])
            case["task_horizon_override"] = int(config["task_horizon_override"])
        if spawn and "player_pos" in spawn:
            case["spawn_position"] = list(spawn["player_pos"])
        return case

    if suite != OFFICIAL_SUITE:
        raise ValueError(f"unsupported JARVIS-1 suite: {suite!r}")
    task_name = str(config["task_name"])
    spawn_file = str(Path(config["spawn_file"]).resolve())
    spawn = random.Random(f"{task_name}:{int(episode_seed)}").choice(
        official_spawn_cases(spawn_file, task_name)
    )
    case = {
        "benchmark": "jarvis1",
        "suite": suite,
        "task_index": 0,
        "task_name": task_name,
        "task_type": task_name,
        "target_item": task_name,
        "instruction": TASK_INSTRUCTIONS[task_name],
        "episode_seed": int(episode_seed),
        "config_seed": int(episode_seed),
        "close_ended": True,
        "spawn_mode": "official_fixed",
        "world_seed": int(spawn["seed"]),
        "preferred_spawn_biome": None,
        "biome": str(spawn["biome"]).lower(),
        "cond_scale": float(config.get("cond_scale", 6.0)),
        "spawn_file": spawn_file,
        "spawn_file_sha256": OFFICIAL_SPAWN_SHA256,
    }
    if "player_pos" in spawn:
        case["spawn_position"] = list(spawn["player_pos"])
    return case


# Legacy seven-task suite used by the earlier Iron-2 pilots.
TASK_INSTRUCTIONS = {
    "oak_log": "Obtain an oak log.",
    "furnace": "Craft a furnace.",
    "stone_pickaxe": "Craft a stone pickaxe.",
    "iron_ore": "Obtain iron ore.",
    "iron_ingot": "Obtain an iron ingot.",
    "bucket": "Craft a bucket.",
    "iron_pickaxe": "Craft an iron pickaxe.",
}
TASK_BIOMES = {
    "oak_log": "oak_forest",
    "furnace": "plains",
    "stone_pickaxe": "plains",
    "iron_ore": "plains",
    "iron_ingot": "plains",
    "bucket": "plains",
    "iron_pickaxe": "plains",
}
OFFICIAL_SUITE = "jarvis_official_random"
OFFICIAL_SPAWN_SHA256 = (
    "127b50cc97b6964d5b46b98639fa5b94832e8fedd1b63eed086b2290931555da"
)
