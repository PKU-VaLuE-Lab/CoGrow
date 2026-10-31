"""JARVIS-style GUI actions exposed as three atomic tree skills."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
from Minecraft.paths import JARVIS_ASSETS as BUNDLED_JARVIS_ASSETS


INVENTORY_SLOTS = {
    **{index: (248 + 18 * index, 247) for index in range(9)},
    **{
        9 + row * 9 + col: (248 + 18 * col, 189 + 18 * row)
        for row in range(3)
        for col in range(9)
    },
}
PLAYER_GRID = {index: (338 + 18 * (index % 2), 123 + 18 * (index // 2)) for index in range(4)}
TABLE_GRID = {index: (270 + 18 * (index % 3), 122 + 18 * (index // 3)) for index in range(9)}
PLAYER_RESULT = (394, 133)
TABLE_RESULT = (364, 140)
FURNACE_INPUT = (295, 125)
FURNACE_FUEL = (295, 152)
FURNACE_RESULT = (356, 139)
GUI_MOVES = (
    (10.0, 66.66666666666667),
    (5.809483127522302, 38.72988751681535),
    (3.2153691330919005, 21.43579422061267),
    (1.6094986352788734, 10.729990901859157),
    (0.6153942662021781, 4.102628441347854),
)
_ACTION_MAPPER: Any = None
_ACTION_TRANSFORMER: Any = None
JARVIS_ASSETS = Path(
    os.environ.get(
        "JARVIS1_ASSETS",
        BUNDLED_JARVIS_ASSETS,
    )
)

RECIPES = {
    "planks": {"grid": 2, "output": 4, "pattern": [(0, "logs")]},
    "crafting_table": {"grid": 2, "output": 1, "pattern": [(0, "planks"), (1, "planks"), (2, "planks"), (3, "planks")]},
    "stick": {"grid": 2, "output": 4, "pattern": [(0, "planks"), (2, "planks")]},
    "sugar": {"grid": 2, "output": 1, "pattern": [(0, "sugar_cane")]},
    "iron_ingot": {"grid": 2, "output": 9, "pattern": [(0, "iron_block")]},
    # The release asset named gold_ingot.json is the smelting recipe.  Keep
    # the equally standard block-unpacking recipe available to the craft
    # skill; _smelting_recipe still reads the release asset directly.
    "gold_ingot": {"grid": 2, "output": 9, "pattern": [(0, "gold_block")]},
    "wooden_pickaxe": {"grid": 3, "output": 1, "pattern": [(0, "planks"), (1, "planks"), (2, "planks"), (4, "stick"), (7, "stick")]},
    "furnace": {"grid": 3, "output": 1, "pattern": [(0, "stone"), (1, "stone"), (2, "stone"), (3, "stone"), (5, "stone"), (6, "stone"), (7, "stone"), (8, "stone")]},
    "stone_pickaxe": {"grid": 3, "output": 1, "pattern": [(0, "stone"), (1, "stone"), (2, "stone"), (4, "stick"), (7, "stick")]},
    "iron_pickaxe": {"grid": 3, "output": 1, "pattern": [(0, "iron_ingot"), (1, "iron_ingot"), (2, "iron_ingot"), (4, "stick"), (7, "stick")]},
    "bucket": {"grid": 3, "output": 1, "pattern": [(0, "iron_ingot"), (2, "iron_ingot"), (4, "iron_ingot")]},
    # The release memory names the old recipe tags rather than one concrete
    # flower.  Every member below is a valid one-slot recipe for that dye.
    "yellow_dye": {"grid": 2, "output": 1, "pattern": [(0, "#yellow_flower")]},
    "red_dye": {"grid": 2, "output": 1, "pattern": [(0, "#red_flower")]},
    "light_gray_dye": {"grid": 2, "output": 1, "pattern": [(0, "#light_gray_flower")]},
    "pink_dye": {"grid": 2, "output": 1, "pattern": [(0, "#pink_flower")]},
    "orange_dye": {"grid": 2, "output": 1, "pattern": [(0, "#orange_flower")]},
    "white_dye": {"grid": 2, "output": 1, "pattern": [(0, "#white_flower")]},
}


def _name(value: Any) -> str:
    return str(value or "").replace("minecraft:", "").lower()


def _inventory(info: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    raw = info.get("inventory") or {}
    return {int(slot): dict(item) for slot, item in raw.items()}


def _matches(item: Mapping[str, Any], material: str) -> bool:
    name = _name(item.get("type") or item.get("item") or item.get("name"))
    if material.startswith("#"):
        return name in _tag_items().get(material[1:], ())
    if material == "logs":
        return name.endswith(("_log", "_wood", "_stem", "_hyphae"))
    if material == "planks":
        return name.endswith("_planks")
    if material == "stone":
        return name in {"cobblestone", "blackstone", "cobbled_deepslate"}
    return name == material


@lru_cache(maxsize=1)
def _tag_items() -> dict[str, tuple[str, ...]]:
    raw = json.loads((JARVIS_ASSETS / "tag_items.json").read_text())
    return {
        _name(tag): tuple(_name(item) for item in items)
        for tag, items in raw.items()
    }


def _ingredient(entry: Mapping[str, Any]) -> str:
    if entry.get("item"):
        return _name(entry["item"])
    return "#" + _name(entry["tag"])


@lru_cache(maxsize=None)
def _recipe(item_name: str) -> dict[str, Any]:
    item_name = _name(item_name)
    if item_name in RECIPES:
        return RECIPES[item_name]
    raw = json.loads((JARVIS_ASSETS / "recipes" / f"{item_name}.json").read_text())
    recipe_type = str(raw["type"])
    if recipe_type == "minecraft:crafting_shaped":
        pattern = list(raw["pattern"])
        grid = 2 if len(pattern) <= 2 and max(map(len, pattern)) <= 2 else 3
        placements = [
            (row * grid + column, _ingredient(raw["key"][symbol]))
            for row, line in enumerate(pattern)
            for column, symbol in enumerate(line)
            if symbol != " "
        ]
    elif recipe_type == "minecraft:crafting_shapeless":
        ingredients = list(raw["ingredients"])
        grid = 2 if len(ingredients) <= 4 else 3
        placements = [
            (index, _ingredient(ingredient))
            for index, ingredient in enumerate(ingredients)
        ]
    else:
        raise ValueError(f"{item_name} is not a crafting recipe")
    result = raw["result"]
    return {
        "grid": grid,
        "output": int(result.get("count", 1)),
        "pattern": placements,
    }


@lru_cache(maxsize=None)
def _smelting_recipe(item_name: str) -> dict[str, Any]:
    item_name = _name(item_name)
    raw = json.loads((JARVIS_ASSETS / "recipes" / f"{item_name}.json").read_text())
    if str(raw["type"]) not in {
        "minecraft:smelting",
        "minecraft:smoking",
        "minecraft:blasting",
    }:
        raise ValueError(f"{item_name} is not a smelting recipe")
    result = raw["result"]
    output = _name(result.get("item") if isinstance(result, Mapping) else result)
    return {
        "ingredient": _ingredient(raw["ingredient"]),
        "output": output,
        "cookingtime": int(raw.get("cookingtime", 200)),
    }


def _slot(info: Mapping[str, Any], material: str) -> int:
    return next(slot for slot, item in _inventory(info).items() if _matches(item, material))


def _slots(info: Mapping[str, Any], material: str) -> list[int]:
    return [slot for slot, item in _inventory(info).items() if _matches(item, material)]


def _material_count(info: Mapping[str, Any], material: str) -> int:
    return sum(
        int(item.get("quantity", item.get("count", 0)) or 0)
        for item in _inventory(info).values()
        if _matches(item, material)
    )


def _can_craft(info: Mapping[str, Any], item_name: str, count: int) -> bool:
    recipe = _recipe(item_name)
    iterations = math.ceil(int(count) / int(recipe["output"]))
    required = Counter(material for _, material in recipe["pattern"])
    if int(recipe["grid"]) == 3 and not _slots(info, "crafting_table"):
        return False
    return all(
        _material_count(info, material) >= amount * iterations
        for material, amount in required.items()
    )


def missing_materials(skill: str, item: str, count: int, info: Mapping[str, Any]) -> dict[str, int]:
    """Report actionable GUI prerequisites before spending frames on an impossible action."""
    if skill == "equip":
        required = {item: 1}
    elif skill == "craft":
        recipe = _recipe(item)
        iterations = math.ceil(count / int(recipe["output"]))
        required = {name: number * iterations for name, number in Counter(
            material for _, material in recipe["pattern"]).items()}
        if recipe["grid"] == 3:
            required["crafting_table"] = 1
    elif skill == "smelt":
        recipe = _smelting_recipe(item)
        fuel, fuel_count = _smelting_fuel(info, count)
        required = {recipe["ingredient"]: count, fuel: fuel_count, "furnace": 1}
    else:
        return {}
    return {name: number - _material_count(info, name) for name, number in required.items()
            if _material_count(info, name) < number}


def _empty_or_stack(info: Mapping[str, Any], item_name: str) -> int:
    inventory = _inventory(info)
    stacked = next((slot for slot, item in inventory.items() if _matches(item, item_name)), None)
    if stacked is not None:
        return stacked
    return next(slot for slot, item in inventory.items() if _name(item.get("type")) in {"", "none", "air"})


def _push(queue: list[dict[str, Any]], button: str = "", camera: Sequence[float] = (0.0, 0.0), count: int = 1) -> None:
    for _ in range(count):
        queue.append({"button": button, "camera": [float(camera[0]), float(camera[1])]})


def _pulse(queue: list[dict[str, Any]], button: str) -> None:
    _push(queue, button)
    _push(queue, count=2)


def _move(queue: list[dict[str, Any]], cursor: list[float], target: Sequence[float]) -> None:
    for axis in (0, 1):
        delta = float(target[axis]) - cursor[axis]
        direction = 1 if delta >= 0 else -1
        remaining = abs(delta)
        counts = []
        for move_index, (_, pixels) in enumerate(GUI_MOVES):
            count = (
                int(round(remaining / pixels))
                if move_index == len(GUI_MOVES) - 1
                else int(remaining // pixels)
            )
            counts.append(count)
            remaining -= count * pixels
        distance = sum(count * pixels for count, (_, pixels) in zip(counts, GUI_MOVES))
        for count, (degrees, _) in zip(counts, GUI_MOVES):
            for _ in range(count):
                amount = direction * degrees
                _push(queue, camera=(amount, 0.0) if axis == 1 else (0.0, amount))
        cursor[axis] += direction * distance


def _click(queue: list[dict[str, Any]], cursor: list[float], target: Sequence[float], button: str = "attack", count: int = 1) -> None:
    _move(queue, cursor, target)
    _push(queue)
    for _ in range(count):
        _pulse(queue, button)


def _open_inventory(queue: list[dict[str, Any]]) -> list[float]:
    _pulse(queue, "inventory")
    _push(queue, count=3)
    return _home_cursor(queue)


def _home_cursor(queue: list[dict[str, Any]]) -> list[float]:
    _push(queue, camera=(-10.0, -10.0), count=9)
    return [0.0, 0.0]


def _close_gui(queue: list[dict[str, Any]]) -> None:
    _pulse(queue, "inventory")
    _push(queue, count=3)


def _select_hotbar(queue: list[dict[str, Any]], slot: int) -> None:
    _pulse(queue, "hotbar.2" if slot == 0 else "hotbar.1")
    _pulse(queue, f"hotbar.{slot + 1}")


def _equip(queue: list[dict[str, Any]], info: Mapping[str, Any], item_name: str) -> int:
    source = _slot(info, item_name)
    return _equip_slot(queue, info, source)


def _equip_slot(queue: list[dict[str, Any]], info: Mapping[str, Any], source: int) -> int:
    if source < 9:
        _select_hotbar(queue, source)
        return source
    inventory = _inventory(info)
    target = next((slot for slot in range(9) if _name(inventory.get(slot, {}).get("type")) in {"", "none", "air"}), 0)
    cursor = _open_inventory(queue)
    _click(queue, cursor, INVENTORY_SLOTS[source])
    _click(queue, cursor, INVENTORY_SLOTS[target])
    if _name(inventory.get(target, {}).get("type")) not in {"", "none", "air"}:
        _click(queue, cursor, INVENTORY_SLOTS[source])
    _close_gui(queue)
    _select_hotbar(queue, target)
    return target


def _station_tool(info: Mapping[str, Any], station: str) -> str:
    candidates = (
        ("iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
        if station == "furnace"
        else ("iron_axe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
    )
    return next(
        (item for item in candidates if any(_matches(entry, item) for entry in _inventory(info).values())),
        "",
    )


def _place_station(queue: list[dict[str, Any]], info: Mapping[str, Any], station: str) -> str:
    recovery_tool = _station_tool(info, station)
    if recovery_tool:
        _equip(queue, info, recovery_tool)
    _push(queue, camera=(-10.0, 0.0), count=18)
    if recovery_tool:
        _push(queue, camera=(10.0, 0.0), count=2)
        for _ in range(4):
            _push(queue, camera=(0.0, 10.0), count=9)
            _push(queue, "attack", count=20)
    else:
        _push(queue, "attack", count=80)
    queue.append({"equip_item": station})
    _push(queue, camera=(10.0, 0.0), count=18)
    queue.append({"clear_placement_crop": True})
    _pulse(queue, "jump")
    # Farmland is 1/16 block lower: wait until the player's feet clear
    # the full-height station before the first placement click.
    _push(queue, count=2)
    _pulse(queue, "use")
    _push(queue, count=3)
    _pulse(queue, "use")
    _push(queue, count=4)
    queue.append({"button": "", "camera": [0.0, 0.0], "require_station_gui": True})
    return recovery_tool


def _recover_station(queue: list[dict[str, Any]], info: Mapping[str, Any]) -> None:
    if info.get("is_gui_open"):
        _close_gui(queue)
    pitch = float(info.get("pitch", 90.0))
    _push(queue, camera=(10.0, 0.0), count=max(0, math.ceil((90.0 - pitch) / 10.0)))
    _push(queue, "attack", count=80)
    _push(queue, "forward", count=4)
    _push(queue, count=8)


def _craft_queue(info: Mapping[str, Any], item_name: str, count: int) -> list[dict[str, Any]]:
    recipe = _recipe(item_name)
    queue: list[dict[str, Any]] = []
    if int(recipe["grid"]) == 3:
        recovery_tool = _place_station(queue, info, "crafting_table")
        queue.append({"station_recipe": "craft", "item": item_name,
                      "count": count, "recovery_tool": recovery_tool})
        return queue
    return _craft_items_queue(info, item_name, count)


def _craft_items_queue(info: Mapping[str, Any], item_name: str, count: int,
                       recovery_tool: str = "") -> list[dict[str, Any]]:
    recipe = _recipe(item_name)
    queue: list[dict[str, Any]] = []
    if int(recipe["grid"]) == 3:
        grid = {slot: (position[0], position[1] + 6) for slot, position in TABLE_GRID.items()}
        result = TABLE_RESULT
        cursor = _home_cursor(queue)
    else:
        cursor = _open_inventory(queue)
        grid, result = PLAYER_GRID, PLAYER_RESULT
    iterations = math.ceil(int(count) / int(recipe["output"]))
    if item_name == "planks":
        inventory = _inventory(info)
        destinations = [
            slot
            for slot, item in inventory.items()
            if _name(item.get("type")) in {"", "none", "air"}
        ]
        remaining = iterations
        for source, destination in zip(_slots(info, "logs"), destinations):
            available = int(inventory[source].get("quantity", inventory[source].get("count", 0)) or 0)
            recipes = min(available, remaining)
            if recipes <= 0:
                continue
            _click(queue, cursor, INVENTORY_SLOTS[source])
            _click(queue, cursor, grid[0], "use", recipes)
            _click(queue, cursor, INVENTORY_SLOTS[source])
            _click(queue, cursor, result, "use", recipes * 2)
            destination_pos = INVENTORY_SLOTS[destination]
            _click(queue, cursor, (destination_pos[0] + 6, destination_pos[1] + 6))
            remaining -= recipes
            if remaining == 0:
                break
        _close_gui(queue)
        return queue
    positions: dict[str, list[int]] = {}
    for resource_index, material in recipe["pattern"]:
        positions.setdefault(str(material), []).append(int(resource_index))
    for material, resource_indices in positions.items():
        placements = [resource_index for resource_index in resource_indices for _ in range(iterations)]
        placement_index = 0
        inventory = _inventory(info)
        for source in _slots(info, material):
            available = int(inventory[source].get("quantity", inventory[source].get("count", 0)) or 0)
            if available <= 0:
                continue
            _click(queue, cursor, INVENTORY_SLOTS[source])
            to_place = min(available, len(placements) - placement_index)
            while to_place > 0:
                resource_index = placements[placement_index]
                run = 1
                while run < to_place and placements[placement_index + run] == resource_index:
                    run += 1
                _click(queue, cursor, grid[resource_index], "use", run)
                placement_index += run
                to_place -= run
            _click(queue, cursor, INVENTORY_SLOTS[source])
            if placement_index == len(placements):
                break
    destination = _empty_or_stack(info, item_name)
    _click(queue, cursor, result, "use", iterations * 2)
    destination_pos = INVENTORY_SLOTS[destination]
    _click(queue, cursor, (destination_pos[0] + 6, destination_pos[1] + 6))
    _close_gui(queue)
    if int(recipe["grid"]) == 3:
        if item_name.endswith("_pickaxe"):
            queue.append({"equip_slot": destination})
        elif recovery_tool:
            queue.append({"equip_item": recovery_tool})
    return queue


def _smelting_fuel(info: Mapping[str, Any], count: int) -> tuple[str, int]:
    if _material_count(info, "#coals"):
        return "#coals", math.ceil(int(count) / 8)
    if _material_count(info, "#planks"):
        return "#planks", math.ceil(int(count) / 1.5)
    return "#logs", math.ceil(int(count) / 1.5)


def _can_smelt(info: Mapping[str, Any], item_name: str, count: int) -> bool:
    recipe = _smelting_recipe(item_name)
    fuel, fuel_count = _smelting_fuel(info, count)
    return (
        bool(_slots(info, "furnace"))
        and _material_count(info, recipe["ingredient"]) >= int(count)
        and _material_count(info, fuel) >= fuel_count
    )


def _smelt_queue(info: Mapping[str, Any], item_name: str, count: int) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    recovery_tool = _place_station(queue, info, "furnace")
    queue.append({"station_recipe": "smelt", "item": item_name,
                  "count": count, "recovery_tool": recovery_tool})
    return queue


def _smelt_items_queue(info: Mapping[str, Any], item_name: str, count: int,
                       recovery_tool: str) -> list[dict[str, Any]]:
    recipe = _smelting_recipe(item_name)
    queue: list[dict[str, Any]] = []
    cursor = _home_cursor(queue)
    ore_slot = _slot(info, recipe["ingredient"])
    fuel, fuel_count = _smelting_fuel(info, count)
    fuel_slot = _slot(info, fuel)
    _click(queue, cursor, INVENTORY_SLOTS[ore_slot])
    _click(queue, cursor, (FURNACE_INPUT[0] - 6, FURNACE_INPUT[1] + 6), "use", int(count))
    _click(queue, cursor, INVENTORY_SLOTS[ore_slot])
    _click(queue, cursor, INVENTORY_SLOTS[fuel_slot])
    _click(queue, cursor, (FURNACE_FUEL[0], FURNACE_FUEL[1] + 6), "use", fuel_count)
    _click(queue, cursor, INVENTORY_SLOTS[fuel_slot])
    _push(queue, count=int(recipe["cookingtime"]) * int(count) + 30)
    destination = _empty_or_stack(info, str(recipe["output"]))
    _click(queue, cursor, (FURNACE_RESULT[0], FURNACE_RESULT[1] + 6), "use", int(count))
    destination_pos = INVENTORY_SLOTS[destination]
    _click(queue, cursor, (destination_pos[0] + 6, destination_pos[1] + 6))
    _close_gui(queue)
    if recovery_tool:
        queue.append({"equip_item": recovery_tool})
    return queue


def _encode(raw: Mapping[str, Any]) -> Dict[str, int]:
    global _ACTION_MAPPER, _ACTION_TRANSFORMER
    from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping
    from minestudio.utils.vpt_lib.actions import ActionTransformer, Buttons

    if _ACTION_MAPPER is None:
        _ACTION_MAPPER = CameraHierarchicalMapping(n_camera_bins=11)
        _ACTION_TRANSFORMER = ActionTransformer(
            camera_quantization_scheme="mu_law",
            camera_mu=10.0,
        )
    buttons = np.zeros((1, len(Buttons.ALL)), dtype=np.int64)
    if raw["button"]:
        buttons[0, Buttons.ALL.index(str(raw["button"]))] = 1
    factored = _ACTION_TRANSFORMER.env2policy(
        {**{name: buttons[:, index] for index, name in enumerate(Buttons.ALL)}, "camera": np.asarray([raw["camera"]], dtype=np.float32)}
    )
    action = _ACTION_MAPPER.from_factored(factored)
    return {"buttons": int(action["buttons"][0, 0]), "camera": int(action["camera"][0, 0])}


def skill_action(
    skill: str,
    arguments: Mapping[str, Any],
    phase: str,
    context: Any,
) -> tuple[Dict[str, int], Dict[str, Any]]:
    memory = dict(context.memory)
    state = dict(memory.get("minestudio_gui_skills") or {})
    phase_state = dict(state.get(phase) or {})
    if phase_state.get("done"):
        # JARVIS retries a scripted subgoal when one GUI attempt finishes
        # without producing the monitored target.
        phase_state = {}
    queue = list(phase_state.get("queue") or [])
    if skill == "inspect_chest":
        # The pilot places a single chest in reach, under the initial crosshair.
        # No scenario flag or world command is used to decide whether it exists.
        if not phase_state:
            if context.env_info.get("is_gui_open"):
                _close_gui(queue)
            target = _name((context.env_info.get("raycast_block") or {}).get("name"))
            # Do not strip logs or till grass while checking for a chest.
            # Keep the same probe duration; absent ray data still permits probing.
            _pulse(queue, "use" if target in {"", "chest", "trapped_chest"} else "")
            _push(queue, count=3)
            phase_state = {"stage": "open"}
        elif not queue and phase_state["stage"] == "open":
            if context.env_info.get("is_gui_open"):
                cursor = _home_cursor(queue)
                _click(queue, cursor, (248, 123))  # First slot of a single chest.
                target = _empty_or_stack(context.env_info, str(arguments["item"]))
                _click(queue, cursor, INVENTORY_SLOTS[target])
                _close_gui(queue)
                phase_state["inspection"] = "container_opened"
            else:
                phase_state["inspection"] = "no_container_opened"
            phase_state["stage"] = "finish"
        raw = queue.pop(0) if queue else {"button": "", "camera": [0.0, 0.0]}
        state[phase] = {**phase_state, "queue": queue,
                        "done": phase_state["stage"] == "finish" and not queue}
        memory["minestudio_gui_skills"] = state
        return _encode(raw), memory
    station = phase_state.get("station")
    if (station and phase_state.get("recovery_attempts")
            and _material_count(context.env_info, station) >= phase_state["station_count"]):
        # Recovery has already closed the GUI. Once the station is picked up,
        # further downward attacks only dig the floor below the player.
        queue = []
        phase_state["queue"] = []
    if phase_state and not queue and station:
        if _material_count(context.env_info, station) >= phase_state["station_count"]:
            phase_state["done"] = True
            state[phase] = phase_state
            memory["minestudio_gui_skills"] = state
            return _encode({"button": "", "camera": [0.0, 0.0]}), memory
        attempts = phase_state.get("recovery_attempts", 0)
        if attempts >= 4:
            phase_state["error"] = {"reason": "station_not_recovered", "missing": {station: 1}}
            state[phase] = phase_state
            memory["minestudio_gui_skills"] = state
            return _encode({"button": "", "camera": [0.0, 0.0]}), memory
        _recover_station(queue, context.env_info)
        phase_state["recovery_attempts"] = attempts + 1
    if not phase_state:
        if skill == "equip":
            item_name = str(arguments["item"])
            if not _slots(context.env_info, item_name):
                return _encode({"button": "", "camera": [0.0, 0.0]}), memory
            queue = []
            # Equip is also entered after a STEVE timeout with a station GUI open.
            # Both hotbar selection and the inventory-transfer path start in-world.
            if context.env_info.get("is_gui_open"):
                _close_gui(queue)
            _equip(queue, context.env_info, item_name)
        elif skill == "attack_collect":
            queue = []
            _push(queue, "attack", count=int(arguments["attack_steps"]))
            _push(queue, "forward", count=int(arguments["collect_steps"]))
        elif skill == "craft":
            item_name = str(arguments["item"])
            count = int(arguments.get("count", 1))
            if not _can_craft(context.env_info, item_name, count):
                return _encode({"button": "", "camera": [0.0, 0.0]}), memory
            queue = _craft_queue(context.env_info, item_name, count)
            if _recipe(item_name)["grid"] == 3:
                station = "crafting_table"
        elif skill == "smelt":
            item_name = str(arguments["item"])
            count = int(arguments.get("count", 1))
            if not _can_smelt(context.env_info, item_name, count):
                return _encode({"button": "", "camera": [0.0, 0.0]}), memory
            queue = _smelt_queue(context.env_info, item_name, count)
            station = "furnace"
        else:
            raise ValueError(f"unknown MineStudio GUI skill: {skill}")
        if station:
            phase_state.update(station=station, station_count=_material_count(context.env_info, station))
    if queue and queue[0].get("clear_placement_crop"):
        queue.pop(0)
        # A standing crop intercepts placement; do not dig the supporting floor.
        if _name((context.env_info.get("raycast_block") or {}).get("name")) == "wheat":
            clearing: list[dict[str, Any]] = []
            _pulse(clearing, "attack")
            queue = clearing + queue
    if queue and queue[0].get("require_station_gui"):
        if context.env_info.get("is_gui_open"):
            queue.pop(0)
        elif phase_state.get("open_attempts", 0) < 3:
            # A missed/early use must not turn inventory clicks into world
            # attacks and camera movements. Re-open before executing them.
            opening: list[dict[str, Any]] = []
            _pulse(opening, "use")
            _push(opening, count=4)
            queue = opening + queue
            phase_state["open_attempts"] = phase_state.get("open_attempts", 0) + 1
        else:
            phase_state["error"] = {"reason": "station_not_opened", "missing":
                                   {station: 1} if not _material_count(context.env_info, station) else {}}
            queue = []
    # Resolve slots only after earlier queued actions have actually run.
    if queue and ("equip_item" in queue[0] or "equip_slot" in queue[0]):
        instruction = queue.pop(0)
        equipping: list[dict[str, Any]] = []
        source = (_slot(context.env_info, instruction["equip_item"])
                  if "equip_item" in instruction else instruction["equip_slot"])
        _equip_slot(equipping, context.env_info, source)
        queue = equipping + queue
    if queue and queue[0].get("station_recipe"):
        instruction = queue.pop(0)
        build = _craft_items_queue if instruction["station_recipe"] == "craft" else _smelt_items_queue
        queue = build(context.env_info, instruction["item"], instruction["count"],
                      instruction["recovery_tool"]) + queue
    raw = queue.pop(0) if queue else {"button": "", "camera": [0.0, 0.0]}
    state[phase] = {**phase_state, "queue": queue, "done": not queue and not station}
    memory["minestudio_gui_skills"] = state
    return _encode(raw), memory
