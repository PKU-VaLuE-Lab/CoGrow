"""Observable inventory, geometry and success predicates for Minecraft trees.
"""

from __future__ import annotations

import fnmatch
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


from .util import clean_name, distance, angle_error, float_or_none


TOOL_TIERS = {"wood": 1, "stone": 2, "iron": 3, "diamond": 4, "netherite": 5}


def _name_matches(name: Any, patterns: Sequence[str]) -> bool:
    clean = clean_name(name)
    for pattern in patterns:
        candidate = clean_name(pattern)
        if fnmatch.fnmatch(clean, candidate):
            return True
    return False


def _inventory_entries(inventory: Any) -> Iterable[Tuple[str, int]]:
    if isinstance(inventory, Mapping):
        values = inventory.items()
    elif isinstance(inventory, list):
        values = (("", value) for value in inventory)
    else:
        return
    for key, value in values:
        if isinstance(value, Mapping):
            name = value.get("type") or value.get("item") or value.get("name") or key
            raw_count = value.get("count") or value.get("quantity")
            count = int(raw_count) if raw_count is not None else (0 if clean_name(name) in {"", "air", "none"} else 1)
        else:
            name = key
            count = int(value) if isinstance(value, (int, float)) else (1 if value else 0)
        yield clean_name(name), max(0, int(count))


def inventory_count(info: Mapping[str, Any], patterns: Sequence[str]) -> int:
    return sum(count for name, count in _inventory_entries(info.get("inventory")) if _name_matches(name, patterns))


def stat_count(info: Mapping[str, Any], event: str, patterns: Sequence[str]) -> int:
    stats = info.get("stats") if isinstance(info.get("stats"), Mapping) else {}
    prefix = f"{event}:"
    total = 0
    for key, value in stats.items():
        if not isinstance(key, str) or not key.startswith(prefix) or not _name_matches(key[len(prefix) :], patterns):
            continue
        if isinstance(value, (int, float)):
            total += int(value)
    return total


def _position(info: Mapping[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    raw = None
    for key in ("location_stats", "locationStats", "position", "pos", "player_pos"):
        if isinstance(info.get(key), Mapping):
            raw = info[key]
            break
    raw = raw or info

    def value(*keys: str) -> Optional[float]:
        for key in keys:
            parsed = float_or_none(raw.get(key))
            if parsed is not None:
                return parsed
        return None

    return value("x", "xpos"), value("y", "ypos"), value("z", "zpos")


def nearest_mob_distance(info: Mapping[str, Any], name: str) -> Optional[float]:
    player_x, _player_y, player_z = _position(info)
    if player_x is None or player_z is None:
        return None
    mobs = info.get("mobs") or []
    if isinstance(mobs, Mapping):
        mobs = mobs.get("mobs") or []
    distances = []
    for mob in mobs:
        if not isinstance(mob, Mapping):
            continue
        mob_name = clean_name(mob.get("name", mob.get("type"))).removesuffix("entity")
        if not _name_matches(mob_name, [name]):
            continue
        position = mob.get("position") if isinstance(mob.get("position"), Mapping) else mob
        x = float_or_none(position.get("x", position.get("xpos")))
        z = float_or_none(position.get("z", position.get("zpos")))
        if x is not None and z is not None:
            if mob.get("source") == "summon_position_before_fall":
                x -= player_x
                z -= player_z
            distances.append(math.hypot(x, z))
    return min(distances) if distances else None


def _block_records(
    info: Mapping[str, Any],
    *,
    raycast_only: bool = False,
    include_local: bool = False,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    raycast = info.get("raycast_block")
    if isinstance(raycast, Mapping):
        records.append({**dict(raycast), "_source": "raycast_block", "_raycast": True})
    if raycast_only:
        return records
    keys = ["visible_target_block", "target_block", "local_target_block",
            "visible_world_blocks", "visible_voxel_records"]
    if include_local:
        keys.extend(("local_world_blocks", "observed_local_world_blocks"))
    for key in keys:
        value = info.get(key)
        candidates = value if isinstance(value, list) else [value]
        for record in candidates:
            if isinstance(record, Mapping):
                records.append({**dict(record), "_source": key, "_raycast": False})
    return records


def nearest_target(
    info: Mapping[str, Any],
    patterns: Sequence[str],
    *,
    raycast_only: bool = False,
    include_local: bool = False,
) -> Optional[Dict[str, Any]]:
    records = [
        record
        for record in _block_records(
            info, raycast_only=raycast_only, include_local=include_local
        )
        if _name_matches(next((
            clean_name(record[key])
            for key in ("name", "nearest_name", "nearest_block", "block_name", "block", "type")
            if record.get(key)
        ), ""), patterns)
    ]
    if not records:
        return None
    records.sort(key=lambda item: distance(item) if distance(item) is not None else float("inf"))
    return records[0]


def tool_tier(info: Mapping[str, Any], tool: str = "pickaxe") -> int:
    best = 0
    for name, rank in TOOL_TIERS.items():
        patterns = [f"{name}_{tool}"]
        if name == "wood":
            patterns.append(f"wooden_{tool}")
        if inventory_count(info, patterns) > 0:
            best = max(best, rank)
    return best


def _condition_patterns(condition: Mapping[str, Any], key: str) -> List[str]:
    raw = condition.get(key) or condition.get("items") or condition.get("blocks") or []
    return [str(item) for item in raw] if isinstance(raw, list) else []


def condition_satisfied(
    condition: Mapping[str, Any] | None,
    prev_info: Mapping[str, Any],
    info: Mapping[str, Any],
    state: Mapping[str, Any] | None = None,
) -> bool:
    kind = str(condition["type"])
    state = {} if state is None else state
    if kind == "always":
        return True
    if kind == "task_reward_positive":
        return bool(info.get("benchmark_success", False))
    if kind == "gui_closed":
        return not bool(info.get("isGuiOpen", info.get("is_gui_open", False)))
    if kind == "mainhand_item_matches":
        equipped = info.get("equipped_items") if isinstance(info.get("equipped_items"), Mapping) else {}
        mainhand = equipped.get("mainhand") if isinstance(equipped.get("mainhand"), Mapping) else {}
        return _name_matches(mainhand.get("type"), _condition_patterns(condition, "items"))
    if kind == "mob_in_range":
        nearest = nearest_mob_distance(info, str(condition["mob"]))
        return nearest is not None and nearest <= float(condition["max_distance"])
    if kind in {"all", "any"}:
        children = condition["conditions"]
        values = [
            condition_satisfied(child, prev_info, info, state)
            for child in children
        ]
        return all(values) if kind == "all" else any(values)
    if kind == "not":
        return not condition_satisfied(
            condition["condition"],
            prev_info,
            info,
            state,
        )
    if kind in {"inventory_count_at_least", "inventory_count_increased"}:
        patterns = _condition_patterns(condition, "items")
        current = inventory_count(info, patterns)
        threshold = int(
            condition[
                "count"
                if kind == "inventory_count_at_least"
                else "amount"
            ]
        )
        if kind == "inventory_count_at_least":
            return current >= threshold
        return current - inventory_count(prev_info, patterns) >= threshold
    if kind in {"stat_count_at_least", "stat_count_increased"}:
        patterns = _condition_patterns(condition, "items")
        event = str(condition["event"])
        current = stat_count(info, event, patterns)
        threshold = int(
            condition[
                "count" if kind == "stat_count_at_least" else "amount"
            ]
        )
        if kind == "stat_count_at_least":
            return current >= threshold
        return current - stat_count(prev_info, event, patterns) >= threshold
    if kind == "tool_tier_at_least":
        return tool_tier(info, str(condition["tool"])) >= TOOL_TIERS[
            str(condition["tier"])
        ]
    if kind in {"block_visible", "block_in_range", "raycast_block", "target_aligned"}:
        patterns = _condition_patterns(condition, "blocks")
        raycast_only = kind == "raycast_block"
        target = nearest_target(
            info,
            patterns,
            raycast_only=raycast_only,
            include_local=kind == "block_in_range",
        )
        if target is None:
            return False
        target_distance = distance(target)
        if kind in {"block_in_range", "raycast_block", "target_aligned"}:
            if target_distance is None or target_distance > float(
                condition["max_distance"]
            ):
                return False
        if kind == "target_aligned":
            if bool(target.get("_raycast")):
                return True
            error = angle_error(target)
            return error is not None and error <= float(
                condition["max_angle"]
            )
        return True
    if kind in {"position_y_at_most", "position_y_at_least"}:
        _x, y, _z = _position(info)
        if y is None:
            return False
        threshold = float(condition["y"])
        return y <= threshold if kind == "position_y_at_most" else y >= threshold
    if kind == "phase_steps_at_least":
        return int(state["phase_step"]) >= int(condition["steps"])
    return {}[kind]
