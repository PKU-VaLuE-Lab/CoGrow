"""Runtime-safe dynamic phase curriculum primitives.

The curriculum is data, not executable Python.  Codex may compose arbitrary
phase sequences from the condition and shaping primitives implemented here.
"""

from __future__ import annotations

import fnmatch
import json
import math
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .util import TaskFamilySpec, TaskPlan, TaskSpec, action_has_attack, action_has_forward, clean_name, distance, angle_error, float_or_none


DYNAMIC_PHASE_TASK = "dynamic_phase"
DYNAMIC_PHASE_ADAPTER = "dynamic_phase_v2"
TASK_FILE_NAMES = (DYNAMIC_PHASE_TASK,)

CONDITION_TYPES = {
    "always",
    "all",
    "any",
    "not",
    "inventory_count_at_least",
    "inventory_count_increased",
    "stat_count_at_least",
    "stat_count_increased",
    "tool_tier_at_least",
    "block_visible",
    "block_in_range",
    "raycast_block",
    "target_aligned",
    "position_y_at_most",
    "position_y_at_least",
    "phase_steps_at_least",
    "task_reward_positive",
    "mainhand_item_matches",
    "gui_closed",
    "mob_in_range",
}

SHAPING_SIGNAL_TYPES = {
    "condition_progress",
    "inventory_increase",
    "target_visible",
    "distance_progress",
    "mob_distance_progress",
    "angle_progress",
    "raycast_target",
    "depth_progress",
    "movement",
    "attack_target",
}

TOOL_TIERS = {"wood": 1, "stone": 2, "iron": 3, "diamond": 4, "netherite": 5}
@dataclass(frozen=True)
class DynamicReward:
    reward: float
    done: bool
    success: bool
    failure_reason: Optional[str]
    details: Dict[str, Any]


def dynamic_task_plan(curriculum: Mapping[str, Any], task_name: str = DYNAMIC_PHASE_TASK) -> TaskPlan:
    phases = tuple(str(item["name"]) for item in curriculum["phases"])
    variants = tuple(
        TaskSpec(
            task_id=f"{task_name}/{phase['name']}",
            goal=str(curriculum["final_goal"]["description"]),
            phase=str(phase["name"]),
            parent_task_id=task_name,
            train_head=str(phase["name"]),
            description=str(phase["description"]),
            length=int(phase["timeout_steps"]),
            entry="",
            success=json.dumps(phase["success_condition"], sort_keys=True),
            reward=(json.dumps(phase["reward"], sort_keys=True),),
        )
        for phase in curriculum["phases"]
    )
    family = TaskFamilySpec(
        task_id=str(task_name),
        goal=str(curriculum["final_goal"]["description"]),
        variants=variants,
        description="Curriculum-defined dynamic phase task.",
    )
    return TaskPlan(task_name=str(task_name), family=family, phases=phases)


def phase_timeout(phase: str, runtime_config: Mapping[str, Any]) -> int:
    return int(runtime_config[str(phase)]["timeout_steps"])


def phase_state(
    phase: str,
    info: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
    step: int,
    runtime_config: Mapping[str, Any],
) -> Dict[str, Any]:
    previous = previous or {}
    config = runtime_config[str(phase)]
    condition = config["success_condition"]
    patterns = _condition_patterns(condition, "items") or _condition_patterns(condition, "blocks")
    target_visible = bool(patterns and nearest_target(info, patterns) is not None)
    return {
        "phase": str(phase),
        "phase_step": int(step),
        "target_lost_steps": 0 if target_visible else int(previous.get("target_lost_steps", 0)) + 1,
        **{
            key: float(previous[key])
            for key in ("shaping_initial_progress", "shaping_best_progress")
            if previous.get(key) is not None
        },
        # Terminal action-credit tasks accumulate their per-frame hits in the
        # phase state, while intentionally emitting no intermediate reward.
        **{
            "terminal_action_hits": int(previous["terminal_action_hits"])
            for _key in ("terminal_action_hits",)
            if previous.get("terminal_action_hits") is not None
        },
    }


def curriculum_runtime_config(spec: Mapping[str, Any]) -> Dict[str, Any]:
    phases = spec["phases"]
    config: Dict[str, Any] = {
        "__curriculum_id__": str(spec["curriculum_id"]),
        "__adapter__": str(spec["adapter"]["name"]),
        "__final_goal__": dict(spec["final_goal"]),
        "__phase_order__": [str(item["name"]) for item in phases],
    }
    if isinstance(spec.get("benchmark"), Mapping):
        config["__benchmark__"] = dict(spec["benchmark"])
    for phase in phases:
        config[str(phase["name"])] = {
            "success_condition": dict(phase["success_condition"]),
            "timeout_steps": int(phase["timeout_steps"]),
            "reward": dict(phase["reward"]),
            "policy_init": dict(phase["policy_init"]),
            "policy_condition": dict(phase.get("policy_condition") or {}),
            "action_profile": str(phase.get("action_profile") or ""),
        }
    return config


def phase_policy_observation(
    observation: Any,
    phase: str,
    runtime_config: Mapping[str, Any],
) -> Any:
    """Apply the low-level controller prompt selected for this tree leaf."""

    if not isinstance(observation, Mapping):
        return observation
    phase_config = runtime_config[str(phase)]
    conditioned = dict(observation)
    policy_condition = phase_config.get("policy_condition")
    if policy_condition:
        conditioned["condition"] = dict(policy_condition)
    action_profile = str(phase_config.get("action_profile") or "")
    if action_profile:
        conditioned["action_profile"] = action_profile
    return conditioned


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


def condition_progress(condition: Mapping[str, Any], info: Mapping[str, Any], state: Mapping[str, Any] | None = None) -> float:
    kind = str(condition["type"])
    if kind == "inventory_count_at_least":
        return min(1.0, inventory_count(info, _condition_patterns(condition, "items")) / float(condition["count"]))
    if kind == "stat_count_at_least":
        return min(1.0, stat_count(info, str(condition["event"]), _condition_patterns(condition, "items")) / float(condition["count"]))
    if kind == "tool_tier_at_least":
        required = TOOL_TIERS[str(condition["tier"])]
        return min(1.0, tool_tier(info, str(condition["tool"])) / float(required))
    if kind in {"block_visible", "block_in_range", "raycast_block", "target_aligned"}:
        target = nearest_target(
            info,
            _condition_patterns(condition, "blocks"),
            raycast_only=kind == "raycast_block",
            include_local=kind == "block_in_range",
        )
        if target is None:
            return 0.0
        if kind == "block_visible":
            return 1.0
        target_distance = distance(target)
        max_distance = float(condition["max_distance"])
        distance_score = 1.0 if target_distance is None else max(0.0, min(1.0, max_distance / max(max_distance, target_distance)))
        if kind != "target_aligned":
            return distance_score
        error = angle_error(target)
        angle_score = 1.0 if target.get("_raycast") else (0.0 if error is None else max(0.0, 1.0 - error / 180.0))
        return 0.5 * distance_score + 0.5 * angle_score
    if kind == "position_y_at_most":
        _x, y, _z = _position(info)
        if y is None:
            return 0.0
        target_y = float(condition["y"])
        start_y = float(condition["start_y"])
        return max(0.0, min(1.0, (start_y - y) / max(1.0, start_y - target_y)))
    if kind == "all":
        children = condition["conditions"]
        return sum(
            condition_progress(child, info, state)
            for child in children
        ) / len(children)
    if kind == "any":
        return max(
            condition_progress(child, info, state)
            for child in condition["conditions"]
        )
    return 1.0 if condition_satisfied(condition, info, info, state) else 0.0


def _signal_value(
    signal: Mapping[str, Any],
    success_condition: Mapping[str, Any],
    prev_info: Mapping[str, Any],
    info: Mapping[str, Any],
    state: Mapping[str, Any],
    action: Mapping[str, Any] | None,
) -> float:
    kind = str(signal["type"])
    patterns = _condition_patterns(signal, "items") or _condition_patterns(signal, "blocks")
    if kind == "condition_progress":
        return max(0.0, condition_progress(success_condition, info, state) - condition_progress(success_condition, prev_info, state))
    if kind == "inventory_increase":
        return min(
            1.0,
            float(
                max(
                    0,
                    inventory_count(info, patterns)
                    - inventory_count(prev_info, patterns),
                )
            ),
        )
    if kind == "target_visible":
        return 1.0 if nearest_target(info, patterns) is not None else 0.0
    if kind in {"distance_progress", "angle_progress"}:
        previous = nearest_target(prev_info, patterns)
        current = nearest_target(info, patterns)
        if previous is None or current is None:
            return 0.0
        before = distance(previous) if kind == "distance_progress" else angle_error(previous)
        after = distance(current) if kind == "distance_progress" else angle_error(current)
        if before is None or after is None:
            return 0.0
        return min(
            1.0,
            max(0.0, before - after)
            / max(1e-6, float(signal["scale"])),
        )
    if kind == "mob_distance_progress":
        if prev_info.get("mob_coordinate_frame") != info.get("mob_coordinate_frame"):
            return 0.0
        previous = nearest_mob_distance(prev_info, str(signal["mob"]))
        current = nearest_mob_distance(info, str(signal["mob"]))
        if previous is None or current is None:
            return 0.0
        return min(1.0, max(0.0, previous - current) / max(1e-6, float(signal["scale"])))
    if kind == "raycast_target":
        return 1.0 if nearest_target(info, patterns, raycast_only=True) is not None else 0.0
    if kind == "depth_progress":
        _px, py, _pz = _position(prev_info)
        _x, y, _z = _position(info)
        if py is None or y is None:
            return 0.0
        direction = str(signal["direction"])
        delta = py - y if direction == "down" else y - py
        return min(1.0, max(0.0, delta) / float(signal["scale"]))
    if kind == "movement":
        px, py, pz = _position(prev_info)
        x, y, z = _position(info)
        if None in {px, py, pz, x, y, z}:
            return 0.0
        moved = math.sqrt((float(x) - float(px)) ** 2 + (float(y) - float(py)) ** 2 + (float(z) - float(pz)) ** 2)
        return min(1.0, moved / float(signal["scale"]))
    if kind == "attack_target":
        return 1.0 if action is not None and action_has_attack(action) and nearest_target(info, patterns, raycast_only=True) is not None else 0.0
    return {}[kind]


def _signal_progress(
    signal: Mapping[str, Any],
    success_condition: Mapping[str, Any],
    info: Mapping[str, Any],
    state: Mapping[str, Any],
    action: Mapping[str, Any] | None,
) -> Optional[float]:
    """Map a shaping signal to a bounded task-progress potential.

    Delta signals such as inventory/depth progress use the canonical success
    condition progress so their full budget is spread over the actual phase
    target.  Per-step movement has no task-aligned potential and is therefore
    intentionally excluded from best-progress shaping.
    """

    kind = str(signal["type"])
    patterns = _condition_patterns(signal, "items") or _condition_patterns(signal, "blocks")
    if kind in {"condition_progress", "inventory_increase", "depth_progress"}:
        return max(0.0, min(1.0, condition_progress(success_condition, info, state)))
    if kind == "target_visible":
        return 1.0 if nearest_target(info, patterns) is not None else 0.0
    if kind == "distance_progress":
        target = nearest_target(info, patterns)
        target_distance = distance(target) if target is not None else None
        if target_distance is None:
            return 0.0
        scale = float(signal["scale"])
        return max(0.0, min(1.0, scale / (scale + max(0.0, float(target_distance)))))
    if kind == "mob_distance_progress":
        target_distance = nearest_mob_distance(info, str(signal["mob"]))
        if target_distance is None:
            return 0.0
        scale = float(signal["scale"])
        return max(0.0, min(1.0, scale / (scale + max(0.0, float(target_distance)))))
    if kind == "angle_progress":
        target = nearest_target(info, patterns)
        error = angle_error(target) if target is not None else None
        if error is None:
            return 0.0
        return max(0.0, min(1.0, 1.0 - float(error) / 180.0))
    if kind == "raycast_target":
        return 1.0 if nearest_target(info, patterns, raycast_only=True) is not None else 0.0
    if kind == "attack_target":
        return (
            1.0
            if action is not None
            and action_has_attack(action)
            and nearest_target(info, patterns, raycast_only=True) is not None
            else 0.0
        )
    if kind == "movement":
        return None
    return None


def _weighted_shaping_progress(
    raw_signals: Sequence[Any],
    success_condition: Mapping[str, Any],
    prev_info: Mapping[str, Any],
    info: Mapping[str, Any],
    state: Mapping[str, Any],
    action: Mapping[str, Any] | None,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    weighted_progress = 0.0
    progress_weight_total = 0.0
    signal_rows: List[Dict[str, Any]] = []
    for raw in raw_signals:
        signal = raw
        weight = float(signal["weight"])
        value = _signal_value(signal, success_condition, prev_info, info, state, action)
        progress = _signal_progress(signal, success_condition, info, state, action)
        if progress is not None and weight > 0.0:
            weighted_progress += weight * max(0.0, min(1.0, float(progress)))
            progress_weight_total += weight
        signal_rows.append(
            {
                "type": signal["type"],
                "value": float(value),
                "progress": None if progress is None else float(progress),
                "weight": float(weight),
            }
        )
    progress = (
        min(1.0, weighted_progress / progress_weight_total)
        if progress_weight_total > 0.0
        else 0.0
    )
    return float(progress), float(progress_weight_total), signal_rows


def dynamic_phase_reward(
    phase: str,
    prev_info: Mapping[str, Any],
    info: Mapping[str, Any],
    state: Mapping[str, Any] | None,
    action: Mapping[str, Any] | None,
    runtime_config: Mapping[str, Any],
) -> DynamicReward:
    state = state or {}
    phase_config = runtime_config[str(phase)]
    success_condition = phase_config["success_condition"]
    reward_config = phase_config["reward"]
    if str(reward_config.get("type", "phase_reward")) == "terminal_action_accumulator":
        action_name = str(reward_config["action"])
        if action_name != "forward":
            raise ValueError(
                f"unsupported terminal action accumulator action: {action_name!r}"
            )
        action_hit = bool(action is not None and action_has_forward(action))
        hits = int(state.get("terminal_action_hits", 0)) + int(action_hit)
        if isinstance(state, MutableMapping):
            state["terminal_action_hits"] = hits
        timeout_steps = int(phase_config["timeout_steps"])
        terminal = int(state["phase_step"]) >= timeout_steps
        success = condition_satisfied(success_condition, prev_info, info, state)
        per_step_reward = float(reward_config["per_step_reward"])
        return DynamicReward(
            reward=float(hits * per_step_reward) if terminal else 0.0,
            done=bool(terminal),
            success=bool(success),
            failure_reason=None if success or not terminal else f"{phase}_timeout",
            details={
                "phase": str(phase),
                "reward_type": "terminal_action_accumulator",
                "action": action_name,
                "action_hit": action_hit,
                "terminal_action_hits": hits,
                "per_step_reward": per_step_reward,
                "terminal_reward": float(hits * per_step_reward) if terminal else 0.0,
                "terminal": terminal,
                "normalized_reward": False,
            },
        )
    success = condition_satisfied(success_condition, prev_info, info, state)
    success_reward = float(reward_config["success_reward"])
    shaping_budget = float(reward_config["shaping_budget"])
    raw_signals = reward_config["signals"]
    previous_progress, progress_weight_total, _previous_rows = _weighted_shaping_progress(
        raw_signals,
        success_condition,
        prev_info,
        prev_info,
        state,
        None,
    )
    current_progress, _current_weight_total, signal_rows = _weighted_shaping_progress(
        raw_signals,
        success_condition,
        prev_info,
        info,
        state,
        action,
    )
    if success and progress_weight_total > 0.0:
        current_progress = 1.0
    if any(signal["type"] == "mob_distance_progress" for signal in raw_signals) and prev_info.get("mob_coordinate_frame") != info.get("mob_coordinate_frame"):
        previous_progress = current_progress
    initial_progress = float(state.get("shaping_initial_progress", previous_progress) or 0.0)
    best_before = float(state.get("shaping_best_progress", initial_progress) or 0.0)
    initial_progress = max(0.0, min(1.0, initial_progress))
    best_before = max(initial_progress, min(1.0, best_before))
    best_after = max(best_before, max(0.0, min(1.0, current_progress)))
    shaping_signal = max(0.0, best_after - best_before)
    if isinstance(state, MutableMapping):
        state["shaping_initial_progress"] = float(initial_progress)
        state["shaping_best_progress"] = float(best_after)
    timeout_steps = int(phase_config["timeout_steps"])
    shaping_reward = shaping_budget * shaping_signal
    timeout = int(state["phase_step"]) >= timeout_steps
    return DynamicReward(
        reward=float((success_reward if success else 0.0) + shaping_reward),
        done=bool(success or timeout),
        success=bool(success),
        failure_reason=None if success or not timeout else f"{phase}_timeout",
        details={
            "phase": str(phase),
            "success_condition": dict(success_condition),
            "success_reward": success_reward,
            "shaping_budget": shaping_budget,
            "shaping_signal": shaping_signal,
            "shaping_reward": shaping_reward,
            "shaping_initial_progress": initial_progress,
            "shaping_previous_progress": previous_progress,
            "shaping_current_progress": current_progress,
            "shaping_best_progress_before": best_before,
            "shaping_best_progress": best_after,
            "shaping_progress_weight_total": progress_weight_total,
            "shaping_reward_mode": "best_progress_delta",
            "signals": signal_rows,
            "normalized_reward": True,
        },
    )


def curriculum_success(info: Mapping[str, Any], runtime_config: Mapping[str, Any]) -> bool:
    condition = runtime_config["__final_goal__"]["success_condition"]
    return condition_satisfied(condition, info, info, {})


def dynamic_aux_features(
    info: Mapping[str, Any],
    phase: str,
    state: Mapping[str, Any] | None,
    runtime_config: Mapping[str, Any],
) -> np.ndarray:
    state = state or {}
    phase_config = runtime_config[str(phase)]
    condition = phase_config["success_condition"]
    patterns = _condition_patterns(condition, "items") or _condition_patterns(condition, "blocks")
    target = nearest_target(info, patterns) if patterns else None
    target_distance = distance(target) if target is not None else None
    target_angle = angle_error(target) if target is not None else None
    _x, y, _z = _position(info)
    timeout = int(phase_config["timeout_steps"])
    values = [
        min(1.0, max(0.0, condition_progress(condition, info, state))),
        min(2.0, inventory_count(info, patterns) / 16.0) if patterns else 0.0,
        1.0 if target is not None else 0.0,
        1.0 if target is not None and bool(target.get("_raycast")) else 0.0,
        min(2.0, float(target_distance) / 16.0) if target_distance is not None else 0.0,
        min(2.0, float(target_angle) / 180.0) if target_angle is not None else 0.0,
        min(1.5, int(state.get("phase_step", 0) or 0) / float(timeout)),
        min(1.5, int(state.get("target_lost_steps", 0) or 0) / 30.0),
        0.0 if y is None else max(-2.0, min(2.0, float(y) / 64.0)),
        min(1.0, tool_tier(info) / 5.0),
    ]
    return np.asarray(values, dtype=np.float32)


def task_contract() -> dict[str, Any]:
    return {
        "task_name": DYNAMIC_PHASE_TASK,
        "adapter": DYNAMIC_PHASE_ADAPTER,
        "condition_types": sorted(CONDITION_TYPES),
        "shaping_signal_types": sorted(SHAPING_SIGNAL_TYPES),
    }
