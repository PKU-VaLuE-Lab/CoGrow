"""MineStudio environment, observation, action, and checkpoint runtime."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

MINECRAFT_RESOLUTION = (640, 360)

VPT_INPUT_RESOLUTION = (128, 128)

DISABLED_VOXEL_RANGE = [0, 0, 0, 0, 0, 0]

VOXEL_RECORD_LIMIT = 4096

VISIBLE_VOXEL_RECORD_LIMIT = 512

POLICY_VISIBLE_WORLD_BLOCK_LIMIT = 64

POLICY_LOCAL_WORLD_BLOCK_LIMIT = 192

POLICY_LOCAL_TARGET_BLOCK_LIMIT = 64

VISIBLE_VOXEL_SCREEN_WIDTH, VISIBLE_VOXEL_SCREEN_HEIGHT = MINECRAFT_RESOLUTION

VISIBLE_VOXEL_VERTICAL_FOV_DEGREES = 70.0

VISIBLE_VOXEL_HORIZONTAL_FOV_DEGREES = math.degrees(
    2.0
    * math.atan(
        math.tan(math.radians(VISIBLE_VOXEL_VERTICAL_FOV_DEGREES) * 0.5)
        * (VISIBLE_VOXEL_SCREEN_WIDTH / VISIBLE_VOXEL_SCREEN_HEIGHT)
    )
)

VISIBLE_VOXEL_NEAR_PLANE = 0.05

VISIBLE_VOXEL_EYE_Y = 1.6

POLICY_BLOCK_FEATURE_POSE_POSITION_EPS = 0.05

POLICY_BLOCK_FEATURE_POSE_ANGLE_EPS = 0.5

POLICY_RAYCAST_MAX_DISTANCE = 6.0

POLICY_TARGET_MEMORY_STEPS = 240

STAGE_DIAGNOSTIC_CONFIG = {
    "collect_logs": {
        "precondition": "fresh_start_or_any_state",
        "postcondition": "wood_tool_and_stone_table_material_ready",
        "target_blocks": ["log", "wood", "stem", "hyphae"],
        "depth": None,
    },
    "craft_wood_tools": {
        "precondition": "wood_tool_and_stone_table_material_ready",
        "postcondition": "wooden_pickaxe_or_better",
        "target_blocks": [],
        "depth": None,
    },
    "mine_cobblestone": {
        "precondition": "wooden_pickaxe_or_better",
        "postcondition": "cobblestone>=11",
        "target_blocks": ["stone", "cobblestone"],
        "depth": None,
    },
    "craft_stone_tools": {
        "precondition": "cobblestone_and_stick_margin",
        "postcondition": "stone_pickaxe_or_better",
        "target_blocks": [],
        "depth": None,
    },
    "collect_iron_ore": {
        "precondition": "stone_pickaxe_or_better",
        "postcondition": "raw_iron_or_iron_ore>=3",
        "target_blocks": ["iron_ore", "deepslate_iron_ore"],
        "depth": {"max_y_after_progress": 52.0, "progress_steps": 1800},
    },
    "craft_iron_pickaxe": {
        "precondition": "iron_material_and_stick_margin",
        "postcondition": "iron_pickaxe_or_better",
        "target_blocks": [],
        "depth": None,
    },
    "mine_diamond": {
        "precondition": "iron_pickaxe_or_better",
        "postcondition": "diamond>=1",
        "target_blocks": ["diamond_ore", "deepslate_diamond_ore"],
        "depth": {"max_y_after_progress": 20.0, "progress_steps": 1200},
    },
}

RUNTIME_DEBUG_ONLY_INFO_KEYS = frozenset(
    {
        "env_info",
        "envInfo",
        "debug_info",
        "debugInfo",
        "privileged_debug_info",
        "privilegedDebugInfo",
        "runtime_debug_info",
        "runtimeDebugInfo",
        "voxel",
        "voxels",
        "voxel_info",
        "voxelInfo",
        "voxel_map",
        "voxelMap",
        "nearby_block",
        "nearbyBlock",
        "nearby_blocks",
        "nearbyBlocks",
        "nearby_blocks_by_type",
        "nearbyBlocksByType",
        "nearby_block_info",
        "nearbyBlockInfo",
        "nearby_block_map",
        "nearbyBlockMap",
        "nearby_block_oracle",
        "nearbyBlockOracle",
        "nearby_resource",
        "nearbyResource",
        "nearby_resources",
        "nearbyResources",
        "nearby_resources_by_type",
        "nearbyResourcesByType",
        "nearby_resource_info",
        "nearbyResourceInfo",
        "nearby_resource_map",
        "nearbyResourceMap",
        "resource_info",
        "resourceInfo",
        "resource_map",
        "resourceMap",
        "block_info",
        "blockInfo",
        "block_map",
        "blockMap",
        "block_oracle",
        "blockOracle",
        "resource_oracle",
        "resourceOracle",
        "nearby_resource_oracle",
        "nearbyResourceOracle",
    }
)

RUNTIME_DEBUG_ONLY_KEY_PATTERNS = (
    "voxel",
    "oracle",
    "nearby_block",
    "nearby_blocks",
    "nearby_resource",
    "nearby_resources",
    "resource_map",
    "block_map",
    "block_info",
)

RUNTIME_DEBUG_ONLY_INFO_KEY_EXCEPTIONS = frozenset(
    {
        "visible_voxel_records",
        "visible_voxels",
        "voxel_feature_age",
        "voxel_feature_updated",
        "voxel_feature_interval",
        "voxel_feature_cache_ttl",
        "voxel_feature_last_update_step",
        "voxel_feature_source",
    }
)

NORMALIZED_RUNTIME_DEBUG_ONLY_INFO_KEY_EXCEPTIONS = frozenset(
    {
        "visible_voxel_records",
        "visible_voxels",
        "voxel_feature_age",
        "voxel_feature_updated",
        "voxel_feature_interval",
        "voxel_feature_cache_ttl",
        "voxel_feature_last_update_step",
        "voxel_feature_source",
    }
)

RUNTIME_PRIVATE_INFO_KEYS = frozenset(
    {
        "run_id",
        "seed",
        "last_policy_info",
    }
)

POLICY_STATE_PROTECTED_KEYS = RUNTIME_DEBUG_ONLY_INFO_KEYS | {
    "runtime",
    "last_policy_info",
}


def sanitize_run_name(run_name: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_name or "").strip())
    return text.strip("._-") or "rollout"


def write_json(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(data), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _prune_far_world_regions(
    world_path: Path,
    position: Dict[str, Any],
    *,
    radius: int = 1,
) -> int:
    center_x = math.floor(float(position["x"]) / 512.0)
    center_z = math.floor(float(position["z"]) / 512.0)
    removed = 0
    for directory_name in ("region", "entities", "poi"):
        directory = world_path / directory_name
        for path in directory.glob("r.*.*.mca"):
            match = re.fullmatch(r"r\.(-?\d+)\.(-?\d+)\.mca", path.name)
            region_x, region_z = int(match.group(1)), int(match.group(2))
            if abs(region_x - center_x) > radius or abs(region_z - center_z) > radius:
                path.unlink()
                removed += 1
        for path in directory.glob("c.*.*.mcc"):
            match = re.fullmatch(r"c\.(-?\d+)\.(-?\d+)\.mcc", path.name)
            region_x = math.floor(int(match.group(1)) / 32)
            region_z = math.floor(int(match.group(2)) / 32)
            if abs(region_x - center_x) > radius or abs(region_z - center_z) > radius:
                path.unlink()
                removed += 1
    return removed


def _relocate_world_spawn_to_checkpoint(env: Any, info: Dict[str, Any]) -> None:
    position = info["position"]
    sim = env.sim
    sim.env.execute_cmd(
        "/setworldspawn "
        f"{math.floor(float(position['x']))} "
        f"{math.floor(float(position['y']))} "
        f"{math.floor(float(position['z']))}"
    )
    sim.env.execute_cmd(
        f"/tp @a {float(position['x'])} {float(position['y'])} "
        f"{float(position['z'])} {float(info['yaw'])} {float(info['pitch'])}"
    )


def save_checkpoint(
    run_dir: Optional[Path],
    env: Any,
    seed: int,
    stage: str,
    step: int,
    info: Dict[str, Any],
    idx: int,
) -> Optional[str]:
    if run_dir is None:
        return None

    checkpoints = run_dir / "checkpoints"
    checkpoint_path = checkpoints / f"seed{seed}_{sanitize_run_name(stage)}_{idx}.json"
    from minestudio.simulator.callbacks import WorldCheckpointCallback

    _relocate_world_spawn_to_checkpoint(env, info)
    export_root = checkpoints / f"seed{seed}_{sanitize_run_name(stage)}_{idx}_world"
    exporter = WorldCheckpointCallback(
        export_root=str(export_root),
        auto_export_on_close=False,
        export_every_n_steps=None,
        overwrite=True,
        verbose=False,
    )
    exported = exporter.export_now(env, tag=f"seed{seed}_{stage}_{idx}", live=True)
    world_export = (Path(exported) / "world").resolve()
    pruned_world_region_file_count = _prune_far_world_regions(
        world_export,
        info["position"],
    )
    world_export_path = str(world_export)

    data = {
        "seed": seed,
        "stage": stage,
        "skill": stage,
        "step": step,
        "info": _checkpoint_info(info),
        "runtime_debug_info": _checkpoint_runtime_debug_info(info),
        "inventory": json_safe(info.get("inventory", {})),
        "position": json_safe(info.get("position")),
        "checkpoint_kind": "world",
        "checkpoint_source_seed": seed,
        "checkpoint_source_stage": stage,
        "world_path": world_export_path,
        "world_region_radius": 1,
        "world_spawn_relocated_to_checkpoint": True,
        "pruned_world_region_file_count": pruned_world_region_file_count,
    }
    write_json(checkpoint_path, data)
    return str(checkpoint_path.resolve())


def load_checkpoint(checkpoint_path: Optional[str]) -> Dict[str, Any]:
    if not checkpoint_path:
        return {}
    path = Path(checkpoint_path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    data["checkpoint_path"] = str(path.resolve())
    return data


def create_environment(
    args: argparse.Namespace,
    seed: int,
    checkpoint_data: Optional[Dict[str, Any]] = None,
) -> Any:
    jar_path = Path(args.simulator_jar).expanduser().resolve()
    os.environ["MINESTUDIO_DIR"] = str(jar_path.parents[3])

    from minestudio.simulator import MinecraftSim

    restore_path = resolve_world_restore_path(checkpoint_data or {})
    return MinecraftSim(
        action_type="agent",
        obs_size=MINECRAFT_RESOLUTION,
        render_size=MINECRAFT_RESOLUTION,
        seed=int(seed),
        restore_checkpoint_path=restore_path,
        preferred_port=args.malmo_port,
        callbacks=[],
    )


def build_episode_context(
    args: argparse.Namespace,
    seed: int,
    run_id: str,
    checkpoint_data: Optional[Dict[str, Any]],
    vpt_runtime: Dict[str, Any],
) -> Dict[str, Any]:
    checkpoint_info = dict((checkpoint_data or {}).get("info") or {})
    runtime_debug_info = dict((checkpoint_data or {}).get("runtime_debug_info") or {})
    stage = (
        args.target_skill
        if args.mode == "checkpoint_start" and args.target_skill
        else checkpoint_info.get("stage") or "collect_logs"
    )
    info = {
        "stage": stage,
        "done": False,
        "success": False,
        "failure_reason": None,
        "inventory": checkpoint_info.get("inventory", {}),
        "position": checkpoint_info.get("position"),
        "yaw": checkpoint_info.get("yaw"),
        "pitch": checkpoint_info.get("pitch"),
        "visible_target_block": checkpoint_info.get("visible_target_block", {}),
        "visible_world_blocks": checkpoint_info.get("visible_world_blocks", []),
        "visible_voxel_records": checkpoint_info.get("visible_voxel_records", []),
        "visible_voxels": checkpoint_info.get("visible_voxels", {}),
        "local_target_block": checkpoint_info.get("local_target_block", {}),
        "local_world_blocks": checkpoint_info.get("local_world_blocks", []),
        "observed_local_world_blocks": checkpoint_info.get("observed_local_world_blocks", []),
        "raycast_block": checkpoint_info.get("raycast_block", {}),
        "block_break_feedback": checkpoint_info.get("block_break_feedback", {}),
        "wood_target_memory": checkpoint_info.get("wood_target_memory", {}),
        "x": checkpoint_info.get("x"),
        "y": checkpoint_info.get("y"),
        "z": checkpoint_info.get("z"),
        "ypos": checkpoint_info.get("ypos"),
        "is_gui_open": bool(checkpoint_info.get("is_gui_open", False)),
        "agent_state": _strip_policy_state_fields(
            checkpoint_info.get("agent_state", {})
        ),
        "vpt_state": _strip_policy_state_fields(checkpoint_info.get("vpt_state", {})),
        "events": [],
        "runtime_debug_info": runtime_debug_info,
        "mode": args.mode,
        "target_skill": args.target_skill,
        "run_id": run_id,
        "seed": seed,
        "step": int(checkpoint_info.get("step", 0) or 0),
        "validation_type": args.validation_type,
        "checkpoint_path": (checkpoint_data or {}).get("checkpoint_path"),
        "checkpoint_kind": (checkpoint_data or {}).get("checkpoint_kind"),
        "checkpoint_source_seed": (checkpoint_data or {}).get("checkpoint_source_seed"),
        "checkpoint_source_stage": (checkpoint_data or {}).get(
            "checkpoint_source_stage"
        ),
        "runtime": {
            "vpt_available": bool(vpt_runtime.get("available")),
            "vpt_get_action": vpt_runtime.get("get_action"),
            "vpt_failure_reason": vpt_runtime.get("failure_reason"),
            "vpt_device": vpt_runtime.get("device"),
        },
    }
    return info


def _strip_debug_only_fields(value: Any) -> Any:
    return _strip_keys_recursive(value, RUNTIME_DEBUG_ONLY_INFO_KEYS)


def _strip_policy_state_fields(value: Any) -> Any:
    return _strip_keys_recursive(value, POLICY_STATE_PROTECTED_KEYS)


def _strip_keys_recursive(value: Any, blocked_keys: Iterable[str]) -> Any:
    blocked = {str(key) for key in blocked_keys}
    normalized_blocked = {_normalize_info_key(key) for key in blocked}
    return _strip_keys_recursive_inner(value, blocked, normalized_blocked)


def _strip_keys_recursive_inner(
    value: Any, blocked: Iterable[str], normalized_blocked: Iterable[str]
) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_keys_recursive_inner(item, blocked, normalized_blocked)
            for key, item in value.items()
            if not _is_blocked_info_key(str(key), blocked, normalized_blocked)
        }
    if isinstance(value, list):
        return [
            _strip_keys_recursive_inner(item, blocked, normalized_blocked)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _strip_keys_recursive_inner(item, blocked, normalized_blocked)
            for item in value
        )
    return value


def _strip_top_level_debug_only_info(info: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in info.items()
        if str(key) == "runtime_debug_info" or not _is_debug_only_info_key(str(key))
    }


def _is_protected_info_key(key: str, protected_keys: Iterable[str]) -> bool:
    protected = {str(item) for item in protected_keys}
    normalized_protected = {_normalize_info_key(item) for item in protected}
    return _is_blocked_info_key(str(key), protected, normalized_protected)


def _is_blocked_info_key(
    key: str, blocked: Iterable[str], normalized_blocked: Iterable[str]
) -> bool:
    key_text = str(key)
    normalized = _normalize_info_key(key_text)
    return (
        key_text in blocked
        or normalized in normalized_blocked
        or _is_debug_only_info_key(key_text)
    )


def _is_debug_only_info_key(key: str) -> bool:
    normalized = _normalize_info_key(key)
    if (
        str(key) in RUNTIME_DEBUG_ONLY_INFO_KEY_EXCEPTIONS
        or normalized in NORMALIZED_RUNTIME_DEBUG_ONLY_INFO_KEY_EXCEPTIONS
    ):
        return False
    if (
        str(key) in RUNTIME_DEBUG_ONLY_INFO_KEYS
        or normalized in NORMALIZED_RUNTIME_DEBUG_ONLY_INFO_KEYS
    ):
        return True
    return any(pattern in normalized for pattern in RUNTIME_DEBUG_ONLY_KEY_PATTERNS)


def _normalize_info_key(key: str) -> str:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key))
    text = re.sub(r"[^A-Za-z0-9]+", "_", text)
    return text.strip("_").lower()


NORMALIZED_RUNTIME_DEBUG_ONLY_INFO_KEYS = frozenset(
    _normalize_info_key(item) for item in RUNTIME_DEBUG_ONLY_INFO_KEYS
)


def merge_environment_info(
    info: Dict[str, Any],
    env_info: Any,
    args: argparse.Namespace,
    allow_voxel_update: bool = True,
) -> Dict[str, Any]:
    updated = _strip_top_level_debug_only_info(dict(info))
    env_dict = env_info if isinstance(env_info, dict) else {}
    step = int(updated.get("step", 0) or 0)
    runtime_debug_info = dict(updated.get("runtime_debug_info") or {})
    runtime_debug_info.update(
        _runtime_debug_from_env_info(
            env_dict,
            runtime_debug_info,
            step,
            args,
            updated.get("stage"),
            allow_voxel_update=allow_voxel_update,
        )
    )
    updated["runtime_debug_info"] = runtime_debug_info

    inventory = _extract_inventory(env_dict)
    position = _extract_position(env_dict)
    if inventory is not None:
        updated["inventory"] = inventory
    if isinstance(env_dict.get("equipped_items"), dict):
        updated["equipped_items"] = json_safe(env_dict["equipped_items"])
    if position is not None:
        updated["position"] = position
        for key, value in _extract_position_components(env_dict, position).items():
            updated[key] = value
    gui_open = _extract_gui_open(env_dict)
    if gui_open is not None:
        updated["is_gui_open"] = gui_open
    for source_key, target_key in (
        ("health", "health"),
        ("food_level", "food_level"),
        ("foodLevel", "food_level"),
        ("food", "food_level"),
        ("mobs", "mobs"),
    ):
        if source_key in env_dict:
            updated[target_key] = json_safe(env_dict.get(source_key))
    yaw_pitch = _extract_yaw_pitch(updated)
    if yaw_pitch.get("yaw") is not None:
        updated["yaw"] = yaw_pitch.get("yaw")
    if yaw_pitch.get("pitch") is not None:
        updated["pitch"] = yaw_pitch.get("pitch")
    for key in RUNTIME_DEBUG_ONLY_INFO_KEY_EXCEPTIONS:
        if str(key).startswith("voxel_feature_"):
            updated[key] = json_safe(runtime_debug_info.get(key))
    if _should_refresh_policy_block_features(updated, runtime_debug_info):
        (
            visible_blocks,
            visible_target,
            visible_voxels,
            visible_voxel_records,
        ) = _policy_visible_world_from_info(updated)
        updated["visible_world_blocks"] = visible_blocks
        updated["visible_target_block"] = visible_target
        updated["visible_voxels"] = visible_voxels
        updated["visible_voxel_records"] = visible_voxel_records
        local_blocks, local_target = _policy_local_world_from_info(updated)
        updated["local_world_blocks"] = local_blocks
        updated["local_target_block"] = local_target
        # Route selectors often run after a GUI or an earlier controller has
        # changed the camera.  Retain one genuinely observed local record per
        # block type so a transient feature refresh cannot erase which
        # mutually exclusive source was present at episode start.
        observed_by_name = {
            str(record.get("name")): dict(record)
            for record in list(updated.get("observed_local_world_blocks") or [])
            if isinstance(record, Mapping) and record.get("name")
        }
        for record in local_blocks:
            if isinstance(record, Mapping) and record.get("name"):
                observed_by_name[str(record["name"])] = dict(record)
        updated["observed_local_world_blocks"] = list(observed_by_name.values())
        updated["raycast_block"] = _policy_raycast_from_info(updated)
        runtime_debug_info["policy_block_feature_last_update_step"] = step
        runtime_debug_info["policy_block_feature_source"] = runtime_debug_info.get(
            "voxel_feature_source"
        )
        runtime_debug_info["policy_block_feature_pose"] = json_safe(
            _policy_block_feature_pose(updated)
        )
        updated["runtime_debug_info"] = runtime_debug_info
        _mark_cached_policy_block_features(updated, runtime_debug_info)
    else:
        local_target = (
            updated.get("local_target_block")
            if isinstance(updated.get("local_target_block"), dict)
            else {}
        )
        _mark_cached_policy_block_features(updated, runtime_debug_info)
    updated["block_break_feedback"] = _policy_break_feedback(info, updated)
    updated["wood_target_memory"] = _policy_target_memory(updated, local_target)
    return updated


def _compact_runtime_env_info(env_info: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(env_info, dict):
        return {}
    keep_keys = (
        "location_stats",
        "locationStats",
        "player_pos",
        "playerPos",
        "position",
        "pos",
        "yaw",
        "pitch",
        "rotation_yaw",
        "rotationYaw",
        "rotation_pitch",
        "rotationPitch",
        "is_gui_open",
        "isGuiOpen",
        "gui_open",
        "guiOpen",
        "health",
        "food_level",
        "foodLevel",
        "food",
        "mobs",
    )
    return {
        key: json_safe(_strip_debug_only_fields(env_info[key]))
        for key in keep_keys
        if key in env_info
    }


def _runtime_debug_from_env_info(
    env_info: Dict[str, Any],
    previous_debug: Optional[Dict[str, Any]],
    step: int,
    args: argparse.Namespace,
    stage: Optional[Any] = None,
    allow_voxel_update: bool = True,
) -> Dict[str, Any]:
    previous_debug = previous_debug if isinstance(previous_debug, dict) else {}
    requested_range = [int(item) for item in args.voxel_range]
    interval = int(args.voxel_feature_interval)
    ttl = int(args.voxel_feature_cache_ttl)
    env_returned_voxels = isinstance(env_info, dict) and "voxels" in env_info
    has_voxels = bool(allow_voxel_update and env_returned_voxels)
    voxel_feature_updated = False
    voxel_feature_source = "cache"
    update_count = _safe_int(previous_debug.get("voxel_feature_update_count")) or 0

    if has_voxels:
        voxel_summary, voxel_records = _voxel_summary_and_records_from_env_info(
            env_info,
            requested_range,
        )
        voxel_feature_updated = True
        voxel_feature_source = "env_info.voxels"
        last_update_step = int(step)
        update_count += 1
    else:
        last_update_step = _safe_int(
            previous_debug.get("voxel_feature_last_update_step")
        )
        cache_age = (
            None
            if last_update_step is None
            else max(0, int(step) - int(last_update_step))
        )
        cache_valid = (
            cache_age is not None
            and cache_age <= ttl
            and isinstance(previous_debug.get("voxel_summary"), dict)
            and isinstance(previous_debug.get("voxel_records"), list)
        )
        if cache_valid:
            voxel_summary = previous_debug.get("voxel_summary") or {}
            voxel_records = previous_debug.get("voxel_records") or []
            voxel_feature_source = "runtime_voxel_cache"
        else:
            voxel_summary = {
                "available": False,
                "parse_failed": False,
                "source_paths": [],
                "requested_range": list(requested_range),
                "total_block_records": 0,
                "block_counts": {},
                "sample_blocks": [],
            }
            voxel_records = []
            voxel_feature_source = (
                "runtime_voxel_cache_expired" if cache_age is not None else "missing"
            )
            last_update_step = None

    feature_age = (
        None if last_update_step is None else max(0, int(step) - int(last_update_step))
    )
    debug: Dict[str, Any] = {
        "env_info": json_safe(_compact_runtime_env_info(env_info)),
        "env_info_detail": "compact_pose_only",
        "env_info_keys": sorted(str(key) for key in env_info),
        "voxel_summary": json_safe(voxel_summary),
        "voxel_records": json_safe(voxel_records),
        "voxel_records_detail": "runtime_only_non_air_records_for_visible_filtering",
        "voxel_feature_updated": bool(voxel_feature_updated),
        "voxel_feature_update_allowed": bool(allow_voxel_update),
        "voxel_feature_env_returned": bool(env_returned_voxels),
        "voxel_feature_age": feature_age,
        "voxel_feature_interval": interval,
        "voxel_feature_cache_ttl": ttl,
        "voxel_feature_last_update_step": last_update_step,
        "voxel_feature_source": voxel_feature_source,
        "voxel_feature_cache_valid": last_update_step is not None,
        "voxel_feature_update_count": update_count,
        "voxel_feature_stage": str(stage or "unknown"),
    }
    privileged_debug_keys = sorted(
        str(key) for key in env_info if _is_debug_only_info_key(str(key))
    )
    if privileged_debug_keys:
        debug["privileged_debug_keys"] = privileged_debug_keys
    return debug


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _should_refresh_policy_block_features(
    info: Dict[str, Any], debug: Dict[str, Any]
) -> bool:
    if debug.get("voxel_feature_updated"):
        return True
    if not debug.get("voxel_feature_cache_valid"):
        return True
    if _policy_block_feature_pose_changed(info, debug):
        return True
    required_keys = (
        "visible_world_blocks",
        "visible_target_block",
        "visible_voxels",
        "visible_voxel_records",
        "local_world_blocks",
        "local_target_block",
        "raycast_block",
    )
    return any(key not in info for key in required_keys)


def _policy_block_feature_pose(info: Dict[str, Any]) -> Dict[str, Optional[float]]:
    position = _position_xyz_from_info(info)
    yaw_pitch = _extract_yaw_pitch(info)
    pose: Dict[str, Optional[float]] = {}
    for key in ("x", "y", "z"):
        pose[key] = _safe_float(
            position.get(key) if isinstance(position, dict) else None
        )
    pose["yaw"] = _safe_float(yaw_pitch.get("yaw"))
    pose["pitch"] = _safe_float(yaw_pitch.get("pitch"))
    return pose


def _policy_block_feature_pose_changed(
    info: Dict[str, Any], debug: Dict[str, Any]
) -> bool:
    previous_pose = debug.get("policy_block_feature_pose")
    if not isinstance(previous_pose, dict):
        return True
    current_pose = _policy_block_feature_pose(info)
    for key in ("x", "y", "z", "yaw", "pitch"):
        current_value = _safe_float(current_pose.get(key))
        previous_value = _safe_float(previous_pose.get(key))
        if current_value is None and previous_value is None:
            continue
        if current_value is None or previous_value is None:
            return True
        epsilon = (
            POLICY_BLOCK_FEATURE_POSE_ANGLE_EPS
            if key in {"yaw", "pitch"}
            else POLICY_BLOCK_FEATURE_POSE_POSITION_EPS
        )
        if abs(float(current_value) - float(previous_value)) > epsilon:
            return True
    return False


def _mark_cached_policy_block_features(
    info: Dict[str, Any], debug: Dict[str, Any]
) -> None:
    feature_age = debug.get("voxel_feature_age")
    feature_updated = bool(debug.get("voxel_feature_updated"))
    for key in ("visible_target_block", "local_target_block", "raycast_block"):
        value = info.get(key)
        if not isinstance(value, dict):
            continue
        updated_value = dict(value)
        updated_value["feature_age"] = feature_age
        updated_value["feature_updated"] = feature_updated
        updated_value["feature_source"] = debug.get("voxel_feature_source")
        updated_value["stale"] = bool(feature_age not in {None, 0})
        info[key] = json_safe(updated_value)


def _checkpoint_runtime_debug_info(info: Dict[str, Any]) -> Dict[str, Any]:
    debug = info.get("runtime_debug_info")
    if not isinstance(debug, dict):
        return {}

    stage = str(info.get("stage") or "unknown")
    position = _position_xyz_from_info(info)
    yaw_pitch = _extract_yaw_pitch(info)
    voxel_summary, block_records = _voxel_summary_and_records(info)
    visible_records = _visible_voxel_records(position, yaw_pitch, block_records)
    visible_counts: Counter[str] = Counter(
        str(record.get("name") or "unknown") for record in visible_records
    )
    compact_summary = {
        "available": bool(visible_records),
        "parse_failed": bool(voxel_summary.get("parse_failed")),
        "source_paths": list(voxel_summary.get("source_paths") or []),
        "requested_range": list(voxel_summary["requested_range"]),
        "shape": voxel_summary.get("shape"),
        "record_detail": "visible_voxel_records_only",
    }
    checkpoint_debug = {
        "env_info": json_safe(debug.get("env_info") or {}),
        "env_info_detail": "compact_pose_only",
        "env_info_keys": list(debug.get("env_info_keys") or []),
        "voxel_feature_age": debug.get("voxel_feature_age"),
        "voxel_feature_updated": debug.get("voxel_feature_updated"),
        "voxel_feature_interval": debug.get("voxel_feature_interval"),
        "voxel_feature_cache_ttl": debug.get("voxel_feature_cache_ttl"),
        "voxel_feature_last_update_step": debug.get("voxel_feature_last_update_step"),
        "voxel_feature_source": debug.get("voxel_feature_source"),
        "voxel_feature_update_count": debug.get("voxel_feature_update_count"),
        "ignored_policy_info_keys": list(debug.get("ignored_policy_info_keys") or []),
        "ignored_policy_info_paths": list(debug.get("ignored_policy_info_paths") or []),
        "privileged_debug_keys": list(debug.get("privileged_debug_keys") or []),
        "voxel_summary": json_safe(compact_summary),
        "visible_voxels": {
            "available": bool(visible_records),
            "record_count": len(visible_records),
            "record_limit": VISIBLE_VOXEL_RECORD_LIMIT,
            "screen_size": [VISIBLE_VOXEL_SCREEN_WIDTH, VISIBLE_VOXEL_SCREEN_HEIGHT],
            "horizontal_fov_degrees": VISIBLE_VOXEL_HORIZONTAL_FOV_DEGREES,
            "vertical_fov_degrees": VISIBLE_VOXEL_VERTICAL_FOV_DEGREES,
            "projection": "minecraft_1_16_5_vertical_fov_70_aabb_screen_intersection",
            "occlusion": "voxel_grid_dda_to_visible_aabb_samples",
            "near_local_included": False,
            "block_counts": dict(visible_counts.most_common(32)),
        },
        "visible_voxel_records": json_safe(visible_records),
        "target_block": json_safe(
            _target_diagnostics(stage, position, yaw_pitch, visible_records)
        ),
        "local_target_block": json_safe(info.get("local_target_block", {})),
        "raycast_block": json_safe(info.get("raycast_block", {})),
        "block_break_feedback": json_safe(info.get("block_break_feedback", {})),
        "wood_target_memory": json_safe(info.get("wood_target_memory", {})),
        "voxel_records_detail": "omitted_from_checkpoint; use visible_voxel_records",
    }
    return checkpoint_debug


def _policy_visible_world_from_info(
    info: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    stage = str(info.get("stage") or "unknown")
    position = _position_xyz_from_info(info)
    yaw_pitch = _extract_yaw_pitch(info)
    voxel_summary, block_records = _voxel_summary_and_records(info)
    visible_records = _visible_voxel_records(position, yaw_pitch, block_records)
    policy_records = [
        _policy_visible_block_record(record)
        for record in visible_records[:POLICY_VISIBLE_WORLD_BLOCK_LIMIT]
    ]
    visible_policy_records = [
        _policy_visible_block_record(record)
        for record in visible_records[:VISIBLE_VOXEL_RECORD_LIMIT]
    ]
    visible_counts: Counter[str] = Counter(
        str(record.get("name") or "unknown") for record in visible_records
    )
    visible_summary = {
        "available": bool(visible_records),
        "record_count": len(visible_records),
        "record_limit": VISIBLE_VOXEL_RECORD_LIMIT,
        "screen_size": [VISIBLE_VOXEL_SCREEN_WIDTH, VISIBLE_VOXEL_SCREEN_HEIGHT],
        "horizontal_fov_degrees": VISIBLE_VOXEL_HORIZONTAL_FOV_DEGREES,
        "vertical_fov_degrees": VISIBLE_VOXEL_VERTICAL_FOV_DEGREES,
        "projection": "minecraft_1_16_5_vertical_fov_70_aabb_screen_intersection",
        "occlusion": "voxel_grid_dda_to_visible_aabb_samples",
        "near_local_included": False,
        "block_counts": dict(visible_counts.most_common(32)),
        "parse_failed": bool(voxel_summary.get("parse_failed")),
        "source_paths": list(voxel_summary.get("source_paths") or []),
    }
    target = _target_diagnostics(stage, position, yaw_pitch, visible_records)
    compact_target = {
        "stage": stage,
        "present": bool(target.get("present")),
        "count": int(target.get("count") or 0),
        "nearest_name": target.get("nearest_block"),
        "nearest_distance": target.get("nearest_distance"),
        "direction": target.get("direction"),
        "angle_error": target.get("angle_error"),
        "angle_error_detail": target.get("angle_error_detail"),
        "source": "visible_non_occluded_world_blocks",
        "available": bool(visible_records),
        "record_count": len(visible_records),
        "record_limit": POLICY_VISIBLE_WORLD_BLOCK_LIMIT,
        "parse_failed": bool(voxel_summary.get("parse_failed")),
    }
    return (
        json_safe(policy_records),
        json_safe(compact_target),
        json_safe(visible_summary),
        json_safe(visible_policy_records),
    )


def _policy_local_world_from_info(
    info: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stage = str(info.get("stage") or "unknown")
    position = _position_xyz_from_info(info)
    yaw_pitch = _extract_yaw_pitch(info)
    voxel_summary, block_records = _voxel_summary_and_records(info)
    records_with_distance: List[Tuple[float, Dict[str, Any]]] = []
    for record in block_records:
        distance = _distance_to_record(position, record)
        if distance is None:
            continue
        records_with_distance.append((float(distance), record))
    records_with_distance.sort(key=lambda item: item[0])

    compact_records: List[Dict[str, Any]] = []
    for distance, record in records_with_distance[:POLICY_LOCAL_WORLD_BLOCK_LIMIT]:
        compact_records.append(
            _policy_local_block_record(record, position, yaw_pitch, distance)
        )

    target_records = [
        record
        for _distance, record in records_with_distance
        if _name_contains_any(
            str(record.get("name") or ""),
            list(STAGE_DIAGNOSTIC_CONFIG.get(stage, {}).get("target_blocks") or []),
        )
    ]
    target = _policy_compact_target_block(
        stage, position, yaw_pitch, target_records, voxel_summary
    )
    return json_safe(compact_records), json_safe(target)


def _policy_visible_block_record(record: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": record.get("name"),
        "cell": record.get("cell"),
        "relative_position": record.get("relative_position"),
        "distance": record.get("distance"),
        "view_angle_error": record.get("view_angle_error"),
        "visibility": record.get("visibility"),
        "screen_bounds": record.get("screen_bounds"),
        "screen_sample_count": record.get("screen_sample_count"),
        "projection_model": record.get("projection_model"),
    }


def _policy_local_block_record(
    record: Dict[str, Any],
    position: Dict[str, Optional[float]],
    yaw_pitch: Dict[str, Optional[float]],
    distance: Optional[float] = None,
) -> Dict[str, Any]:
    direction = _direction_to_record(position, record)
    angle_error = _angle_error_to_direction(yaw_pitch, direction) if direction else None
    return {
        "name": record.get("name"),
        "position": record.get("position"),
        "relative_position": direction or record.get("relative_position"),
        "distance": distance
        if distance is not None
        else _distance_to_record(position, record),
        "angle_error": angle_error.get("combined_error")
        if isinstance(angle_error, dict)
        else None,
        "angle_error_detail": angle_error,
    }


def _policy_compact_target_block(
    stage: str,
    position: Dict[str, Optional[float]],
    yaw_pitch: Dict[str, Optional[float]],
    records: List[Dict[str, Any]],
    voxel_summary: Dict[str, Any],
) -> Dict[str, Any]:
    nearest = _nearest_record(position, records)
    direction = _direction_to_record(position, nearest) if nearest else None
    angle_error = _angle_error_to_direction(yaw_pitch, direction) if direction else None
    return {
        "stage": stage,
        "present": bool(records),
        "count": len(records),
        "nearest_name": nearest.get("name") if nearest else None,
        "nearest_distance": nearest.get("distance") if nearest else None,
        "nearest_position": nearest.get("position") if nearest else None,
        "direction": direction,
        "angle_error": angle_error.get("combined_error")
        if isinstance(angle_error, dict)
        else None,
        "angle_error_detail": angle_error,
        "source": "local_non_air_world_blocks",
        "available": bool(records),
        "record_count": min(len(records), POLICY_LOCAL_TARGET_BLOCK_LIMIT),
        "record_limit": POLICY_LOCAL_TARGET_BLOCK_LIMIT,
        "parse_failed": bool(voxel_summary.get("parse_failed")),
    }


def _policy_raycast_from_info(info: Dict[str, Any]) -> Dict[str, Any]:
    position = _position_xyz_from_info(info)
    yaw_pitch = _extract_yaw_pitch(info)
    voxel_summary, block_records = _voxel_summary_and_records(info)
    direction = _policy_view_direction(yaw_pitch)
    if not direction:
        return {
            "present": False,
            "name": None,
            "source": "local_non_air_world_blocks",
            "available": bool(block_records),
            "parse_failed": bool(voxel_summary.get("parse_failed")),
        }

    player_fraction = _player_block_fraction(position)
    if player_fraction is None:
        return {
            "present": False,
            "name": None,
            "source": "local_crosshair_raycast",
            "available": bool(block_records),
            "parse_failed": bool(voxel_summary.get("parse_failed")),
            "failure_reason": "player_position_fraction_unavailable",
        }

    best_hit: Optional[Dict[str, Any]] = None
    for record in block_records:
        relative = _direction_to_record(position, record)
        if not relative:
            continue
        cell = _raycast_record_cell(record, relative, player_fraction)
        bounds = _voxel_cell_aabb(cell, player_fraction)
        intersection = _raycast_block_intersection(bounds, direction)
        if intersection is None:
            continue
        hit_distance, hit_position, hit_face = intersection
        if hit_distance > POLICY_RAYCAST_MAX_DISTANCE:
            continue
        center = _voxel_aabb_center(bounds)
        center_direction = {
            "dx": center[0],
            "dy": center[1] - VISIBLE_VOXEL_EYE_Y,
            "dz": center[2],
        }
        face_center = _raycast_face_center(bounds, hit_face)
        face_center_direction = {
            "dx": face_center[0],
            "dy": face_center[1] - VISIBLE_VOXEL_EYE_Y,
            "dz": face_center[2],
        }
        center_distance = _direction_distance(center_direction)
        candidate = {
            "hit_distance": hit_distance,
            "center_distance": center_distance,
            "cell": cell,
            "record": record,
            "relative": relative,
            "hit_position": hit_position,
            "hit_face": hit_face,
            "bounds": bounds,
            "center": center,
            "center_direction": center_direction,
            "face_center": face_center,
            "face_center_direction": face_center_direction,
        }
        if best_hit is None or (
            candidate["hit_distance"],
            candidate["center_distance"],
        ) < (
            best_hit["hit_distance"],
            best_hit["center_distance"],
        ):
            best_hit = candidate

    if best_hit is not None:
        hit_distance = float(best_hit["hit_distance"])
        center_distance = float(best_hit["center_distance"])
        cell = best_hit["cell"]
        record = best_hit["record"]
        hit_position = best_hit["hit_position"]
        hit_face = best_hit["hit_face"]
        bounds = best_hit["bounds"]
        center = best_hit["center"]
        center_direction = best_hit["center_direction"]
        face_center = best_hit["face_center"]
        face_center_direction = best_hit["face_center_direction"]
        compact = _policy_local_block_record(
            record, position, yaw_pitch, center_distance
        )
        center_angle_error_detail = _angle_error_to_direction(
            yaw_pitch, center_direction
        )
        center_angle_error = (
            center_angle_error_detail.get("combined_error")
            if isinstance(center_angle_error_detail, dict)
            else None
        )
        face_center_angle_error_detail = _angle_error_to_direction(
            yaw_pitch, face_center_direction
        )
        face_center_angle_error = (
            face_center_angle_error_detail.get("combined_error")
            if isinstance(face_center_angle_error_detail, dict)
            else None
        )
        compact.update(
            {
                "present": True,
                "hit_distance": hit_distance,
                "hit_position": {
                    "dx": hit_position[0],
                    "dy": hit_position[1],
                    "dz": hit_position[2],
                },
                "hit_face": hit_face,
                "hit_face_center": {
                    "dx": face_center[0],
                    "dy": face_center[1],
                    "dz": face_center[2],
                },
                "hit_face_center_direction": face_center_direction,
                "cell": {"dx": cell[0], "dy": cell[1], "dz": cell[2]},
                "source": "local_crosshair_raycast",
                "raycast_method": "ray_aabb_intersection",
                "raycast_bounds_source": "player_fractional_voxel_aabb",
                "raycast_bounds": {
                    "x": [bounds[0][0], bounds[0][1]],
                    "y": [bounds[1][0], bounds[1][1]],
                    "z": [bounds[2][0], bounds[2][1]],
                },
                "raycast_center": {
                    "dx": center[0],
                    "dy": center[1],
                    "dz": center[2],
                },
                "raycast_center_direction": center_direction,
                "player_block_fraction": (
                    {
                        "x": player_fraction[0],
                        "y": player_fraction[1],
                        "z": player_fraction[2],
                    }
                    if player_fraction is not None
                    else None
                ),
                "available": True,
                "parse_failed": bool(voxel_summary.get("parse_failed")),
                "center_angle_error": center_angle_error,
                "center_angle_error_detail": center_angle_error_detail,
                "face_center_angle_error": face_center_angle_error,
                "face_center_angle_error_detail": face_center_angle_error_detail,
                "angle_error": 0.0,
                "angle_error_detail": {
                    "yaw_error": 0.0,
                    "pitch_error": 0.0,
                    "combined_error": 0.0,
                    "source": "ray_aabb_intersection",
                },
            }
        )
        return json_safe(compact)

    return {
        "present": False,
        "name": None,
        "source": "local_crosshair_raycast",
        "available": bool(block_records),
        "parse_failed": bool(voxel_summary.get("parse_failed")),
    }


def _raycast_block_intersection(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    direction: Tuple[float, float, float],
) -> Optional[Tuple[float, Tuple[float, float, float], Optional[str]]]:
    eye = (0.0, VISIBLE_VOXEL_EYE_Y, 0.0)
    center = _voxel_aabb_center(bounds)
    center_vector = (center[0] - eye[0], center[1] - eye[1], center[2] - eye[2])
    if _dot3(center_vector, direction) <= 1e-6:
        return None
    hit = _ray_aabb_intersection(eye, direction, bounds)
    if hit is None:
        return None
    distance, _exit_distance = hit
    hit_position = (
        eye[0] + direction[0] * distance,
        eye[1] + direction[1] * distance,
        eye[2] + direction[2] * distance,
    )
    return distance, hit_position, _raycast_hit_face(hit_position, bounds)


def _voxel_cell_aabb(
    cell: Tuple[int, int, int],
    fraction: Tuple[float, float, float],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    return (
        (float(cell[0]) - fraction[0], float(cell[0]) + 1.0 - fraction[0]),
        (float(cell[1]) - fraction[1], float(cell[1]) + 1.0 - fraction[1]),
        (float(cell[2]) - fraction[2], float(cell[2]) + 1.0 - fraction[2]),
    )


def _voxel_aabb_center(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> Tuple[float, float, float]:
    return (
        (bounds[0][0] + bounds[0][1]) * 0.5,
        (bounds[1][0] + bounds[1][1]) * 0.5,
        (bounds[2][0] + bounds[2][1]) * 0.5,
    )


def _raycast_record_cell(
    record: Dict[str, Any],
    relative: Dict[str, float],
    player_fraction: Tuple[float, float, float],
) -> Tuple[int, int, int]:
    raw_cell = _relative_xyz_from_any(record.get("relative_position"))
    if raw_cell:
        return (int(raw_cell["x"]), int(raw_cell["y"]), int(raw_cell["z"]))
    return (
        int(math.floor(float(relative["dx"]) + player_fraction[0])),
        int(math.floor(float(relative["dy"]) + player_fraction[1])),
        int(math.floor(float(relative["dz"]) + player_fraction[2])),
    )


def _player_block_fraction(
    position: Dict[str, Optional[float]]
) -> Optional[Tuple[float, float, float]]:
    values = [_safe_float(position.get(key)) for key in ("x", "y", "z")]
    if any(value is None for value in values):
        return None
    x, y, z = values
    return (x - math.floor(x), y - math.floor(y), z - math.floor(z))


def _raycast_hit_face(
    hit_position: Tuple[float, float, float],
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> Optional[str]:
    names = (("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max"))
    best_face: Optional[str] = None
    best_error = float("inf")
    for axis, (low, high) in enumerate(bounds):
        low_error = abs(hit_position[axis] - low)
        if low_error < best_error:
            best_error = low_error
            best_face = names[axis][0]
        high_error = abs(hit_position[axis] - high)
        if high_error < best_error:
            best_error = high_error
            best_face = names[axis][1]
    return best_face if best_error <= 1e-5 else None


def _raycast_face_center(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    hit_face: Optional[str],
) -> Tuple[float, float, float]:
    center = list(_voxel_aabb_center(bounds))
    face_axes = {
        "x_min": (0, bounds[0][0]),
        "x_max": (0, bounds[0][1]),
        "y_min": (1, bounds[1][0]),
        "y_max": (1, bounds[1][1]),
        "z_min": (2, bounds[2][0]),
        "z_max": (2, bounds[2][1]),
    }
    face_axis = face_axes.get(str(hit_face or ""))
    if face_axis is None:
        return (center[0], center[1], center[2])
    axis, value = face_axis
    center[axis] = value
    return (center[0], center[1], center[2])


def _ray_aabb_intersection(
    origin: Tuple[float, float, float],
    direction: Tuple[float, float, float],
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    t_min = -float("inf")
    t_max = float("inf")
    for axis in range(3):
        low, high = bounds[axis]
        ray_origin = origin[axis]
        ray_direction = direction[axis]
        if abs(ray_direction) <= 1e-9:
            if ray_origin < low or ray_origin > high:
                return None
            continue
        near = (low - ray_origin) / ray_direction
        far = (high - ray_origin) / ray_direction
        if near > far:
            near, far = far, near
        t_min = max(t_min, near)
        t_max = min(t_max, far)
        if t_min > t_max:
            return None
    if t_max < 0.0:
        return None
    return max(0.0, t_min), t_max


def _dot3(
    first: Tuple[float, float, float], second: Tuple[float, float, float]
) -> float:
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2]


def _policy_view_direction(
    yaw_pitch: Dict[str, Optional[float]]
) -> Optional[Tuple[float, float, float]]:
    yaw = _safe_float(yaw_pitch.get("yaw"))
    pitch = _safe_float(yaw_pitch.get("pitch"))
    if yaw is None or pitch is None:
        return None
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    horizontal = math.cos(pitch)
    return (-math.sin(yaw) * horizontal, -math.sin(pitch), math.cos(yaw) * horizontal)


def _policy_break_feedback(
    previous_info: Dict[str, Any], current_info: Dict[str, Any]
) -> Dict[str, Any]:
    previous_inventory = previous_info.get("inventory", {})
    current_inventory = current_info.get("inventory", {})
    previous_wood = _inventory_count(
        previous_inventory, ["log", "wood", "stem", "hyphae", "planks"]
    )
    current_wood = _inventory_count(
        current_inventory, ["log", "wood", "stem", "hyphae", "planks"]
    )
    previous_raycast = (
        previous_info.get("raycast_block")
        if isinstance(previous_info.get("raycast_block"), dict)
        else {}
    )
    current_raycast = (
        current_info.get("raycast_block")
        if isinstance(current_info.get("raycast_block"), dict)
        else {}
    )
    previous_name = str(previous_raycast.get("name") or "")
    current_name = str(current_raycast.get("name") or "")
    previous_target_was_wood = _name_contains_any(
        previous_name, ["log", "wood", "stem", "hyphae"]
    )
    current_target_is_wood = _name_contains_any(
        current_name, ["log", "wood", "stem", "hyphae"]
    )
    removed = False
    previous_position = previous_raycast.get("position")
    if previous_target_was_wood and previous_position:
        _summary, block_records = _voxel_summary_and_records(current_info)
        removed = not _policy_position_present(block_records, previous_position)
    return json_safe(
        {
            "available": True,
            "wood_inventory_before": previous_wood,
            "wood_inventory_after": current_wood,
            "wood_inventory_delta": current_wood - previous_wood,
            "previous_raycast_name": previous_name or None,
            "previous_raycast_position": previous_position
            if previous_position
            else None,
            "current_raycast_name": current_name or None,
            "previous_target_was_wood": previous_target_was_wood,
            "current_target_is_wood": current_target_is_wood,
            "previous_target_removed": bool(removed),
            "wood_break_observed": (current_wood > previous_wood) or bool(removed),
        }
    )


def _policy_position_present(
    block_records: List[Dict[str, Any]], position: Any
) -> bool:
    target = _position_xyz_from_any(position)
    if not target:
        return False
    target_key = _policy_position_key(target)
    for record in block_records:
        record_key = _policy_position_key(
            _position_xyz_from_any(record.get("position"))
        )
        if record_key and record_key == target_key:
            return True
    return False


def _policy_position_key(position: Dict[str, float]) -> Optional[Tuple[int, int, int]]:
    if not position:
        return None
    values = [_safe_float(position.get(key)) for key in ("x", "y", "z")]
    if any(value is None for value in values):
        return None
    return tuple(int(math.floor(value + 0.5)) for value in values)


def _policy_target_memory(
    info: Dict[str, Any], target: Dict[str, Any]
) -> Dict[str, Any]:
    stage = str(info.get("stage") or "")
    step = int(info.get("step") or 0)
    previous = (
        info.get("wood_target_memory")
        if isinstance(info.get("wood_target_memory"), dict)
        else {}
    )
    if stage == "collect_logs" and bool(target.get("present")):
        return json_safe(
            {
                "available": True,
                "stale": False,
                "last_seen_step": step,
                "expires_step": step + POLICY_TARGET_MEMORY_STEPS,
                "target": target,
                "source": "local_target_block",
            }
        )

    expires = (
        int(previous.get("expires_step") or -1) if isinstance(previous, dict) else -1
    )
    if stage == "collect_logs" and previous and step <= expires:
        memory = dict(previous)
        memory["stale"] = True
        memory["stale_steps"] = max(0, step - int(memory.get("last_seen_step") or step))
        return json_safe(memory)

    return {
        "available": False,
        "stale": False,
        "target": {},
        "source": "local_target_block",
    }


def _position_xyz_from_info(info: Dict[str, Any]) -> Dict[str, Optional[float]]:
    raw = info.get("position")
    coords = _coords_from_position_value(raw)
    for key in ("x", "y", "ypos", "z"):
        if key in info:
            coords.setdefault(key, info.get(key))
    result: Dict[str, Optional[float]] = {}
    for key in ("x", "y", "z"):
        source_key = (
            "ypos" if key == "y" and "y" not in coords and "ypos" in coords else key
        )
        result[key] = _safe_float(coords.get(source_key))
    return result if any(value is not None for value in result.values()) else {}


def _extract_yaw_pitch(info: Dict[str, Any]) -> Dict[str, Optional[float]]:
    env_info = _runtime_env_info(info)
    candidates: List[Dict[str, Any]] = [env_info]
    for key in (
        "location_stats",
        "locationStats",
        "position",
        "pos",
        "player_pos",
        "playerPos",
    ):
        value = env_info.get(key)
        if isinstance(value, dict):
            candidates.append(value)
    candidates.append(info)
    result: Dict[str, Optional[float]] = {"yaw": None, "pitch": None}
    for candidate in candidates:
        for target_key, names in (
            ("yaw", ("yaw", "rotation_yaw", "rotationYaw")),
            ("pitch", ("pitch", "rotation_pitch", "rotationPitch")),
        ):
            if result[target_key] is not None:
                continue
            for name in names:
                if name in candidate:
                    result[target_key] = _safe_float(candidate.get(name))
    return result


def _runtime_env_info(info: Dict[str, Any]) -> Dict[str, Any]:
    debug = info.get("runtime_debug_info")
    if not isinstance(debug, dict):
        return {}
    env_info = debug.get("env_info")
    return env_info if isinstance(env_info, dict) else {}


def _voxel_summary_and_records(
    info: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    debug = info.get("runtime_debug_info")
    if not isinstance(debug, dict):
        return {
            "available": False,
            "parse_failed": False,
            "source_paths": [],
            "block_counts": {},
            "sample_blocks": [],
        }, []
    precomputed_summary = debug.get("voxel_summary")
    precomputed_records = debug.get("voxel_records")
    if isinstance(precomputed_summary, dict) and isinstance(precomputed_records, list):
        return precomputed_summary, precomputed_records
    source_values = _find_debug_values(
        debug,
        (
            "voxel",
            "nearby_block",
            "nearby_blocks",
            "block_map",
            "block_info",
            "nearby_resource",
        ),
    )
    records: List[Dict[str, Any]] = []
    source_paths: List[str] = []
    for path, value in source_values[:16]:
        source_paths.append(path)
        records.extend(
            _extract_block_records(value, path=path, limit=256 - len(records))
        )
        if len(records) >= 256:
            break
    counts: Counter[str] = Counter()
    for record in records:
        name = str(record.get("name") or "unknown")
        counts[name] += 1
    return (
        {
            "available": bool(records),
            "parse_failed": bool(source_values and not records),
            "source_paths": source_paths,
            "total_block_records": len(records),
            "block_counts": dict(counts.most_common(32)),
            "sample_blocks": records[:24],
        },
        records,
    )


def _voxel_summary_and_records_from_env_info(
    env_info: Dict[str, Any],
    requested_range: List[int],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not isinstance(env_info, dict) or "voxels" not in env_info:
        return (
            {
                "available": False,
                "parse_failed": False,
                "source_paths": [],
                "requested_range": list(requested_range),
                "total_block_records": 0,
                "block_counts": {},
                "sample_blocks": [],
            },
            [],
        )

    position = _coords_from_position_value(
        env_info.get("player_pos") or env_info.get("location_stats") or {}
    )
    voxel_shape = _mine_studio_voxel_shape(
        env_info.get("voxels"),
        requested_range,
    )
    records = _extract_mine_studio_voxel_records(
        env_info.get("voxels"),
        position=position,
        requested_range=requested_range,
        source="env_info.voxels",
        limit=VOXEL_RECORD_LIMIT,
    )
    for record in records:
        record["requested_range"] = list(requested_range)
    return (
        {
            "available": bool(records),
            "parse_failed": voxel_shape is None,
            "source_paths": ["env_info.voxels"],
            "requested_range": list(requested_range),
            "shape": voxel_shape,
            "total_block_records": len(records),
            "block_counts": {},
            "sample_blocks": [],
            "record_detail": "visible_voxel_records_only",
        },
        records,
    )


def _extract_mine_studio_voxel_records(
    value: Any,
    position: Dict[str, Any],
    requested_range: List[int],
    source: str,
    limit: int,
) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []
    if isinstance(value, (list, tuple)):
        return _extract_flat_voxel_records(
            value,
            position=position,
            requested_range=requested_range,
            source=source,
            limit=limit,
        )
    if not isinstance(value, dict):
        return []
    if "block_name" not in value:
        return _extract_voxel_mapping_records(value, source=source, limit=limit)

    import numpy as np

    block_names = np.asarray(value.get("block_name"))

    if block_names.ndim != 3:
        return []

    x0, _x1, y0, _y1, z0, _z1 = [int(item) for item in requested_range]
    origin = _position_xyz_from_any(position)
    records: List[Dict[str, Any]] = []
    for ix in range(block_names.shape[0]):
        for iy in range(block_names.shape[1]):
            for iz in range(block_names.shape[2]):
                name = _normalize_block_name(block_names[ix, iy, iz])
                if not name or name in {"air", "cave_air", "void_air"}:
                    continue
                dx = x0 + ix
                dy = y0 + iy
                dz = z0 + iz
                record_position: Dict[str, Any]
                if origin:
                    record_position = {
                        "x": float(origin["x"]) + dx,
                        "y": float(origin["y"]) + dy,
                        "z": float(origin["z"]) + dz,
                    }
                else:
                    record_position = {"dx": dx, "dy": dy, "dz": dz}
                records.append(
                    {
                        "name": name,
                        "position": record_position,
                        "relative_position": {"dx": dx, "dy": dy, "dz": dz},
                        "source": f"{source}.block_name[{ix}][{iy}][{iz}]",
                    }
                )
                if len(records) >= limit:
                    return records
    return records


def _extract_flat_voxel_records(
    values: Any,
    position: Dict[str, Any],
    requested_range: List[int],
    source: str,
    limit: int,
) -> List[Dict[str, Any]]:
    if limit <= 0:
        return []
    flat_values = list(values)

    x0, x1, y0, y1, z0, z1 = [int(item) for item in requested_range]
    x_count = x1 - x0 + 1
    y_count = y1 - y0 + 1
    z_count = z1 - z0 + 1
    expected = x_count * y_count * z_count
    if expected <= 0 or len(flat_values) != expected:
        return _extract_voxel_sequence_records(flat_values, source=source, limit=limit)

    origin = _position_xyz_from_any(position)
    records: List[Dict[str, Any]] = []
    idx = 0
    for iy in range(y_count):
        for iz in range(z_count):
            for ix in range(x_count):
                name = _normalize_block_name(flat_values[idx])
                idx += 1
                if not name or name in {"air", "cave_air", "void_air"}:
                    continue
                dx = x0 + ix
                dy = y0 + iy
                dz = z0 + iz
                records.append(
                    _voxel_record(
                        name=name,
                        origin=origin,
                        dx=dx,
                        dy=dy,
                        dz=dz,
                        source=f"{source}[{idx - 1}]",
                    )
                )
                if len(records) >= limit:
                    return records
    return records


def _extract_voxel_sequence_records(
    values: List[Any], source: str, limit: int
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx, item in enumerate(values[:limit]):
        if isinstance(item, dict):
            name = (
                _block_name_from_explicit_voxel_mapping(item)
                if source.startswith("env_info.voxels")
                else _block_name_from_mapping(item)
            )
            if not name:
                continue
            records.append(
                {
                    "name": name,
                    "position": _block_position_from_mapping(item),
                    "source": f"{source}[{idx}]",
                }
            )
            continue
        name = _normalize_block_name(item)
        if name and name not in {"air", "cave_air", "void_air"}:
            records.append({"name": name, "position": {}, "source": f"{source}[{idx}]"})
    return records


def _extract_voxel_mapping_records(
    value: Dict[str, Any], source: str, limit: int
) -> List[Dict[str, Any]]:
    if "type" in value or "name" in value or "block" in value:
        name = (
            _block_name_from_explicit_voxel_mapping(value)
            if source.startswith("env_info.voxels")
            else _block_name_from_mapping(value)
        )
        if name:
            return [
                {
                    "name": name,
                    "position": _block_position_from_mapping(value),
                    "source": source,
                }
            ]
    return _extract_block_records(value, path=source, limit=limit)


def _voxel_record(
    name: str,
    origin: Dict[str, float],
    dx: int,
    dy: int,
    dz: int,
    source: str,
) -> Dict[str, Any]:
    if origin:
        position: Dict[str, Any] = {
            "x": float(origin["x"]) + dx,
            "y": float(origin["y"]) + dy,
            "z": float(origin["z"]) + dz,
        }
    else:
        position = {"dx": dx, "dy": dy, "dz": dz}
    return {
        "name": name,
        "position": position,
        "relative_position": {"dx": dx, "dy": dy, "dz": dz},
        "source": source,
    }


def _mine_studio_voxel_shape(
    value: Any, requested_range: List[int]
) -> Optional[List[int]]:
    if isinstance(value, (list, tuple)):
        x0, x1, y0, y1, z0, z1 = [int(item) for item in requested_range]
        expected_shape = [x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1]
        expected = expected_shape[0] * expected_shape[1] * expected_shape[2]
        return expected_shape if len(value) == expected else [len(value)]
    if not isinstance(value, dict) or "block_name" not in value:
        return None
    import numpy as np

    block_names = np.asarray(value.get("block_name"))
    if block_names.ndim != 3:
        return None
    return [int(item) for item in block_names.shape]


def _normalize_block_name(value: Any) -> str:
    text = str(value)
    if text.startswith("b'") and text.endswith("'"):
        text = text[2:-1]
    return text.split(":")[-1].lower()


def _find_debug_values(
    value: Any, patterns: Tuple[str, ...], prefix: str = "", depth: int = 0
) -> List[Tuple[str, Any]]:
    if depth > 5:
        return []
    matches: List[Tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = _normalize_info_key(str(key))
            path = f"{prefix}.{key}" if prefix else str(key)
            if any(pattern in key_text for pattern in patterns):
                matches.append((path, item))
            matches.extend(_find_debug_values(item, patterns, path, depth + 1))
    elif isinstance(value, list):
        for idx, item in enumerate(value[:64]):
            path = f"{prefix}[{idx}]"
            matches.extend(_find_debug_values(item, patterns, path, depth + 1))
    return matches


def _extract_block_records(
    value: Any, path: str = "", limit: int = 256, depth: int = 0
) -> List[Dict[str, Any]]:
    if limit <= 0 or depth > 5:
        return []
    records: List[Dict[str, Any]] = []
    if isinstance(value, dict):
        name = _block_name_from_mapping(value)
        position = _block_position_from_mapping(value)
        if name:
            records.append({"name": name, "position": position, "source": path})
            if len(records) >= limit:
                return records
        for key, item in value.items():
            key_name = str(key).split(":")[-1].lower()
            if _looks_like_block_name(key_name):
                if isinstance(item, list):
                    for idx, entry in enumerate(item[: max(0, limit - len(records))]):
                        records.append(
                            {
                                "name": key_name,
                                "position": _coords_from_position_value(entry)
                                or _block_position_from_mapping(entry),
                                "source": f"{path}.{key}[{idx}]",
                            }
                        )
                        if len(records) >= limit:
                            return records
                elif isinstance(item, dict):
                    records.append(
                        {
                            "name": key_name,
                            "position": _coords_from_position_value(item)
                            or _block_position_from_mapping(item),
                            "source": f"{path}.{key}",
                        }
                    )
                    if len(records) >= limit:
                        return records
            records.extend(
                _extract_block_records(
                    item,
                    f"{path}.{key}" if path else str(key),
                    limit - len(records),
                    depth + 1,
                )
            )
            if len(records) >= limit:
                return records
    elif isinstance(value, list):
        for idx, item in enumerate(value[: min(len(value), limit)]):
            records.extend(
                _extract_block_records(
                    item, f"{path}[{idx}]", limit - len(records), depth + 1
                )
            )
            if len(records) >= limit:
                return records
    return records


def _block_name_from_mapping(value: Dict[str, Any]) -> Optional[str]:
    for key in ("name", "type", "block", "block_type", "blockType", "id", "material"):
        item = value.get(key)
        if isinstance(item, str) and _looks_like_block_name(item):
            return item.split(":")[-1].lower()
    return None


def _block_name_from_explicit_voxel_mapping(value: Dict[str, Any]) -> Optional[str]:
    for key in ("name", "type", "block", "block_type", "blockType", "id", "material"):
        item = value.get(key)
        if not isinstance(item, str):
            continue
        name = _normalize_block_name(item)
        if name and name not in {"air", "cave_air", "void_air"}:
            return name
    return None


def _block_position_from_mapping(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    for key in ("position", "pos", "location", "xyz"):
        coords = _coords_from_position_value(value.get(key))
        if coords:
            return coords
    return _coords_from_position_value(value)


def _looks_like_block_name(name: str) -> bool:
    text = str(name).split(":")[-1].lower()
    block_terms = (
        "log",
        "wood",
        "stem",
        "hyphae",
        "stone",
        "ore",
        "diamond",
        "iron",
        "lava",
        "water",
        "cobblestone",
        "deepslate",
        "dirt",
        "sand",
        "gravel",
    )
    return any(term in text for term in block_terms)


def _visible_voxel_records(
    position: Dict[str, Optional[float]],
    yaw_pitch: Dict[str, Optional[float]],
    block_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    yaw = _safe_float(yaw_pitch.get("yaw"))
    pitch = _safe_float(yaw_pitch.get("pitch"))
    if yaw is None or pitch is None:
        return []
    player_fraction = _player_block_fraction(position)
    if player_fraction is None:
        return []

    records_with_geometry: List[
        Tuple[
            Dict[str, Any],
            Tuple[int, int, int],
            Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
            Dict[str, float],
            float,
        ]
    ] = []
    occupied: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for record in block_records:
        direction = _record_relative_direction(record, position)
        if not direction:
            continue
        cell = _raycast_record_cell(record, direction, player_fraction)
        bounds = _voxel_cell_aabb(cell, player_fraction)
        center = _voxel_aabb_center(bounds)
        center_direction = {
            "dx": center[0],
            "dy": center[1] - VISIBLE_VOXEL_EYE_Y,
            "dz": center[2],
        }
        distance = _direction_distance(center_direction)
        if distance <= 0.0:
            continue
        occupied.setdefault(cell, record)
        records_with_geometry.append((record, cell, bounds, center_direction, distance))

    records_with_geometry.sort(key=lambda item: item[4])
    visible_by_cell: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for (
        record,
        target_cell,
        bounds,
        center_direction,
        distance,
    ) in records_with_geometry:
        if target_cell in visible_by_cell:
            continue
        if not _aabb_intersects_screen_frustum(bounds, yaw, pitch):
            continue
        visible_samples = _screen_visible_aabb_samples(
            bounds, yaw, pitch, target_cell, occupied, player_fraction
        )
        if not visible_samples:
            continue
        angle_error = _angle_error_to_direction(
            {"yaw": yaw, "pitch": pitch}, center_direction
        )
        screen_bounds = _screen_sample_bounds(visible_samples)
        nearest_sample_distance = min(
            float(sample.get("distance") or distance) for sample in visible_samples
        )
        visible_by_cell[target_cell] = _visible_voxel_policy_record(
            record,
            target_cell,
            center_direction,
            distance,
            angle_error,
            visibility="screen_visible",
            screen_bounds=screen_bounds,
            screen_sample_count=len(visible_samples),
            nearest_sample_distance=nearest_sample_distance,
        )

    visible = sorted(
        visible_by_cell.values(), key=lambda item: float(item.get("distance") or 9999.0)
    )
    return visible[:VISIBLE_VOXEL_RECORD_LIMIT]


def _aabb_intersects_screen_frustum(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    yaw: float,
    pitch: float,
) -> bool:
    tan_x, tan_y = _minecraft_projection_tangents()
    camera_points = [
        _camera_space_from_point(point, yaw, pitch) for point in _aabb_corners(bounds)
    ]
    planes = (
        lambda point: point[2] - VISIBLE_VOXEL_NEAR_PLANE,
        lambda point: point[0] + point[2] * tan_x,
        lambda point: -point[0] + point[2] * tan_x,
        lambda point: point[1] + point[2] * tan_y,
        lambda point: -point[1] + point[2] * tan_y,
    )
    for plane in planes:
        if all(plane(point) < -1e-6 for point in camera_points):
            return False
    return True


def _screen_visible_aabb_samples(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    yaw: float,
    pitch: float,
    target_cell: Tuple[int, int, int],
    occupied: Dict[Tuple[int, int, int], Dict[str, Any]],
    player_fraction: Tuple[float, float, float],
) -> List[Dict[str, float]]:
    visible_samples: List[Dict[str, float]] = []
    for point in _aabb_surface_sample_points(bounds):
        projected = _project_world_point_to_screen(point, yaw, pitch)
        if projected is None:
            continue
        if _voxel_point_occluded_by_dda(point, target_cell, occupied, player_fraction):
            continue
        visible_samples.append(projected)
    return visible_samples


def _minecraft_projection_tangents() -> Tuple[float, float]:
    tan_y = math.tan(math.radians(VISIBLE_VOXEL_VERTICAL_FOV_DEGREES) * 0.5)
    tan_x = tan_y * (VISIBLE_VOXEL_SCREEN_WIDTH / VISIBLE_VOXEL_SCREEN_HEIGHT)
    return tan_x, tan_y


def _camera_space_from_point(
    point: Tuple[float, float, float], yaw: float, pitch: float
) -> Tuple[float, float, float]:
    vx = point[0]
    vy = point[1] - VISIBLE_VOXEL_EYE_Y
    vz = point[2]
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    cos_yaw = math.cos(yaw_rad)
    sin_yaw = math.sin(yaw_rad)
    x_yaw = vx * cos_yaw + vz * sin_yaw
    z_yaw = -vx * sin_yaw + vz * cos_yaw
    cos_pitch = math.cos(pitch_rad)
    sin_pitch = math.sin(pitch_rad)
    y_pitch = vy * cos_pitch + z_yaw * sin_pitch
    z_pitch = -vy * sin_pitch + z_yaw * cos_pitch
    return x_yaw, y_pitch, z_pitch


def _project_world_point_to_screen(
    point: Tuple[float, float, float],
    yaw: float,
    pitch: float,
) -> Optional[Dict[str, float]]:
    camera_point = _camera_space_from_point(point, yaw, pitch)
    x_cam, y_cam, z_cam = camera_point
    if z_cam <= VISIBLE_VOXEL_NEAR_PLANE:
        return None
    tan_x, tan_y = _minecraft_projection_tangents()
    x_ndc = x_cam / (z_cam * tan_x)
    y_ndc = y_cam / (z_cam * tan_y)
    if x_ndc < -1.0 or x_ndc > 1.0 or y_ndc < -1.0 or y_ndc > 1.0:
        return None
    pixel_x = (x_ndc * 0.5 + 0.5) * VISIBLE_VOXEL_SCREEN_WIDTH
    pixel_y = (0.5 - y_ndc * 0.5) * VISIBLE_VOXEL_SCREEN_HEIGHT
    eye = (0.0, VISIBLE_VOXEL_EYE_Y, 0.0)
    distance = math.sqrt(
        (point[0] - eye[0]) * (point[0] - eye[0])
        + (point[1] - eye[1]) * (point[1] - eye[1])
        + (point[2] - eye[2]) * (point[2] - eye[2])
    )
    return {"x": pixel_x, "y": pixel_y, "distance": distance}


def _screen_sample_bounds(samples: List[Dict[str, float]]) -> Dict[str, float]:
    xs = [float(sample["x"]) for sample in samples if "x" in sample]
    ys = [float(sample["y"]) for sample in samples if "y" in sample]
    if not xs or not ys:
        return {}
    return {
        "x_min": max(0.0, min(xs)),
        "x_max": min(float(VISIBLE_VOXEL_SCREEN_WIDTH), max(xs)),
        "y_min": max(0.0, min(ys)),
        "y_max": min(float(VISIBLE_VOXEL_SCREEN_HEIGHT), max(ys)),
    }


def _aabb_corners(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> List[Tuple[float, float, float]]:
    return [
        (x, y, z)
        for x in (bounds[0][0], bounds[0][1])
        for y in (bounds[1][0], bounds[1][1])
        for z in (bounds[2][0], bounds[2][1])
    ]


def _aabb_surface_sample_points(
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> List[Tuple[float, float, float]]:
    ratios = (0.0, 0.25, 0.5, 0.75, 1.0)
    xs = [bounds[0][0] + (bounds[0][1] - bounds[0][0]) * ratio for ratio in ratios]
    ys = [bounds[1][0] + (bounds[1][1] - bounds[1][0]) * ratio for ratio in ratios]
    zs = [bounds[2][0] + (bounds[2][1] - bounds[2][0]) * ratio for ratio in ratios]
    points = set()
    for x in xs:
        for y in ys:
            points.add((x, y, bounds[2][0]))
            points.add((x, y, bounds[2][1]))
    for x in xs:
        for z in zs:
            points.add((x, bounds[1][0], z))
            points.add((x, bounds[1][1], z))
    for y in ys:
        for z in zs:
            points.add((bounds[0][0], y, z))
            points.add((bounds[0][1], y, z))
    return list(points)


def _voxel_point_occluded_by_dda(
    point: Tuple[float, float, float],
    target_cell: Tuple[int, int, int],
    occupied: Dict[Tuple[int, int, int], Dict[str, Any]],
    player_fraction: Tuple[float, float, float],
) -> bool:
    eye = (0.0, VISIBLE_VOXEL_EYE_Y, 0.0)
    vector = (point[0] - eye[0], point[1] - eye[1], point[2] - eye[2])
    distance = math.sqrt(
        vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]
    )
    if distance <= 1e-8:
        return False
    direction = (vector[0] / distance, vector[1] / distance, vector[2] / distance)
    cell = list(_voxel_cell_containing_point(eye, player_fraction))
    steps = [0, 0, 0]
    t_max = [float("inf"), float("inf"), float("inf")]
    t_delta = [float("inf"), float("inf"), float("inf")]

    for axis in range(3):
        axis_direction = direction[axis]
        if axis_direction > 1e-12:
            steps[axis] = 1
            next_boundary = float(cell[axis] + 1) - player_fraction[axis]
            t_max[axis] = (next_boundary - eye[axis]) / axis_direction
            t_delta[axis] = 1.0 / axis_direction
        elif axis_direction < -1e-12:
            steps[axis] = -1
            next_boundary = float(cell[axis]) - player_fraction[axis]
            t_max[axis] = (next_boundary - eye[axis]) / axis_direction
            t_delta[axis] = -1.0 / axis_direction

    max_param = distance + 1e-6
    checked: set[Tuple[int, int, int]] = set()
    while min(t_max) <= max_param:
        axis = min(range(3), key=lambda item: t_max[item])
        cell[axis] += steps[axis]
        t_max[axis] += t_delta[axis]
        current_cell = (int(cell[0]), int(cell[1]), int(cell[2]))
        if current_cell == target_cell:
            return False
        if current_cell in checked:
            continue
        checked.add(current_cell)
        blocker = occupied.get(current_cell)
        if blocker is not None and _voxel_record_occludes(blocker):
            return True
    return False


def _voxel_cell_containing_point(
    point: Tuple[float, float, float],
    fraction: Tuple[float, float, float],
) -> Tuple[int, int, int]:
    return (
        int(math.floor(point[0] + fraction[0])),
        int(math.floor(point[1] + fraction[1])),
        int(math.floor(point[2] + fraction[2])),
    )


def _visible_voxel_policy_record(
    record: Dict[str, Any],
    cell: Tuple[int, int, int],
    direction: Dict[str, float],
    distance: float,
    angle_error: Optional[Dict[str, Optional[float]]],
    visibility: str,
    screen_bounds: Dict[str, float],
    screen_sample_count: int,
    nearest_sample_distance: float,
) -> Dict[str, Any]:
    return {
        "name": record.get("name"),
        "position": record.get("position"),
        "cell": {"dx": cell[0], "dy": cell[1], "dz": cell[2]},
        "relative_position": {
            "dx": cell[0],
            "dy": cell[1],
            "dz": cell[2],
        },
        "distance": distance,
        "nearest_visible_sample_distance": nearest_sample_distance,
        "view_angle_error": angle_error,
        "source": record.get("source"),
        "visibility": visibility,
        "screen_bounds": screen_bounds,
        "screen_sample_count": screen_sample_count,
        "projection_model": "minecraft_1_16_5_vertical_fov_70_640x360_aabb",
        "center_direction": direction,
    }


def _record_relative_direction(
    record: Dict[str, Any], position: Dict[str, Optional[float]]
) -> Optional[Dict[str, float]]:
    relative = _relative_xyz_from_any(record.get("relative_position"))
    if relative:
        return {"dx": relative["x"], "dy": relative["y"], "dz": relative["z"]}

    record_position = record.get("position")
    relative = _relative_delta_from_any(record_position)
    if relative:
        return {"dx": relative["x"], "dy": relative["y"], "dz": relative["z"]}

    coords = _position_xyz_from_any(record_position)
    if not coords:
        return None
    source = str(record.get("source") or "")
    if source.startswith("env_info.voxels") and _coords_within_requested_voxel_range(
        coords,
        record.get("requested_range"),
    ):
        return {"dx": coords["x"], "dy": coords["y"], "dz": coords["z"]}

    origin = _position_xyz_from_any(position)
    if not origin:
        return None
    coords_values = [_safe_float(coords.get(key)) for key in ("x", "y", "z")]
    origin_values = [_safe_float(origin.get(key)) for key in ("x", "y", "z")]
    if any(value is None for value in (*coords_values, *origin_values)):
        return None
    return {
        key: current - start
        for key, current, start in zip(("dx", "dy", "dz"), coords_values, origin_values)
    }


def _relative_xyz_from_any(value: Any) -> Dict[str, float]:
    if not isinstance(value, dict):
        return {}
    key_options = (("dx", "dy", "dz"), ("x", "y", "z"), ("x", "ypos", "z"))
    for x_key, y_key, z_key in key_options:
        if x_key not in value or y_key not in value or z_key not in value:
            continue
        values = [_safe_float(value[key]) for key in (x_key, y_key, z_key)]
        return (
            dict(zip(("x", "y", "z"), values))
            if all(item is not None for item in values)
            else {}
        )
    return {}


def _relative_delta_from_any(value: Any) -> Dict[str, float]:
    if not isinstance(value, dict) or not {"dx", "dy", "dz"} <= set(value):
        return {}
    values = [_safe_float(value[key]) for key in ("dx", "dy", "dz")]
    return (
        dict(zip(("x", "y", "z"), values))
        if all(item is not None for item in values)
        else {}
    )


def _coords_within_requested_voxel_range(
    coords: Dict[str, float],
    requested_range: Any,
) -> bool:
    x0, x1, y0, y1, z0, z1 = [float(item) for item in requested_range]
    return (
        x0 <= coords["x"] <= x1
        and y0 <= coords["y"] <= y1
        and z0 <= coords["z"] <= z1
    )


def _direction_distance(direction: Dict[str, float]) -> float:
    return math.sqrt(
        direction["dx"] * direction["dx"]
        + direction["dy"] * direction["dy"]
        + direction["dz"] * direction["dz"]
    )


def _angle_error_to_direction(
    yaw_pitch: Dict[str, Optional[float]],
    direction: Dict[str, float],
) -> Optional[Dict[str, Optional[float]]]:
    dx = direction["dx"]
    dy = direction["dy"]
    dz = direction["dz"]
    horizontal = math.sqrt(dx * dx + dz * dz)
    target_yaw = math.degrees(math.atan2(-dx, dz))
    target_pitch = math.degrees(math.atan2(-dy, max(horizontal, 1e-6)))
    yaw = yaw_pitch.get("yaw")
    pitch = yaw_pitch.get("pitch")
    yaw_error = (
        _wrap_angle_degrees(float(yaw) - target_yaw) if yaw is not None else None
    )
    pitch_error = float(pitch) - target_pitch if pitch is not None else None
    if yaw_error is None and pitch_error is None:
        return None
    return {
        "yaw_error": yaw_error,
        "pitch_error": pitch_error,
        "combined_error": max(abs(yaw_error or 0.0), abs(pitch_error or 0.0)),
    }


def _voxel_record_occludes(record: Dict[str, Any]) -> bool:
    name = str(record.get("name") or "").split(":")[-1].lower()
    transparent_terms = (
        "air",
        "water",
        "lava",
        "glass",
        "ice",
        "torch",
        "flower",
        "grass",
        "fern",
        "sapling",
        "vine",
        "snow",
        "seagrass",
    )
    return not any(term in name for term in transparent_terms)


def _target_diagnostics(
    stage: str,
    position: Dict[str, Optional[float]],
    yaw_pitch: Dict[str, Optional[float]],
    block_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    targets = list(STAGE_DIAGNOSTIC_CONFIG.get(stage, {}).get("target_blocks") or [])
    if not targets:
        return {
            "target_blocks": [],
            "present": None,
            "nearest_distance": None,
            "direction": None,
            "angle_error": None,
        }
    matches = [
        record
        for record in block_records
        if _name_contains_any(str(record.get("name") or ""), targets)
    ]
    nearest = _nearest_record(position, matches)
    direction = _direction_to_record(position, nearest) if nearest else None
    angle_error = (
        _angle_error_to_record(position, yaw_pitch, nearest) if nearest else None
    )
    return {
        "target_blocks": targets,
        "present": bool(matches),
        "count": len(matches),
        "nearest_distance": nearest.get("distance") if nearest else None,
        "nearest_block": nearest.get("name") if nearest else None,
        "direction": direction,
        "angle_error": angle_error.get("combined_error")
        if isinstance(angle_error, dict)
        else None,
        "angle_error_detail": angle_error,
    }


def _nearest_record(
    position: Dict[str, Optional[float]], records: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    best: Optional[Dict[str, Any]] = None
    for record in records:
        distance = _distance_to_record(position, record)
        if distance is None:
            continue
        candidate = dict(record)
        candidate["distance"] = distance
        if best is None or distance < float(best.get("distance", 10**9)):
            best = candidate
    return best


def _distance_to_record(
    position: Dict[str, Optional[float]], record: Dict[str, Any]
) -> Optional[float]:
    direction = _record_relative_direction(record, position)
    if direction:
        return _direction_distance(direction)
    return _distance_between_positions(position, record.get("position"))


def _direction_to_record(
    position: Dict[str, Optional[float]], record: Optional[Dict[str, Any]]
) -> Optional[Dict[str, float]]:
    if not record:
        return None
    direction = _record_relative_direction(record, position)
    if direction:
        return direction
    target = _position_xyz_from_any(record.get("position"))
    origin = _position_xyz_from_any(position)
    if not target or not origin:
        return None
    return {
        key: target[source] - origin[source]
        for key, source in zip(("dx", "dy", "dz"), ("x", "y", "z"))
    }


def _angle_error_to_record(
    position: Dict[str, Optional[float]],
    yaw_pitch: Dict[str, Optional[float]],
    record: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Optional[float]]]:
    direction = _direction_to_record(position, record)
    if not direction:
        return None
    return _angle_error_to_direction(yaw_pitch, direction)


def _wrap_angle_degrees(value: float) -> float:
    while value > 180.0:
        value -= 360.0
    while value < -180.0:
        value += 360.0
    return value


def _name_contains_any(name: str, targets: List[str]) -> bool:
    clean = str(name).split(":")[-1].lower()
    return any(target in clean for target in targets)


def _inventory_count(info_or_inventory: Any, names: List[str]) -> int:
    inventory = (
        info_or_inventory.get("inventory")
        if isinstance(info_or_inventory, dict) and "inventory" in info_or_inventory
        else info_or_inventory
    )
    inventory = inventory or {}
    total = 0
    if isinstance(inventory, dict):
        for key, value in inventory.items():
            total += _count_inventory_entry_diag(str(key), value, names)
    elif isinstance(inventory, list):
        for value in inventory:
            total += _count_inventory_entry_diag("", value, names)
    return total


def _count_inventory_entry_diag(key: str, value: Any, names: List[str]) -> int:
    key_match = _inventory_name_matches(key, names)
    if isinstance(value, (int, float)):
        return int(value) if key_match else 0
    if isinstance(value, dict):
        item_name = str(
            value.get("type") or value.get("name") or value.get("item") or key
        )
        if _inventory_name_matches(item_name, names):
            return _safe_int(
                value.get("count") or value.get("quantity") or value.get("qty")
            ) or 1
    return 1 if key_match and value else 0


def _inventory_name_matches(name: str, names: List[str]) -> bool:
    clean = str(name).split(":")[-1].lower()
    return any(
        clean == target or clean.endswith("_" + target) or target in clean
        for target in names
    )


def _distance_between_positions(a: Any, b: Any) -> Optional[float]:
    first = _position_xyz_from_any(a)
    second = _position_xyz_from_any(b)
    if not first or not second:
        return None
    differences = [second[key] - first[key] for key in ("x", "y", "z")]
    return math.sqrt(sum(value * value for value in differences))


def _position_xyz_from_any(value: Any) -> Dict[str, float]:
    coords = _coords_from_position_value(value)
    if not coords and isinstance(value, dict):
        coords = dict(value)
    result: Dict[str, float] = {}
    for key in ("x", "y", "z"):
        source_key = (
            "ypos" if key == "y" and "y" not in coords and "ypos" in coords else key
        )
        parsed = _safe_float(coords.get(source_key))
        if parsed is not None:
            result[key] = parsed
    return result if {"x", "y", "z"} <= set(result) else {}


def _checkpoint_info(info: Dict[str, Any]) -> Dict[str, Any]:
    excluded = (
        RUNTIME_DEBUG_ONLY_INFO_KEYS | RUNTIME_PRIVATE_INFO_KEYS | {"runtime", "events"}
    )
    return json_safe(
        {
            key: _strip_debug_only_fields(value)
            for key, value in info.items()
            if not _is_protected_info_key(str(key), excluded)
        }
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        return None
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size <= 64:
            return value.tolist()
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    return str(value)


def prepare_vpt_observation(obs: Any) -> Any:
    if not isinstance(obs, dict):
        return obs

    image = obs.get("image") if obs.get("image") is not None else obs.get("pov")
    resized = _resize_vpt_image(image)

    prepared = dict(obs)
    prepared["image"] = resized
    return prepared


def _resize_vpt_image(image: Any) -> Any:
    import cv2
    import numpy as np

    array = np.asarray(image)
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if tuple(array.shape[:2]) == VPT_INPUT_RESOLUTION:
        return array
    return cv2.resize(
        array.astype("uint8"),
        (VPT_INPUT_RESOLUTION[1], VPT_INPUT_RESOLUTION[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def _extract_inventory(env_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for key in ("inventory", "inv"):
        value = env_info.get(key)
        if isinstance(value, dict):
            return json_safe(value)
    return None


def _extract_position(env_info: Dict[str, Any]) -> Any:
    for key in ("position", "pos", "location", "player_pos", "playerPos"):
        if key in env_info:
            coords = _coords_from_position_value(env_info.get(key))
            if coords:
                return json_safe(coords)
    for key in ("location_stats", "locationStats"):
        location_stats = env_info.get(key)
        if isinstance(location_stats, dict):
            for nested_key in (
                "position",
                "pos",
                "location",
                "player_pos",
                "playerPos",
            ):
                if nested_key in location_stats:
                    coords = _coords_from_position_value(location_stats.get(nested_key))
                    if coords:
                        return json_safe(coords)
            coords = _coords_from_position_value(location_stats)
            if coords:
                return json_safe(coords)
    coords = {}
    for key in ("xpos", "ypos", "zpos", "x", "y", "z"):
        if key in env_info:
            coords[key] = env_info[key]
    return json_safe(coords) if coords else None


def _extract_position_components(
    env_info: Dict[str, Any], position: Any
) -> Dict[str, Any]:
    coords: Dict[str, Any] = {}
    env_key_map = {
        "x": "x",
        "xpos": "x",
        "y": "y",
        "ypos": "ypos",
        "z": "z",
        "zpos": "z",
    }
    for source_key, target_key in env_key_map.items():
        if source_key in env_info:
            coords[target_key] = json_safe(env_info[source_key])

    for source in (
        position,
        env_info.get("player_pos"),
        env_info.get("playerPos"),
        env_info.get("location_stats"),
        env_info.get("locationStats"),
    ):
        for key, value in _coords_from_position_value(source).items():
            coords.setdefault(key, value)

    if "ypos" not in coords and "y" in coords:
        coords["ypos"] = coords["y"]
    if "y" not in coords and "ypos" in coords:
        coords["y"] = coords["ypos"]
    return coords


def _coords_from_position_value(position: Any) -> Dict[str, Any]:
    coords: Dict[str, Any] = {}
    key_map = {
        "x": "x",
        "xpos": "x",
        "y": "y",
        "ypos": "ypos",
        "z": "z",
        "zpos": "z",
    }
    if isinstance(position, dict):
        for source_key, target_key in key_map.items():
            if source_key in position:
                coords[target_key] = json_safe(position[source_key])
    elif isinstance(position, (list, tuple)) and len(position) >= 3:
        coords["x"] = json_safe(position[0])
        coords["y"] = json_safe(position[1])
        coords["z"] = json_safe(position[2])
    if "ypos" not in coords and "y" in coords:
        coords["ypos"] = coords["y"]
    if "y" not in coords and "ypos" in coords:
        coords["y"] = coords["ypos"]
    return coords


def _extract_gui_open(env_info: Dict[str, Any]) -> Optional[bool]:
    for key in ("is_gui_open", "isGuiOpen", "gui_open", "guiOpen"):
        if key in env_info:
            return bool(env_info.get(key))
    return None


def normalize_action(action: Any) -> Dict[str, Any]:
    import numpy as np

    normalized = dict(action)
    for key in ("buttons", "camera"):
        value = normalized[key]
        normalized[key] = value if hasattr(value, "ndim") else np.array([value], dtype=np.int64)
    return normalized


def with_voxel_request(
    action: Dict[str, Any],
    voxel_range: List[int],
    request_voxels: bool,
) -> Dict[str, Any]:
    requested = dict(action)
    if request_voxels:
        requested["voxels"] = list(voxel_range)
    else:
        requested["voxels"] = list(DISABLED_VOXEL_RANGE)
    return requested


def resolve_world_restore_path(checkpoint_data: Dict[str, Any]) -> Optional[str]:
    if not checkpoint_data:
        return None
    return str(Path(checkpoint_data["world_path"]).resolve())
