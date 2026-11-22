"""Shared checkpoint-pool format and latest-entry merging."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


START_STATE_POOL_FORMAT = "indexed_agent_start_state_pool"
START_STATE_ENTRY_VERSION = 2
VPT_STATE_FORMAT = "vpt_recurrent_state"
VPT_STATE_FORMAT_VERSION = 1


def make_start_state_entry(
    world_checkpoint: str | Path,
    *,
    vpt_state_path: str | Path,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "entry_version": START_STATE_ENTRY_VERSION,
        "world_checkpoint": str(world_checkpoint),
        "state": {"vpt": {
            "path": str(vpt_state_path),
            "format": VPT_STATE_FORMAT,
            "format_version": VPT_STATE_FORMAT_VERSION,
        }},
        "metadata": dict(metadata or {}),
    }


def normalize_start_state_entry(value: Any) -> dict[str, Any]:
    if value is None or value == "" or value == {}:
        return {}
    state = dict(value["state"])
    vpt = dict(state["vpt"])
    return {
        "entry_version": int(value["entry_version"]),
        "world_checkpoint": str(value["world_checkpoint"]),
        "state": {**state, "vpt": {
            "path": str(vpt["path"]),
            "format": str(vpt["format"]),
            "format_version": int(vpt["format_version"]),
        }},
        "metadata": dict(value["metadata"]),
    }


def start_state_pool_index(pool: Any) -> dict[str, dict[str, Any]]:
    if pool is None or pool == {} or pool == []:
        return {}
    if isinstance(pool, Mapping) and "format" in pool:
        items = pool["entries"].items()
    elif isinstance(pool, Mapping) and "entry_version" in pool:
        items = ((pool["world_checkpoint"], pool),)
    elif isinstance(pool, Mapping):
        items = pool.items()
    else:
        items = (("", value) for value in pool)
    result: dict[str, dict[str, Any]] = {}
    for _key, value in items:
        entry = normalize_start_state_entry(value)
        result[entry["world_checkpoint"]] = entry
    return result


def start_state_checkpoint(value: Any) -> str:
    return str(
        normalize_start_state_entry(value).get("world_checkpoint") or ""
    )


def start_state_vpt_path(value: Any) -> str:
    entry = normalize_start_state_entry(value)
    return str(entry["state"]["vpt"]["path"]) if entry else ""


def start_state_pool_manifest(
    pool: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    entries = start_state_pool_index(pool)
    return {
        "format": START_STATE_POOL_FORMAT,
        "format_version": START_STATE_ENTRY_VERSION,
        "count": len(entries),
        "metadata": dict(metadata or {}),
        "entries": entries,
    }


def merge_checkpoint_entries(
    entries: Iterable[tuple[str, str, Mapping[str, Any]]],
    *,
    target_size: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate by source key, keeping the newest entry and insertion order."""

    by_source: dict[str, tuple[str, dict[str, Any]]] = {}
    order: list[str] = []
    removed: list[dict[str, Any]] = []
    for source_key, entry_key, raw_entry in entries:
        entry = dict(raw_entry)
        if source_key in by_source:
            previous_key, previous = by_source[source_key]
            if previous_key != entry_key:
                removed.append(previous)
            order.remove(source_key)
        by_source[source_key] = (entry_key, entry)
        order.append(source_key)
    if target_size > 0 and len(order) > target_size:
        removed_sources = order[:-target_size]
        removed.extend(by_source[source][1] for source in removed_sources)
        order = order[-target_size:]
    return (
        {
            by_source[source][0]: by_source[source][1]
            for source in order
        },
        removed,
    )
