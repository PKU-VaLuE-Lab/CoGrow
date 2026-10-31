"""Checkpoint-pool routing at tree boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from self_evolution.components.rl.checkpoint_pool import (
    merge_checkpoint_entries,
    normalize_start_state_entry,
    start_state_checkpoint,
    start_state_pool_index,
    start_state_pool_manifest,
)

from .functions import FunctionRegistry
from .model import (
    build_tree_index,
    phase_entry_source_nodes,
    phase_entry_source_phases,
    phase_predecessor_phases,
    repeat_ancestor,
    repeat_ancestors,
    repeat_body_entry_phases,
    xor_ancestors,
)
from .runtime import SelectorContext, select_xor_child


MIN_PHASE_ENTRY_SAMPLES = 256
MIN_XOR_ROUTE_SAMPLES = 32


def _write(path: str | Path, value: Mapping[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(value), indent=2, sort_keys=True), encoding="utf-8")
    return str(path.resolve())


def _is_craftax_pool(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("format") == "craftax_state_pool"


def _read_craftax_pool(value: Any) -> Dict[str, Any]:
    pool = dict(value)
    pool["entries"] = {
        str(seed): {
            **dict(entry),
            "checkpoint_path": str(
                Path(entry["checkpoint_path"]).resolve()
            ),
        }
        for seed, entry in pool["entries"].items()
    }
    return pool


def _merge_pools(*pools: Any) -> Dict[str, Any]:
    values = [pool for pool in pools if pool]
    if not values:
        return {}
    if any(_is_craftax_pool(pool) for pool in values):
        from self_evolution.components.rl.backends.craftax.artifacts import (
            merge_state_pools,
        )

        return merge_state_pools(
            *(pool for pool in values if _is_craftax_pool(pool))
        )
    entries, _removed = merge_checkpoint_entries(
        (
            (
                str(
                    entry["metadata"].get(
                        "checkpoint_source_seed",
                        entry["metadata"].get("seed", checkpoint),
                    )
                ),
                checkpoint,
                entry,
            )
            for pool in values
            for checkpoint, entry in start_state_pool_index(pool).items()
        )
    )
    return start_state_pool_manifest(entries)


def _craftax_pool(
    entries: Mapping[str, Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "format": "craftax_state_pool",
        "format_version": 2,
        "count": len(entries),
        "metadata": dict(metadata),
        "entries": {
            str(entry_id): dict(entry)
            for entry_id, entry in entries.items()
        },
    }


def _repeat_contexts(entry: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    contexts = {
        str(node_id): {
            **dict(context),
            "depth": int(dict(context).get("depth", depth)),
        }
        for depth, (node_id, context) in enumerate(
            dict(entry.get("repeat_contexts") or {}).items()
        )
    }
    active = str(entry.get("repeat_node_id") or "")
    if active:
        depth = int(
            contexts.get(active, {}).get(
                "depth",
                max(
                    (
                        int(context["depth"])
                        for context in contexts.values()
                    ),
                    default=-1,
                )
                + 1,
            )
        )
        contexts[active] = {
            "iteration": int(entry["repeat_iteration"]),
            "initial_checkpoint_path": str(
                entry.get("repeat_initial_checkpoint_path")
                or entry["checkpoint_path"]
            ),
            "depth": depth,
        }
    return contexts


def repeat_entry_id(
    seed: int,
    contexts: Mapping[str, Mapping[str, Any]],
) -> str:
    coordinates = "|".join(
        f"{node_id}:{int(context['iteration'])}"
        for node_id, context in sorted(
            contexts.items(),
            key=lambda item: int(item[1]["depth"]),
        )
    )
    return f"{int(seed)}:{coordinates}"


def activate_repeat_entry(
    entry: Mapping[str, Any],
    node_id: str,
    iteration: int,
    initial_checkpoint_path: str,
) -> Dict[str, Any]:
    updated = dict(entry)
    contexts = _repeat_contexts(updated)
    depth = int(
        contexts.get(str(node_id), {}).get(
            "depth",
            max(
                (
                    int(context["depth"])
                    for context in contexts.values()
                ),
                default=-1,
            )
            + 1,
        )
    )
    contexts[str(node_id)] = {
        "iteration": int(iteration),
        "initial_checkpoint_path": str(initial_checkpoint_path),
        "depth": depth,
    }
    seed = int(updated.get("source_seed", updated["seed"]))
    updated.update(
        {
            "entry_id": repeat_entry_id(seed, contexts),
            "source_seed": seed,
            "repeat_contexts": contexts,
            "repeat_node_id": str(node_id),
            "repeat_iteration": int(iteration),
            "repeat_initial_checkpoint_path": str(
                initial_checkpoint_path
            ),
        }
    )
    return updated


def _annotate_repeat_pool(
    pool: Mapping[str, Any],
    node_id: str,
    iteration: int,
) -> Dict[str, Any]:
    entries = {}
    for raw in pool.get("entries", {}).values():
        entry = activate_repeat_entry(
            raw,
            node_id,
            iteration,
            str(raw["checkpoint_path"]),
        )
        entries[str(entry["entry_id"])] = entry
    return _craftax_pool(
        entries,
        metadata={
            **dict(pool.get("metadata") or {}),
            "repeat_node_id": node_id,
        },
    )


def _condition_matches(
    condition: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    initial_path: str,
    env: Any,
) -> bool:
    from flax import serialization
    import jax
    import numpy as np

    from self_evolution.components.rl.backends.craftax.task import (
        compile_condition,
    )

    state = serialization.msgpack_restore(
        Path(str(entry["checkpoint_path"])).read_bytes()
    )
    initial_state = serialization.msgpack_restore(
        Path(initial_path).read_bytes()
    )
    value = compile_condition(condition, env)(
        jax.tree.map(lambda item: np.expand_dims(item, 0), state),
        jax.tree.map(
            lambda item: np.expand_dims(item, 0),
            initial_state,
        ),
        (),
    )
    return bool(np.asarray(value)[0])


def _split_repeat_results(
    pool: Mapping[str, Any],
    node: Mapping[str, Any],
    *,
    env: Any,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, int]]:
    node_id = str(node["node_id"])
    terminal: Dict[str, Dict[str, Any]] = {}
    feedback: Dict[str, Dict[str, Any]] = {}
    counts = {
        "terminal": 0,
        "progress": 0,
        "invalid_progress": 0,
        "repeat_limit": 0,
    }
    for raw in pool.get("entries", {}).values():
        entry = dict(raw)
        context = _repeat_contexts(entry).get(node_id)
        if context is None:
            continue
        initial_path = str(context["initial_checkpoint_path"])
        if _condition_matches(
            node["until_condition"],
            entry,
            initial_path=str(entry["checkpoint_path"]),
            env=env,
        ):
            terminal[str(entry["entry_id"])] = entry
            counts["terminal"] += 1
            continue
        if not _condition_matches(
            node["progress_condition"],
            entry,
            initial_path=initial_path,
            env=env,
        ):
            counts["invalid_progress"] += 1
            continue
        next_iteration = int(context["iteration"]) + 1
        if next_iteration >= int(node["max_repeats"]):
            counts["repeat_limit"] += 1
            continue
        entry = activate_repeat_entry(
            entry,
            node_id,
            next_iteration,
            str(entry["checkpoint_path"]),
        )
        feedback[str(entry["entry_id"])] = entry
        counts["progress"] += 1
    metadata = {
        "repeat_node_id": node_id,
        "repeat_routing_counts": counts,
    }
    return (
        _craftax_pool(terminal, metadata=metadata),
        _craftax_pool(feedback, metadata=metadata),
        counts,
    )


def balanced_repeat_pool(
    pool: Mapping[str, Any],
    node_id: str,
    active_iterations: Sequence[int] | None = None,
) -> Dict[str, Any]:
    groups: Dict[int, list[Dict[str, Any]]] = {}
    for raw in pool.get("entries", {}).values():
        entry = dict(raw)
        context = _repeat_contexts(entry).get(str(node_id))
        if context is None:
            continue
        entry = activate_repeat_entry(
            entry,
            str(node_id),
            int(context["iteration"]),
            str(context["initial_checkpoint_path"]),
        )
        groups.setdefault(int(context["iteration"]), []).append(entry)
    supported = {}
    for iteration, group_entries in groups.items():
        if len(
            {
                int(entry.get("source_seed", entry["seed"]))
                for entry in group_entries
            }
        ) < MIN_PHASE_ENTRY_SAMPLES:
            continue
        strata: Dict[tuple[tuple[str, int], ...], list[Dict[str, Any]]] = {}
        for entry in group_entries:
            coordinate = tuple(
                (repeat_id, int(context["iteration"]))
                for repeat_id, context in sorted(
                    _repeat_contexts(entry).items(),
                    key=lambda item: int(item[1]["depth"]),
                )
            )
            strata.setdefault(coordinate, []).append(entry)
        for entries in strata.values():
            entries.sort(
                key=lambda entry: (
                    int(entry.get("source_seed", entry["seed"])),
                    str(entry["entry_id"]),
                )
            )
        supported[iteration] = [
            strata[coordinate][offset]
            for offset in range(
                max(len(entries) for entries in strata.values())
            )
            for coordinate in sorted(strata)
            if offset < len(strata[coordinate])
        ]
    if active_iterations is not None:
        requested = [int(iteration) for iteration in active_iterations]
        supported = (
            {
                iteration: supported[iteration]
                for iteration in requested
            }
            if all(iteration in supported for iteration in requested)
            else {}
        )
    active = sorted(supported)
    per_iteration = min(
        (len(entries) for entries in supported.values()),
        default=0,
    )
    entries = {
        str(entry["entry_id"]): entry
        for iteration in active
        for entry in supported[iteration][:per_iteration]
    }
    coordinates = {
        tuple(
            (repeat_id, int(context["iteration"]))
            for repeat_id, context in sorted(
                _repeat_contexts(entry).items(),
                key=lambda item: int(item[1]["depth"]),
            )
        )
        for entry in entries.values()
    }
    signature = ";".join(
        "|".join(
            f"{repeat_id}:{iteration}"
            for repeat_id, iteration in coordinate
        )
        for coordinate in sorted(coordinates)
    )
    return _craftax_pool(
        entries,
        metadata={
            **dict(pool.get("metadata") or {}),
            "repeat_node_id": str(node_id),
            "active_repeat_iterations": active,
            "available_repeat_iteration_counts": {
                str(iteration): len(values)
                for iteration, values in sorted(groups.items())
            },
            "balanced_entries_per_iteration": per_iteration,
            "entry_pool_signature": signature,
        },
    )


def _partition_repeat_entries(
    pool: Mapping[str, Any],
    node: Mapping[str, Any],
    *,
    env: Any,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    pending: Dict[str, Dict[str, Any]] = {}
    terminal: Dict[str, Dict[str, Any]] = {}
    for raw in pool.get("entries", {}).values():
        entry = dict(raw)
        if _condition_matches(
            node["until_condition"],
            entry,
            initial_path=str(entry["checkpoint_path"]),
            env=env,
        ):
            terminal[str(entry["entry_id"])] = entry
        else:
            pending[str(entry["entry_id"])] = entry
    metadata = {
        **dict(pool.get("metadata") or {}),
        "repeat_node_id": str(node["node_id"]),
    }
    return (
        _craftax_pool(pending, metadata=metadata),
        _craftax_pool(terminal, metadata=metadata),
    )


def _project_repeat_pool(
    pool: Mapping[str, Any],
    node_id: str,
    *,
    include_node: bool,
) -> Dict[str, Any]:
    normalized = []
    for raw_entry in pool.get("entries", {}).values():
        entry = dict(raw_entry)
        source_seed = str(entry.get("source_seed", entry["seed"]))
        contexts = _repeat_contexts(entry)
        if str(node_id) in contexts:
            node_depth = int(contexts[str(node_id)]["depth"])
            contexts = {
                repeat_id: context
                for repeat_id, context in contexts.items()
                if int(context["depth"])
                < node_depth + int(include_node)
            }
        if contexts:
            active_node, active = max(
                contexts.items(),
                key=lambda item: int(item[1]["depth"]),
            )
            entry.update(
                {
                    "repeat_contexts": contexts,
                    "repeat_node_id": active_node,
                    "repeat_iteration": int(active["iteration"]),
                    "repeat_initial_checkpoint_path": str(
                        active["initial_checkpoint_path"]
                    ),
                }
            )
            entry_id = repeat_entry_id(int(source_seed), contexts)
            entry["entry_id"] = entry_id
            normalized.append((entry_id, entry_id, entry))
        else:
            for key in (
                "entry_id",
                "repeat_contexts",
                "repeat_initial_checkpoint_path",
                "repeat_iteration",
                "repeat_node_id",
                "source_seed",
            ):
                entry.pop(key, None)
            normalized.append((source_seed, source_seed, entry))
    entries, _removed = merge_checkpoint_entries(
        normalized
    )
    metadata = dict(pool.get("metadata") or {})
    for key in (
        "active_repeat_iterations",
        "available_repeat_iteration_counts",
        "balanced_entries_per_iteration",
        "entry_pool_signature",
    ):
        metadata.pop(key, None)
    if include_node:
        metadata["repeat_node_id"] = str(node_id)
    else:
        metadata.pop("repeat_node_id", None)
    return _craftax_pool(
        entries,
        metadata=metadata,
    )


def _checkpoint_context(entry: Mapping[str, Any]) -> SelectorContext:
    entry = normalize_start_state_entry(entry)
    selector = entry["metadata"]["selector_context"]
    checkpoint = json.loads(
        Path(start_state_checkpoint(entry)).read_text(encoding="utf-8")
    )
    return SelectorContext(
        task_name=str(selector["task_name"]),
        obs=checkpoint.get("obs"),
        env_info=dict(checkpoint["info"]),
        state=dict(entry["state"]),
        memory=dict(selector["memory"]),
    )


def phase_accepts_context(
    spec: Mapping[str, Any],
    phase: str,
    context: SelectorContext,
    *,
    functions: Optional[FunctionRegistry] = None,
    env: Any = None,
) -> bool:
    index = build_tree_index(spec)
    registry = functions or FunctionRegistry()
    for xor_id, required_child in xor_ancestors(index, phase):
        child, _ = select_xor_child(
            index,
            xor_id,
            context,
            functions=registry,
            env=env,
        )
        if child != required_child:
            return False
    return True


def route_pool_to_phase(
    spec: Mapping[str, Any],
    phase: str,
    pool: Any,
    *,
    functions: Optional[FunctionRegistry] = None,
    env: Any = None,
) -> Dict[str, Any]:
    index = build_tree_index(spec)
    registry = functions or FunctionRegistry()
    ancestors = xor_ancestors(index, phase)
    use_selector = bool(ancestors)
    craftax = _is_craftax_pool(pool)
    if craftax:
        from flax import serialization

    routed: Dict[str, Dict[str, Any]] = {}
    entries = (
        dict(pool["entries"])
        if craftax
        else start_state_pool_index(pool)
    )
    for checkpoint, raw in entries.items():
        if craftax:
            entry = dict(raw)
            routes = dict(entry.get("tree_routes") or {})
            context = None
            accepted = True
            for xor_id, required_child in ancestors:
                selected = str(routes.get(xor_id) or "")
                if not selected:
                    if context is None:
                        context = SelectorContext(
                            task_name="craftax_achievement",
                            state=serialization.msgpack_restore(
                                Path(
                                    str(entry["checkpoint_path"])
                                ).read_bytes()
                            ),
                        )
                    selected, _reason = select_xor_child(
                        index,
                        xor_id,
                        context,
                        functions=registry,
                        env=env,
                    )
                    routes[xor_id] = selected
                if selected != required_child:
                    accepted = False
                    break
            if accepted:
                entry["tree_routes"] = routes
                routed[str(checkpoint)] = entry
            continue
        entry = normalize_start_state_entry(raw)
        if not use_selector or phase_accepts_context(
            spec,
            phase,
            _checkpoint_context(entry),
            functions=registry,
            env=env,
        ):
            entry["metadata"]["routed_target_phase"] = str(phase)
            routed[checkpoint] = entry
    if not craftax:
        return routed
    return {
        **dict(pool),
        "count": len(routed),
        "metadata": {
            **dict(pool.get("metadata") or {}),
            "routed_target_phase": str(phase),
            "source_count": len(entries),
            "routed_count": len(routed),
        },
        "entries": routed,
    }


def route_pool_to_entry_phases(
    spec: Mapping[str, Any],
    node_id: str,
    pool: Any,
    *,
    functions: Optional[FunctionRegistry] = None,
    env: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """Enter a tree node and route its pool to every entry leaf."""

    index = build_tree_index(spec)
    if _is_craftax_pool(pool):
        xor_ids = {
            descendant
            for descendant in index.descendant_nodes(str(node_id))
            if index.node(descendant)["type"] == "xor"
        }
        entries = {}
        for entry_id, raw in pool.get("entries", {}).items():
            entry = dict(raw)
            routes = dict(entry.get("tree_routes") or {})
            for xor_id in xor_ids:
                routes.pop(xor_id, None)
            entry["tree_routes"] = routes
            entries[str(entry_id)] = entry
        pool = {**dict(pool), "entries": entries, "count": len(entries)}
    return {
        phase: route_pool_to_phase(
            spec,
            phase,
            pool,
            functions=functions,
            env=env,
        )
        for phase in index.entry_phases(str(node_id))
    }


def phase_start_pool(
    spec: Mapping[str, Any],
    phase: str,
    phase_end_pools: Mapping[str, Any],
    *,
    functions: Optional[FunctionRegistry] = None,
    env: Any = None,
) -> Dict[str, Any]:
    index = build_tree_index(spec)
    source_nodes = phase_entry_source_nodes(index, phase)
    pools = []
    for source_node_id in source_nodes:
        source_node = index.node(source_node_id)
        source_pool = _merge_pools(
            *(
                phase_end_pools.get(source_phase)
                for source_phase in index.terminal_phases(source_node_id)
            )
        )
        if source_node["type"] == "repeat_until" and source_pool:
            source_pool, _feedback, _counts = _split_repeat_results(
                source_pool,
                source_node,
                env=env,
            )
        if source_pool:
            pools.append(source_pool)
    if (
        not pools
        and str((spec.get("adapter") or {}).get("name") or "")
        == "craftax_achievement_v1"
    ):
        from self_evolution.components.rl.backends.craftax.artifacts import (
            merge_state_pools,
        )

        return route_pool_to_phase(
            spec,
            phase,
            merge_state_pools(),
            functions=functions,
            env=env,
        )
    if pools and _is_craftax_pool(pools[0]):
        return route_pool_to_phase(
            spec,
            phase,
            _merge_pools(*pools),
            functions=functions,
            env=env,
        )
    merged = {
        checkpoint: entry
        for pool in pools
        for checkpoint, entry in start_state_pool_index(pool).items()
    }
    return route_pool_to_phase(
        spec,
        phase,
        merged,
        functions=functions,
        env=env,
    )


def phase_starts_fresh(spec: Mapping[str, Any], phase: str) -> bool:
    return not phase_entry_source_phases(build_tree_index(spec), phase)


def write_tree_boundary_pool_map(
    spec: Mapping[str, Any],
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    env: Any = None,
) -> str:
    """Publish boundaries produced by the currently deployed checkpoints."""

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    index = build_tree_index(spec)
    phase_pools = manifest["start_state_pools"]
    phase_entry_pools = manifest.get("phase_entry_pools", {})
    manifest_repeat_terminals = manifest.get("repeat_terminal_pools", {})
    policy_checkpoints = {
        str(phase): str(entry["latest_checkpoint"])
        for phase, entry in manifest["phase_policy_checkpoints"].items()
    }
    pools: Dict[str, Any] = {}
    repeat_entries: Dict[str, Any] = {}
    repeat_diagnostics: Dict[str, Any] = {}

    def collect(node_id: str) -> Any:
        node = index.node(node_id)
        if node["type"] == "phase":
            current = phase_pools.get(str(node["phase"]))
        else:
            child_pools = [
                collect(child) for child in index.children[node_id]
            ]
            if node["type"] == "repeat_until":
                terminal, feedback, counts = _split_repeat_results(
                    child_pools[0] or _craftax_pool({}, metadata={}),
                    node,
                    env=env,
                )
                body_entries = _merge_pools(
                    *(
                        phase_entry_pools.get(phase)
                        for phase in repeat_body_entry_phases(
                            index,
                            node_id,
                        )
                    )
                )
                if body_entries:
                    body_entries = _project_repeat_pool(
                        body_entries,
                        node_id,
                        include_node=True,
                    )
                repeat_entries[node_id] = _merge_pools(
                    body_entries,
                    feedback,
                    manifest_repeat_terminals.get(node_id),
                )
                if repeat_entries[node_id]:
                    repeat_entries[node_id] = _project_repeat_pool(
                        repeat_entries[node_id],
                        node_id,
                        include_node=True,
                    )
                repeat_diagnostics[node_id] = counts
                current = _merge_pools(
                    terminal,
                    manifest_repeat_terminals.get(node_id),
                )
                current = _project_repeat_pool(
                    current,
                    node_id,
                    include_node=False,
                )
            else:
                current = (
                    child_pools[-1]
                    if node["type"] == "seqand"
                    else _merge_pools(*child_pools)
                )
        if current is None:
            current = {}
        pools[node_id] = current
        return pools[node_id]

    collect(index.root_id)
    return _write(
        output_path,
        {
            "format": "tree_boundary_pool_map",
            "format_version": 1,
            "curriculum_id": str(spec["curriculum_id"]),
            "source_manifest": str(Path(manifest_path).resolve()),
            "policy_checkpoints": policy_checkpoints,
            "pools": pools,
            "repeat_entries": repeat_entries,
            "repeat_diagnostics": repeat_diagnostics,
        },
    )


def write_tree_phase_entry_pool_map(
    spec: Mapping[str, Any],
    boundary_map_path: str | Path,
    output_path: str | Path,
    *,
    phase_repeat_iterations: Mapping[str, Sequence[int]] | None = None,
    env: Any = None,
) -> str:
    """Route stable predecessor-boundary pools to all current leaves."""

    index = build_tree_index(spec)
    boundary_payload = (
        json.loads(Path(boundary_map_path).read_text(encoding="utf-8"))
        if str(boundary_map_path)
        else {"pools": {}, "repeat_entries": {}}
    )
    boundary_pools = dict(boundary_payload.get("pools") or {})
    policy_checkpoints = {
        str(phase): str(checkpoint)
        for phase, checkpoint in dict(
            boundary_payload.get("policy_checkpoints") or {}
        ).items()
    }
    repeat_entries = dict(boundary_payload.get("repeat_entries") or {})
    repeat_pending: Dict[str, Any] = {}
    repeat_nodes = sorted(
        (
            (node_id, node)
            for node_id, node in index.nodes.items()
            if node["type"] == "repeat_until"
        ),
        key=lambda item: len(index.node_paths[item[0]]),
    )
    for node_id, node in repeat_nodes:
        entry_phase = repeat_body_entry_phases(index, node_id)[0]
        ancestors = repeat_ancestors(index, entry_phase)
        parent_repeat = (
            ancestors[ancestors.index(node_id) - 1]
            if node_id in ancestors and ancestors.index(node_id) > 0
            else ""
        )
        anchor = (
            repeat_pending.get(parent_repeat, {})
            if (
                parent_repeat
                and entry_phase
                in repeat_body_entry_phases(index, parent_repeat)
            )
            else _merge_pools(
                *(
                    boundary_pools.get(source)
                    for source in phase_entry_source_nodes(
                        index,
                        entry_phase,
                    )
                )
            )
        )
        if anchor:
            anchor = _annotate_repeat_pool(anchor, node_id, 0)
        combined = _merge_pools(repeat_entries.get(node_id), anchor)
        if combined:
            combined = _project_repeat_pool(
                combined,
                node_id,
                include_node=True,
            )
        pending, terminal = _partition_repeat_entries(
            combined,
            node,
            env=env,
        )
        repeat_entries[node_id] = combined
        repeat_pending[node_id] = pending
        boundary_pools[node_id] = _merge_pools(
            boundary_pools.get(node_id),
            terminal,
        )
        boundary_pools[node_id] = _project_repeat_pool(
            boundary_pools[node_id],
            node_id,
            include_node=False,
        )
    if str(boundary_map_path):
        boundary_payload["pools"] = boundary_pools
        boundary_payload["repeat_entries"] = repeat_entries
        _write(boundary_map_path, boundary_payload)
    repeat_routes = {
        node_id: route_pool_to_entry_phases(
            spec,
            node_id,
            pool,
            env=env,
        )
        for node_id, pool in repeat_pending.items()
        if pool
    }
    pools = {}
    for phase in index.leaf_order:
        repeat_id = repeat_ancestor(index, phase)
        if (
            repeat_id
            and phase in repeat_body_entry_phases(index, repeat_id)
        ):
            pool = repeat_routes.get(repeat_id, {}).get(phase, {})
            if (
                not int((pool or {}).get("count", 0))
                and not phase_entry_source_nodes(index, phase)
                and not int(
                    (repeat_entries.get(repeat_id) or {}).get("count", 0)
                )
            ):
                continue
        else:
            sources = phase_entry_source_nodes(index, phase)
            if not sources:
                continue
            pool = _merge_pools(
                *(boundary_pools.get(source) for source in sources)
            )
        if (
            not pool
            and str((spec.get("adapter") or {}).get("name") or "")
            == "craftax_achievement_v1"
        ):
            from self_evolution.components.rl.backends.craftax.artifacts import (
                merge_state_pools,
            )

            pool = merge_state_pools()
        if repeat_id and pool:
            pool = balanced_repeat_pool(
                pool,
                repeat_id,
                (phase_repeat_iterations or {}).get(phase),
            )
        else:
            pool = route_pool_to_phase(spec, phase, pool, env=env)
        if pool:
            metadata = {
                "entry_policy_checkpoints": {
                    predecessor: policy_checkpoints[predecessor]
                    for predecessor in phase_predecessor_phases(index, phase)
                    if predecessor in policy_checkpoints
                },
            }
            pool = (
                {
                    **pool,
                    "metadata": {
                        **dict(pool.get("metadata") or {}),
                        **metadata,
                    },
                }
                if _is_craftax_pool(pool)
                else start_state_pool_manifest(pool, metadata=metadata)
            )
        pools[phase] = pool
    return _write(
        output_path,
        {
            "format": "tree_phase_entry_pool_map",
            "format_version": 1,
            "curriculum_id": str(spec["curriculum_id"]),
            "source_boundary_map": str(Path(boundary_map_path).resolve()),
            "source_manifest": str(
                boundary_payload.get("source_manifest") or ""
            ),
            "policy_checkpoints": policy_checkpoints,
            "pools": pools,
        },
    )


def write_routed_phase_start_pool(
    spec: Mapping[str, Any],
    phase_entry_pool_map_path: str | Path,
    phase: str,
    output_path: str | Path,
) -> str:
    phase_entry_pools = json.loads(
        Path(phase_entry_pool_map_path).read_text(encoding="utf-8")
    )
    index = build_tree_index(spec)
    sources = phase_entry_source_nodes(index, phase)
    pool = phase_entry_pools["pools"][phase]
    metadata = {
        "curriculum_id": str(spec["curriculum_id"]),
        "kind": "tree_phase_start",
        "phase": str(phase),
        "source_node_ids": list(sources),
    }
    payload = (
        {**pool, "metadata": {**dict(pool.get("metadata") or {}), **metadata}}
        if _is_craftax_pool(pool)
        else start_state_pool_manifest(pool, metadata=metadata)
    )
    return _write(output_path, payload)


def write_repeat_anchor_pool(
    boundary_map_path: str | Path,
    repeat_node_id: str,
    output_path: str | Path,
) -> str:
    boundary = json.loads(
        Path(boundary_map_path).read_text(encoding="utf-8")
    )
    source = boundary.get("repeat_entries", {}).get(repeat_node_id)
    if not source:
        raise ValueError(
            f"repeat node {repeat_node_id!r} has no persisted anchor pool"
        )
    entries = {
        str(entry["entry_id"]): activate_repeat_entry(
            entry,
            repeat_node_id,
            0,
            str(
                _repeat_contexts(entry)[repeat_node_id][
                    "initial_checkpoint_path"
                ]
            ),
        )
        for entry in source.get("entries", {}).values()
        if (
            repeat_node_id in _repeat_contexts(entry)
            and int(
                _repeat_contexts(entry)[repeat_node_id]["iteration"]
            )
            == 0
        )
    }
    if not entries:
        raise ValueError(
            f"repeat node {repeat_node_id!r} has no iteration-0 anchors"
        )
    return _write(
        output_path,
        _craftax_pool(
            entries,
            metadata={
                **dict(source.get("metadata") or {}),
                "repeat_node_id": repeat_node_id,
                "repeat_iteration": 0,
                "kind": "repeat_anchor_validation",
            },
        ),
    )


def load_route_checkpoint_pool_map(path: str | Path) -> Dict[str, Any]:
    pools = json.loads(Path(path).read_text(encoding="utf-8"))["pools"]
    return {
        phase: (
            _read_craftax_pool(pool)
            if _is_craftax_pool(pool)
            else start_state_pool_index(pool)
        )
        for phase, pool in pools.items()
    }
