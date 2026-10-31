"""RL checkpoint and start-state artifact adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .checkpoint_pool import (
    normalize_start_state_entry,
    start_state_checkpoint,
    start_state_pool_index,
    start_state_pool_manifest,
    start_state_vpt_path,
)


def _write(path: str | Path, value: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    return str(path.resolve())


def _policy_init_entries(path: str | Path) -> Dict[str, Dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_entries = payload["entries"]
    if not isinstance(raw_entries, Mapping):
        raise ValueError("policy init checkpoint map entries must be an object")
    entries: Dict[str, Dict[str, str]] = {}
    for phase, raw_entry in raw_entries.items():
        if not isinstance(raw_entry, Mapping):
            raise ValueError(
                f"invalid policy init checkpoint entry for {phase!r}"
            )
        kind = str(raw_entry["type"])
        if kind == "checkpoint":
            metadata = {
                "type": kind,
                "checkpoint_id": str(raw_entry["checkpoint_id"]),
                "source_phase": str(raw_entry["source_phase"]),
            }
        else:
            raise ValueError(f"invalid policy init type for {phase!r}: {kind!r}")
        checkpoint = Path(raw_entry["checkpoint"]).resolve()
        if not checkpoint.is_file():
            raise ValueError(
                f"policy init checkpoint does not exist for {phase!r}: "
                f"{checkpoint}"
            )
        entries[str(phase)] = {**metadata, "checkpoint": str(checkpoint)}
    return entries


def read_policy_init_checkpoint_map(
    path: str | Path,
    spec: Mapping[str, Any],
) -> Dict[str, Dict[str, str]]:
    if not str(path):
        expected = [
            str(phase["name"])
            for phase in spec["phases"]
            if phase["policy_init"]["type"]
            not in {"base_model", "deferred"}
        ]
        if expected:
            raise ValueError(
                f"missing policy init checkpoint map for phases {expected}"
            )
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(payload["curriculum_id"]) != str(spec["curriculum_id"]):
        raise ValueError(
            "policy init checkpoint map curriculum_id does not match spec"
        )
    entries = _policy_init_entries(path)
    expected = {
        str(phase["name"]): dict(phase["policy_init"])
        for phase in spec["phases"]
        if phase["policy_init"]["type"]
        not in {"base_model", "deferred"}
    }
    if set(entries) != set(expected):
        raise ValueError(
            "policy init checkpoint map phases do not match the spec"
        )
    for phase, policy_init in expected.items():
        entry = entries[phase]
        comparable = {
            key: entry[key]
            for key in policy_init
        }
        if comparable != policy_init:
            raise ValueError(
                f"policy init checkpoint source does not match phase {phase!r}"
            )
    return entries


def write_policy_init_checkpoint_map(
    *,
    previous_map_path: str | Path,
    candidate_spec: Mapping[str, Any],
    checkpoint_catalog: Mapping[str, Mapping[str, Any]],
    reinitialized_phases: Sequence[str],
    output_path: str | Path,
) -> str:
    previous_entries = (
        _policy_init_entries(previous_map_path)
        if str(previous_map_path)
        else {}
    )
    candidate_phases = list(candidate_spec["phases"])
    reinitialized = set(reinitialized_phases)

    entries: Dict[str, Dict[str, str]] = {}
    for phase in candidate_phases:
        name = str(phase["name"])
        policy_init = dict(phase["policy_init"])
        if policy_init["type"] in {"base_model", "deferred"}:
            continue
        previous_entry = previous_entries.get(name)
        if (
            name not in reinitialized
            and previous_entry is not None
            and {
                key: previous_entry[key]
                for key in policy_init
            }
            == policy_init
        ):
            entries[name] = previous_entry
            continue
        checkpoint_id = str(policy_init["checkpoint_id"])
        source = checkpoint_catalog[checkpoint_id]
        checkpoint = Path(str(source["checkpoint"])).resolve()
        if not checkpoint.is_file():
            raise ValueError(
                f"catalog checkpoint does not exist for {name!r}: {checkpoint}"
            )
        entries[name] = {
            "type": "checkpoint",
            "checkpoint_id": checkpoint_id,
            "source_phase": str(source["source_phase"]),
            "checkpoint": str(checkpoint),
        }
    return _write(
        output_path,
        {
            "format": "policy_init_checkpoint_map",
            "format_version": 1,
            "curriculum_id": str(candidate_spec["curriculum_id"]),
            "entries": entries,
        },
    )


def write_checkpoint_map_from_manifest(
    manifest_path: str | Path,
    phases: Sequence[str],
    output_path: str | Path,
    fallback_checkpoints: Mapping[str, str] | None = None,
) -> str:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trained = manifest["phase_policy_checkpoints"]
    fallback_checkpoints = fallback_checkpoints or {}
    checkpoints = {
        str(phase): str(
            Path(
                trained[phase]["latest_checkpoint"]
                if phase in trained
                else fallback_checkpoints[phase]
            ).resolve()
        )
        for phase in phases
    }
    return _write(output_path, {
        "mode": "phase_policy_bundle",
        "task_name": str(manifest["task_name"]),
        "phase_order": list(phases),
        "checkpoints": checkpoints,
        "source_manifest": str(manifest_path.resolve()),
    })


def write_phase_start_state_pool_from_manifest(
    manifest_path: str | Path,
    phases: Sequence[str],
    phase: str,
    output_path: str | Path,
) -> str:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    order = [str(item) for item in phases]
    source = order[order.index(phase) - 1]
    bundle = json.loads(
        Path(manifest["phase_resume_bundles"][phase]).read_text(encoding="utf-8")
    )
    entries: Dict[str, Dict[str, Any]] = {}
    for raw in start_state_pool_index(bundle["start_state"]["pool"]).values():
        entry = normalize_start_state_entry(raw)
        entry["world_checkpoint"] = str(Path(start_state_checkpoint(entry)).resolve())
        vpt_state_path = start_state_vpt_path(entry)
        entry["state"]["vpt"]["path"] = (
            str(Path(vpt_state_path).resolve()) if vpt_state_path else ""
        )
        entries[entry["world_checkpoint"]] = entry
    return _write(output_path, start_state_pool_manifest(entries, metadata={
        "curriculum_id": str(bundle["curriculum_id"]),
        "kind": "phase_start",
        "phase": str(phase),
        "source_phase": source,
    }))
