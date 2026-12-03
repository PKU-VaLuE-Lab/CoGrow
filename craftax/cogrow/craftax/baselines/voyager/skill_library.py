"""Typed, append-only skill library for the Full Craftax Voyager adaptation.

The existing scalar and adaptive trainers own mutable PPO state and phase
heads.  A Voyager library must not silently rewrite either while a job is
running: each training invocation therefore receives a frozen materialized
snapshot, while later LLM calls may only append reusable typed records to the
library for a *future* snapshot.

This module is standard-library only so it can be inspected and used by a
small scheduler without importing JAX or Craftax.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence


LIBRARY_FORMAT = "voyager_craftax_typed_skill_library_v2"
PHASE_KIND = "phase_policy_v1"
PROPOSAL_FORMAT = "voyager_craftax_skill_proposal_v1"
IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{2,79}$")

_CONDITION_LEAVES: dict[str, tuple[str, ...]] = {
    "inventory_at_least": ("field", "target"),
    "tool_tier_at_least": ("tool", "tier"),
    "player_level_at_least": ("level",),
    "player_level_equals": ("level",),
    "player_health_at_least": ("health",),
    "player_food_at_least": ("value",),
    "player_drink_at_least": ("value",),
    "player_energy_at_least": ("value",),
    "current_level_kills_at_least": ("kills",),
    "down_ladder_within": ("distance",),
    "down_ladder_unlocked": (),
    "current_floor_has_diamond": (),
}
_INTEGER_FIELDS = {
    "target", "tier", "level", "health", "value", "kills", "distance",
}
_PROGRESS_FIELDS: dict[str, tuple[str, ...]] = {
    "inventory": ("field", "target"),
    "tool": ("field", "target"),
    "player_level": ("target",),
    "current_level_kills": ("target",),
}


class SkillLibraryError(ValueError):
    """Raised when a library/proposal violates the append-only contract."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SkillLibraryError(f"{label} must be an object")
    return value


def _nonnegative_int(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SkillLibraryError(f"{label} must be an integer")
    if value < 0 or (positive and value <= 0):
        raise SkillLibraryError(f"{label} must be {'positive' if positive else 'nonnegative'}")
    return int(value)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def record_digest(record: Mapping[str, Any]) -> str:
    """Hash a record without its self-referential digest field."""
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    return sha256(body)


def initial_records_digest(
    immutable_goal_sha256: str,
    initial_skill_ids: Sequence[str],
    initial_records: Sequence[Mapping[str, Any]],
) -> str:
    """Bind the materialized bootstrap snapshot to the immutable goal root."""
    return sha256({
        "immutable_final_goal_sha256": immutable_goal_sha256,
        "initial_skill_ids": list(initial_skill_ids),
        "initial_records": list(initial_records),
    })


def validate_condition(condition: Any) -> None:
    condition = _mapping(condition, "condition")
    kind = condition.get("type")
    if kind in {"all", "any"}:
        if set(condition) != {"type", "conditions"}:
            raise SkillLibraryError(f"{kind} condition has unsupported fields")
        children = condition["conditions"]
        if not isinstance(children, list) or not children:
            raise SkillLibraryError(f"{kind}.conditions must be a nonempty list")
        for child in children:
            validate_condition(child)
        return
    if kind not in _CONDITION_LEAVES:
        raise SkillLibraryError(f"unsupported condition type: {kind!r}")
    expected = {"type", *_CONDITION_LEAVES[str(kind)]}
    if set(condition) != expected:
        raise SkillLibraryError(
            f"{kind} condition must have exactly {sorted(expected)}"
        )
    for field in _CONDITION_LEAVES[str(kind)]:
        value = condition[field]
        if field in _INTEGER_FIELDS:
            # Floor zero, distance zero, and a zero-valued threshold are all
            # meaningful Craftax predicates (for example a surface-ladder
            # skill uses player_level_equals(0)).
            _nonnegative_int(value, f"condition.{field}")
        elif not isinstance(value, str) or not value:
            raise SkillLibraryError(f"condition.{field} must be a nonempty string")


def validate_reward(reward: Any) -> None:
    reward = _mapping(reward, "trainer_skill.reward")
    expected = {"progress", "dense_blocks", "dense_items", "achievements"}
    if set(reward) != expected:
        raise SkillLibraryError(f"reward must have exactly {sorted(expected)}")
    progress = _mapping(reward["progress"], "reward.progress")
    progress_type = progress.get("type")
    if progress_type not in _PROGRESS_FIELDS:
        raise SkillLibraryError(f"unsupported progress type: {progress_type!r}")
    progress_expected = {"type", *_PROGRESS_FIELDS[str(progress_type)]}
    if set(progress) != progress_expected:
        raise SkillLibraryError(
            f"{progress_type} progress must have exactly {sorted(progress_expected)}"
        )
    for field in _PROGRESS_FIELDS[str(progress_type)]:
        value = progress[field]
        if field == "target":
            _nonnegative_int(value, "reward.progress.target", positive=True)
        elif not isinstance(value, str) or not value:
            raise SkillLibraryError(f"reward.progress.{field} must be a nonempty string")
    for field in ("dense_blocks", "dense_items", "achievements"):
        values = reward[field]
        if not isinstance(values, list) or any(not isinstance(item, str) or not item for item in values):
            raise SkillLibraryError(f"reward.{field} must be a list of nonempty strings")
        if len(values) != len(set(values)):
            raise SkillLibraryError(f"reward.{field} contains duplicates")
    if set(reward["dense_items"]) - {"LADDER_DOWN"}:
        raise SkillLibraryError("only LADDER_DOWN is supported in dense_items")


def validate_trainer_skill(skill: Any) -> None:
    skill = _mapping(skill, "trainer_skill")
    expected = {"name", "success_condition", "reward"}
    if set(skill) != expected:
        raise SkillLibraryError(f"trainer_skill must have exactly {sorted(expected)}")
    name = skill["name"]
    if not isinstance(name, str) or not IDENTIFIER.fullmatch(name):
        raise SkillLibraryError("trainer_skill.name must be a lowercase identifier")
    validate_condition(skill["success_condition"])
    validate_reward(skill["reward"])


def _validate_record(record: Any, immutable_goal: Mapping[str, Any]) -> None:
    record = _mapping(record, "skill record")
    expected = {
        "id", "kind", "created_at_frames", "description", "tags",
        "trainer_skill", "terminal", "provenance", "record_sha256",
    }
    if set(record) != expected:
        raise SkillLibraryError(f"skill record must have exactly {sorted(expected)}")
    if not isinstance(record["id"], str) or not IDENTIFIER.fullmatch(record["id"]):
        raise SkillLibraryError("skill record id must be a lowercase identifier")
    if record["kind"] != PHASE_KIND:
        raise SkillLibraryError(f"unsupported skill kind: {record['kind']!r}")
    _nonnegative_int(record["created_at_frames"], "created_at_frames")
    if not isinstance(record["description"], str) or not record["description"].strip():
        raise SkillLibraryError("description must be a nonempty string")
    tags = record["tags"]
    if not isinstance(tags, list) or not tags or any(
        not isinstance(tag, str) or not IDENTIFIER.fullmatch(tag) for tag in tags
    ):
        raise SkillLibraryError("tags must be nonempty lowercase identifiers")
    if len(tags) != len(set(tags)):
        raise SkillLibraryError("tags contain duplicates")
    validate_trainer_skill(record["trainer_skill"])
    if not isinstance(record["terminal"], bool):
        raise SkillLibraryError("terminal must be boolean")
    provenance = _mapping(record["provenance"], "provenance")
    if set(provenance) - {"source", "boundary_frames", "proposal_sha256"}:
        raise SkillLibraryError("provenance contains unsupported fields")
    if not isinstance(provenance.get("source"), str) or not provenance["source"]:
        raise SkillLibraryError("provenance.source must be a nonempty string")
    if "boundary_frames" in provenance:
        _nonnegative_int(provenance["boundary_frames"], "provenance.boundary_frames")
    if "proposal_sha256" in provenance and not isinstance(provenance["proposal_sha256"], str):
        raise SkillLibraryError("provenance.proposal_sha256 must be a string")
    if record["terminal"] and record["trainer_skill"]["success_condition"] != immutable_goal:
        raise SkillLibraryError("the sole terminal record must preserve immutable_final_goal")
    if record.get("record_sha256") != record_digest(record):
        raise SkillLibraryError(f"record hash mismatch for {record['id']!r}")


def validate_library(document: Any) -> dict[str, Any]:
    """Validate and return a deep, JSON-safe copy of a library document."""
    document = _mapping(document, "library")
    expected = {
        "format", "schema_version", "task", "created_at_frames",
        "immutable_final_goal", "immutable_final_goal_sha256", "records",
        "initial_skill_ids", "initial_records_sha256", "events",
    }
    if set(document) != expected:
        raise SkillLibraryError(f"library must have exactly {sorted(expected)}")
    if document["format"] != LIBRARY_FORMAT or document["schema_version"] != 2:
        raise SkillLibraryError("unsupported library format/schema version")
    if not isinstance(document["task"], str) or not document["task"]:
        raise SkillLibraryError("task must be a nonempty string")
    _nonnegative_int(document["created_at_frames"], "created_at_frames")
    immutable_goal = _mapping(document["immutable_final_goal"], "immutable_final_goal")
    validate_condition(immutable_goal)
    if document["immutable_final_goal_sha256"] != sha256(immutable_goal):
        raise SkillLibraryError("immutable final-goal hash mismatch")
    records = document["records"]
    if not isinstance(records, list) or not records:
        raise SkillLibraryError("records must be a nonempty list")
    record_ids: list[str] = []
    previous_frame = -1
    terminal_count = 0
    for record in records:
        _validate_record(record, immutable_goal)
        record_ids.append(str(record["id"]))
        frame = int(record["created_at_frames"])
        if frame < previous_frame:
            raise SkillLibraryError("records are not append ordered by created_at_frames")
        previous_frame = frame
        terminal_count += int(record["terminal"])
    if len(record_ids) != len(set(record_ids)):
        raise SkillLibraryError("record ids must be unique")
    if terminal_count != 1:
        raise SkillLibraryError("library must contain exactly one immutable terminal record")
    initial_ids = document["initial_skill_ids"]
    if not isinstance(initial_ids, list) or not initial_ids:
        raise SkillLibraryError("initial_skill_ids must be a nonempty list")
    if len(initial_ids) != len(set(initial_ids)) or any(item not in record_ids for item in initial_ids):
        raise SkillLibraryError("initial_skill_ids are invalid")
    if initial_ids != record_ids[:len(initial_ids)]:
        raise SkillLibraryError("initial_skill_ids must exactly bind the ordered bootstrap prefix")
    by_id = {record["id"]: record for record in records}
    if not by_id[initial_ids[-1]]["terminal"]:
        raise SkillLibraryError("initial snapshot must end at immutable terminal skill")
    initial_records = records[:len(initial_ids)]
    if any(record["created_at_frames"] != 0 for record in initial_records):
        raise SkillLibraryError("initial records must be frame-zero bootstrap records")
    if document["initial_records_sha256"] != initial_records_digest(
        document["immutable_final_goal_sha256"], initial_ids, initial_records,
    ):
        raise SkillLibraryError("initial-record bootstrap fingerprint mismatch")
    events = document["events"]
    if not isinstance(events, list) or not events:
        raise SkillLibraryError("events must contain initialization")
    last_boundary = -1
    for event in events:
        event = _mapping(event, "library event")
        allowed = {
            "event", "boundary_frames", "actual_frames", "action",
            "retrieved_skill_ids", "added_skill_ids", "proposal_sha256",
            "memory", "reason",
        }
        if set(event) - allowed:
            raise SkillLibraryError("library event has unsupported fields")
        if event.get("event") not in {"initialized", "planner_checkpoint"}:
            raise SkillLibraryError("unknown library event")
        boundary = _nonnegative_int(event.get("boundary_frames"), "event.boundary_frames")
        if boundary < last_boundary:
            raise SkillLibraryError("library events are not monotonic")
        last_boundary = boundary
        if event["event"] == "initialized" and boundary != 0:
            raise SkillLibraryError("initialization boundary must be zero")
        if event.get("action") not in {"initialized", "append_skill", "no_append"}:
            raise SkillLibraryError("unknown event action")
        for key in ("retrieved_skill_ids", "added_skill_ids"):
            values = event.get(key, [])
            if not isinstance(values, list) or any(item not in record_ids for item in values):
                raise SkillLibraryError(f"invalid event.{key}")
    return deepcopy(dict(document))


def _finalize_record(record: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(record))
    result.pop("record_sha256", None)
    result["record_sha256"] = record_digest(result)
    return result


def make_library(
    *,
    task: str,
    immutable_final_goal: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    initial_skill_ids: Sequence[str],
) -> dict[str, Any]:
    """Create a valid immutable-root, append-only library at frame zero."""
    initial = [_finalize_record(record) for record in records]
    document = {
        "format": LIBRARY_FORMAT,
        "schema_version": 2,
        "task": task,
        "created_at_frames": 0,
        "immutable_final_goal": deepcopy(dict(immutable_final_goal)),
        "immutable_final_goal_sha256": sha256(immutable_final_goal),
        "records": initial,
        "initial_skill_ids": list(initial_skill_ids),
        "initial_records_sha256": initial_records_digest(
            sha256(immutable_final_goal), list(initial_skill_ids), initial,
        ),
        "events": [{
            "event": "initialized",
            "boundary_frames": 0,
            "actual_frames": 0,
            "action": "initialized",
            "retrieved_skill_ids": [],
            "added_skill_ids": [],
            "reason": "bootstrap frozen scalar snapshot",
        }],
    }
    return validate_library(document)


def append_proposal(
    document: Mapping[str, Any],
    proposal: Mapping[str, Any],
    *,
    boundary_frames: int,
    actual_frames: int,
    retrieved_skill_ids: Sequence[str],
) -> dict[str, Any]:
    """Append one new non-terminal skill, or record a no-op planner decision.

    Existing records, their hashes, bootstrap order and immutable root are
    copied unchanged.  Replacements, splits, rewrites and rollback commands
    are rejected rather than interpreted permissively.
    """
    result = validate_library(document)
    proposal = _mapping(proposal, "proposal")
    if proposal.get("format") != PROPOSAL_FORMAT:
        raise SkillLibraryError("proposal has unsupported format")
    action = proposal.get("action")
    if action not in {"append_skill", "no_append"}:
        raise SkillLibraryError("proposal action must be append_skill or no_append")
    _nonnegative_int(boundary_frames, "boundary_frames", positive=True)
    _nonnegative_int(actual_frames, "actual_frames", positive=True)
    if actual_frames < boundary_frames:
        raise SkillLibraryError("actual_frames cannot precede boundary_frames")
    last_boundary = int(result["events"][-1]["boundary_frames"])
    if boundary_frames <= last_boundary:
        raise SkillLibraryError("planner boundary must strictly advance")
    record_ids = {record["id"] for record in result["records"]}
    retrieved = list(retrieved_skill_ids)
    if len(retrieved) != len(set(retrieved)) or any(item not in record_ids for item in retrieved):
        raise SkillLibraryError("retrieved_skill_ids are not records in this library")
    reason = proposal.get("reason")
    memory = proposal.get("memory", "")
    if not isinstance(reason, str) or not reason.strip() or not isinstance(memory, str):
        raise SkillLibraryError("proposal reason/memory must be strings")
    allowed = {"format", "action", "reason", "memory"}
    added: list[str] = []
    if action == "append_skill":
        allowed.add("skill")
        candidate = _mapping(proposal.get("skill"), "proposal.skill")
        record = deepcopy(dict(candidate))
        if set(record) - {
            "id", "kind", "description", "tags", "trainer_skill", "terminal", "provenance",
        }:
            raise SkillLibraryError("proposal.skill contains immutable/internal fields")
        if record.get("terminal") is not False:
            raise SkillLibraryError("an appended Voyager skill must explicitly be non-terminal")
        record["created_at_frames"] = int(boundary_frames)
        provenance = dict(record.get("provenance", {}))
        provenance.update({
            "source": "llm_proposal",
            "boundary_frames": int(boundary_frames),
            "proposal_sha256": sha256(proposal),
        })
        record["provenance"] = provenance
        record = _finalize_record(record)
        _validate_record(record, result["immutable_final_goal"])
        if record["id"] in record_ids:
            raise SkillLibraryError("append_skill id already exists")
        result["records"].append(record)
        added = [str(record["id"])]
    if set(proposal) != allowed:
        raise SkillLibraryError("proposal has unsupported fields for its action")
    result["events"].append({
        "event": "planner_checkpoint",
        "boundary_frames": int(boundary_frames),
        "actual_frames": int(actual_frames),
        "action": str(action),
        "retrieved_skill_ids": retrieved,
        "added_skill_ids": added,
        "proposal_sha256": sha256(proposal),
        "memory": memory,
        "reason": reason,
    })
    return validate_library(result)


def retrieve(
    document: Mapping[str, Any],
    query: str,
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Deterministic, inspectable lexical retrieval over append-only records."""
    validated = validate_library(document)
    if not isinstance(query, str) or not query.strip():
        raise SkillLibraryError("retrieval query must be nonempty")
    _nonnegative_int(limit, "limit", positive=True)
    query_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
    ranked: list[tuple[int, int, str, dict[str, Any]]] = []
    for index, record in enumerate(validated["records"]):
        searchable = " ".join([
            record["id"], record["description"], *record["tags"],
            record["trainer_skill"]["name"],
            record["trainer_skill"]["success_condition"]["type"],
        ]).lower()
        tokens = set(re.findall(r"[a-z0-9_]+", searchable))
        score = 3 * len(query_tokens & set(record["tags"])) + len(query_tokens & tokens)
        if record["terminal"]:
            score += 1
        ranked.append((score, -index, record["id"], record))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [deepcopy(item[3]) for item in ranked[:limit]]


def materialize_phase_snapshot(
    document: Mapping[str, Any], skill_ids: Sequence[str]) -> dict[str, Any]:
    """Produce an immutable ``cogrow.craftax/train.py`` skills document.

    This does not mutate the library.  A future run can use newly appended
    records, but an already-running scalar invocation retains its own frozen
    snapshot and checkpoint; no hot curriculum rewrite is attempted.
    """
    validated = validate_library(document)
    ordered = list(skill_ids)
    if not ordered or len(ordered) != len(set(ordered)):
        raise SkillLibraryError("snapshot skill ids must be nonempty and unique")
    by_id = {record["id"]: record for record in validated["records"]}
    if any(skill_id not in by_id for skill_id in ordered):
        raise SkillLibraryError("snapshot references a missing library record")
    selected = [by_id[skill_id] for skill_id in ordered]
    if not selected[-1]["terminal"] or any(record["terminal"] for record in selected[:-1]):
        raise SkillLibraryError("snapshot must end at the sole immutable terminal skill")
    return {
        "source": "voyager append-only library materialization",
        "library_format": LIBRARY_FORMAT,
        "library_root_goal_sha256": validated["immutable_final_goal_sha256"],
        "library_skill_ids": ordered,
        "skills": [deepcopy(record["trainer_skill"]) for record in selected],
    }


def load_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SkillLibraryError(f"missing JSON file: {path}") from error
    except json.JSONDecodeError as error:
        raise SkillLibraryError(f"invalid JSON in {path}: {error}") from error
    return _mapping(raw, str(path))  # type: ignore[return-value]


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically replace one explicitly named small JSON artifact."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
