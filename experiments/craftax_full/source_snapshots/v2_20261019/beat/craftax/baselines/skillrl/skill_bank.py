"""Tamper-evident append-only SkillBank for the Craftax SkillRL adaptation.

SkillRL's language-side memory is deliberately kept outside Craftax's policy
input.  A bank transaction is valid only if its complete bootstrap, every
later typed card, and every append event validate together.  This makes a
failed proposal a no-op: callers compile a candidate curriculum before they
call :func:`append_event`, and this module writes only a fully validated,
atomically replaced document.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence


FORMAT = "skillrl_craftax_skillbank_v2"
SCHEMA_VERSION = 2
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{2,79}$")
_MEMORY_KEYS = {"general_skills", "task_skills", "mistakes"}


class SkillBankError(ValueError):
    """Raised when a SkillBank is malformed or a transaction is unsafe."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _exact_mapping(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SkillBankError(f"{label} must have exactly {sorted(expected)}")
    return dict(value)


def _nonnegative_int(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SkillBankError(f"{label} must be an integer")
    if value < 0 or (positive and value <= 0):
        requirement = "positive" if positive else "nonnegative"
        raise SkillBankError(f"{label} must be {requirement}")
    return int(value)


def _entry_digest(entry: Mapping[str, Any]) -> str:
    return _sha256({key: value for key, value in entry.items() if key != "entry_sha256"})


def _event_digest(event: Mapping[str, Any]) -> str:
    return _sha256({key: value for key, value in event.items() if key != "event_sha256"})


def _bootstrap_digest(
    immutable_goal_sha256: str,
    bootstrap_ids: Sequence[str],
    bootstrap_entries: Sequence[Mapping[str, Any]],
) -> str:
    return _sha256({
        "immutable_goal_sha256": immutable_goal_sha256,
        "bootstrap_skill_ids": list(bootstrap_ids),
        "bootstrap_entries": list(bootstrap_entries),
    })


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False,
        prefix=f".{path.name}.", suffix=".tmp",
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _validate_trainer_skill(skill: Any, *, expected_id: str) -> dict[str, Any]:
    result = _exact_mapping(skill, {"name", "success_condition", "reward"}, "trainer_skill")
    if result["name"] != expected_id:
        raise SkillBankError("trainer_skill.name must equal its immutable SkillBank id")
    if not isinstance(result["success_condition"], Mapping):
        raise SkillBankError("trainer_skill.success_condition must be an object")
    if not isinstance(result["reward"], Mapping):
        raise SkillBankError("trainer_skill.reward must be an object")
    # Ensure the stored value is JSON-only before its hash becomes audit data.
    _canonical_bytes(result)
    return deepcopy(result)


def _make_entry(skill: Mapping[str, Any], *, source: str, frames: int) -> dict[str, Any]:
    if source not in {"bootstrap", "planner_split"}:
        raise SkillBankError(f"unsupported SkillBank entry source: {source!r}")
    raw = dict(skill)
    name = raw.get("name")
    if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
        raise SkillBankError(f"invalid typed SkillBank id: {name!r}")
    result = {
        "id": name,
        "source": source,
        "added_at_frames": _nonnegative_int(frames, "added_at_frames"),
        "trainer_skill": _validate_trainer_skill(raw, expected_id=name),
    }
    result["entry_sha256"] = _entry_digest(result)
    return result


def _validate_entry(entry: Any) -> dict[str, Any]:
    result = _exact_mapping(
        entry,
        {"id", "source", "added_at_frames", "trainer_skill", "entry_sha256"},
        "SkillBank entry",
    )
    identifier = result["id"]
    if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
        raise SkillBankError("SkillBank entry id must be a lowercase identifier")
    if result["source"] not in {"bootstrap", "planner_split"}:
        raise SkillBankError("SkillBank entry source is unsupported")
    _nonnegative_int(result["added_at_frames"], "entry.added_at_frames")
    result["trainer_skill"] = _validate_trainer_skill(result["trainer_skill"], expected_id=identifier)
    if result["entry_sha256"] != _entry_digest(result):
        raise SkillBankError(f"SkillBank entry hash mismatch for {identifier!r}")
    return deepcopy(result)


def validate_memory(value: Any) -> str:
    """Accept only a compact, structured planner lesson and canonicalize it."""
    if not isinstance(value, str):
        raise SkillBankError("planner memory must be a JSON string")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise SkillBankError(f"planner memory is not JSON: {error}") from error
    if not isinstance(parsed, Mapping) or set(parsed) != _MEMORY_KEYS:
        raise SkillBankError(f"planner memory must have exactly {sorted(_MEMORY_KEYS)}")
    normalized: dict[str, list[str]] = {}
    for key in sorted(_MEMORY_KEYS):
        rows = parsed[key]
        if not isinstance(rows, list) or len(rows) > 16:
            raise SkillBankError(f"planner memory.{key} must be a <=16-item list")
        if any(not isinstance(row, str) or not row.strip() or len(row) > 500 for row in rows):
            raise SkillBankError(f"planner memory.{key} must contain short nonempty strings")
        normalized[key] = list(rows)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _make_event(
    *,
    event: str,
    boundary_frames: int,
    actual_frames: int,
    action: str,
    retrieved_ids: Sequence[str],
    added_ids: Sequence[str],
    reason: str,
    memory: str,
) -> dict[str, Any]:
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 2_000:
        raise SkillBankError("planner reason must be a short nonempty string")
    result = {
        "event": event,
        "boundary_frames": _nonnegative_int(boundary_frames, "event.boundary_frames"),
        "actual_frames": _nonnegative_int(actual_frames, "event.actual_frames"),
        "action": action,
        "retrieved_ids": list(retrieved_ids),
        "added_ids": list(added_ids),
        "reason": reason,
        "memory": validate_memory(memory),
    }
    result["event_sha256"] = _event_digest(result)
    return result


def _validate_event(event: Any) -> dict[str, Any]:
    result = _exact_mapping(
        event,
        {
            "event", "boundary_frames", "actual_frames", "action", "retrieved_ids",
            "added_ids", "reason", "memory", "event_sha256",
        },
        "SkillBank event",
    )
    if not isinstance(result["event"], str) or not isinstance(result["action"], str):
        raise SkillBankError("SkillBank event/action must be strings")
    _nonnegative_int(result["boundary_frames"], "event.boundary_frames")
    _nonnegative_int(result["actual_frames"], "event.actual_frames")
    for key in ("retrieved_ids", "added_ids"):
        values = result[key]
        if not isinstance(values, list) or any(not isinstance(item, str) or not _IDENTIFIER.fullmatch(item) for item in values):
            raise SkillBankError(f"event.{key} must be lowercase identifier list")
        if len(values) != len(set(values)):
            raise SkillBankError(f"event.{key} contains duplicate ids")
    if not isinstance(result["reason"], str) or not result["reason"].strip() or len(result["reason"]) > 2_000:
        raise SkillBankError("event.reason must be a short nonempty string")
    result["memory"] = validate_memory(result["memory"])
    if result["event_sha256"] != _event_digest(result):
        raise SkillBankError("SkillBank event hash mismatch")
    return deepcopy(result)


def _empty_memory() -> str:
    return json.dumps({key: [] for key in sorted(_MEMORY_KEYS)}, sort_keys=True, separators=(",", ":"))


def validate_bank(document: Any) -> dict[str, Any]:
    """Validate the full append-only history and return a defensive copy."""
    result = _exact_mapping(
        document,
        {
            "format", "schema_version", "task", "immutable_final_goal", "immutable_goal_sha256",
            "bootstrap_skill_ids", "bootstrap_entries_sha256", "entries", "events",
        },
        "SkillBank document",
    )
    if result["format"] != FORMAT or result["schema_version"] != SCHEMA_VERSION:
        raise SkillBankError("unsupported SkillBank format/schema version")
    if not isinstance(result["task"], str) or not result["task"]:
        raise SkillBankError("SkillBank task must be a nonempty string")
    if not isinstance(result["immutable_final_goal"], Mapping):
        raise SkillBankError("immutable_final_goal must be an object")
    immutable_goal = deepcopy(dict(result["immutable_final_goal"]))
    _canonical_bytes(immutable_goal)
    if result["immutable_goal_sha256"] != _sha256(immutable_goal):
        raise SkillBankError("immutable final-goal hash mismatch")

    raw_entries = result["entries"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise SkillBankError("SkillBank entries must be a nonempty list")
    entries = [_validate_entry(entry) for entry in raw_entries]
    ids = [entry["id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise SkillBankError("SkillBank entry IDs must be unique")
    bootstrap_ids = result["bootstrap_skill_ids"]
    if not isinstance(bootstrap_ids, list) or not bootstrap_ids:
        raise SkillBankError("bootstrap_skill_ids must be a nonempty list")
    if any(not isinstance(identifier, str) for identifier in bootstrap_ids):
        raise SkillBankError("bootstrap_skill_ids must be strings")
    if len(bootstrap_ids) != len(set(bootstrap_ids)):
        raise SkillBankError("bootstrap_skill_ids must be unique")
    count = len(bootstrap_ids)
    if count > len(entries) or bootstrap_ids != ids[:count]:
        raise SkillBankError("bootstrap IDs must exactly bind the initial ordered entries")
    bootstrap_entries = entries[:count]
    if any(entry["source"] != "bootstrap" or entry["added_at_frames"] != 0 for entry in bootstrap_entries):
        raise SkillBankError("bootstrap entries must be frame-zero bootstrap records")
    if any(entry["source"] != "planner_split" for entry in entries[count:]):
        raise SkillBankError("only planner splits may follow bootstrap entries")
    if bootstrap_entries[-1]["trainer_skill"]["success_condition"] != immutable_goal:
        raise SkillBankError("last bootstrap card must equal immutable benchmark goal")
    if any(entry["trainer_skill"]["success_condition"] == immutable_goal for entry in bootstrap_entries[:-1]):
        raise SkillBankError("only last bootstrap card may be terminal")
    if any(entry["trainer_skill"]["success_condition"] == immutable_goal for entry in entries[count:]):
        raise SkillBankError("an appended SkillBank card cannot duplicate the terminal goal")
    if result["bootstrap_entries_sha256"] != _bootstrap_digest(
        result["immutable_goal_sha256"], bootstrap_ids, bootstrap_entries,
    ):
        raise SkillBankError("bootstrap fingerprint mismatch")
    previous_entry_frame = 0
    for entry in entries[count:]:
        if entry["added_at_frames"] <= 0 or entry["added_at_frames"] < previous_entry_frame:
            raise SkillBankError("planner entries must be ordered at positive boundary frames")
        previous_entry_frame = entry["added_at_frames"]

    raw_events = result["events"]
    if not isinstance(raw_events, list) or not raw_events:
        raise SkillBankError("SkillBank must include its initialization event")
    events = [_validate_event(event) for event in raw_events]
    initial = events[0]
    if (
        initial["event"] != "initialized" or initial["action"] != "initialized"
        or initial["boundary_frames"] != 0 or initial["actual_frames"] != 0
        or initial["retrieved_ids"] or initial["added_ids"]
    ):
        raise SkillBankError("SkillBank initialization event is malformed")
    visible_ids = set(ids[:count])
    expected_added = entries[count:]
    offset = 0
    last_boundary = 0
    for event in events[1:]:
        if event["event"] != "planner_boundary" or event["action"] != "split_phase":
            raise SkillBankError("only a split transaction may follow SkillBank initialization")
        boundary = event["boundary_frames"]
        if boundary <= last_boundary or event["actual_frames"] < boundary:
            raise SkillBankError("SkillBank planner boundaries must strictly advance")
        if any(identifier not in visible_ids for identifier in event["retrieved_ids"]):
            raise SkillBankError("SkillBank retrieval references a future or unknown card")
        added_ids = event["added_ids"]
        if not 1 <= len(added_ids) <= 3:
            raise SkillBankError("each SkillBank transaction must append one to three cards")
        expected = expected_added[offset: offset + len(added_ids)]
        if added_ids != [entry["id"] for entry in expected]:
            raise SkillBankError("SkillBank event additions do not match append-only entries")
        if any(entry["added_at_frames"] != boundary for entry in expected):
            raise SkillBankError("SkillBank entry frame does not match its event boundary")
        visible_ids.update(added_ids)
        offset += len(added_ids)
        last_boundary = boundary
    if offset != len(expected_added):
        raise SkillBankError("SkillBank appended entries are missing audit events")
    return deepcopy(result)


def make_bank(
    *, task: str, final_goal: Mapping[str, Any], skills: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Create a fresh, fully bound frame-zero SkillBank."""
    if not skills:
        raise SkillBankError("a SkillBank needs at least one bootstrap skill")
    entries = [_make_entry(skill, source="bootstrap", frames=0) for skill in skills]
    final_goal_copy = deepcopy(dict(final_goal))
    if entries[-1]["trainer_skill"]["success_condition"] != final_goal_copy:
        raise SkillBankError("last bootstrap skill must equal immutable benchmark goal")
    goal_hash = _sha256(final_goal_copy)
    bootstrap_ids = [entry["id"] for entry in entries]
    document = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "task": str(task),
        "immutable_final_goal": final_goal_copy,
        "immutable_goal_sha256": goal_hash,
        "bootstrap_skill_ids": bootstrap_ids,
        "bootstrap_entries_sha256": _bootstrap_digest(goal_hash, bootstrap_ids, entries),
        "entries": entries,
        "events": [_make_event(
            event="initialized",
            boundary_frames=0,
            actual_frames=0,
            action="initialized",
            retrieved_ids=(),
            added_ids=(),
            reason="fixed typed bootstrap cards",
            memory=_empty_memory(),
        )],
    }
    return validate_bank(document)


def load_bank(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SkillBankError(f"missing SkillBank document: {path}") from error
    except json.JSONDecodeError as error:
        raise SkillBankError(f"invalid JSON in SkillBank document: {path}: {error}") from error
    return validate_bank(document)


def write_bank(path: Path, document: Mapping[str, Any]) -> None:
    _atomic_json(path, validate_bank(document))


def bootstrap_skills(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the immutable bootstrap snapshot in its committed order."""
    validated = validate_bank(document)
    by_id = {entry["id"]: entry for entry in validated["entries"]}
    return [deepcopy(by_id[identifier]["trainer_skill"]) for identifier in validated["bootstrap_skill_ids"]]


def retrieved_entries(document: Mapping[str, Any], limit: int = 6) -> list[dict[str, Any]]:
    """Deterministic recency retrieval; planner language never reaches PPO."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise SkillBankError("retrieval limit must be positive")
    validated = validate_bank(document)
    return deepcopy(validated["entries"][-limit:])


def append_event(
    path: Path,
    *,
    boundary_frames: int,
    actual_frames: int,
    action: str,
    decision: Mapping[str, Any],
    retrieved_ids: Sequence[str],
    added_skills: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Append a compiled, append-only typed-card transaction atomically.

    No ``keep_training`` event is persisted: a no-op has no mutable SkillBank
    effect, while the trainer manifest retains the read-only planner outcome.
    """
    if action != "split_phase":
        raise SkillBankError("only a compiled split may mutate the SkillBank")
    if not 1 <= len(added_skills) <= 3:
        raise SkillBankError("a SkillBank transaction must add one to three cards")
    document = load_bank(path)
    boundary = _nonnegative_int(boundary_frames, "boundary_frames", positive=True)
    actual = _nonnegative_int(actual_frames, "actual_frames", positive=True)
    if actual < boundary:
        raise SkillBankError("actual_frames cannot precede boundary_frames")
    last_boundary = int(document["events"][-1]["boundary_frames"])
    if boundary <= last_boundary:
        raise SkillBankError("planner boundaries must advance strictly")
    known_ids = {entry["id"] for entry in document["entries"]}
    retrieved = list(retrieved_ids)
    if len(retrieved) != len(set(retrieved)) or any(identifier not in known_ids for identifier in retrieved):
        raise SkillBankError("retrieval contains an unknown SkillBank entry")
    entries = [_make_entry(skill, source="planner_split", frames=boundary) for skill in added_skills]
    added_ids = [entry["id"] for entry in entries]
    if len(added_ids) != len(set(added_ids)) or any(identifier in known_ids for identifier in added_ids):
        raise SkillBankError("planner attempted to overwrite an existing SkillBank id")
    reason = decision.get("reason")
    memory = decision.get("memory")
    event = _make_event(
        event="planner_boundary",
        boundary_frames=boundary,
        actual_frames=actual,
        action="split_phase",
        retrieved_ids=retrieved,
        added_ids=added_ids,
        reason=reason,
        memory=memory,
    )
    updated = deepcopy(document)
    updated["entries"].extend(entries)
    updated["events"].append(event)
    updated = validate_bank(updated)
    _atomic_json(path, updated)
    return updated
