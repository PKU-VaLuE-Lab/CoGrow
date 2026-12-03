"""Schema handling for a fixed, sequential typed Craftax reward machine."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any, Mapping

from cogrow.craftax.baselines.arm_fm.embedding import freeze_state_embeddings, state_embedding_matrix
from cogrow.craftax.baselines.arm_fm.runtime import phase_train_module
from cogrow.craftax.baselines.arm_fm.task_registry import task_definition


FORMAT = "arm_fm_craftax_reward_machine"
FORMAT_VERSION = 1
_STATE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
_STATE_KEYS = {"id", "goal", "success_condition", "reward"}


def _condition_atoms(condition: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Flatten the typed condition leaves for the small semantic audit."""

    if str(condition.get("type", "")) in {"all", "any"}:
        return tuple(
            atom
            for child in condition.get("conditions", ())
            for atom in _condition_atoms(child)
        )
    return (condition,)


def _guarantees_tool(
    condition: Mapping[str, Any], tool: str, tier: int,
) -> bool:
    """Whether every satisfying branch establishes the required tool tier."""

    kind = str(condition.get("type", ""))
    if kind == "tool_tier_at_least":
        return (
            str(condition.get("tool", "")) == tool
            and int(condition.get("tier", 0)) >= tier
        )
    children = condition.get("conditions", ())
    if kind == "all":
        return any(_guarantees_tool(child, tool, tier) for child in children)
    if kind == "any":
        return bool(children) and all(
            _guarantees_tool(child, tool, tier) for child in children
        )
    return False


def _has_signal(
    reward: Mapping[str, Any], *, blocks: tuple[str, ...] = (),
    items: tuple[str, ...] = (), achievements: tuple[str, ...] = (),
) -> bool:
    return bool(
        set(reward.get("dense_blocks", ())).intersection(blocks)
        or set(reward.get("dense_items", ())).intersection(items)
        or set(reward.get("achievements", ())).intersection(achievements)
    )


def _semantic_audit(task: str, states: list[Mapping[str, Any]]) -> None:
    """Reject known-invalid Craftax chains before a frozen machine is written.

    This is intentionally narrow: it guards demonstrated LLM failure modes,
    while preserving the freedom to choose broad, task-appropriate states.
    """

    has_wood_pickaxe = False
    errors: list[str] = []
    for state in states:
        identifier = str(state["id"])
        condition = state["success_condition"]
        reward = state["reward"]
        atoms = _condition_atoms(condition)
        atom_types = {str(atom.get("type", "")) for atom in atoms}

        has_stone_target = any(
            atom.get("type") == "inventory_at_least"
            and atom.get("field") == "stone"
            for atom in atoms
        )
        state_has_wood_pickaxe = _guarantees_tool(condition, "pickaxe", 1)
        if has_stone_target and not (has_wood_pickaxe or state_has_wood_pickaxe):
            errors.append(
                f"{identifier}: standalone stone target appears before a wood-pickaxe state"
            )

        for atom in atoms:
            kind = str(atom.get("type", ""))
            if kind == "inventory_at_least":
                field = str(atom.get("field", ""))
                expected = {
                    "wood": (("TREE",), (), ("COLLECT_WOOD",)),
                    "stone": (("STONE",), (), ("COLLECT_STONE",)),
                    "coal": (("COAL",), (), ("COLLECT_COAL",)),
                    "iron": (("IRON",), (), ("COLLECT_IRON",)),
                    "diamond": (("DIAMOND",), (), ("COLLECT_DIAMOND",)),
                }.get(field)
                if expected and not _has_signal(
                    reward,
                    blocks=expected[0],
                    items=expected[1],
                    achievements=expected[2],
                ):
                    errors.append(
                        f"{identifier}: {field} state omits its available typed shaping signal"
                    )
            elif kind == "tool_tier_at_least":
                tool = str(atom.get("tool", ""))
                tier = int(atom.get("tier", 0))
                expected_achievements = {
                    ("pickaxe", 1): ("MAKE_WOOD_PICKAXE",),
                    ("pickaxe", 2): ("MAKE_STONE_PICKAXE",),
                    ("pickaxe", 3): ("MAKE_IRON_PICKAXE",),
                    ("sword", 2): ("MAKE_STONE_SWORD",),
                }.get((tool, tier), ())
                blocks = ("CRAFTING_TABLE", "FURNACE") if tier >= 3 else ("CRAFTING_TABLE",)
                if expected_achievements and not _has_signal(
                    reward, blocks=blocks, achievements=expected_achievements
                ):
                    errors.append(
                        f"{identifier}: {tool} tier-{tier} state omits its available crafting signal"
                    )
            elif kind == "current_level_kills_at_least":
                if not _has_signal(
                    reward,
                    achievements=("DEFEAT_ORC_SOLIDER", "DEFEAT_ORC_MAGE"),
                ):
                    errors.append(
                        f"{identifier}: floor-kill state omits available Orc achievement signals"
                    )

        if len(atoms) == 1 and atoms[0].get("type") in {
            "player_level_at_least", "player_level_equals",
        }:
            level = int(atoms[0].get("level", 0))
            entry = (
                ("ENTER_GNOMISH_MINES",)
                if level >= 2
                else ("ENTER_DUNGEON",)
            )
            if not _has_signal(
                reward,
                items=("LADDER_DOWN",),
                achievements=entry,
            ):
                errors.append(
                    f"{identifier}: level-transition state omits its available ladder/entry signal"
                )

        has_ladder_distance = "down_ladder_within" in atom_types
        if task == "enter_gnomish_mines" and has_ladder_distance:
            has_floor_one = any(
                atom.get("type") == "player_level_equals"
                and int(atom.get("level", -1)) == 1
                for atom in atoms
            )
            has_unlocked = any(
                atom.get("type") == "down_ladder_unlocked" for atom in atoms
            )
            if not (has_floor_one and has_unlocked):
                errors.append(
                    f"{identifier}: floor-1 ladder approach requires level-1 and unlocked guards"
                )
            if not _has_signal(reward, items=("LADDER_DOWN",)):
                errors.append(
                    f"{identifier}: floor-1 ladder approach omits LADDER_DOWN shaping"
                )
        has_wood_pickaxe = has_wood_pickaxe or state_has_wood_pickaxe
    if errors:
        raise ValueError("ARM-FM semantic audit failed: " + "; ".join(errors))


def machine_skills(machine: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Adapt machine states to CoGrow's typed sequential skill runtime."""

    return [
        {
            "name": str(state["id"]),
            "success_condition": deepcopy(state["success_condition"]),
            "reward": deepcopy(state["reward"]),
        }
        for state in machine["states"]
    ]


def validate_machine(
    machine: Mapping[str, Any],
    *,
    expected_task: str | None = None,
    require_embeddings: bool = True,
) -> None:
    """Validate the restricted RM schema and compile its exact typed rewards."""

    if machine.get("format") != FORMAT:
        raise ValueError(f"machine format must be {FORMAT}")
    if int(machine.get("format_version", 0)) != FORMAT_VERSION:
        raise ValueError(f"machine format_version must be {FORMAT_VERSION}")
    expected_keys = {
        "format", "format_version", "task", "terminal_condition", "states",
    }
    if require_embeddings:
        expected_keys.add("frozen_text_embedding")
    if set(machine) != expected_keys:
        raise ValueError(f"machine must have exactly {expected_keys}")
    task = str(machine.get("task", ""))
    if expected_task is not None and task != expected_task:
        raise ValueError(f"machine task {task} does not match requested {expected_task}")
    definition = task_definition(task)
    if machine.get("terminal_condition") != definition["terminal_condition"]:
        raise ValueError("machine terminal_condition differs from immutable task goal")
    states = machine.get("states")
    if not isinstance(states, list) or not 1 <= len(states) <= 8:
        raise ValueError("reward machine requires 1 through 8 nonterminal states")
    identifiers = []
    for state in states:
        if not isinstance(state, Mapping) or set(state) != _STATE_KEYS:
            raise ValueError(f"state must have exactly {_STATE_KEYS}: {state}")
        identifier = str(state["id"])
        if not _STATE_ID_RE.fullmatch(identifier):
            raise ValueError(f"invalid state id: {identifier}")
        if not isinstance(state["goal"], str) or not state["goal"].strip():
            raise ValueError(f"state {identifier} needs a nonempty goal")
        if not isinstance(state["success_condition"], Mapping):
            raise ValueError(f"state {identifier} needs a typed success_condition")
        if not isinstance(state["reward"], Mapping):
            raise ValueError(f"state {identifier} needs a typed reward")
        identifiers.append(identifier)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("reward-machine state ids must be unique")
    if states[-1]["success_condition"] != definition["terminal_condition"]:
        raise ValueError("last state must retain the immutable task terminal condition")

    # This is the source-of-truth static check for all supported predicates,
    # progress fields, block names, item names and achievement names.
    phase_train_module().compile_skill_runtime(
        machine_skills(machine),
        radius=30,
        dense_reward_scale=0.01,
        health_penalty_scale=0.1,
    )
    _semantic_audit(task, states)
    if require_embeddings:
        matrix = state_embedding_matrix(machine)
        if len(matrix) != len(states):
            raise ValueError("frozen embedding count does not match states")


def freeze_machine(machine: Mapping[str, Any], embedding_dimension: int) -> dict[str, Any]:
    """Attach deterministic language embeddings, then validate the full machine."""

    frozen = deepcopy(dict(machine))
    task = str(frozen["task"])
    frozen["frozen_text_embedding"] = freeze_state_embeddings(
        task_definition(task)["description"], frozen["states"], embedding_dimension
    )
    validate_machine(frozen, require_embeddings=True)
    return frozen


def load_machine(
    path: Path,
    *,
    expected_task: str | None = None,
    require_embeddings: bool = True,
) -> dict[str, Any]:
    machine = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(machine, dict):
        raise ValueError(f"machine must be a JSON object: {path}")
    validate_machine(
        machine,
        expected_task=expected_task,
        require_embeddings=require_embeddings,
    )
    return machine
