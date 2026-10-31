"""Phase-conditioned PPO for Full Craftax tasks and fixed-prior ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Mapping, NamedTuple, Sequence

from craftax.craftax.constants import (
    Action,
    Achievement,
    BlockType,
    DIRECTIONS,
    ItemType,
    MOB_TYPE_DEFENSE_MAPPING,
    MONSTERS_KILLED_TO_CLEAR_LEVEL,
)
from craftax.craftax.util.game_logic_utils import get_damage, get_player_damage_vector, in_bounds
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.model import PhaseActorCritic, apply_policy, initial_memory, initialize_phase_params


class Transition(NamedTuple):
    done: Any
    action: Any
    value: Any
    reward: Any
    log_prob: Any
    observation: Any
    skill_id: Any
    success: Any


class RunnerState(NamedTuple):
    environment_state: Any
    observation: Any
    skill_ids: Any
    frontier_states: Any
    frontier_valid: Any
    rng: Any
    memory: Any = ()
    visited: Any = ()


def initial_visited(states: Any, enabled: bool) -> Any:
    if not enabled:
        return ()
    count = states.player_level.shape[0]
    return jnp.zeros((count, 48, 48), dtype=bool).at[
        jnp.arange(count), states.player_position[:, 0], states.player_position[:, 1]
    ].set(states.player_level == 0)


def first_visit_reward(previous_state: Any, state: Any, visited: Any,
                       terminal: Any, global_frames: Any, scale: float,
                       decay_frames: int) -> tuple[Any, Any]:
    indices = (jnp.arange(visited.shape[0]), state.player_position[:, 0],
               state.player_position[:, 1])
    seen = visited[indices]
    surface = state.player_level == 0
    first = (previous_state.player_level == 0) & surface & ~seen & ~terminal
    coefficient = scale * jnp.maximum(0, decay_frames - global_frames) / float(decay_frames)
    return coefficient * first, visited.at[indices].set(seen | surface)


class CompiledSkillRuntime(NamedTuple):
    targets: Any
    condition_values: Any
    satisfied: Any
    auxiliary_satisfied: Any
    reward: Any
    goal_complete: Any


def tree_select(mask: Any, selected: Any, original: Any) -> Any:
    return jax.tree.map(
        lambda new, old: jnp.where(
            mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim)),
            new,
            old,
        ),
        selected,
        original,
    )


def categorical_log_prob(logits: Any, actions: Any) -> Any:
    return jnp.take_along_axis(
        jax.nn.log_softmax(logits),
        actions[..., None],
        axis=-1,
    )[..., 0]


def categorical_entropy(logits: Any) -> Any:
    log_probabilities = jax.nn.log_softmax(logits)
    probabilities = jax.nn.softmax(logits)
    return -(probabilities * log_probabilities).sum(axis=-1)


def melee_damage(state: Any, action: Any) -> Any:
    """Exact effective HP removed by this step's floor-one melee interaction."""
    eligible = (
        (state.player_level == 1)
        & (state.monsters_killed[1] < MONSTERS_KILLED_TO_CLEAR_LEVEL)
        & (action == Action.DO.value)
        & ~state.is_sleeping
        & ~state.is_resting
    )
    target_position = state.player_position + DIRECTIONS[state.player_direction]
    damage_vector = get_player_damage_vector(state)
    total = jnp.asarray(0.0, dtype=jnp.float32)
    for field, class_id in (("melee_mobs", 1), ("ranged_mobs", 2)):
        mobs = getattr(state, field)
        hit = mobs.mask[1] & jnp.all(mobs.position[1] == target_position, axis=-1)
        defenses = MOB_TYPE_DEFENSE_MAPPING[mobs.type_id[1], class_id]
        damage = jax.vmap(lambda defense: get_damage(damage_vector, defense))(defenses)
        effective_damage = jnp.minimum(jnp.maximum(mobs.health[1], 0.0), damage)
        total += jnp.where(hit, effective_damage, 0.0).sum()
    return jnp.where(eligible, total, 0.0)


def opened_chest(previous_state: Any, state: Any, action: Any) -> Any:
    """Whether an awake DO interaction actually turned the facing chest into a path."""
    position = previous_state.player_position + DIRECTIONS[previous_state.player_direction]
    level = previous_state.player_level
    return (
        (action == Action.DO.value)
        & ~previous_state.is_sleeping
        & ~previous_state.is_resting
        & in_bounds(previous_state, position)
        & (level == state.player_level)
        & (previous_state.map[level, position[0], position[1]] == BlockType.CHEST.value)
        & (state.map[level, position[0], position[1]] == BlockType.PATH.value)
    )


def hydration_potential_reward(
    previous_state: Any, state: Any, terminal: Any, gamma: float
) -> Any:
    """Unit-scale episodic drinking potential; every terminal has zero potential."""
    previous_potential = jnp.minimum(previous_state.player_drink, 3)
    potential = jnp.where(terminal, 0, jnp.minimum(state.player_drink, 3))
    return gamma * potential - previous_potential


def energy_potential_reward(
    previous_state: Any, state: Any, terminal: Any, gamma: float
) -> Any:
    """Unit-scale episodic energy potential; every terminal has zero potential."""
    previous_potential = jnp.minimum(previous_state.player_energy, 3)
    potential = jnp.where(terminal, 0, jnp.minimum(state.player_energy, 3))
    return gamma * potential - previous_potential


def nearest_position_offset(
    positions: Any,
    valid: Any,
    player_position: Any,
    radius: int,
) -> Any:
    """Return the nearest Manhattan offset or the paper radius sentinel."""

    offsets = positions - player_position
    distances = jnp.abs(offsets).sum(axis=-1)
    candidates = jnp.logical_and(valid, distances <= radius)
    index = jnp.argmin(jnp.where(candidates, distances, 2 * radius + 1))
    return jnp.where(
        jnp.any(candidates),
        offsets[index],
        jnp.full((2,), radius, dtype=offsets.dtype),
    )


def nearest_map_offsets(state: Any, block_ids: Any, radius: int) -> Any:
    """Return fixed-radius nearest offsets on the player's current map."""

    block_map = (
        state.map[state.player_level]
        if hasattr(state, "player_level")
        else state.map
    )
    rows, columns = jnp.indices(block_map.shape)
    positions = jnp.stack((rows, columns), axis=-1).reshape((-1, 2))
    blocks = block_map.reshape((-1,))
    return jax.vmap(
        lambda block: nearest_position_offset(
            positions,
            blocks == block,
            state.player_position,
            radius,
        )
    )(block_ids)


def down_ladder_facts(state: Any) -> tuple[Any, Any, Any]:
    """Current-floor ladder distance, existence, and unlock flag, batched or scalar."""
    level = state.player_level
    ladder = jnp.take_along_axis(
        state.down_ladders, level[..., None, None], axis=-2
    )[..., 0, :]
    height, width = state.item_map.shape[-2:]
    item_index = (level * height + ladder[..., 0]) * width + ladder[..., 1]
    item = jnp.take_along_axis(
        state.item_map.reshape(state.item_map.shape[:-3] + (-1,)),
        item_index[..., None],
        axis=-1,
    )[..., 0]
    exists = item == ItemType.LADDER_DOWN.value
    kills = jnp.take_along_axis(
        state.monsters_killed, level[..., None], axis=-1
    )[..., 0]
    distance = jnp.abs(ladder - state.player_position).sum(axis=-1)
    return distance, exists, exists & (kills >= MONSTERS_KILLED_TO_CLEAR_LEVEL)


def make_observer(
    environment: Any,
    *,
    radius: int,
    block_names: Sequence[str],
    entity_names: Sequence[str],
) -> Any:
    """Append the paper-style local nearest block and mob offsets."""

    block_ids = jnp.asarray(
        [BlockType[name].value for name in block_names],
        dtype=jnp.int32,
    )
    classic_entities = {
        "zombie": "zombies",
        "cow": "cows",
        "skeleton": "skeletons",
    }
    entity_fields = tuple(
        classic_entities.get(name, name) for name in entity_names
    )

    def observe(state: Any) -> Any:
        block_offsets = nearest_map_offsets(state, block_ids, radius)
        entity_offsets = []
        for field in entity_fields:
            entities = getattr(state, field)
            positions = entities.position
            valid = entities.mask
            if hasattr(state, "player_level"):
                positions = positions[state.player_level]
                valid = valid[state.player_level]
            entity_offsets.append(
                nearest_position_offset(
                    positions,
                    valid,
                    state.player_position,
                    radius,
                )
            )
        return jnp.concatenate(
            (
                environment.get_obs(state),
                block_offsets.astype(jnp.float32).reshape((-1,)) / radius,
                jnp.stack(entity_offsets).astype(jnp.float32).reshape((-1,))
                / radius,
            )
        )

    return observe


def compile_skill_runtime(
    skills: Sequence[dict[str, Any]],
    *,
    radius: int,
    dense_reward_scale: float,
    health_penalty_scale: float,
    auxiliary_conditions: Sequence[dict[str, Any]] = (),
    reward_clip: float | None = 1.0,
    kill_progress_scale: float = 1.0,
) -> CompiledSkillRuntime:
    """Compile shared facts, skill completion, and phase rewards."""

    success_conditions = tuple(
        skill["success_condition"]
        if "success_condition" in skill
        else {
            "type": "inventory_at_least",
            "field": skill["state_field"],
            "target": skill["target"],
        }
        for skill in skills
    )
    reward_specs = tuple(
        {"dense_blocks": [], "achievements": [], **skill["reward"]}
        if "reward" in skill
        else {
            "progress": {
                "type": "legacy_inventory",
                "field": skill["state_field"],
                "target": skill["target"],
            },
            "dense_blocks": skill["dense_blocks"],
            "achievements": [
                {
                    "place_table": "PLACE_TABLE",
                    "place_furnace": "PLACE_FURNACE",
                }[name]
                for name in skill["ephemeral_actions"]
            ],
        }
        for skill in skills
    )
    progress_types = {
        "legacy_inventory": 0,
        "inventory": 1,
        "tool": 1,
        "player_level": 2,
        "current_level_kills": 3,
        "player_dexterity": 4,
        "player_strength": 4,
    }
    state_fields = tuple(
        str(spec["progress"].get("field", "wood"))
        for spec in reward_specs
    )
    targets = jnp.asarray(
        [int(spec["progress"].get("target", 1)) for spec in reward_specs],
        dtype=jnp.int32,
    )
    progress_type_names = tuple(
        str(spec["progress"]["type"]) for spec in reward_specs
    )
    progress_type_ids = jnp.asarray(
        [progress_types[name] for name in progress_type_names],
        dtype=jnp.int32,
    )
    legacy_rewards = progress_type_ids == progress_types["legacy_inventory"]
    max_dense_blocks = max(len(spec["dense_blocks"]) for spec in reward_specs)
    dense_blocks = jnp.asarray(
        [
            [
                BlockType[name].value
                for name in spec["dense_blocks"]
            ]
            + [-1] * (max_dense_blocks - len(spec["dense_blocks"]))
            for spec in reward_specs
        ],
        dtype=jnp.int32,
    )
    for spec in reward_specs:
        if set(spec.get("dense_items", ())) - {"LADDER_DOWN"}:
            raise ValueError("dense_items supports only LADDER_DOWN")
    ladder_rewards = [
        "LADDER_DOWN" in spec.get("dense_items", ()) for spec in reward_specs
    ]
    needs_ladder_reward = any(ladder_rewards)
    dense_ladders = jnp.asarray(ladder_rewards, dtype=jnp.bool_)
    max_achievements = max(len(spec["achievements"]) for spec in reward_specs)
    achievement_indices = jnp.asarray(
        [
            [
                Achievement[name].value
                for name in spec["achievements"]
            ]
            + [-1] * (max_achievements - len(spec["achievements"]))
            for spec in reward_specs
        ],
        dtype=jnp.int32,
    )

    all_conditions = (*success_conditions, *auxiliary_conditions)
    inventory_fields = {
        "wood",
        "stone",
        "coal",
        "iron",
        "diamond",
        "sapling",
        "pickaxe",
        "sword",
        "bow",
        "arrows",
        "armour",
        "torches",
        "ruby",
        "sapphire",
        "potions",
        "books",
    }
    for progress_type, state_field in zip(
        progress_type_names,
        state_fields,
        strict=True,
    ):
        if (
            progress_type in {"legacy_inventory", "inventory", "tool"}
            and state_field not in inventory_fields
        ):
            raise ValueError(f"invalid reward inventory field: {state_field}")

    def validate_condition(condition: Mapping[str, Any]) -> None:
        condition_type = str(condition.get("type", ""))
        if condition_type == "inventory_at_least":
            if str(condition.get("field", "")) not in inventory_fields:
                raise ValueError(f"invalid inventory condition: {condition}")
            int(condition["target"])
            return
        if condition_type == "tool_tier_at_least":
            if str(condition.get("tool", "")) not in inventory_fields:
                raise ValueError(f"invalid tool condition: {condition}")
            int(condition["tier"])
            return
        scalar_keys = {
            "player_level_at_least": "level",
            "player_level_equals": "level",
            "player_health_at_least": "health",
            "player_food_at_least": "value",
            "player_drink_at_least": "value",
            "player_energy_at_least": "value",
            "player_dexterity_at_least": "value",
            "player_strength_at_least": "value",
            "current_level_kills_at_least": "kills",
        }
        if condition_type in scalar_keys:
            float(condition[scalar_keys[condition_type]])
            return
        if condition_type == "current_floor_has_diamond":
            return
        if condition_type == "down_ladder_within":
            if float(condition["distance"]) < 0:
                raise ValueError("down_ladder_within distance must be nonnegative")
            return
        if condition_type == "down_ladder_unlocked":
            return
        if condition_type in {"all", "any"}:
            children = condition.get("conditions")
            if not isinstance(children, Sequence) or not children:
                raise ValueError(f"empty composite condition: {condition}")
            for child in children:
                validate_condition(child)
            return
        raise ValueError(f"unsupported condition: {condition_type}")

    for condition in all_conditions:
        validate_condition(condition)
    condition_stack = list(all_conditions)
    condition_types = set()
    while condition_stack:
        condition = condition_stack.pop()
        condition_types.add(str(condition["type"]))
        condition_stack.extend(condition.get("conditions", ()))
    needs_current_diamond = "current_floor_has_diamond" in condition_types
    needs_current_kills = (
        "current_level_kills_at_least" in condition_types
        or "current_level_kills" in progress_type_names
    )
    needs_player_level_progress = "player_level" in progress_type_names
    needs_ladder_conditions = bool(
        condition_types & {"down_ladder_within", "down_ladder_unlocked"}
    )

    def current_level_value(values: Any, state: Any) -> Any:
        selector = jax.nn.one_hot(state.player_level, values.shape[-1])
        return jnp.sum(values * selector, axis=-1)

    def condition_value(facts: dict[str, Any], condition: dict[str, Any]) -> Any:
        condition_type = str(condition["type"])
        if condition_type == "inventory_at_least":
            return (
                getattr(facts["inventory"], str(condition["field"]))
                >= int(condition["target"])
            )
        if condition_type == "tool_tier_at_least":
            return (
                getattr(facts["inventory"], str(condition["tool"]))
                >= int(condition["tier"])
            )
        if condition_type == "player_level_at_least":
            return facts["player_level"] >= int(condition["level"])
        if condition_type == "player_level_equals":
            return facts["player_level"] == int(condition["level"])
        if condition_type == "player_health_at_least":
            return facts["player_health"] >= float(condition["health"])
        if condition_type in {
            "player_food_at_least",
            "player_drink_at_least",
            "player_energy_at_least",
            "player_dexterity_at_least",
            "player_strength_at_least",
        }:
            field_name = condition_type.removeprefix("player_").removesuffix(
                "_at_least"
            )
            return facts[f"player_{field_name}"] >= float(condition["value"])
        if condition_type == "current_floor_has_diamond":
            return facts["current_floor_has_diamond"]
        if condition_type == "current_level_kills_at_least":
            return facts["current_level_kills"] >= int(condition["kills"])
        if condition_type == "down_ladder_within":
            return facts["down_ladder_exists"] & (
                facts["down_ladder_distance"] <= float(condition["distance"])
            )
        if condition_type == "down_ladder_unlocked":
            return facts["down_ladder_unlocked"]
        values = [
            condition_value(facts, child)
            for child in condition["conditions"]
        ]
        if condition_type == "all":
            return jnp.all(jnp.stack(values), axis=0)
        if condition_type == "any":
            return jnp.any(jnp.stack(values), axis=0)
        raise ValueError(condition_type)

    def condition_values(state: Any) -> Any:
        facts = {
            "inventory": state.inventory,
            "player_level": getattr(state, "player_level", 0),
            "player_health": state.player_health,
            "player_food": state.player_food,
            "player_drink": state.player_drink,
            "player_energy": state.player_energy,
        }
        for field in ("player_dexterity", "player_strength"):
            if f"{field}_at_least" in condition_types:
                facts[field] = getattr(state, field)
        if needs_current_diamond:
            level = state.player_level.astype(jnp.int32)
            selector = jax.nn.one_hot(level, state.map.shape[-3])
            current_map = jnp.sum(
                state.map * selector[..., :, None, None],
                axis=-3,
            )
            facts["current_floor_has_diamond"] = jnp.any(
                current_map == BlockType.DIAMOND.value,
                axis=(-2, -1),
            )
        if needs_current_kills:
            facts["current_level_kills"] = current_level_value(
                state.monsters_killed,
                state,
            )
        if needs_ladder_conditions:
            (
                facts["down_ladder_distance"],
                facts["down_ladder_exists"],
                facts["down_ladder_unlocked"],
            ) = down_ladder_facts(state)
        return jnp.stack(
            [
                condition_value(facts, condition)
                for condition in all_conditions
            ],
            axis=-1,
        )

    def phase_satisfied(state: Any) -> Any:
        return condition_values(state)[..., : len(skills)]

    def auxiliary_satisfied(state: Any) -> Any:
        return condition_values(state)[..., len(skills) :]

    def skill_values(state: Any) -> Any:
        return jnp.stack(
            [
                getattr(state, progress_type)
                if progress_type in ("player_dexterity", "player_strength")
                else getattr(state.inventory, name)
                for progress_type, name in zip(progress_type_names, state_fields, strict=True)
            ],
            axis=-1,
        )

    def distances(source_state: Any, selected_blocks: Any) -> Any:
        return jax.vmap(
            lambda state, blocks: jnp.abs(
                nearest_map_offsets(state, blocks, radius)
            ).sum(axis=-1)
        )(
            source_state,
            selected_blocks,
        )

    def reward(
        previous_state: Any,
        state: Any,
        skill_ids: Any,
    ) -> Any:
        previous_values = skill_values(previous_state)
        values = skill_values(state)
        previous_selected = jnp.take_along_axis(
            previous_values,
            skill_ids[..., None],
            axis=-1,
        )[..., 0]
        selected = jnp.take_along_axis(
            values,
            skill_ids[..., None],
            axis=-1,
        )[..., 0]
        selected_targets = targets[skill_ids]
        inventory_progress = (
            jnp.minimum(selected, selected_targets)
            - jnp.minimum(previous_selected, selected_targets)
        ).astype(jnp.float32)
        progress_type = progress_type_ids[skill_ids]
        progress = jnp.where(
            progress_type == progress_types["legacy_inventory"],
            selected - previous_selected,
            inventory_progress,
        ).astype(jnp.float32)
        if needs_player_level_progress:
            progress = jnp.where(
                progress_type == progress_types["player_level"],
                jnp.logical_and(
                    previous_state.player_level < selected_targets,
                    state.player_level >= selected_targets,
                ),
                progress,
            ).astype(jnp.float32)
        if needs_current_kills:
            kill_progress = jnp.clip(
                jnp.minimum(
                    current_level_value(state.monsters_killed, state),
                    selected_targets,
                )
                - jnp.minimum(
                    current_level_value(previous_state.monsters_killed, previous_state),
                    selected_targets,
                ),
                0,
                1,
            ).astype(jnp.float32) * float(kill_progress_scale) / selected_targets
            kill_progress = jnp.where(
                previous_state.player_level == state.player_level,
                kill_progress,
                0.0,
            )
            progress = jnp.where(
                progress_type == progress_types["current_level_kills"],
                kill_progress,
                progress,
            )

        selected_dense = dense_blocks[skill_ids]
        dense_valid = selected_dense >= 0
        distance_progress = (
            (
                distances(previous_state, selected_dense)
                - distances(state, selected_dense)
            )
            * dense_valid
        ).sum(axis=-1) / jnp.maximum(1, dense_valid.sum(axis=-1))
        if needs_ladder_reward:
            previous_distance, _, previous_unlocked = down_ladder_facts(previous_state)
            ladder_distance, _, unlocked = down_ladder_facts(state)
            ladder_progress = (
                jnp.minimum(previous_distance, radius)
                - jnp.minimum(ladder_distance, radius)
            )
            ladder_active = (
                dense_ladders[skill_ids]
                & previous_unlocked
                & unlocked
                & (previous_state.player_level == state.player_level)
            )
            distance_progress += jnp.where(ladder_active, ladder_progress, 0)

        selected_achievements = achievement_indices[skill_ids]
        achievement_valid = selected_achievements >= 0
        achievement_selected = jnp.maximum(selected_achievements, 0)
        achievement_progress = (
            jnp.take_along_axis(
                state.achievements,
                achievement_selected,
                axis=-1,
            ).astype(jnp.float32)
            - jnp.take_along_axis(
                previous_state.achievements,
                achievement_selected,
                axis=-1,
            ).astype(jnp.float32)
        )
        achievement_progress = (
            achievement_progress * achievement_valid
        ).sum(axis=-1)
        legacy_dense = float(dense_reward_scale) * jnp.clip(
            distance_progress + achievement_progress,
            -1.0,
            1.0,
        )
        matched_dense = float(dense_reward_scale) * jnp.clip(
            jnp.clip(distance_progress, -1.0, 1.0) + achievement_progress,
            -1.0,
            1.0,
        )
        dense = jnp.where(
            legacy_rewards[skill_ids],
            legacy_dense,
            matched_dense,
        )
        health_penalty = float(health_penalty_scale) * jnp.minimum(
            0,
            state.player_health - previous_state.player_health,
        )
        result = (
            progress
            + jnp.where(progress == 0, dense, 0.0)
            + health_penalty
        )
        if reward_clip is None:
            return result
        return jnp.where(
            legacy_rewards[skill_ids],
            result,
            jnp.clip(result, -float(reward_clip), float(reward_clip)),
        )

    def goal_complete(state: Any) -> Any:
        return phase_satisfied(state)[..., -1]

    return CompiledSkillRuntime(
        targets,
        condition_values,
        phase_satisfied,
        auxiliary_satisfied,
        reward,
        goal_complete,
    )


def make_skill_runtime(
    skills: Sequence[dict[str, Any]],
    *,
    radius: int,
    dense_reward_scale: float,
    health_penalty_scale: float,
    reward_clip: float | None = 1.0,
    kill_progress_scale: float = 1.0,
) -> tuple[Any, Any, Any, Any]:
    """Compile skill completion, controller advancement, and rewards."""

    runtime = compile_skill_runtime(
        skills,
        radius=radius,
        dense_reward_scale=dense_reward_scale,
        health_penalty_scale=health_penalty_scale,
        reward_clip=reward_clip,
        kill_progress_scale=kill_progress_scale,
    )

    def advance_satisfied(
        state: Any,
        skill_ids: Any,
        target_skill: Any,
    ) -> Any:
        satisfied = runtime.satisfied(state)
        for _ in skills:
            clipped = jnp.minimum(skill_ids, len(skills) - 1)
            complete = jnp.take_along_axis(
                satisfied,
                clipped[..., None],
                axis=-1,
            )[..., 0]
            skill_ids = skill_ids + jnp.logical_and(
                skill_ids <= target_skill,
                complete,
            ).astype(jnp.int32)
        return skill_ids

    return (
        runtime.targets,
        advance_satisfied,
        runtime.reward,
        runtime.goal_complete,
    )


def sequence_minibatches(values: Any, permutation: Any, num_minibatches: int) -> Any:
    """Shuffle environments while retaining each complete time sequence."""
    return jax.tree.map(
        lambda value: value[:, permutation].reshape(
            (value.shape[0], num_minibatches, -1) + value.shape[2:]
        ).swapaxes(0, 1), values)


def make_train_step(
    *,
    environment: Any,
    environment_params: Any,
    network: PhaseActorCritic,
    observe: Any,
    advance_satisfied: Any,
    skill_reward: Any,
    goal_complete: Any,
    config: dict[str, Any],
    tree_routing: tuple[Any, Any, Any] | None = None,
    combat_skill_mask: Any = None,
) -> Any:
    """Build one rollout-and-PPO-update step with cross-skill GAE."""

    num_envs = int(config["num_envs"])
    rollout_steps = int(config["rollout_steps"])
    batch_size = num_envs * rollout_steps
    num_minibatches = int(config["num_minibatches"])
    minibatch_size = batch_size // num_minibatches
    recurrent = getattr(network, "architecture", None) == "gru_memory"
    num_resets = num_envs // int(config["reset_ratio"])
    reset_repeats = jnp.arange(num_resets).repeat(
        int(config["reset_ratio"])
    )
    step_environment = jax.vmap(
        environment.step,
        in_axes=(0, 0, 0, None),
    )
    reset_environment = jax.vmap(environment.reset, in_axes=(0, None))
    observe_batch = jax.vmap(observe)
    melee_damage_scale = float(config.get("melee_damage_reward_scale", 0.0))
    goal_completion_bonus = float(config.get("goal_completion_bonus", 0.0))
    chest_open_reward_scale = float(config.get("chest_open_reward_scale", 0.0))
    hydration_potential_scale = float(config.get("hydration_potential_scale", 0.0))
    energy_potential_scale = float(config.get("energy_potential_scale", 0.0))
    first_visit_scale = float(config.get("first_visit_reward_scale", 0.0))
    collect_diagnostics = bool(config.get("collect_online_diagnostics", False))
    if collect_diagnostics:
        from beat.craftax.diagnostics import empty_diagnostics, summarize_step
    if melee_damage_scale:
        combat_skill_mask = jnp.asarray(combat_skill_mask, dtype=jnp.bool_)
        melee_damage_batch = jax.vmap(melee_damage)
    if chest_open_reward_scale:
        opened_chest_batch = jax.vmap(opened_chest)

    def update_ppo(
        train_state: TrainState,
        rng: Any,
        trajectory: Transition,
        advantages: Any,
        targets: Any,
        rollout_memory: Any,
    ) -> tuple[TrainState, Any, tuple[Any, ...]]:
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std() + 1e-8)

        def update_epoch(
            state_and_rng: tuple[TrainState, Any],
            unused: Any,
        ) -> tuple[tuple[TrainState, Any], Any]:
            del unused
            state, key = state_and_rng
            key, permutation_key = jax.random.split(key)
            permutation = jax.random.permutation(
                permutation_key,
                num_envs if recurrent else batch_size,
            )
            if recurrent:
                shuffled = sequence_minibatches(
                    (trajectory, advantages, targets), permutation, num_minibatches)
                memories = jax.tree.map(
                    lambda value: jax.lax.stop_gradient(value)[permutation].reshape(
                        (num_minibatches, num_envs // num_minibatches) + value.shape[1:]),
                    rollout_memory)
            else:
                shuffled = jax.tree.map(
                    lambda value: value.reshape(
                        (batch_size,) + value.shape[2:]
                    )[permutation].reshape(
                        (num_minibatches, minibatch_size) + value.shape[2:]
                    ),
                    (trajectory, advantages, targets),
                )
                memories = ()

            def update_minibatch(
                current: TrainState,
                minibatch: tuple[Any, ...],
            ) -> tuple[TrainState, Any]:
                transitions, minibatch_advantages, minibatch_targets, memory = (
                    minibatch
                )

                def loss(parameters: Any) -> tuple[Any, tuple[Any, ...]]:
                    episode_starts = (jnp.concatenate((
                        jnp.zeros_like(transitions.done[:1]), transitions.done[:-1]), axis=0)
                        if recurrent else None)
                    logits, values, _ = apply_policy(
                        network, parameters,
                        transitions.observation,
                        transitions.skill_id,
                        memory, episode_starts,
                    )
                    log_prob = categorical_log_prob(
                        logits,
                        transitions.action,
                    )
                    value_clipped = transitions.value + jnp.clip(
                        values - transitions.value,
                        -float(config["clip_eps"]),
                        float(config["clip_eps"]),
                    )
                    value_loss = 0.5 * jnp.maximum(
                        jnp.square(values - minibatch_targets),
                        jnp.square(value_clipped - minibatch_targets),
                    ).mean()
                    ratio = jnp.exp(log_prob - transitions.log_prob)
                    actor_loss = -jnp.minimum(
                        ratio * minibatch_advantages,
                        jnp.clip(
                            ratio,
                            1.0 - float(config["clip_eps"]),
                            1.0 + float(config["clip_eps"]),
                        )
                        * minibatch_advantages,
                    ).mean()
                    entropy = categorical_entropy(logits).mean()
                    total = (
                        actor_loss
                        + float(config["value_coef"]) * value_loss
                        - float(config["entropy_coef"]) * entropy
                    )
                    return total, (actor_loss, value_loss, entropy)

                (total_loss, auxiliary), gradients = jax.value_and_grad(
                    loss,
                    has_aux=True,
                )(current.params)
                return current.apply_gradients(grads=gradients), (
                    total_loss,
                    *auxiliary,
                )

            state, losses = jax.lax.scan(
                update_minibatch,
                state,
                (*shuffled, memories),
            )
            return (state, key), losses

        (train_state, rng), losses = jax.lax.scan(
            update_epoch,
            (train_state, rng),
            None,
            length=int(config["update_epochs"]),
        )
        return train_state, rng, tuple(value.mean() for value in losses)

    def train_step(
        train_state: TrainState,
        runner: RunnerState,
        target_skill: Any,
        frontier_reset_probability: Any = None,
        global_frames: Any = 0,
    ) -> tuple[TrainState, RunnerState, dict[str, Any]]:
        if frontier_reset_probability is None:
            frontier_reset_probability = float(config["frontier_reset_probability"])
        if tree_routing is None:
            target_start = target_skill
            target_end = target_skill
        else:
            target_start = target_skill.start
            target_end = target_skill.end
            root_skill, target_entry_skill, crossed_target_entry = tree_routing
        rollout_memory = runner.memory

        def environment_step(
            current: RunnerState,
            rollout_index: Any,
        ) -> tuple[RunnerState, Transition]:
            (
                environment_state,
                observation,
                skill_ids,
                frontier_states,
                frontier_valid,
                rng,
                memory,
                visited,
            ) = current
            skill_ids = advance_satisfied(
                environment_state,
                skill_ids,
                target_end,
            )
            final_target = target_end == network.skill_count - 1
            precompleted = jnp.where(
                final_target,
                goal_complete(environment_state),
                skill_ids > target_end,
            )
            active_skill_ids = jnp.minimum(
                skill_ids,
                target_end,
            )
            rng, action_key, environment_key = jax.random.split(rng, 3)
            logits, value, next_memory = apply_policy(
                network, train_state.params,
                observation,
                active_skill_ids,
                memory,
            )
            action = jax.random.categorical(action_key, logits)
            log_prob = categorical_log_prob(logits, action)
            (
                _base_observation,
                stepped_state,
                native_reward,
                environment_done,
                _info,
            ) = step_environment(
                jax.random.split(environment_key, num_envs),
                environment_state,
                action,
                environment_params,
            )
            stepped_skill_ids = advance_satisfied(
                stepped_state,
                skill_ids,
                target_end,
            )
            success = jnp.where(
                final_target,
                goal_complete(stepped_state),
                stepped_skill_ids > target_end,
            )
            if tree_routing is None:
                crossed_frontier = jnp.logical_and(
                    skill_ids < target_start,
                    stepped_skill_ids == target_start,
                )
            else:
                crossed_frontier = crossed_target_entry(
                    skill_ids,
                    stepped_skill_ids,
                    target_start,
                    target_end,
                )
            if config.get("replay_internal_skill_entries", False):
                internal_entry = (
                    final_target
                    & (skill_ids >= target_start)
                    & (stepped_skill_ids > skill_ids)
                    & (stepped_skill_ids <= target_end)
                    & ~(environment_done | success | precompleted)
                )
                crossed_frontier = crossed_frontier | internal_entry
            frontier_states = tree_select(
                crossed_frontier,
                stepped_state,
                frontier_states,
            )
            frontier_valid = jnp.logical_or(
                frontier_valid,
                crossed_frontier,
            )
            reward = skill_reward(
                environment_state,
                stepped_state,
                active_skill_ids,
            )
            if collect_diagnostics:
                phase_reward = reward
            if melee_damage_scale:
                reward = reward + (
                    melee_damage_scale
                    * combat_skill_mask[active_skill_ids]
                    * melee_damage_batch(environment_state, action)
                )
            if goal_completion_bonus:
                reward = reward + goal_completion_bonus * (
                    ~goal_complete(environment_state) & goal_complete(stepped_state)
                )
            if chest_open_reward_scale:
                reward = reward + chest_open_reward_scale * opened_chest_batch(
                    environment_state, stepped_state, action
                )
            if config.get("add_native_reward", False):
                reward = reward + native_reward
            terminal = jnp.logical_or(
                environment_done,
                jnp.logical_or(success, precompleted),
            )
            if hydration_potential_scale:
                reward = reward + hydration_potential_scale * hydration_potential_reward(
                    environment_state, stepped_state, terminal, float(config["gamma"])
                )
            if energy_potential_scale:
                reward = reward + energy_potential_scale * energy_potential_reward(
                    environment_state, stepped_state, terminal, float(config["gamma"])
                )
            if first_visit_scale:
                bonus, visited = first_visit_reward(
                    environment_state, stepped_state, visited, terminal,
                    global_frames + rollout_index * num_envs, first_visit_scale,
                    int(config["first_visit_decay_frames"]))
                reward = reward + bonus

            rng, fresh_key, frontier_key, use_frontier_key = (
                jax.random.split(rng, 4)
            )
            _fresh_observation, fresh_states = reset_environment(
                jax.random.split(fresh_key, num_resets),
                environment_params,
            )
            fresh_states = jax.tree.map(
                lambda value: value[reset_repeats],
                fresh_states,
            )
            frontier_indices = jax.random.categorical(
                frontier_key,
                jnp.where(frontier_valid, 0.0, -1.0e9),
                shape=(num_envs,),
            )
            selected_frontier = jax.tree.map(
                lambda value: value[frontier_indices],
                frontier_states,
            )
            use_frontier = jnp.logical_and(
                target_start > 0,
                jnp.logical_and(
                    jnp.any(frontier_valid),
                    jax.random.bernoulli(
                        use_frontier_key,
                        frontier_reset_probability,
                        (num_envs,),
                    ),
                ),
            )
            reset_states = tree_select(
                use_frontier,
                selected_frontier,
                fresh_states,
            )
            if tree_routing is None:
                reset_skill_ids = jnp.where(
                    use_frontier,
                    target_start,
                    0,
                ).astype(jnp.int32)
            else:
                reset_skill_ids = jnp.where(
                    use_frontier,
                    target_entry_skill(
                        selected_frontier,
                        target_skill.entry_routes,
                    ),
                    root_skill(fresh_states),
                ).astype(jnp.int32)
            next_state = tree_select(
                terminal,
                reset_states,
                stepped_state,
            )
            next_skill_ids = jnp.where(
                terminal,
                reset_skill_ids,
                stepped_skill_ids,
            )
            next_observation = observe_batch(next_state)
            next_memory = jax.tree.map(
                lambda value: jnp.where(terminal[..., None], 0.0, value), next_memory)
            if first_visit_scale:
                visited = jnp.where(terminal[:, None, None],
                                    initial_visited(next_state, True), visited)
            transition = Transition(
                done=terminal,
                action=action,
                value=value,
                reward=reward,
                log_prob=log_prob,
                observation=observation,
                skill_id=active_skill_ids,
                success=success,
            )
            next_runner = RunnerState(
                next_state,
                next_observation,
                next_skill_ids,
                frontier_states,
                frontier_valid,
                rng,
                next_memory,
                visited,
            )
            if collect_diagnostics:
                diagnostics = summarize_step(
                    environment_state, stepped_state, active_skill_ids,
                    stepped_skill_ids, action, reward, phase_reward, native_reward,
                    native_reward if config.get("add_native_reward", False)
                    else jnp.zeros_like(native_reward),
                    environment_done, success, precompleted, target_end,
                    network.skill_count,
                )
                return next_runner, (transition, diagnostics)
            return next_runner, transition

        rollout_indices = jnp.arange(rollout_steps) if first_visit_scale else None
        if collect_diagnostics:
            def diagnostic_step(carry: Any, index: Any) -> Any:
                current, totals = carry
                current, (transition, step_totals) = environment_step(current, index)
                totals = jax.tree.map(jnp.add, totals, step_totals)
                return (current, totals), transition

            (runner, diagnostics), trajectory = jax.lax.scan(
                diagnostic_step,
                (runner, empty_diagnostics(
                    network.skill_count, runner.environment_state.map.shape[1])),
                rollout_indices,
                length=rollout_steps,
            )
        else:
            runner, trajectory = jax.lax.scan(
                environment_step, runner, rollout_indices, length=rollout_steps,
            )
        last_skill_ids = advance_satisfied(
            runner.environment_state,
            runner.skill_ids,
            target_end,
        )
        # Bootstrap consumes the final observation only for its value; do not
        # advance the runner's memory before the next rollout consumes it.
        _, last_value, _ = apply_policy(
            network, train_state.params,
            runner.observation,
            jnp.minimum(last_skill_ids, network.skill_count - 1),
            runner.memory,
        )

        def gae_step(
            carry: tuple[Any, Any],
            transition: Transition,
        ) -> tuple[tuple[Any, Any], Any]:
            gae, next_value = carry
            not_done = 1.0 - transition.done.astype(jnp.float32)
            delta = (
                transition.reward
                + float(config["gamma"]) * next_value * not_done
                - transition.value
            )
            gae = (
                delta
                + float(config["gamma"])
                * float(config["gae_lambda"])
                * not_done
                * gae
            )
            return (gae, transition.value), gae

        _, advantages = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_value), last_value),
            trajectory,
            reverse=True,
        )
        ppo_targets = advantages + trajectory.value
        train_state, rng, losses = update_ppo(
            train_state,
            runner.rng,
            trajectory,
            advantages,
            ppo_targets,
            rollout_memory,
        )
        runner = runner._replace(rng=rng)
        skill_frames = jnp.bincount(
            trajectory.skill_id.reshape((-1,)),
            length=network.skill_count,
        )
        metrics = {
            "frames": jnp.asarray(batch_size),
            "episodes": trajectory.done.sum(),
            "target_successes": trajectory.success.sum(),
            "mean_reward": trajectory.reward.mean(),
            "frontier_count": runner.frontier_valid.sum(),
            "frontier_reset_probability": jnp.asarray(frontier_reset_probability),
            "skill_frames": skill_frames,
            "loss": losses[0],
            "actor_loss": losses[1],
            "value_loss": losses[2],
            "entropy": losses[3],
        }
        if collect_diagnostics:
            metrics["online_diagnostics"] = diagnostics
        return train_state, runner, metrics

    return jax.jit(train_step)


def make_evaluator(
    *,
    environment: Any,
    environment_params: Any,
    network: PhaseActorCritic,
    observe: Any,
    advance_satisfied: Any,
    goal_complete: Any,
    max_steps: int,
    deterministic: bool,
) -> Any:
    step_environment = jax.vmap(
        environment.step,
        in_axes=(0, 0, 0, None),
    )
    observe_batch = jax.vmap(observe)

    def evaluate(
        parameters: Any,
        rng: Any,
        initial_states: Any,
        initial_skill_ids: Any,
        target_skill: Any,
    ) -> tuple[Any, Any, Any, Any]:
        observation = observe_batch(initial_states)
        initial_skill_ids = advance_satisfied(
            initial_states,
            initial_skill_ids,
            target_skill,
        )
        final_target = target_skill == network.skill_count - 1
        entry_satisfied = jnp.where(
            final_target,
            goal_complete(initial_states),
            initial_skill_ids > target_skill,
        )
        active = jnp.logical_not(entry_satisfied)
        success = entry_satisfied
        furthest_skill = initial_skill_ids
        steps = jnp.zeros(initial_skill_ids.shape, dtype=jnp.int32)

        def environment_step(
            carry: tuple[Any, ...],
        ) -> tuple[Any, ...]:
            (
                state,
                current_observation,
                skill_ids,
                active,
                success,
                furthest_skill,
                steps,
                key,
                iteration,
                memory,
            ) = carry
            skill_ids = advance_satisfied(
                state,
                skill_ids,
                target_skill,
            )
            active_skill_ids = jnp.minimum(
                skill_ids,
                target_skill,
            )
            logits, _value, next_memory = apply_policy(
                network, parameters,
                current_observation,
                active_skill_ids,
                memory,
            )
            key, action_key, environment_key = jax.random.split(key, 3)
            action = (
                jnp.argmax(logits, axis=-1)
                if deterministic
                else jax.random.categorical(action_key, logits)
            )
            (
                _base_observation,
                stepped_state,
                _reward,
                done,
                _info,
            ) = step_environment(
                jax.random.split(environment_key, active.shape[0]),
                state,
                action,
                environment_params,
            )
            stepped_skill_ids = advance_satisfied(
                stepped_state,
                skill_ids,
                target_skill,
            )
            newly_successful = jnp.logical_and(
                active,
                jnp.where(
                    final_target,
                    goal_complete(stepped_state),
                    stepped_skill_ids > target_skill,
                ),
            )
            next_active = jnp.logical_and(
                active,
                jnp.logical_not(jnp.logical_or(done, newly_successful)),
            )
            next_state = tree_select(active, stepped_state, state)
            next_observation = observe_batch(next_state)
            return (
                next_state,
                next_observation,
                jnp.where(active, stepped_skill_ids, skill_ids),
                next_active,
                jnp.logical_or(success, newly_successful),
                jnp.maximum(
                    furthest_skill,
                    jnp.where(active, stepped_skill_ids, skill_ids),
                ),
                steps + active.astype(jnp.int32),
                key,
                iteration + 1,
                jax.tree.map(lambda value: jnp.where(next_active[..., None], value, 0.0), next_memory),
            )

        result = jax.lax.while_loop(
            lambda carry: jnp.logical_and(
                jnp.any(carry[3]),
                carry[8] < max_steps,
            ),
            environment_step,
            (
                initial_states,
                observation,
                initial_skill_ids,
                active,
                success,
                furthest_skill,
                steps,
                rng,
                jnp.asarray(0, dtype=jnp.int32),
                initial_memory(network, initial_skill_ids.shape[0]),
            ),
        )
        return result[4], result[5], result[6], entry_satisfied

    return jax.jit(evaluate)


def save_model(
    path: Path,
    *,
    parameters: Any,
    model_config: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "beat_phase_policy",
        "format_version": 1,
        "model_config": model_config,
        "params": jax.device_get(parameters),
        "metadata": metadata,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(
        serialization.msgpack_serialize(
            serialization.to_state_dict(payload)
        )
    )
    temporary.replace(path)
    return str(path.resolve())


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    config_path = Path(args.config).resolve()
    skills_path = Path(args.skills).resolve()
    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    from beat.craftax.frame_budget import training_frame_limit
    execution_limit = training_frame_limit(config)
    skills_document = json.loads(skills_path.read_text(encoding="utf-8"))
    skills = list(skills_document["skills"])
    resume_manifest_path = (
        Path(args.resume_manifest).resolve() if args.resume_manifest else None
    )
    resume_manifest = (
        json.loads(resume_manifest_path.read_text(encoding="utf-8"))
        if resume_manifest_path
        else None
    )
    resume_checkpoint = (
        serialization.msgpack_restore(
            Path(resume_manifest["latest_checkpoint"]).read_bytes()
        )
        if resume_manifest
        else None
    )
    total_frames = int(resume_manifest["total_frames"]) if resume_manifest else 0

    environment = make_craftax_env_from_name(
        str(config["env_id"]),
        auto_reset=False,
    )
    environment_params = environment.default_params.replace(
        max_timesteps=int(config["max_episode_steps"]),
        always_diamond=bool(config["always_diamond"]),
    )
    observe = make_observer(
        environment,
        radius=int(config["nearest_offset_radius"]),
        block_names=config["nearest_offset_blocks"],
        entity_names=config["nearest_offset_entities"],
    )
    targets, advance_satisfied, skill_reward, goal_complete = make_skill_runtime(
        skills,
        radius=int(config["nearest_offset_radius"]),
        dense_reward_scale=float(config["dense_reward_scale"]),
        health_penalty_scale=float(config["health_penalty_scale"]),
        reward_clip=config.get("reward_clip", 1.0),
        kill_progress_scale=float(config.get("kill_progress_scale", 1.0)),
    )
    del targets

    seed = int(config["seed"])
    rng = jax.random.PRNGKey(seed)
    rng, reset_key, initialization_key = jax.random.split(rng, 3)
    reset_environment = jax.vmap(environment.reset, in_axes=(0, None))
    _base_observation, initial_states = reset_environment(
        jax.random.split(reset_key, int(config["num_envs"])),
        environment_params,
    )
    initial_observation = jax.vmap(observe)(initial_states)
    observation_size = int(initial_observation.shape[-1])
    network = PhaseActorCritic(
        action_dim=int(environment.action_space(environment_params).n),
        skill_count=len(skills),
        layer_width=int(config["layer_width"]),
        architecture=str(config["model_architecture"]),
    )
    initial_checkpoint = (
        serialization.msgpack_restore(
            Path(config["initial_checkpoint"]).read_bytes()
        )
        if config["initial_checkpoint"]
        else None
    )
    parameters = (
        resume_checkpoint["params"]
        if resume_checkpoint
        else initialize_phase_params(
            network,
            initialization_key,
            observation_size,
            initial_checkpoint["params"] if initial_checkpoint else None,
        )
    )
    batch_size = int(config["num_envs"]) * int(config["rollout_steps"])
    remaining_frames = int(config["total_frames"]) - total_frames
    total_updates = max(1, remaining_frames // batch_size)
    optimizer_steps = (
        total_updates
        * int(config["update_epochs"])
        * int(config["num_minibatches"])
    )
    learning_rate = optax.linear_schedule(
        init_value=float(config["learning_rate"])
        * remaining_frames
        / int(config["total_frames"]),
        end_value=0.0,
        transition_steps=max(1, optimizer_steps),
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(float(config["max_grad_norm"])),
        optax.adam(learning_rate, eps=1e-5),
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=parameters,
        tx=optimizer,
    )
    train_step = make_train_step(
        environment=environment,
        environment_params=environment_params,
        network=network,
        observe=observe,
        advance_satisfied=advance_satisfied,
        skill_reward=skill_reward,
        goal_complete=goal_complete,
        config=config,
        combat_skill_mask=[
            skill.get("reward", {}).get("progress", {}).get("type")
            == "current_level_kills"
            for skill in skills
        ],
    )
    evaluator = make_evaluator(
        environment=environment,
        environment_params=environment_params,
        network=network,
        observe=observe,
        advance_satisfied=advance_satisfied,
        goal_complete=goal_complete,
        max_steps=int(config["max_episode_steps"]),
        deterministic=bool(config["deterministic_evaluation"]),
    )
    evaluation_count = int(config["evaluation_episodes"])
    evaluation_keys = jax.random.split(
        jax.random.PRNGKey(int(config["evaluation_seed"])),
        evaluation_count,
    )
    _evaluation_observation, evaluation_states = reset_environment(
        evaluation_keys,
        environment_params,
    )
    updates_per_evaluation = max(
        1,
        int(config["evaluation_interval_frames"]) // batch_size,
    )
    history: list[dict[str, Any]] = (
        list(resume_manifest["history"]) if resume_manifest else []
    )
    root_goal_history: list[dict[str, Any]] = (
        list(resume_manifest["root_goal_history"]) if resume_manifest else []
    )
    completed_skills: list[str] = (
        list(resume_manifest["completed_skills"]) if resume_manifest else []
    )
    exhausted_skills: list[str] = []
    start_skill = (
        int(resume_checkpoint["metadata"]["target_skill_index"])
        if resume_checkpoint
        else 0
    )
    if (
        resume_checkpoint
        and resume_checkpoint["metadata"]["target_skill"]
        in completed_skills
    ):
        start_skill += 1
    if resume_manifest:
        rng = jax.random.fold_in(rng, total_frames // batch_size)
    status = "running"
    model_config = {
        "action_dim": int(environment.action_space(environment_params).n),
        "skill_count": len(skills),
        "layer_width": int(config["layer_width"]),
        "architecture": str(config["model_architecture"]),
        "observation_size": observation_size,
        "nearest_offset_radius": int(config["nearest_offset_radius"]),
        "nearest_offset_blocks": ",".join(config["nearest_offset_blocks"]),
        "nearest_offset_entities": ",".join(config["nearest_offset_entities"]),
    }

    best_rate = max((row["success_rate"] for row in root_goal_history), default=-1.0)
    rng, initial_goal_key = jax.random.split(rng)
    (
        initial_goal_success,
        initial_goal_furthest,
        initial_goal_steps,
        initial_goal_entry,
    ) = evaluator(
        train_state.params,
        initial_goal_key,
        evaluation_states,
        jnp.zeros((evaluation_count,), dtype=jnp.int32),
        jnp.asarray(len(skills) - 1, dtype=jnp.int32),
    )
    initial_goal_success = np.asarray(
        jax.device_get(initial_goal_success),
        dtype=bool,
    )
    initial_goal_furthest = np.asarray(
        jax.device_get(initial_goal_furthest),
        dtype=np.int32,
    )
    initial_goal_entry = np.asarray(
        jax.device_get(initial_goal_entry),
        dtype=bool,
    )
    initial_goal_row = {
        "total_frames": total_frames,
        "successes": int(initial_goal_success.sum()),
        "episodes": evaluation_count,
        "success_rate": float(initial_goal_success.mean()),
        "entry_satisfied": int(initial_goal_entry.sum()),
        "mean_steps": float(
            np.asarray(jax.device_get(initial_goal_steps)).mean()
        ),
        "completion_rates": {
            str(skill["name"]): float((initial_goal_furthest > index).mean())
            for index, skill in enumerate(skills)
        },
    }
    if initial_goal_row["success_rate"] > best_rate:
        best_rate = initial_goal_row["success_rate"]
        checkpoint = save_model(output_directory / "checkpoints" / "best.msgpack",
            parameters=train_state.params, model_config=model_config,
            metadata={"target_skill": skills[start_skill]["name"],
                      "target_skill_index": start_skill, "total_frames": total_frames})
        (output_directory / "best_manifest.json").write_text(json.dumps({
            "config": str(config_path), "skills": str(skills_path),
            "latest_checkpoint": checkpoint, "selection_success_rate": best_rate,
            "total_frames": total_frames, "completed_skills": completed_skills,
            "history": history, "root_goal_history": [*root_goal_history, initial_goal_row],
        }, indent=2) + "\n")
    root_goal_history.append(initial_goal_row)
    print(
        json.dumps({"event": "beat_root_evaluation", **initial_goal_row}),
        flush=True,
    )

    for target_skill, skill in enumerate(
        skills[start_skill:],
        start=start_skill,
    ):
        if total_frames + batch_size > execution_limit:
            status = "total_budget_exhausted"
            break
        rng, stage_reset_key = jax.random.split(rng)
        _stage_observation, stage_states = reset_environment(
            jax.random.split(stage_reset_key, int(config["num_envs"])),
            environment_params,
        )
        runner = RunnerState(
            environment_state=stage_states,
            observation=jax.vmap(observe)(stage_states),
            skill_ids=jnp.zeros(
                (int(config["num_envs"]),),
                dtype=jnp.int32,
            ),
            frontier_states=stage_states,
            frontier_valid=jnp.zeros(
                (int(config["num_envs"]),),
                dtype=bool,
            ),
            rng=rng,
            memory=initial_memory(network, int(config["num_envs"])),
            visited=initial_visited(stage_states, bool(config.get("first_visit_reward_scale", 0.0))),
        )
        remaining_frames = execution_limit - total_frames
        stage_budget = (
            remaining_frames
            if target_skill == len(skills) - 1
            and bool(config["goal_uses_remaining_budget"])
            else min(
                remaining_frames,
                int(config["max_non_goal_skill_frames"]),
            )
        )
        stage_updates = stage_budget // batch_size
        stage_frames = 0
        graduated = False

        for update in range(1, stage_updates + 1):
            train_state, runner, metrics = train_step(
                train_state,
                runner,
                jnp.asarray(target_skill, dtype=jnp.int32),
                global_frames=jnp.asarray(total_frames, dtype=jnp.int32),
            )
            jax.block_until_ready(train_state.params)
            total_frames += batch_size
            stage_frames += batch_size
            if (
                update % updates_per_evaluation
                and update != stage_updates
            ):
                continue

            frontier_valid = np.asarray(
                jax.device_get(runner.frontier_valid),
                dtype=bool,
            )
            if target_skill and frontier_valid.any():
                valid_indices = np.flatnonzero(frontier_valid)
                sampled_indices = np.random.default_rng(
                    seed + 100_000 * target_skill + update
                ).choice(
                    valid_indices,
                    size=evaluation_count,
                    replace=True,
                )
                conditional_states = jax.tree.map(
                    lambda value: value[sampled_indices],
                    runner.frontier_states,
                )
                conditional_skill_ids = jnp.full(
                    (evaluation_count,),
                    target_skill,
                    dtype=jnp.int32,
                )
            else:
                conditional_states = evaluation_states
                conditional_skill_ids = jnp.zeros(
                    (evaluation_count,),
                    dtype=jnp.int32,
                )
            rng, conditional_key, root_key, goal_key = jax.random.split(rng, 4)
            (
                conditional_success,
                _conditional_furthest,
                conditional_steps,
                conditional_entry_satisfied,
            ) = (
                evaluator(
                    train_state.params,
                    conditional_key,
                    conditional_states,
                    conditional_skill_ids,
                    jnp.asarray(target_skill, dtype=jnp.int32),
                )
            )
            (
                root_success,
                root_furthest,
                root_steps,
                root_entry_satisfied,
            ) = evaluator(
                train_state.params,
                root_key,
                evaluation_states,
                jnp.zeros((evaluation_count,), dtype=jnp.int32),
                jnp.asarray(target_skill, dtype=jnp.int32),
            )
            conditional_success = np.asarray(
                jax.device_get(conditional_success),
                dtype=bool,
            )
            conditional_entry_satisfied = np.asarray(
                jax.device_get(conditional_entry_satisfied),
                dtype=bool,
            )
            root_success = np.asarray(
                jax.device_get(root_success),
                dtype=bool,
            )
            root_entry_satisfied = np.asarray(
                jax.device_get(root_entry_satisfied),
                dtype=bool,
            )
            root_furthest = np.asarray(
                jax.device_get(root_furthest),
                dtype=np.int32,
            )
            if target_skill == len(skills) - 1:
                goal_success = root_success
                goal_furthest = root_furthest
                goal_steps = root_steps
                goal_entry_satisfied = root_entry_satisfied
            else:
                (
                    goal_success,
                    goal_furthest,
                    goal_steps,
                    goal_entry_satisfied,
                ) = evaluator(
                    train_state.params,
                    goal_key,
                    evaluation_states,
                    jnp.zeros((evaluation_count,), dtype=jnp.int32),
                    jnp.asarray(len(skills) - 1, dtype=jnp.int32),
                )
                goal_success = np.asarray(
                    jax.device_get(goal_success),
                    dtype=bool,
                )
                goal_furthest = np.asarray(
                    jax.device_get(goal_furthest),
                    dtype=np.int32,
                )
                goal_entry_satisfied = np.asarray(
                    jax.device_get(goal_entry_satisfied),
                    dtype=bool,
                )
            goal_row = {
                "total_frames": total_frames,
                "successes": int(goal_success.sum()),
                "episodes": evaluation_count,
                "success_rate": float(goal_success.mean()),
                "entry_satisfied": int(goal_entry_satisfied.sum()),
                "mean_steps": float(
                    np.asarray(jax.device_get(goal_steps)).mean()
                ),
                "completion_rates": {
                    str(candidate["name"]): float(
                        (goal_furthest > index).mean()
                    )
                    for index, candidate in enumerate(skills)
                },
            }
            root_goal_history.append(goal_row)
            conditional_action_required = np.logical_not(
                conditional_entry_satisfied
            )
            root_action_required = np.logical_not(root_entry_satisfied)
            conditional_action_required_success_rate = (
                float(
                    conditional_success[conditional_action_required].mean()
                )
                if conditional_action_required.any()
                else 1.0
            )
            root_action_required_success_rate = (
                float(root_success[root_action_required].mean())
                if root_action_required.any()
                else 1.0
            )
            host_metrics = {
                name: (
                    np.asarray(jax.device_get(value)).tolist()
                    if name == "skill_frames"
                    else float(jax.device_get(value))
                )
                for name, value in metrics.items()
            }
            row = {
                "target_skill": str(skill["name"]),
                "target_skill_index": target_skill,
                "update": update,
                "stage_frames": stage_frames,
                "total_frames": total_frames,
                "conditional_success_rate": float(
                    conditional_success.mean()
                ),
                "conditional_entry_satisfied_rate": float(
                    conditional_entry_satisfied.mean()
                ),
                "conditional_action_required_episodes": int(
                    conditional_action_required.sum()
                ),
                "conditional_action_required_success_rate": (
                    conditional_action_required_success_rate
                ),
                "root_through_target_success_rate": float(
                    root_success.mean()
                ),
                "root_entry_satisfied_rate": float(
                    root_entry_satisfied.mean()
                ),
                "root_action_required_success_rate": (
                    root_action_required_success_rate
                ),
                "mean_conditional_steps": float(
                    np.asarray(jax.device_get(conditional_steps)).mean()
                ),
                "mean_root_steps": float(
                    np.asarray(jax.device_get(root_steps)).mean()
                ),
                "completion_rates": {
                    str(candidate["name"]): float(
                        (root_furthest > index).mean()
                    )
                    for index, candidate in enumerate(
                        skills[: target_skill + 1]
                    )
                },
                "training_metrics": host_metrics,
                "elapsed_seconds": time.monotonic() - started,
            }
            history.append(row)
            checkpoint = save_model(
                output_directory / "checkpoints" / "latest.msgpack",
                parameters=train_state.params,
                model_config=model_config,
                metadata={
                    "target_skill": str(skill["name"]),
                    "target_skill_index": target_skill,
                    "total_frames": total_frames,
                },
            )
            manifest = {
                "format": "beat_phase_policy_run",
                "format_version": 1,
                "config": str(config_path),
                "skills": str(skills_path),
                "status": status,
                "completed_skills": completed_skills,
                "exhausted_skills": exhausted_skills,
                "current_skill": str(skill["name"]),
                "initial_checkpoint": str(config["initial_checkpoint"]),
                "resume_manifest": str(resume_manifest_path)
                if resume_manifest_path
                else None,
                "total_frames": total_frames,
                "latest_checkpoint": checkpoint,
                "history": history,
                "root_goal_history": root_goal_history,
                "elapsed_seconds": time.monotonic() - started,
            }
            if goal_row["success_rate"] > best_rate:
                best_rate = goal_row["success_rate"]
                best_checkpoint = output_directory / "checkpoints" / "best.msgpack"
                best_checkpoint.write_bytes(Path(checkpoint).read_bytes())
                best_manifest = dict(manifest, latest_checkpoint=str(best_checkpoint.resolve()),
                                     selection_success_rate=best_rate)
                (output_directory / "best_manifest.json").write_text(json.dumps(best_manifest, indent=2) + "\n")
            (output_directory / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            print(json.dumps({"event": "beat_evaluation", **row}), flush=True)
            print(
                json.dumps({"event": "beat_root_evaluation", **goal_row}),
                flush=True,
            )

            threshold = (
                float(config["goal_success_rate"])
                if target_skill == len(skills) - 1
                else float(config["graduation_success_rate"])
            )
            graduation_rate = (
                goal_row["success_rate"]
                if target_skill == len(skills) - 1
                else row["conditional_action_required_success_rate"]
            )
            if graduation_rate >= threshold:
                graduated = True
                completed_skills.append(str(skill["name"]))
                save_model(
                    output_directory
                    / "checkpoints"
                    / f"skill_{target_skill:02d}_{skill['name']}.msgpack",
                    parameters=train_state.params,
                    model_config=model_config,
                    metadata={
                        "target_skill": str(skill["name"]),
                        "target_skill_index": target_skill,
                        "total_frames": total_frames,
                        "conditional_action_required_success_rate": row[
                            "conditional_action_required_success_rate"
                        ],
                    },
                )
                break

        rng = runner.rng
        if not graduated:
            exhausted_skills.append(str(skill["name"]))
            if target_skill == len(skills) - 1:
                status = "total_budget_exhausted"
                break
        if target_skill == len(skills) - 1:
            status = "goal_reached"

    if status == "running":
        status = "total_budget_exhausted"
    manifest = {
        "format": "beat_phase_policy_run",
        "format_version": 1,
        "config": str(config_path),
        "skills": str(skills_path),
        "status": status,
        "completed_skills": completed_skills,
        "exhausted_skills": exhausted_skills,
        "initial_checkpoint": str(config["initial_checkpoint"]),
        "resume_manifest": str(resume_manifest_path)
        if resume_manifest_path
        else None,
        "latest_checkpoint": str(
            (output_directory / "checkpoints" / "latest.msgpack").resolve()
        ),
        "total_frames": total_frames,
        "history": history,
        "root_goal_history": root_goal_history,
        "elapsed_seconds": time.monotonic() - started,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"event": "beat_run_complete", **manifest}), flush=True)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--skills",
        required=True,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-manifest")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    main()
