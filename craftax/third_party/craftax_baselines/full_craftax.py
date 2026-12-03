"""Shared Full Craftax metrics and experiment logging.

Training uses the environment's native reward unchanged.  The paper's
``UnlockGnomishLadder`` target is not a registered Craftax achievement in
Craftax 1.6.1.  It is the native game-state transition that opens the ladder
from level 1 (Dungeon) to level 2 (Gnomish Mines) after eight Dungeon kills.
This module records that event as an evaluation metric without adding reward.
"""

from __future__ import annotations

import json
import os
import time
from functools import partial
from typing import Any, Dict, Union

import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from craftax.environment_base import spaces

from craftax.craftax.constants import (
    Achievement,
    BlockType,
    MONSTERS_KILLED_TO_CLEAR_LEVEL,
)
from wrappers import GymnaxWrapper


TARGET_KEYS = (
    "Achievements/collect_diamond",
    "Achievements/enter_dungeon",
    "Achievements/unlock_gnomish_ladder",
    "Achievements/enter_gnomish_mines",
)

COGROW_NEAREST_BLOCKS = (
    "WATER",
    "STONE",
    "TREE",
    "COAL",
    "IRON",
    "DIAMOND",
    "CRAFTING_TABLE",
    "FURNACE",
    "PLANT",
    "RIPE_PLANT",
    "PATH",
    "SAND",
    "LAVA",
    "WALL",
    "DARKNESS",
    "STALAGMITE",
    "CHEST",
    "FOUNTAIN",
)

COGROW_NEAREST_ENTITIES = (
    "melee_mobs",
    "passive_mobs",
    "ranged_mobs",
    "mob_projectiles",
    "player_projectiles",
)


def nearest_position_offset(positions, valid, player_position, radius):
    offsets = positions - player_position
    distances = jnp.abs(offsets).sum(axis=-1)
    candidates = jnp.logical_and(valid, distances <= radius)
    index = jnp.argmin(jnp.where(candidates, distances, 2 * radius + 1))
    return jnp.where(
        jnp.any(candidates),
        offsets[index],
        jnp.full((2,), radius, dtype=offsets.dtype),
    )


class NearestOffsetEnvironment(GymnaxWrapper):
    """Exact radius-limited nearest-offset observation used by HAgent."""

    def __init__(self, base_env, radius, block_names, entity_names):
        super().__init__(base_env)
        self.radius = int(radius)
        self.block_ids = jnp.asarray(
            [BlockType[name].value for name in block_names], dtype=jnp.int32
        )
        self.entity_names = tuple(entity_names)
        self.feature_size = 2 * (len(block_names) + len(entity_names))

    def observation_space(self, params):
        base = self._env.observation_space(params)
        return spaces.Box(
            low=-jnp.inf,
            high=jnp.inf,
            shape=(base.shape[0] + self.feature_size,),
            dtype=jnp.float32,
        )

    def get_obs(self, state):
        observation = self._env.get_obs(state)
        block_map = state.map[state.player_level]
        rows, columns = jnp.indices(block_map.shape)
        positions = jnp.stack((rows, columns), axis=-1).reshape((-1, 2))
        features = [observation]
        block_offsets = jax.vmap(
            lambda block: nearest_position_offset(
                positions,
                block_map.reshape((-1,)) == block,
                state.player_position,
                self.radius,
            )
        )(self.block_ids)
        features.append(
            block_offsets.astype(jnp.float32).reshape((-1,)) / self.radius
        )
        entity_offsets = []
        for name in self.entity_names:
            entities = getattr(state, name)
            entity_offsets.append(
                nearest_position_offset(
                    entities.position[state.player_level],
                    entities.mask[state.player_level],
                    state.player_position,
                    self.radius,
                )
            )
        features.append(
            jnp.stack(entity_offsets).astype(jnp.float32).reshape((-1,))
            / self.radius
        )
        return jnp.concatenate(features, axis=-1)

    def reset(self, key, params=None):
        _, state = self._env.reset(key, params)
        return self.get_obs(state), state

    def step(self, key, state, action, params=None):
        _, next_state, reward, done, info = self._env.step(
            key, state, action, params
        )
        return self.get_obs(next_state), next_state, reward, done, info


def maybe_add_cogrow_nearest_offsets(env, radius):
    if int(radius) <= 0:
        return env
    return NearestOffsetEnvironment(
        env,
        int(radius),
        COGROW_NEAREST_BLOCKS,
        COGROW_NEAREST_ENTITIES,
    )


def load_weak_prior_spec(path: str) -> Dict[str, Any]:
    """Load the deliberately coarse fixed prior used by the PPO ablation."""

    with open(path) as handle:
        spec = json.load(handle)
    if spec.get("format") != "craftax_weak_achievement_prior_v1":
        raise ValueError(f"Unsupported weak-prior format in {path}")
    if not isinstance(spec.get("milestones"), list) or not spec["milestones"]:
        raise ValueError("weak-prior spec requires a non-empty milestones list")
    return spec


class WeakPriorRewardWrapper(GymnaxWrapper):
    """Add sparse, order-free milestone bonuses to the native reward.

    This wrapper intentionally provides no coordinates, stage resets, branch
    state, nearest-object oracle, or task-specific policy head.  A single fixed
    vector of first-achievement bonuses is shared by all four paper targets.
    """

    def __init__(self, base_env, spec: Dict[str, Any]):
        super().__init__(base_env)
        size = max(item.value for item in Achievement) + 1
        weights = np.zeros(size, dtype=np.float32)
        ladder_weight = 0.0
        for milestone in spec["milestones"]:
            name = str(milestone["achievement"]).upper()
            weight = float(milestone.get("weight", 1.0))
            if name == "UNLOCK_GNOMISH_LADDER":
                ladder_weight = weight
            else:
                try:
                    weights[Achievement[name].value] = weight
                except KeyError as error:
                    raise ValueError(f"Unknown Craftax achievement: {name}") from error
        self.weights = jnp.asarray(weights)
        self.ladder_weight = float(ladder_weight)
        self.scale = float(spec.get("scale", 1.0))

    def step(self, key, state, action, params=None):
        obs, next_state, native_reward, done, info = self._env.step(
            key, state, action, params
        )
        achievement_delta = jnp.clip(
            next_state.achievements.astype(jnp.float32)
            - state.achievements.astype(jnp.float32),
            0.0,
            1.0,
        )
        bonus = jnp.dot(achievement_delta, self.weights)
        old_ladder = state.monsters_killed[1] >= MONSTERS_KILLED_TO_CLEAR_LEVEL
        new_ladder = (
            next_state.monsters_killed[1] >= MONSTERS_KILLED_TO_CLEAR_LEVEL
        )
        bonus = bonus + self.ladder_weight * jnp.logical_and(
            new_ladder, jnp.logical_not(old_ladder)
        ).astype(jnp.float32)
        bonus = self.scale * bonus
        info = dict(info)
        info["native_reward"] = native_reward
        info["weak_prior_bonus"] = bonus
        return obs, next_state, native_reward + bonus, done, info


@struct.dataclass
class FullCraftaxLogState:
    env_state: Any
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    ladder_unlocked: bool


class FullCraftaxLogWrapper(GymnaxWrapper):
    """Log episodes and expose the paper's four Full Craftax targets."""

    @partial(jax.jit, static_argnums=(0, 2))
    def reset(self, key: chex.PRNGKey, params=None):
        obs, env_state = self._env.reset(key, params)
        state = FullCraftaxLogState(env_state, 0.0, 0, 0.0, 0, False)
        return obs, state

    @partial(jax.jit, static_argnums=(0, 4))
    def step(
        self,
        key: chex.PRNGKey,
        state: FullCraftaxLogState,
        action: Union[int, float],
        params=None,
    ):
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action, params
        )
        ladder_now_open = (
            env_state.monsters_killed[1] >= MONSTERS_KILLED_TO_CLEAR_LEVEL
        )
        ladder_unlocked = jnp.logical_or(state.ladder_unlocked, ladder_now_open)
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        next_state = FullCraftaxLogState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=(
                state.returned_episode_returns * (1 - done)
                + new_episode_return * done
            ),
            returned_episode_lengths=(
                state.returned_episode_lengths * (1 - done)
                + new_episode_length * done
            ),
            ladder_unlocked=jnp.logical_and(ladder_unlocked, jnp.logical_not(done)),
        )
        info = dict(info)
        # Craftax's registered ``Achievements/*`` info values use percentage
        # units (0 or 100 per episode), so the derived metric follows suit.
        unlock_percent = ladder_unlocked.astype(jnp.float32) * 100.0
        # Keep the local alias for v1 compatibility and expose the exact key
        # used by the final paper experiment's native_bootstrap.py.
        info["Achievements/unlock_gnomish_ladder"] = unlock_percent
        info["Tasks/unlock_gnomish_ladder"] = unlock_percent
        info["returned_episode_returns"] = next_state.returned_episode_returns
        info["returned_episode_lengths"] = next_state.returned_episode_lengths
        info["returned_episode"] = done
        return obs, next_state, reward, done, info


def aggregate_completed_episodes(info: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
    """Average info values over completed episodes in a [time, env] batch."""

    completed = info["returned_episode"].astype(jnp.float32)
    count = completed.sum()
    denom = jnp.maximum(count, 1.0)
    def completed_mean(value):
        mean = (value.astype(jnp.float32) * completed).sum() / denom
        return jnp.where(count > 0, mean, jnp.nan)

    metrics = {
        key: completed_mean(value)
        for key, value in info.items()
        if key.startswith(("Achievements/", "Tasks/"))
    }
    metrics["episode_return"] = completed_mean(info["returned_episode_returns"])
    metrics["episode_length"] = completed_mean(info["returned_episode_lengths"])
    metrics["completed_episodes"] = count
    return metrics


class RunLogger:
    """Write durable JSONL logs and optionally mirror them to Weights & Biases."""

    def __init__(self, output_dir: str, config: Dict[str, Any], use_wandb: bool):
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        self.log_path = os.path.join(self.output_dir, "metrics.jsonl")
        self.start_time = time.time()
        self.use_wandb = use_wandb
        with open(os.path.join(self.output_dir, "config.json"), "w") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)

    def log(self, env_steps: int, metrics: Dict[str, Any]):
        clean = {key: float(np.asarray(value)) for key, value in metrics.items()}
        clean["env_steps"] = int(env_steps)
        clean["wall_time_seconds"] = float(time.time() - self.start_time)
        with open(self.log_path, "a") as handle:
            handle.write(json.dumps(clean, sort_keys=True) + "\n")
        if self.use_wandb:
            import wandb

            wandb.log(clean, step=int(env_steps))


class WindowedRunLogger:
    """Aggregate scalar rollout metrics before durable/W&B logging."""

    def __init__(self, output_dir, config, use_wandb, window_updates):
        self.base = RunLogger(output_dir, config, use_wandb)
        self.window_updates = int(window_updates)
        self.reset()

    def reset(self):
        self.updates = 0
        self.completed = 0.0
        self.episode_sums = {}
        self.other_sums = {}

    def log(self, env_steps, metrics):
        values = {key: float(np.asarray(value)) for key, value in metrics.items()}
        completed = values.get("completed_episodes", 0.0)
        for key, value in values.items():
            if key.startswith(("Achievements/", "Tasks/")) or key in (
                "episode_return",
                "episode_length",
            ):
                if completed > 0 and np.isfinite(value):
                    self.episode_sums[key] = self.episode_sums.get(key, 0.0) + (
                        value * completed
                    )
            elif key != "completed_episodes" and np.isfinite(value):
                self.other_sums[key] = self.other_sums.get(key, 0.0) + value
        self.completed += completed
        self.updates += 1
        if self.updates < self.window_updates:
            return
        result = {
            key: value / self.completed if self.completed > 0 else float("nan")
            for key, value in self.episode_sums.items()
        }
        result.update(
            {key: value / self.updates for key, value in self.other_sums.items()}
        )
        result["completed_episodes"] = self.completed
        self.base.log(int(env_steps), result)
        self.reset()


def create_log_dict(info):
    to_log = {
        "episode_return": info["returned_episode_returns"],
        "episode_length": info["returned_episode_lengths"],
    }

    sum_achievements = 0
    for k, v in info.items():
        if "achievements" in k.lower():
            to_log[k] = v
            sum_achievements += v / 100.0

    to_log["achievements"] = sum_achievements


    return to_log
