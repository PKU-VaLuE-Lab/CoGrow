"""State-based Language Table pilot with native goals and sequential skill heads."""

from __future__ import annotations

from copy import deepcopy

import gymnasium as gym
from gymnasium import spaces
import numpy as np


from language_table.environments import blocks, constants, language_table  # noqa: E402
from language_table.environments.rewards import (  # noqa: E402
    block2absolutelocation, block2block, block2relativelocation, separate_blocks,
)


TASK_REWARDS = {
    "block_to_absolute": block2absolutelocation.BlockToAbsoluteLocationReward,
    "block_to_block": block2block.BlockToBlockReward,
    "block_to_reloc": block2relativelocation.BlockToRelativeLocationReward,
    "separate_blocks": separate_blocks.SeparateBlocksReward,
}
BLOCK_NAMES = tuple(blocks.FIXED_4_COMBINATION)
DISTANCE_METRICS = (
    "goal_distance", "effector_source_distance", "effector_push_distance",
)
DISTANCE_SCALE = 0.5
STATE_SIZE = 31


class _StateOnlyTable(language_table.LanguageTable):
    """Skip camera work while keeping official state, physics and reward code."""

    def _render_camera(self, image_size, return_seg_mask=False):
        return None

    def _compute_state(self, request_task_update=True):
        state = super()._compute_state(request_task_update=request_task_update)
        self.raw_state = state
        return state


class LanguageTableStateEnv(gym.Env):
    """Privileged-geometry prototype, not the RGB/language benchmark protocol.

    The state vector contains four block xy/sin(yaw)/cos(yaw) tuples, actual
    and commanded effector xy, source one-hot, goal xy, target-block one-hot
    (avoid-group multi-hot for separation, zero for fixed-location goals), and
    the native goal radius. Coordinates are
    centered at the workspace center and divided by 0.5 metres; radii use the
    same fixed scale. Phase selection is separate from these 31 state features.
    """

    metadata = {"render_modes": []}

    def __init__(self, task, curriculum, max_episode_steps=200):
        super().__init__()
        self.task = task
        self.curriculum = deepcopy(curriculum)
        self._pending_curriculum = None
        self.max_episode_steps = int(max_episode_steps)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-np.inf, np.inf, shape=(STATE_SIZE,), dtype=np.float32),
            "phase_id": spaces.Box(0, 2, shape=(1,), dtype=np.int64),
        })
        self._table = _StateOnlyTable(
            block_mode=blocks.LanguageTableBlockVariants.BLOCK_4,
            reward_factory=TASK_REWARDS[task],
            control_frequency=10.0,
            seed=0,
            delay_reward_steps=0,
            shared_memory=False,
            render_text_in_image=False,
            debug_visuals=False,
            add_invisible_walls=False,
        )
        self._workspace_center = np.mean(constants.WORKSPACE_BOUNDS, axis=0)
        self._phase_id = 0
        self._steps = 0

    def set_curriculum(self, curriculum):
        """Queue a curriculum; the running episode is unchanged until reset."""
        self._pending_curriculum = deepcopy(curriculum)

    def _geometry(self):
        state = self._table.raw_state
        source_name = self._table._start_block
        source = state[f"block_{source_name}_translation"]
        target_name = self._table._oracle_target_block
        target = (
            state[f"block_{target_name}_translation"]
            if target_name is not None
            else np.asarray(self._table._oracle_target_translation)
        )
        # Relative-location goals are fixed at reset. Separation instead uses
        # the official live target, 10 cm away from the avoid-group centroid.
        # Its native goal is a 2.5 cm ball around that point, not "farther is
        # always better"; preserve this residual and its push direction.
        effector = state["effector_translation"]
        offset = target - source
        goal_distance = float(np.linalg.norm(offset))
        push_point = np.clip(
            source - 0.05 * offset / max(goal_distance, 1e-8),
            constants.WORKSPACE_BOUNDS[0], constants.WORKSPACE_BOUNDS[1],
        )
        metrics = {
            "goal_distance": goal_distance,
            "effector_source_distance": float(np.linalg.norm(effector - source)),
            "effector_push_distance": float(np.linalg.norm(effector - push_point)),
        }
        return state, source_name, target_name, target, metrics

    def _observation(self, geometry):
        state, source_name, target_name, target, _ = geometry

        def position(xy):
            return (np.asarray(xy) - self._workspace_center) / DISTANCE_SCALE

        values = []
        for name in BLOCK_NAMES:
            yaw = float(np.asarray(state[f"block_{name}_orientation"]).item())
            values.extend(position(state[f"block_{name}_translation"]))
            values.extend((np.sin(yaw), np.cos(yaw)))
        values.extend(position(state["effector_translation"]))
        values.extend(position(state["effector_target_translation"]))
        values.extend(float(name == source_name) for name in BLOCK_NAMES)
        values.extend(position(target))
        if self.task == "separate_blocks":
            values.extend(
                float(name in self._table._task_info.avoid_blocks)
                for name in BLOCK_NAMES
            )
            radius = separate_blocks.DISTANCE_TO_TARGET_THRESHOLD
        else:
            values.extend(float(name == target_name) for name in BLOCK_NAMES)
            _, radius = self._table._reward_calculator.get_goal_region()
        values.append(radius / DISTANCE_SCALE)
        return {
            "state": np.asarray(values, dtype=np.float32),
            "phase_id": np.asarray([self._phase_id], dtype=np.int64),
        }

    def _satisfied(self, condition, metrics, is_success):
        if condition["type"] == "native_success":
            return is_success
        if condition["type"] == "distance_below":
            return metrics[condition["metric"]] < float(condition["threshold"])
        raise ValueError(f"Unsupported condition: {condition['type']}")

    def _advance(self, metrics, is_success):
        leaves = self.curriculum["leaves"]
        completed = False
        while self._satisfied(
            leaves[self._phase_id]["success_condition"], metrics, is_success,
        ):
            completed = True
            if self._phase_id == len(leaves) - 1:
                break
            self._phase_id += 1
        return completed

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._pending_curriculum is not None:
            self.curriculum = self._pending_curriculum
            self._pending_curriculum = None
        if seed is not None:
            self._table.seed(seed)
        self._table.reset()
        self._steps = 0
        self._phase_id = 0
        geometry = self._geometry()
        self._metrics = geometry[-1]
        self._advance(self._metrics, is_success=False)
        info = {
            "is_success": False,
            "native_reward": 0.0,
            "shaping_reward": 0.0,
            **self._metrics,
            "phase_id": self._phase_id,
            "next_phase_id": self._phase_id,
            "phase_completed": False,
        }
        return self._observation(geometry), info

    def step(self, action):
        phase_id = self._phase_id
        weights = self.curriculum["leaves"][phase_id]["reward"]
        _, native_reward, native_done, _ = self._table.step(
            np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) * 0.1
        )
        geometry = self._geometry()
        metrics = geometry[-1]
        shaping_reward = sum(
            float(weights.get(name, 0.0)) * (
                np.clip(self._metrics[name], 0.0, DISTANCE_SCALE)
                - np.clip(metrics[name], 0.0, DISTANCE_SCALE)
            ) / DISTANCE_SCALE
            for name in DISTANCE_METRICS
        )
        is_success = bool(native_done and native_reward > 0.0)
        phase_completed = self._advance(metrics, is_success)
        self._steps += 1
        self._metrics = metrics
        info = {
            "is_success": is_success,
            "native_reward": float(native_reward),
            "shaping_reward": float(shaping_reward),
            **metrics,
            "phase_id": phase_id,
            "next_phase_id": self._phase_id,
            "phase_completed": phase_completed,
        }
        return (
            self._observation(geometry),
            float(native_reward / 100.0 + shaping_reward),
            is_success,
            bool(self._steps >= self.max_episode_steps and not is_success),
            info,
        )

    def close(self):
        self._table.pybullet_client.disconnect()
