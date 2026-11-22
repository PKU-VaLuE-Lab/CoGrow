"""MineStudio environment adapter for OpenHA task configurations."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Mapping

from ...runtime.core import (
    MINECRAFT_RESOLUTION,
    resolve_world_restore_path,
)


def _materialize_case(case: Mapping[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    materialized = dict(case)
    if materialized.get("instruction") and isinstance(materialized.get("rewards"), list):
        return materialized, {}

    from openagents.envs.tasks.task_manager import choose_available_task

    random_state = random.getstate()
    try:
        random.seed(int(materialized["config_seed"]))
        task_config = choose_available_task(
            str(materialized["task_name"]),
            difficulty=str(materialized["difficulty"]),
        )
    finally:
        random.setstate(random_state)
    rewards = task_config["rewards"]
    materialized.update(
        {
            "instruction": str(task_config["task_description"]),
            "world_seed": int(task_config["seed"]),
            "rewards": list(rewards),
        }
    )
    return materialized, dict(task_config)


def _callbacks(task_config: Mapping[str, Any], rewards: list[Any], *, fresh_start: bool) -> tuple[list[Any], Any]:
    from minestudio.simulator.callbacks import RewardsCallback

    reward_callback = RewardsCallback(rewards)
    if not fresh_start:
        return [reward_callback], reward_callback

    from openagents.envs.callbacks import CommandsCallback, InitInventoryCallback, SummonMobsCallback

    callback_config = task_config.get("callback") if isinstance(task_config.get("callback"), Mapping) else {}
    inventory_config = (
        callback_config.get("init_inventory")
        if isinstance(callback_config.get("init_inventory"), Mapping)
        else {}
    )
    callbacks: list[Any] = [
        InitInventoryCallback(
            inventory_config.get("init_inventory", []),
            inventory_distraction_level=inventory_config.get("inventory_distraction_level", [0]),
            equip_distraction_level=inventory_config.get("equip_distraction_level", [0]),
            forbidden_slots=inventory_config.get("forbidden_slots", []),
        ),
        reward_callback,
        CommandsCallback(callback_config.get("commands", [])),
    ]
    if callback_config.get("mobs"):
        callbacks.append(SummonMobsCallback(callback_config["mobs"]))
    return callbacks, reward_callback


class OpenHATaskEnvironment:
    """Attach task conditioning and sticky official success to MinecraftSim."""

    def __init__(self, sim: Any, case: Mapping[str, Any], *, initial_success: bool = False) -> None:
        self.sim = sim
        self.case = dict(case)
        self.success = bool(initial_success)

    def _decorate(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        decorated_info = dict(info) if isinstance(info, Mapping) else {}
        decorated_info.update(
            {
                "benchmark_case": dict(self.case),
                "benchmark_success": bool(self.success),
                "task_instruction": str(self.case["instruction"]),
            }
        )
        conditioned = (
            dict(obs)
            if isinstance(obs, Mapping)
            else {"image": obs}
        )
        conditioned["condition"] = {
            "text": str(self.case["instruction"]),
            "cond_scale": float(self.case["cond_scale"]),
        }
        return conditioned, decorated_info

    def decorate_initial(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        return self._decorate(obs, info)

    def step(
        self,
        action: Mapping[str, Any],
        no_callback: bool = False,
    ) -> tuple[Dict[str, Any], Any, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.sim.step(
            dict(action),
            no_callback=bool(no_callback),
        )
        self.success = self.success or float(reward) > 0.0
        obs, info = self._decorate(obs, info)
        return obs, reward, bool(terminated or self.success), bool(truncated), info

    def close(self) -> Any:
        return self.sim.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sim, name)


def initialize_episode(
    *,
    args: Any,
    checkpoint_data: Mapping[str, Any],
    case: Mapping[str, Any],
) -> tuple[OpenHATaskEnvironment, Dict[str, Any], Dict[str, Any]]:
    """Create one fresh or checkpoint-restored OpenHA benchmark episode."""

    from minestudio.simulator import MinecraftSim

    jar_path = Path(args.simulator_jar).expanduser().resolve()
    minestudio_dir = jar_path.parents[3]
    os.environ["MINESTUDIO_DIR"] = str(minestudio_dir)

    materialized_case, task_config = _materialize_case(case)
    fresh_start = not bool(checkpoint_data)
    callbacks, reward_callback = _callbacks(
        task_config,
        list(materialized_case.get("rewards") or []),
        fresh_start=fresh_start,
    )
    restore_path = resolve_world_restore_path(dict(checkpoint_data))
    sim = MinecraftSim(
        action_type="agent",
        obs_size=MINECRAFT_RESOLUTION,
        render_size=MINECRAFT_RESOLUTION,
        seed=int(materialized_case["world_seed"]),
        restore_checkpoint_path=restore_path,
        preferred_port=args.malmo_port,
        callbacks=callbacks,
    )
    obs, info = sim.reset()
    if fresh_start:
        original_action_type = sim.action_type
        try:
            sim.action_type = "env"
            for action in task_config.get("init_actions", []):
                obs, _reward, _terminated, _truncated, info = sim.step(dict(action), no_callback=True)
        finally:
            sim.action_type = original_action_type
        obs, info = reward_callback.after_reset(sim, obs, info)

    checkpoint_info = checkpoint_data.get("info") if isinstance(checkpoint_data.get("info"), Mapping) else {}
    env = OpenHATaskEnvironment(
        sim,
        materialized_case,
        initial_success=bool(checkpoint_info.get("benchmark_success", False)),
    )
    obs, info = env.decorate_initial(obs, info)
    return env, obs, info
