"""Action-only terminal-credit control task for PPO sanity checks."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Mapping

from ..runtime.core import MINECRAFT_RESOLUTION, resolve_world_restore_path
from ..tasks.util import action_has_forward
from .controlled_sheep import PLAINS_SPAWN_POOL
from .jarvis1.environment import JARVIS_COMMANDS


class HoldForwardEnvironment:
    """Expose terminal all-W success while leaving reward calculation to phases."""

    def __init__(self, sim: Any, case: Mapping[str, Any]) -> None:
        self.sim = sim
        self.case = dict(case)
        self.episode_steps = 0
        self.forward_steps = 0
        self.success = False

    def _decorate(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        decorated_info = dict(info) if isinstance(info, Mapping) else {}
        horizon = int(self.case["max_steps"])
        self.success = bool(self.episode_steps >= horizon and self.forward_steps == horizon)
        decorated_info.update(
            {
                "benchmark_case": dict(self.case),
                "benchmark_success": self.success,
                "task_instruction": str(self.case["instruction"]),
                "task_id": str(self.case["task_id"]),
                "task_index": 0,
                "task_group": "hold_forward",
                "forward_steps": int(self.forward_steps),
            }
        )
        conditioned = dict(obs) if isinstance(obs, Mapping) else {"image": obs}
        conditioned["task_index"] = 0
        conditioned["condition"] = {
            "text": str(self.case["instruction"]),
            "cond_scale": float(self.case["cond_scale"]),
        }
        return conditioned, decorated_info

    def decorate_initial(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        return self._decorate(obs, info)

    def step(self, action: Mapping[str, Any], no_callback: bool = False):
        # Inspect precisely the VPT joint action, before MinecraftSim converts
        # it to MineRL's factored action and mutates its own action copy.
        self.forward_steps += int(action_has_forward(action))
        obs, reward, terminated, truncated, info = self.sim.step(
            dict(action), no_callback=bool(no_callback)
        )
        self.episode_steps += 1
        obs, info = self._decorate(obs, info)
        horizon_reached = self.episode_steps >= int(self.case["max_steps"])
        return (
            obs,
            reward,
            bool(terminated or self.success),
            bool(truncated or (horizon_reached and not self.success)),
            info,
        )

    def close(self) -> Any:
        return self.sim.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sim, name)


def select_case(config: Mapping[str, Any], *, episode_seed: int) -> Dict[str, Any]:
    # Reuse the frozen released plains pool from the prior control.  This keeps
    # the simulator/reset distribution fixed, although only the sampled W key
    # affects this task's reward.
    spawn = random.Random(f"hold_forward_plains:{int(episode_seed)}").choice(
        PLAINS_SPAWN_POOL
    )
    return {
        "benchmark": "hold_forward",
        "suite": "hold_forward_v1",
        "task_id": "hold_forward/w_terminal_credit",
        "task_index": 0,
        "task_name": "w_terminal_credit",
        "task_type": "hold_forward",
        "group": "hold_forward",
        "episode_seed": int(episode_seed),
        "config_seed": int(episode_seed),
        "world_seed": int(spawn["seed"]),
        "spawn_position": list(spawn["player_pos"]),
        "spawn_mode": "official_fixed_plains",
        "spawn_pool_id": "jarvis1_plains_concrete_y_v1",
        "spawn_pool_source": "JARVIS-1/jarvis/assets/spawn.json",
        "preferred_spawn_biome": None,
        "biome": "plains",
        "instruction": str(config.get("instruction", "hold W and move forward")),
        "cond_scale": float(config.get("cond_scale", 6.0)),
        "max_steps": int(config.get("task_horizon", 120)),
        "per_step_reward": float(config.get("per_step_reward", 0.01)),
    }


def initialize_episode(
    *,
    args: Any,
    checkpoint_data: Mapping[str, Any],
    case: Mapping[str, Any],
) -> tuple[HoldForwardEnvironment, Dict[str, Any], Dict[str, Any]]:
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import CommandsCallback, HardResetCallback

    jar_path = Path(args.simulator_jar).expanduser().resolve()
    os.environ["MINESTUDIO_DIR"] = str(jar_path.parents[3])
    fresh_start = not bool(checkpoint_data)
    callbacks = []
    if fresh_start:
        callbacks = [
            HardResetCallback(
                [{"seed": int(case["world_seed"]), "position": list(case["spawn_position"])}]
            ),
            CommandsCallback(list(JARVIS_COMMANDS)),
        ]
    sim = MinecraftSim(
        action_type="agent",
        obs_size=MINECRAFT_RESOLUTION,
        render_size=MINECRAFT_RESOLUTION,
        seed=int(case["world_seed"]),
        preferred_spawn_biome=None,
        restore_checkpoint_path=resolve_world_restore_path(dict(checkpoint_data)),
        preferred_port=args.malmo_port,
        callbacks=callbacks,
    )
    obs, info = sim.reset()
    env = HoldForwardEnvironment(sim, case)
    obs, info = env.decorate_initial(obs, info)
    return env, obs, info
