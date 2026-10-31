"""Short-horizon plains sheep-control task used only for PPO sanity checks."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Mapping

from ..runtime.core import MINECRAFT_RESOLUTION, resolve_world_restore_path
from .jarvis1.environment import JARVIS_COMMANDS, JarvisTable2Environment, initial_inventory_slots


# These are the released JARVIS spawn-pool rows labelled ``plains`` whose
# coordinates include a concrete Y value.  Pinning both the world seed and
# position makes the episode close-ended: Minecraft never has to perform its
# approximate preferred-biome search, which can place an agent near rather
# than inside the requested biome.  Keep this pool frozen for comparable PPO
# updates (source: JARVIS-1/jarvis/assets/spawn.json).
PLAINS_SPAWN_POOL = (
    {"seed": 19961103, "player_pos": (-373, 64, 830)},
    {"seed": 19961103, "player_pos": (-232, 67, 887)},
    {"seed": 19961103, "player_pos": (-160, 65, 900)},
    {"seed": 7117208482782893000, "player_pos": (-400, 70, 300)},
    {"seed": 12345, "player_pos": (384, 68, 791)},
    {"seed": 12345, "player_pos": (239, 70, 823)},
    {"seed": 12345, "player_pos": (146, 72, 844)},
    {"seed": 12345, "player_pos": (64, 73, 864)},
    {"seed": 3084926540389419500, "player_pos": (792, 70, 248)},
    {"seed": 2168077837307163000, "player_pos": (-275, 70, -514)},
    {"seed": 3795791292830484500, "player_pos": (147, 70, 105)},
    {"seed": 1141999397725834000, "player_pos": (-680, 70, -156)},
    {"seed": 2714987843146942000, "player_pos": (552, 70, 155)},
)


def select_case(config: Mapping[str, Any], *, episode_seed: int) -> Dict[str, Any]:
    spawn = (
        {"seed": int(config["fixed_world_seed"]), "player_pos": tuple(config["fixed_spawn_position"])}
        if "fixed_world_seed" in config
        else random.Random(f"controlled_sheep_plains:{int(episode_seed)}").choice(PLAINS_SPAWN_POOL)
    )
    target_item = str(config.get("target_item", "white_wool"))
    return {
        "benchmark": "controlled_sheep",
        "suite": "controlled_sheep_v1",
        "task_id": f"controlled_sheep/{target_item}",
        "task_index": 0,
        "task_name": target_item,
        "task_type": "controlled_sheep",
        "group": "controlled_sheep",
        "target_item": target_item,
        "target_event": config.get("target_event"),
        "target_count": 1,
        "instruction": str(config.get("instruction", "kill the sheep and collect white wool")),
        "episode_seed": int(episode_seed),
        "config_seed": int(config.get("fixed_world_seed", episode_seed)),
        "world_seed": int(spawn["seed"]),
        "spawn_position": list(spawn["player_pos"]),
        "spawn_mode": "official_fixed_plains",
        "spawn_pool_id": "jarvis1_plains_concrete_y_v1",
        "spawn_pool_source": "JARVIS-1/jarvis/assets/spawn.json",
        "preferred_spawn_biome": None,
        "biome": "plains",
        # Slot 0 maps to MineRL's ``weapon.mainhand``.  The generic
        # ``initial_inventory`` fallback starts at slot 35, which leaves the
        # supplied axe in the inventory rather than in the player's hand.
        "setting_profile": "public_release",
        "initial_inventory_slots": {
            0: {"type": "iron_axe", "quantity": 1},
        },
        "initial_inventory": {"iron_axe": 1},
        "cond_scale": float(config.get("cond_scale", 6.0)),
        "max_steps": int(config.get("task_horizon", 600)),
        "summon_mobs": [{
            "name": "sheep",
            "number": int(config.get("sheep_count", 2)),
            "range_x": list(config.get("sheep_range_x", [-8, 8])),
            "range_z": list(config.get("sheep_range_z", [-8, 8])),
        }],
        "adaptive_codex_evidence": bool(config.get("adaptive_codex_evidence", False)),
    }


def initialize_episode(
    *,
    args: Any,
    checkpoint_data: Mapping[str, Any],
    case: Mapping[str, Any],
) -> tuple[JarvisTable2Environment, Dict[str, Any], Dict[str, Any]]:
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import (
        CommandsCallback,
        HardResetCallback,
        SummonMobsCallback,
    )

    class ObservedSummonMobsCallback(SummonMobsCallback):
        def after_reset(self, sim, obs, info):
            spawned = []
            for mob in self.mobs:
                for _ in range(int(mob["number"])):
                    x_offset = float(sim.np_random.uniform(*mob["range_x"]))
                    z_offset = float(sim.np_random.uniform(*mob["range_z"]))
                    name = str(mob.get("name", mob.get("mob_name")))
                    command = (
                        f"/execute as @p at @p run summon minecraft:{name} "
                        f"~{x_offset} ~3 ~{z_offset} {{Age:0}}"
                    )
                    obs, _reward, _done, info = sim.env.execute_cmd(command)
                    spawn_x, spawn_y, spawn_z = case["spawn_position"]
                    spawned.append({
                        "name": name,
                        "x": float(spawn_x) + x_offset,
                        "y": float(spawn_y) + 3.0,
                        "z": float(spawn_z) + z_offset,
                        "source": "summon_position_before_fall",
                    })
            obs, info = sim._wrap_obs_info(obs, info)
            return obs, {**info, "mobs": spawned}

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
            (ObservedSummonMobsCallback if case.get("adaptive_codex_evidence") else SummonMobsCallback)(
                list(case["summon_mobs"])
            ),
        ]
    sim = MinecraftSim(
        action_type="agent",
        obs_size=MINECRAFT_RESOLUTION,
        render_size=MINECRAFT_RESOLUTION,
        seed=int(case["world_seed"]),
        inventory=initial_inventory_slots(case) if fresh_start else None,
        # The exact released plains coordinate above is enforced by the hard
        # reset callback.  Do not request MineStudio's approximate biome
        # search as a secondary source of variability.
        preferred_spawn_biome=None,
        restore_checkpoint_path=resolve_world_restore_path(dict(checkpoint_data)),
        preferred_port=args.malmo_port,
        callbacks=callbacks,
    )
    obs, info = sim.reset()
    checkpoint_info = checkpoint_data.get("info") if isinstance(checkpoint_data.get("info"), Mapping) else {}
    env = JarvisTable2Environment(
        sim,
        case,
        initial_success=bool(checkpoint_info.get("benchmark_success", False)),
    )
    obs, info = env.decorate_initial(obs, info)
    return env, obs, info
