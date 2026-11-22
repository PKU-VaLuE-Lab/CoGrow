"""MineStudio adapter for the public JARVIS-1 task settings."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Mapping

from ...runtime.core import MINECRAFT_RESOLUTION, resolve_world_restore_path
from ...tasks.dynamic_phase import inventory_count


JARVIS_COMMANDS = (
    "/gamerule keepInventory true",
    "/effect give @a night_vision 99999 250 true",
    "/difficulty peaceful",
    "/gamerule doDaylightCycle false",
    "/time set 0",
    "/weather clear",
    "/gamerule sendCommandFeedback false",
)

OPTIMUS_COMMANDS = (
    "/gamerule sendCommandFeedback false",
    "/gamerule commandBlockOutput false",
    "/gamerule keepInventory true",
    "/effect give @a night_vision 99999 250 true",
    "/gamerule doDaylightCycle false",
    "/time set 0",
    "/gamerule doImmediateRespawn true",
    "/spawnpoint",
)


def engine_world_seed(case: Mapping[str, Any]) -> int | None:
    """Return the engine seed used by JARVIS's fixed/open-ended branches."""

    value = case.get("world_seed")
    return None if value is None else int(value)


def initial_inventory_slots(case: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    if "initial_inventory_slots" in case:
        return {int(slot): dict(item) for slot, item in case["initial_inventory_slots"].items()}
    return {
        35 - index: {"type": item, "quantity": int(count)}
        for index, (item, count) in enumerate(case.get("initial_inventory", {}).items())
    }


def episode_commands(case: Mapping[str, Any]) -> list[str]:
    """Commands used by persistent lanes to reconfigure one task episode."""

    from minestudio.simulator.minerl.utils.inventory import map_slot_number_to_cmd_slot

    shared = case.get("setting_profile") == "optimus_shared"
    commands = (["/clear @a", *OPTIMUS_COMMANDS] if shared else
                ["/clear @a", "/kill @e[type=!player]", *JARVIS_COMMANDS])
    for slot, item in initial_inventory_slots(case).items():
        commands.append(
            f"/replaceitem entity @p {map_slot_number_to_cmd_slot(slot)} "
            f"minecraft:{item['type']} {int(item['quantity'])}"
        )
    if shared:
        if case.get("mixed_pilot"):
            commands.extend(case["setup_commands"])
        if case.get("workbench_mixed"):
            # All four variants use the same facing direction. Only the chest
            # variant adds a container; its content is obtained through GUI actions.
            commands.append("/tp @p ~ ~ ~ 0 25")
            if case["start_variant"] == "chest":
                commands.extend([
                    "/setblock ~ ~-1 ~2 minecraft:grass_block",
                    "/setblock ~ ~1 ~2 minecraft:air",
                    '/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:crafting_table",Count:1b}]}',
                ])
        return commands
    rng = random.Random(int(case["config_seed"]))
    for mob in case.get("summon_mobs", []):
        for _ in range(int(mob["number"])):
            x = rng.randint(*mob["range_x"])
            z = rng.randint(*mob["range_z"])
            commands.append(
                f"/execute as @p at @p run summon minecraft:{mob['name']} "
                f"~{x} ~ ~{z} {{Age:0}}"
            )
    return commands


def _restore_checkpoint_player_pose(sim: Any, checkpoint_data: Mapping[str, Any]) -> tuple[Any, Any]:
    """Cancel reset warmup drift without overriding the checkpoint's inventory."""

    saved_info = checkpoint_data["info"]
    position = checkpoint_data["position"]
    yaw = float(saved_info["yaw"])
    pitch = float(saved_info["pitch"])
    raw_obs, _reward, _done, raw_info = sim.env.execute_cmd(
        f"/tp @a {float(position['x'])} {float(position['y'])} {float(position['z'])} {yaw} {pitch}"
    )
    for _ in range(2):
        raw_obs, _reward, _done, raw_info = sim.env.step(
            sim.env.action_space.no_op()
        )
    return sim._wrap_obs_info(raw_obs, raw_info)


class JarvisTable2Environment:
    def __init__(self, sim: Any, case: Mapping[str, Any], *, initial_success: bool = False) -> None:
        self.sim = sim
        self.case = dict(case)
        self.success = bool(initial_success)
        self.episode_steps = 0
        self.ore_rng = random.Random(int(self.case.get("config_seed", 0)))
        self.ore_levels: set[int] = set()
        self.height_steps: dict[int, int] = {}
        self.active_subgoal: tuple[str, str, int] | None = None
        self.recoveries = 0

    def reset_case(
        self,
        case: Mapping[str, Any],
        obs: Any,
        info: Any,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        self.case = dict(case)
        self.success = False
        self.episode_steps = 0
        self.ore_rng = random.Random(int(self.case.get("config_seed", 0)))
        self.ore_levels.clear()
        self.height_steps.clear()
        self.active_subgoal = None
        self.recoveries = 0
        return self._decorate(obs, info)

    def _recover_shared_mining(self, obs: Any, info: Any) -> tuple[Any, Any]:
        if self.case.get("setting_profile") != "optimus_shared" or not self.active_subgoal:
            return obs, info
        kind, item, count = self.active_subgoal
        if kind != "mine":
            return obs, info
        y = int(float(info["location_stats"]["ypos"]))
        self.height_steps[y] = self.height_steps.get(y, 0) + 1
        too_deep = item == "iron_ore" and y < 25 and inventory_count(info, [item]) < count
        if self.height_steps[y] <= 8000 and not too_deep:
            return obs, info
        raw_obs, _reward, _done, raw_info = self.sim.env.execute_cmd("/kill @p")
        remaining = int(self.case["max_steps"]) - self.episode_steps
        for _ in range(min(50, remaining)):
            raw_obs, _reward, _done, raw_info = self.sim.env.step(self.sim.env.action_space.no_op())
            self.episode_steps += 1
        self.height_steps.clear()
        self.recoveries += 1
        obs, info = self.sim._wrap_obs_info(raw_obs, raw_info)
        return obs, info

    def _spawn_shared_ore(self, obs: Any, info: Any) -> tuple[Any, Any]:
        if self.case.get("setting_profile") != "optimus_shared":
            return obs, info
        y = int(float(info["location_stats"]["ypos"]))
        if y in self.ore_levels or self.ore_rng.random() <= 0.9:
            return obs, info
        dy = self.ore_rng.randint(-5, -3)
        ore_y = y + dy
        ore = None
        if 45 <= y <= 50 and ore_y >= 45:
            ore = "coal_ore"
        elif 26 <= y <= 43 and ore_y >= 26:
            ore = "iron_ore"
        elif 14 < y <= 26 and ore_y >= 17:
            ore = "gold_ore"
        elif 14 < y <= 26 and ore_y <= 16:
            ore = "redstone_ore"
        elif y <= 14 and ore_y >= 1:
            ore = "diamond_ore"
        if ore is None or ore_y in self.ore_levels:
            return obs, info
        self.ore_levels.update((y, ore_y))
        raw_obs, _reward, _done, raw_info = self.sim.env.execute_cmd(
            f"/setblock ~ ~{dy} ~ minecraft:{ore}"
        )
        return self.sim._wrap_obs_info(raw_obs, raw_info)

    def _decorate(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        decorated_info = dict(info) if isinstance(info, Mapping) else {}
        if self.case.get("target_event"):
            event = decorated_info.get(self.case["target_event"], {})
            count = event.get(self.case["target_item"], 0) if isinstance(event, Mapping) else 0
        else:
            count = inventory_count(decorated_info, [str(self.case["target_item"])])
        self.success = self.success or count >= int(self.case.get("target_count", 1))
        decorated_info.update(
            {
                "benchmark_case": dict(self.case),
                "benchmark_success": self.success,
                "task_instruction": str(self.case["instruction"]),
                "task_id": str(self.case.get("task_id", self.case["task_name"])),
                "task_index": int(self.case.get("task_index", 0)),
                "task_group": str(self.case.get("group", self.case["task_type"])),
            }
        )
        conditioned = dict(obs) if isinstance(obs, Mapping) else {"image": obs}
        conditioned["task_index"] = int(self.case.get("task_index", 0))
        conditioned["condition"] = {
            "text": str(self.case["instruction"]),
            "cond_scale": float(self.case["cond_scale"]),
        }
        return conditioned, decorated_info

    def decorate_initial(self, obs: Any, info: Any) -> tuple[Dict[str, Any], Dict[str, Any]]:
        return self._decorate(obs, info)

    def step(self, action: Mapping[str, Any], no_callback: bool = False):
        obs, reward, terminated, truncated, info = self.sim.step(
            dict(action),
            no_callback=bool(no_callback),
        )
        # MineStudio returns a random observation when its connection times out.
        # This is an invalid rollout, not a task outcome or a success observation.
        if info.get("error"):
            raise ConnectionError(f"MineStudio step {self.episode_steps}: {info['error']}")
        self.episode_steps += 1
        if not (terminated or truncated):
            if self.active_subgoal and self.active_subgoal[0] == "mine":
                obs, info = self._spawn_shared_ore(obs, info)
            obs, info = self._recover_shared_mining(obs, info)
        obs, info = self._decorate(obs, info)
        truncated = bool(
            truncated
            or (
                not self.success
                and self.episode_steps >= int(self.case.get("max_steps", 12000))
            )
        )
        return obs, reward, bool(terminated or self.success), truncated, info

    def close(self) -> Any:
        return self.sim.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sim, name)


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

    jar_path = Path(args.simulator_jar).expanduser().resolve()
    os.environ["MINESTUDIO_DIR"] = str(jar_path.parents[3])
    fresh_start = not bool(checkpoint_data)
    world_seed = engine_world_seed(case)
    callbacks = []
    if fresh_start:
        reset_position = case.get("spawn_position")
        if reset_position:
            callbacks.append(
                HardResetCallback(
                    [{"seed": world_seed, "position": list(reset_position)}]
                )
            )
        callbacks.append(CommandsCallback(
            episode_commands(case) if case.get("setting_profile") == "optimus_shared"
            else list(JARVIS_COMMANDS)
        ))
        if case.get("summon_mobs"):
            callbacks.append(SummonMobsCallback(list(case["summon_mobs"])))
    sim = MinecraftSim(
        action_type="agent",
        obs_size=MINECRAFT_RESOLUTION,
        render_size=MINECRAFT_RESOLUTION,
        seed=world_seed,
        inventory=initial_inventory_slots(case) if fresh_start else None,
        # The released JARVIS wrapper leaves this argument disabled.  Biome
        # remains benchmark metadata; missing spawn-pool rows use an ordinary
        # open-ended random world.
        preferred_spawn_biome=(case.get("preferred_spawn_biome")
                              if case.get("setting_profile") == "optimus_shared" else None),
        restore_checkpoint_path=resolve_world_restore_path(dict(checkpoint_data)),
        preferred_port=args.malmo_port,
        callbacks=callbacks,
    )
    obs, info = sim.reset()
    if fresh_start and (case.get("workbench_mixed") or case.get("mixed_pilot")):
        # execute_cmd returns before the final placement/teleport is necessarily
        # reflected in the next client frame. Settle setup before the first skill.
        for _ in range(20 if case.get("mixed_pilot") else 10):
            setup_action = sim.env.action_space.no_op()
            if case.get("mixed_pilot"):
                setup_action["mobs"] = [-8, 8, -4, 4, -8, 8]
                setup_action["voxels"] = [-4, 4, -2, 3, -4, 4]
            raw_obs, _reward, _done, raw_info = sim.env.step(setup_action)
        obs, info = sim._wrap_obs_info(raw_obs, raw_info)
    if checkpoint_data:
        obs, info = _restore_checkpoint_player_pose(sim, checkpoint_data)
    checkpoint_info = checkpoint_data.get("info") if isinstance(checkpoint_data.get("info"), Mapping) else {}
    env = JarvisTable2Environment(
        sim,
        case,
        initial_success=bool(checkpoint_info.get("benchmark_success", False)),
    )
    obs, info = env.decorate_initial(obs, info)
    return env, obs, info


JarvisIron2Environment = JarvisTable2Environment
