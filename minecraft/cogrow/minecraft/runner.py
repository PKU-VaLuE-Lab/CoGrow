"""Paired MineStudio episodes with one shared STEVE-1 inference actor."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from cogrow.minecraft.backend.benchmarks.jarvis1.plans import _patterns
from cogrow.minecraft.backend.gui_skills import missing_materials, skill_action
from cogrow.minecraft.backend.rollout.episode_runtime import (
    clear_central_vpt_episode_state,
    close_worker_env,
    init_worker_episode,
    patch_minestudio_text_sample_dtype,
    sample_with_central_vpt,
)
from cogrow.minecraft.backend.runtime.episode import extract_frame, step_env
from cogrow.minecraft.backend.tasks.dynamic_phase import inventory_count

from .code_agent import CodeAgent
from .methods import Subgoal
from .agent import CoGrowAgent, plan_to_spec
from .rl_trajectory import REWARD_MODE, PhaseTrajectories


DEFAULT_JAR = os.environ.get("COGROW_MINECRAFT_JAR", "assets/minecraft_runtime/engine/build/libs/mcprec-6.13.jar")
DEFAULT_STEVE = os.environ.get("COGROW_STEVE_MODEL", "assets/models/steve1")
DEFAULT_OPTIMUS = "third_party/optimus1"
DEFAULT_XENON = "third_party/xenon"
FROZEN_TREES = {"cogrow", "fixed", "prompt_only", "chain"}
FROZEN_PROGRAMS = {"code"}
FROZEN_GRAPHS = {"plan4mc_frozen"}
FROZEN_PLANS = {
    "jarvis1_frozen", "optimus1_frozen", "xenon_star_frozen",
    "deps_frozen", "gpt56_goal_only_frozen", "gpt56_direct_frozen", "reflexion_frozen",
}
SCRIPT_KINDS = {"craft", "smelt", "equip", "inspect_chest"}


def counts(info: dict) -> dict[str, int]:
    inventory = {}
    for slot in info["inventory"].values():
        name = str(slot["type"]).removeprefix("minecraft:")
        if name != "none":
            inventory[name] = inventory.get(name, 0) + int(slot["quantity"])
    inventory["logs"] = inventory_count(info, ["*_log", "*_wood", "*_stem", "*_hyphae"])
    inventory["planks"] = inventory_count(info, ["*_planks"])
    return inventory


def _best_pickaxe(inventory: dict) -> str:
    return next((item for item in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe")
                 if inventory.get(item, 0) > 0), "")


def _auto_mining_pickaxe(item: str, inventory: dict) -> str:
    # Preserve the spec's axe/sword for logging, cobwebs, and combat.
    if item in {"logs", "wood", "dirt", "sand", "gravel", "string"} or item.endswith(
        ("_log", "_wood", "_stem", "_hyphae")
    ):
        return ""
    return _best_pickaxe(inventory)


def _make_agent(payload: dict):
    method, task = payload["method"], payload["task"]
    if method in FROZEN_GRAPHS:
        from .offline_agents import GraphAgent
        return GraphAgent(task, payload["artifact"], payload["case"])
    if method in FROZEN_PROGRAMS:
        return CodeAgent(task, payload["code_artifact"], payload["case"])
    if method in FROZEN_PLANS:
        spec = plan_to_spec(task, payload["case"]["max_steps"], payload["frozen_plan"]["steps"])
        spec["curriculum_id"] = f"{task}_{method}"
        return CoGrowAgent(task, spec, payload["case"])
    if method in FROZEN_TREES:
        return CoGrowAgent(task, payload["cogrow_spec"], payload["case"])
    raise ValueError(method)


def run_episode(payload: dict) -> dict:
    started = time.monotonic()
    patch_minestudio_text_sample_dtype()
    case = payload["case"]
    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=True)
    agent = _make_agent(payload)
    episode_index = int(payload["episode_index"])
    env, obs, info, runtime_args = init_worker_episode(
        int(case["world_seed"]), int(case["max_steps"]), payload["jar"], bool(case.get("mixed_pilot")),
        [-4, 4, -2, 3, -4, 4] if case.get("mixed_pilot") else [-2, 2, -2, 2, -2, 2],
        20, 20, case["task_name"],
        int(payload["port_base"]), int(payload["port_pool_size"]),
        int(payload["workers"]), episode_index, benchmark_case=case,
    )
    steps, phase_steps, phase_number = 0, 0, 0
    active: Subgoal | None = None
    phase_key = ""
    script_memory: dict = {}
    auto_equip_done = False
    events: list[dict] = []
    checkpoint = str(payload.get("rl_checkpoint", ""))
    phase_checkpoints = payload.get("phase_checkpoints", {})
    checkpoint_actor_map = payload.get("central_vpt_checkpoint_actor_map", {})
    used_checkpoints = set()
    collect_rl = bool(payload.get("collect_rl", False))
    collect_phases = payload.get("collect_phases")
    reward_mode = payload.get("rl_reward_mode", REWARD_MODE)
    trajectories = PhaseTrajectories(reward_mode) if collect_rl else None
    rl_phase_stats: dict = {}
    reason = "horizon"
    try:
        initial_inventory = counts(info)
        initial_location = {key: info[key] for key in ("position", "yaw", "pitch") if key in info}
        initial_sensors = {key: info.get(key) for key in ("mobs", "visible_world_blocks", "raycast_block")}
        if payload.get("record_initial"):
            Image.fromarray(extract_frame(obs)).save(output / "initial.png")
        while steps < case["max_steps"] and not info["benchmark_success"]:
            rl_transition = None
            inventory = counts(info)
            frame = extract_frame(obs)
            if hasattr(agent, "env_info") and case.get("mixed_pilot"):
                agent.env_info = {key: info[key] for key in
                                  ("mobs", "position", "visible_world_blocks", "raycast_block") if key in info}
            if hasattr(agent, "episode_steps"):
                agent.episode_steps = steps
            step = agent.current(inventory, None if payload.get("structured_only") else frame)
            if step is None:
                reason = getattr(agent, "failure_reason", "") or "no_plan"
                break
            if step != active:
                active = step
                phase_steps = 0
                phase_number += 1
                phase_key = f"{phase_number}_{step.kind}_{step.item}"
                auto_equip_done = False
            have = inventory_count(info, _patterns(step.item))
            scripted = step.kind in SCRIPT_KINDS
            script_state = script_memory.get("minestudio_gui_skills", {}).get(phase_key, {})
            script_in_progress = bool(script_state) and not script_state.get("done")
            if have >= step.count and step.kind != "equip" and not script_in_progress and not info.get("is_gui_open"):
                if isinstance(agent, CoGrowAgent):
                    agent.succeeded(step, inventory)
                else:
                    agent.succeeded(step)
                events.append({"phase": phase_key, "result": "success", "step": steps,
                               "inventory": counts(info), "gui_open": bool(info.get("is_gui_open"))})
                active = None
                continue
            if scripted and not script_in_progress:
                try:
                    missing = missing_materials(step.kind, step.item, max(1, step.count - have), info)
                    error = {"reason": "missing_materials", "missing": missing} if missing else None
                except (FileNotFoundError, ValueError) as exc:
                    error = {"reason": "unsupported_skill", "detail": str(exc)}
                if error:
                    events.append({"phase": phase_key, "result": "failure", "step": steps,
                                   "inventory": inventory, "gui_open": bool(info.get("is_gui_open")), "error": error})
                    agent.failed(step, inventory, frame, error=error)
                    active = None
                    continue
            equip_item = _auto_mining_pickaxe(step.item, inventory) if step.kind == "mine" else ""
            auto_equip = bool(equip_item and not auto_equip_done)
            if auto_equip:
                action, script_memory = skill_action(
                    "equip", {"item": equip_item}, phase_key + "_auto_equip",
                    SimpleNamespace(memory=script_memory, env_info=info),
                )
            elif scripted:
                action, script_memory = skill_action(
                    step.kind, {"item": step.item,
                                "count": max(1, step.count - have) if step.kind != "equip" else step.count},
                    phase_key,
                    SimpleNamespace(memory=script_memory, env_info=info),
                )
            else:
                phase_name = getattr(agent, "active_phase", phase_key)
                phase_stat = rl_phase_stats.setdefault(phase_name, {
                    "attempts": 0, "successes": 0, "steps": 0,
                })
                if phase_steps == 0:
                    phase_stat["attempts"] += 1
                checkpoint = (str(phase_checkpoints[agent.active_phase]) if phase_checkpoints
                              else str(payload.get("rl_checkpoint", "")))
                used_checkpoints.add(checkpoint)
                collect_phase = collect_rl and (collect_phases is None or agent.active_phase in collect_phases)
                conditioned = dict(obs)
                conditioned["condition"] = {
                    "text": step.prompt, "cond_scale": 6.0,
                    "target_count": step.count, "prior_deterministic": False,
                }
                conditioned["action_profile"] = "jarvis_low_level"
                vpt_payload = {
                    "checkpoint": checkpoint, "seed": int(case["config_seed"]),
                    "central_vpt_checkpoint_actor_map": checkpoint_actor_map,
                    "policy_sampling_seed": int(case["config_seed"]) * 1_000_000 + steps,
                    "policy_condition_sampling_seed": int(case["config_seed"]) * 1_000_000 + phase_number,
                }
                action, _state, rl_transition = sample_with_central_vpt(
                    # Retries must reset and overwrite the same recurrent slot.
                    # Using the monotonically increasing execution phase key here
                    # retained one full STEVE state per retry until episode end.
                    vpt_payload, episode_index=episode_index,
                    phase=f"{step.kind}_{step.item}",
                    obs=conditioned, aux=np.zeros(1, dtype=np.float32),
                    reset_state=phase_steps == 0, deterministic=False,
                    collect_vpt_input=collect_phase and payload.get("policy_train_scope") == "full_vpt",
                    predict_value=collect_phase,
                    head_index=(payload["phase_head_indices"][agent.active_phase]
                                if "phase_head_indices" in payload else 0),
                )
                if not collect_phase:
                    rl_transition = None
            env.active_subgoal = (step.kind, step.item, step.count) if not auto_equip else None
            before_steps = steps
            before_recoveries = env.recoveries
            obs, info, _step_result = step_env(env, runtime_args, info, action, bool(case.get("mixed_pilot")))
            if trajectories is not None and rl_transition is not None:
                trajectories.append(
                    agent.active_phase, rl_transition, conditioned["condition"], phase_steps == 0,
                    have, inventory_count(info, _patterns(step.item)),
                )
            steps = env.episode_steps
            if auto_equip:
                auto_state = script_memory["minestudio_gui_skills"][phase_key + "_auto_equip"]
                auto_equip_done = bool(auto_state["done"] and not info.get("is_gui_open"))
                continue
            phase_steps += steps - before_steps
            have = inventory_count(info, _patterns(step.item))
            if not scripted:
                phase_stat["steps"] += steps - before_steps
                phase_stat["successes"] += int(have >= step.count)
            script_done = (script_memory.get("minestudio_gui_skills", {}).get(phase_key, {}).get("done", False)
                           and not info.get("is_gui_open")) if scripted else True
            error = script_memory.get("minestudio_gui_skills", {}).get(phase_key, {}).get("error") if scripted else None
            if (error and error.get("reason") == "station_not_recovered"
                    and have >= step.count and not info.get("is_gui_open")):
                if isinstance(agent, CoGrowAgent):
                    agent.succeeded(step, counts(info))
                else:
                    agent.succeeded(step)
                events.append({"phase": phase_key, "result": "success", "step": steps,
                               "inventory": counts(info), "gui_open": False,
                               "cleanup_error": error})
                active = None
            elif error:
                events.append({"phase": phase_key, "result": "failure", "step": steps,
                               "inventory": counts(info), "gui_open": bool(info.get("is_gui_open")), "error": error})
                agent.failed(step, counts(info), extract_frame(obs), error=error)
                active = None
            elif (have >= step.count and script_done) or (step.kind in {"equip", "inspect_chest"} and script_done):
                if isinstance(agent, CoGrowAgent):
                    agent.succeeded(step, counts(info))
                else:
                    agent.succeeded(step)
                events.append({"phase": phase_key, "result": "success", "step": steps,
                               "inventory": counts(info), "gui_open": bool(info.get("is_gui_open")),
                               "inspection": script_memory.get("minestudio_gui_skills", {}).get(phase_key, {}).get("inspection")})
                active = None
            elif phase_steps >= step.timeout and (not scripted or script_done):
                agent.failed(step, counts(info), extract_frame(obs))
                events.append({"phase": phase_key, "result": "timeout", "step": steps,
                               "inventory": counts(info), "gui_open": bool(info.get("is_gui_open"))})
                active = None
            elif env.recoveries > before_recoveries:
                events.append({"phase": phase_key, "result": "recovery", "step": steps,
                               "inventory": counts(info), "gui_open": bool(info.get("is_gui_open"))})
                active = None
            if (payload.get("stop_after_collect_phase") and not scripted
                    and phase_name in collect_phases and active is None and have >= step.count):
                reason = "bottleneck_success"
                break
        success = bool(info["benchmark_success"])
        if success:
            reason = "success"
        result = {
            "method": payload["method"], "task": payload["task"],
            "execution_mode": ("frozen_graph" if payload["method"] in FROZEN_GRAPHS
                               else "frozen_code" if payload["method"] in FROZEN_PROGRAMS
                               else "frozen_plan" if payload["method"].endswith("_frozen")
                               else "frozen_tree" if payload["method"] in FROZEN_TREES
                               else "unknown"),
            "seed": int(case["world_seed"]), "success": success,
            "steps": steps, "failure_reason": reason, "codex_calls": 0,
            "events": events, "memory": getattr(agent, "memory", {}),
            "final_inventory": counts(info), "final_gui_open": bool(info.get("is_gui_open")),
            "initial_inventory": initial_inventory, "initial_location": initial_location,
            "initial_sensors": initial_sensors,
            "setting_profile": case["setting_profile"],
            "case": case, "wall_seconds": round(time.monotonic() - started, 2),
            "environment_recoveries": env.recoveries,
            "rl_phase_stats": rl_phase_stats,
        }
        if isinstance(agent, CoGrowAgent):
            result.update(spec_id=agent.spec["curriculum_id"], repairs=agent.repair_count,
                          retries=agent.retry_count, route_trace=agent.cursor.route_trace)
            if payload.get("development") and payload.get("save_feedback_frame", True):
                frame_path = output / "final.png"
                Image.fromarray(extract_frame(obs)).save(frame_path)
                result["frame"] = str(frame_path)
        elif isinstance(agent, CodeAgent):
            result.update(code_revision=agent.artifact.get("revision"),
                          code_trace=agent.history, code_decisions=agent.decision_count)
        collected = trajectories.results(episode_index, payload["task"]) if trajectories is not None else None
        if collected is not None:
            result["rl_reward_mode"] = reward_mode
            result["rl_phase_rewards"] = {row["phase"]: row["episode_score"] for row in collected}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if collected is not None:
            result["trajectories"] = collected
        return result
    finally:
        for used_checkpoint in sorted(used_checkpoints):
            clear_central_vpt_episode_state({
                "checkpoint": used_checkpoint,
                "central_vpt_checkpoint_actor_map": checkpoint_actor_map,
            }, episode_index)
        close_worker_env(env)


def actor_args(cli: argparse.Namespace) -> argparse.Namespace:
    actor_count = max(1, int(getattr(cli, "actor_count", 1)))
    return argparse.Namespace(
        rollout_vpt_actor_count=actor_count,
        rollout_vpt_actor_checkpoints=[],
        rollout_vpt_actor_checkpoint_map={},
        rollout_vpt_actor_devices=cli.actor_device,
        rollout_vpt_actor_batch_size=min(8, max(1, (cli.workers + actor_count - 1) // actor_count)),
        rollout_vpt_actor_max_wait_seconds=0.02,
        rollout_vpt_actor_start_timeout_seconds=240,
        policy_backend="steve1", steve1_model_path=cli.steve,
        vpt_model_path=None, vpt_weights_path=None,
        torch_threads=1, mp_start_method="spawn",
    )
