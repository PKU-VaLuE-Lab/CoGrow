"""Paired MineStudio episodes with one shared STEVE-1 inference actor."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1.plans import _patterns
from self_evolution.components.rl.backends.minestudio.gui_skills import missing_materials, skill_action
from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import (
    clear_central_vpt_episode_state,
    close_worker_env,
    init_worker_episode,
    patch_minestudio_text_sample_dtype,
    rollout_executor,
    sample_with_central_vpt,
    write_phase_end_checkpoint,
)
from self_evolution.components.rl.backends.minestudio.runtime.episode import extract_frame, step_env
from self_evolution.components.rl.backends.minestudio.tasks.dynamic_phase import inventory_count

from .code_agent import CodeAgent
from .methods import COUNT_RULE, SKILL_RULES, CodexPlanner, FixedJarvis, Optimus1, Subgoal, XenonStar, _load_graph
from .root import RootAgent, plan_to_spec, revise_spec, single_leaf
from .rl_trajectory import REWARD_MODE, PhaseTrajectories
from .settings import OUTPUT, SPLIT_SEEDS, case_for
from .paths import COGROW_ROOT


DEFAULT_JAR = os.environ.get("COGROW_MINECRAFT_JAR", str(COGROW_ROOT / "assets/minecraft_runtime/engine/build/libs/mcprec-6.13.jar"))
DEFAULT_STEVE = os.environ.get("COGROW_STEVE_MODEL", str(COGROW_ROOT / "assets/models/steve1"))
DEFAULT_OPTIMUS = os.environ.get("COGROW_OPTIMUS_SOURCE", str(COGROW_ROOT / "third_party/optimus1"))
DEFAULT_XENON = os.environ.get("COGROW_XENON_SOURCE", str(COGROW_ROOT / "third_party/xenon"))
FROZEN_TREES = {"root", "fixed", "prompt_only", "chain"}
FROZEN_PROGRAMS = {"code", "react_offline", "voyager_offline"}
FROZEN_GRAPHS = {"plan4mc_frozen", "psn_frozen", "mineevolve_frozen"}
FROZEN_PLANS = {
    "jarvis1_frozen", "optimus1_frozen", "xenon_star_frozen",
    "deps_frozen", "gpt56_goal_only_frozen", "gpt56_direct_frozen", "reflexion_frozen",
    "bar_static_frozen",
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


def _make_agent(payload: dict, planner: CodexPlanner):
    method, task = payload["method"], payload["task"]
    if method == "mineevolve_frozen":
        from .recent_mineevolve import MineEvolveAgent
        return MineEvolveAgent(task, payload["artifact"], payload["case"])
    if method == "psn_frozen":
        from .recent_psn import PSNAgent
        return PSNAgent(task, payload["artifact"], payload["case"])
    if method in FROZEN_GRAPHS | {"react_offline", "voyager_offline", "react_development"}:
        from .offline_agents import GraphAgent, FrozenProgramAgent, LibraryAgent, ReActDevelopmentAgent
        artifact = payload["artifact"]
        if method == "react_development":
            assert payload["development"], "online ReAct is development-only"
            return ReActDevelopmentAgent(task, artifact, payload["case"], planner)
        cls = {"plan4mc_frozen": GraphAgent, "react_offline": FrozenProgramAgent,
               "voyager_offline": LibraryAgent}[method]
        return cls(task, artifact, payload["case"])
    if method in FROZEN_PROGRAMS:
        return CodeAgent(task, payload["code_artifact"], payload["case"])
    if method in FROZEN_PLANS:
        spec = plan_to_spec(task, payload["case"]["max_steps"], payload["frozen_plan"]["steps"])
        spec["curriculum_id"] = f"{task}_{method}"
        return RootAgent(task, spec, payload["case"])
    if method == "jarvis_fixed":
        return FixedJarvis(task, payload.get("initial_plan"))
    if method == "optimus1":
        return Optimus1(task, planner, Path(payload["optimus_source"]), payload["memory"],
                        external_prior=payload["external_prior"])
    if method == "xenon_star":
        return XenonStar(task, planner, Path(payload["xenon_source"]), payload["memory"],
                         external_prior=payload["external_prior"])
    if method in FROZEN_TREES:
        return RootAgent(task, payload["root_spec"], payload["case"])
    raise ValueError(method)


def run_episode(payload: dict) -> dict:
    started = time.monotonic()
    patch_minestudio_text_sample_dtype()
    case = payload["case"]
    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=True)
    offline = payload["method"] in FROZEN_TREES | FROZEN_PLANS | FROZEN_PROGRAMS | FROZEN_GRAPHS
    planner = CodexPlanner(output / "planner", limit=0 if offline else 16, proxy=payload["proxy"])
    agent = _make_agent(payload, planner)
    episode_index = int(payload["episode_index"])
    env, obs, info, runtime_args, _checkpoint = init_worker_episode(
        int(case["world_seed"]), int(case["max_steps"]), payload["jar"], bool(case.get("mixed_pilot")),
        [-4, 4, -2, 3, -4, 4] if case.get("mixed_pilot") else [-2, 2, -2, 2, -2, 2],
        20, 20, case["task_name"], payload.get("world_checkpoint_start"),
        int(payload["port_base"]), int(payload["port_pool_size"]),
        int(payload["workers"]), episode_index, benchmark_case=case,
    )
    steps, phase_steps, phase_number = 0, 0, 0
    start_step = 0
    if payload.get("world_checkpoint_start"):
        state_path = Path(payload["world_checkpoint_start"]).with_suffix(".executor.pkl")
        with state_path.open("rb") as handle:
            state = pickle.load(handle)
        agent.cursor.__dict__.update(state["cursor"])
        for key in ("repairs", "repair_count", "retry_count"):
            setattr(agent, key, state[key])
        for key, value in state["environment"].items():
            if key == "ore_rng_state":
                env.ore_rng.setstate(value)
            else:
                setattr(env, key, value)
        start_step = steps = env.episode_steps
        phase_number = state["phase_number"] - 1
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
    world_start = None
    reason = "horizon"
    try:
        initial_inventory = counts(info)
        initial_location = {key: info[key] for key in ("position", "yaw", "pitch") if key in info}
        initial_sensors = {key: info.get(key) for key in ("mobs", "visible_world_blocks", "raycast_block")}
        if payload.get("record_initial"):
            Image.fromarray(extract_frame(obs)).save(output / "initial.png")
        while steps < case["max_steps"] and not info["benchmark_success"] and not info.get("done"):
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
                if isinstance(agent, RootAgent):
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
                if (collect_phase and payload.get("world_checkpoint_dir")
                        and world_start is None and not payload.get("world_checkpoint_start")):
                    world_start = write_phase_end_checkpoint(
                        payload["world_checkpoint_dir"], env, int(case["world_seed"]),
                        phase_name, steps, info, episode_index)
                    state = {
                        "cursor": {key: deepcopy(value) for key, value in agent.cursor.__dict__.items()
                                   if key not in {"index", "functions", "env"}},
                        "repairs": agent.repairs, "repair_count": agent.repair_count,
                        "retry_count": agent.retry_count, "phase_number": phase_number,
                        "environment": {
                            "episode_steps": env.episode_steps, "recoveries": env.recoveries,
                            "ore_levels": env.ore_levels, "height_steps": env.height_steps,
                            "ore_rng_state": env.ore_rng.getstate(),
                        },
                    }
                    state_path = Path(world_start["checkpoint_path"]).with_suffix(".executor.pkl")
                    with state_path.open("wb") as handle:
                        pickle.dump(state, handle)
                    print(json.dumps({"world_checkpoint_saved": world_start["checkpoint_path"],
                                      "phase": phase_name, "step": steps}), flush=True)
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
                if isinstance(agent, RootAgent):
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
                if isinstance(agent, RootAgent):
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
            elif phase_steps % 1200 == 0 and not scripted and hasattr(agent, "reflect"):
                if agent.reflect(step, counts(info), extract_frame(obs)):
                    active = None
            if (payload.get("stop_after_collect_phase") and not scripted
                    and phase_name in collect_phases and active is None and have >= step.count):
                reason = "bottleneck_success"
                break
        success = bool(info["benchmark_success"])
        if success:
            reason = "success"
        elif planner.exhausted:
            reason = "planner_budget_exhausted"
        elif info.get("done") and steps < case["max_steps"]:
            reason = "environment_terminated" if info.get("terminated") else "environment_truncated"
        result = {
            "method": payload["method"], "task": payload["task"],
            "execution_mode": ("frozen_graph" if payload["method"] in FROZEN_GRAPHS
                               else "frozen_code" if payload["method"] in FROZEN_PROGRAMS
                               else "frozen_plan" if payload["method"].endswith("_frozen")
                               else "frozen_tree" if payload["method"] in FROZEN_TREES
                               else "fixed_plan" if payload["method"] == "jarvis_fixed" else "online"),
            "seed": int(case["world_seed"]), "success": success,
            "steps": steps, "failure_reason": reason, "codex_calls": planner.calls,
            "events": events, "memory": getattr(agent, "memory", {}),
            "final_inventory": counts(info), "final_gui_open": bool(info.get("is_gui_open")),
            "initial_inventory": initial_inventory, "initial_location": initial_location,
            "initial_sensors": initial_sensors,
            "setting_profile": case["setting_profile"],
            "case": case, "wall_seconds": round(time.monotonic() - started, 2),
            "environment_recoveries": env.recoveries,
            "rl_phase_stats": rl_phase_stats,
        }
        if payload.get("world_checkpoint_dir") or payload.get("world_checkpoint_start"):
            result.update(start_step=start_step, rollout_steps=steps - start_step,
                          world_checkpoint_start=payload.get("world_checkpoint_start"),
                          world_checkpoint_saved=world_start)
        if isinstance(agent, RootAgent):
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
        reserve_cuda_memory_worker_gb=2.0,
        policy_backend="steve1", steve1_model_path=cli.steve,
        vpt_model_path=None, vpt_weights_path=None,
        torch_threads=1, mp_start_method="spawn",
    )


def goal_only_initial_plan(task: str, output: Path, proxy: str) -> list[dict]:
    path = output / "epr_initial" / f"{task}.json"
    if path.is_file():
        return json.loads(path.read_text())
    planner = CodexPlanner(output / "epr_initial" / task / "planner", limit=1, proxy=proxy)
    result = planner.ask(
        f"Minecraft goal: obtain 1 {task}. Starting inventory is empty. "
        "No dependency graph, human example plan, or recipe list is provided. "
        "Produce one short executable decomposition using mine, craft, smelt, or equip. "
        "STEVE-1 runs mine leaves; shared GUI tools run craft/smelt/equip leaves. "
        + SKILL_RULES + COUNT_RULE +
        'Return {"steps":[{"kind":"mine|craft|smelt|equip","item":"name",'
        '"count":1,"prompt":"short STEVE instruction","timeout":1800},...]}.')
    plan = result["steps"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def develop_root(cli: argparse.Namespace, output: Path, seeds: tuple, executor: Any) -> None:
    """One initial design and five feedback revisions over eight reusable development worlds."""
    directory = output / "root" / cli.task
    directory.mkdir(parents=True, exist_ok=True)
    horizon = case_for(cli.task, seeds[0])["max_steps"]
    planner = CodexPlanner(directory / "revisions", limit=6, proxy=cli.proxy)
    prior = "" if cli.epr else str(_load_graph(Path(cli.optimus_source), "graph.py").compile(cli.task))
    initial = directory / "initial_spec.json"
    if initial.is_file():
        spec = json.loads(initial.read_text())
    else:
        seed_spec = single_leaf(cli.task, horizon)
        (directory / "single_leaf_spec.json").write_text(json.dumps(seed_spec, indent=2) + "\n")
        spec = revise_spec(cli.task, seed_spec, [], planner, horizon=horizon, prior=prior)
        initial.write_text(json.dumps(spec, indent=2) + "\n")
    planner.calls = 1
    feedback = []
    for round_index in range(5):
        batch = [seeds[(round_index * 4 + offset) % len(seeds)] for offset in range(min(4, len(seeds)))]
        futures = []
        for index, seed in enumerate(batch):
            episode_dir = directory / f"development_round_{round_index + 1:02d}" / str(seed)
            result_path = episode_dir / "result.json"
            payload = {
                "method": "root", "task": cli.task, "case": case_for(cli.task, seed),
                "episode_index": index, "output": str(episode_dir), "jar": cli.jar,
                "proxy": cli.proxy, "root_spec": spec, "development": True,
                "port_base": cli.port_base, "port_pool_size": cli.workers * 3, "workers": cli.workers,
            }
            futures.append(json.loads(result_path.read_text()) if result_path.is_file()
                           else executor.submit(run_episode, payload))
        rows = [entry if isinstance(entry, dict) else entry.result() for entry in futures]
        for result in rows:
            feedback.append({key: result[key] for key in
                             ("seed", "spec_id", "success", "steps", "events", "final_inventory", "failure_reason")})
            print(json.dumps({"round": round_index + 1, **{key: result[key] for key in
                              ("task", "seed", "success", "steps", "failure_reason")}}), flush=True)
        snapshot = directory / f"spec_revision_{round_index + 1}.json"
        if snapshot.is_file():
            spec = json.loads(snapshot.read_text())
        else:
            example = next((row for row in rows if not row["success"]), rows[0])
            with Image.open(example["frame"]) as img:
                frame = np.asarray(img.convert("RGB"))
            spec = revise_spec(cli.task, spec, feedback, planner, horizon=horizon, prior=prior, frame=frame)
            snapshot.write_text(json.dumps(spec, indent=2) + "\n")
        planner.calls = round_index + 2
    (directory / "development_spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    (directory / "development_summary.json").write_text(json.dumps({
        "codex_calls": planner.calls, "episodes": len(feedback), "unique_seeds": sorted(set(seeds)),
        "external_prior": not cli.epr, "max_steps": horizon,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--method", choices=("jarvis_fixed", "optimus1", "xenon_star", "root",
                                             "optimus1_frozen", "xenon_star_frozen"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--split", choices=tuple(SPLIT_SEEDS), default="test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--optimus-source", default=DEFAULT_OPTIMUS)
    parser.add_argument("--xenon-source", default=DEFAULT_XENON)
    parser.add_argument("--proxy", default="http://127.0.0.1:17891")
    parser.add_argument("--port-base", type=int, default=34000)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--epr", action="store_true")
    parser.add_argument("--root-spec", default="")
    parser.add_argument("--initial-plan", default="")
    parser.add_argument("--frozen-plan", default="")
    parser.add_argument("--memory", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--diagnostic-max-steps", type=int, default=0)
    cli = parser.parse_args()
    frozen_plan = None
    if cli.method.endswith("_frozen"):
        if not cli.frozen_plan or cli.split == "development":
            parser.error("Frozen evaluation requires --frozen-plan and a validation/test split.")
        frozen_plan = json.loads(Path(cli.frozen_plan).read_text())
        if (frozen_plan["task"], frozen_plan["method"], frozen_plan["track"]) != (
                cli.task, cli.method, "epr" if cli.epr else "prior"):
            parser.error("Frozen plan task/method/track does not match this evaluation.")
    elif cli.frozen_plan:
        parser.error("--frozen-plan requires an explicitly named *_frozen method.")
    assert 1 <= cli.workers <= 32
    seeds = cli.seeds or SPLIT_SEEDS[cli.split]
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = str(cli.workers)
    os.environ.setdefault("MINESTUDIO_MAX_MEM", "4G")
    output = Path(cli.output) / ("epr" if cli.epr else "prior")
    memory_path = Path(cli.memory) if cli.memory else output / cli.method / cli.task / "development_memory.json"
    memory: dict = json.loads(memory_path.read_text()) if cli.split != "development" and memory_path.is_file() else {}
    initial_plan = json.loads(Path(cli.initial_plan).read_text()) if cli.initial_plan else None
    if cli.epr and cli.method == "jarvis_fixed" and initial_plan is None:
        initial_plan = goal_only_initial_plan(cli.task, output, cli.proxy)
    default_spec = (plan_to_spec(cli.task, case_for(cli.task, seeds[0])["max_steps"], initial_plan)
                    if cli.epr and initial_plan is not None
                    else single_leaf(cli.task, case_for(cli.task, seeds[0])["max_steps"]))
    saved_spec = output / "root" / cli.task / "development_spec.json"
    root_spec = (json.loads(Path(cli.root_spec).read_text()) if cli.root_spec else
                 json.loads(saved_spec.read_text()) if cli.split != "development" and saved_spec.is_file()
                 else default_spec)
    with rollout_executor(actor_args(cli), cli.workers) as executor:
        if cli.split == "development" and cli.method == "root":
            develop_root(cli, output, seeds, executor)
            return
        futures = []
        for index, seed in enumerate(seeds):
            case = case_for(cli.task, seed)
            if cli.diagnostic_max_steps:
                case["max_steps"] = cli.diagnostic_max_steps
            payload = {
                "method": cli.method, "task": cli.task, "case": case,
                "episode_index": index,
                "output": str(output / cli.method / cli.task / cli.tag / str(seed)),
                "jar": cli.jar, "optimus_source": cli.optimus_source,
                "xenon_source": cli.xenon_source, "proxy": cli.proxy,
                "external_prior": not cli.epr, "memory": memory.copy(), "root_spec": root_spec,
                "initial_plan": initial_plan,
                "frozen_plan": frozen_plan,
                "port_base": cli.port_base, "port_pool_size": cli.workers * 3,
                "workers": cli.workers,
            }
            result_path = Path(payload["output"]) / "result.json"
            future = (json.loads(result_path.read_text()) if result_path.is_file()
                      else executor.submit(run_episode, payload))
            if cli.split == "development" and cli.method in {"optimus1", "xenon_star"}:
                result = future if isinstance(future, dict) else future.result()
                memory = result["memory"]
                print(json.dumps({key: result[key] for key in
                                  ("method", "task", "seed", "success", "steps", "failure_reason", "codex_calls")}))
            else:
                if not isinstance(future, dict):
                    futures.append(future)
        for future in futures:
            result = future.result()
            print(json.dumps({key: result[key] for key in
                              ("method", "task", "seed", "success", "steps", "failure_reason", "codex_calls")}))
    if cli.split == "development" and cli.method in {"optimus1", "xenon_star"}:
        path = output / cli.method / cli.task / "development_memory.json"
        path.write_text(json.dumps(memory, indent=2) + "\n")


if __name__ == "__main__":
    main()
