#!/usr/bin/env python3
"""Task-file-driven evaluator for single- and multi-phase RL policies."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from self_evolution.components.rl.runtime.arguments import (
    boolean_argument,
)
from self_evolution.components.rl.tracking import (
    add_tracking_arguments,
    initialize_tracking,
    settings_from_args,
)
from self_evolution.core.root_evaluation import read_seed_list

from ..model.policy_backend import POLICY_BACKENDS
from ..model.policy_backend import observation_action_profile, observation_policy_condition
from ..benchmarks import (
    benchmark_config,
    inherited_benchmark_case,
    merge_benchmark_info,
    select_benchmark_case,
    summarize_benchmark_results,
)
from ..rollout.episode_runtime import (
    apply_checkpoint_vpt_state,
    attach_phase_end_vpt_state,
    central_vpt_enabled,
    clear_central_vpt_episode_state,
    clear_episode_timeout,
    close_worker_env,
    configure_rollout_cuda,
    cached_vpt,
    init_worker_episode,
    resolve_rollout_device,
    write_phase_end_checkpoint,
    sample_with_central_vpt,
    sample_with_policy,
    stagger_worker_start,
    arm_episode_timeout,
    patch_minestudio_text_sample_dtype,
    rollout_executor,
)
from ....checkpoint_pool import (
    make_start_state_entry,
    normalize_start_state_entry,
    start_state_checkpoint,
    start_state_pool_index,
    start_state_vpt_path,
)
from ..tasks.dynamic_phase import (
    curriculum_runtime_config,
    curriculum_success,
    dynamic_aux_features,
    dynamic_phase_reward,
    dynamic_task_plan,
    phase_state as build_phase_state,
    phase_policy_observation,
    phase_timeout,
    inventory_count,
)
from ..runtime.episode import extract_frame, limit_torch_cpu_threads, step_env
from ..runtime.core import merge_environment_info
from ..vpt_state import load_vpt_recurrent_state
from .artifacts import (
    capture_video_frame as _capture_eval_video_frame,
    episode_dir as _episode_artifact_dir,
    finalize as _finalize_episode_artifacts,
    finish_video as _finish_episode_video,
    info_snapshot as _info_snapshot,
    start_video as _start_episode_video,
    write_json as _write_json,
)


JARVIS_RELEASE_POST_SAMPLE_PROFILE = "jarvis_release_post_sample"


class SpecExecutionError(RuntimeError):
    """A failed spec wave, with consumed environment steps for budget accounting."""

    def __init__(self, message: str, steps: int):
        super().__init__(message, steps)
        self.steps = int(steps)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_start_checkpoint_pool(value: str) -> List[Dict[str, Any]]:
    data = _read_json(Path(value))
    indexed = start_state_pool_index(data)
    entries: List[Dict[str, Any]] = []
    for entry in indexed.values():
        normalized = normalize_start_state_entry(entry)
        normalized["world_checkpoint"] = str(
            Path(start_state_checkpoint(entry)).resolve()
        )
        state_path = start_state_vpt_path(normalized)
        normalized["state"]["vpt"]["path"] = (
            str(Path(state_path).resolve()) if state_path else ""
        )
        entries.append(normalized)
    return entries


def _sample_vpt_action(
    payload: Mapping[str, Any],
    *,
    checkpoint: str,
    episode_index: int,
    phase: str,
    obs: Any,
    aux: Any,
    vpt_policy: Any,
    state_in: Any,
    initial_state_path: str = "",
    local_steps: int = 0,
    phase_index: int = 0,
    phase_attempt: int = 1,
) -> tuple[Dict[str, int], Any, Dict[str, Any]]:
    deterministic = bool(payload["deterministic"])
    task_index = int(dict(payload.get("benchmark_case") or {}).get("task_index", 0))
    head_index = int(dict(payload.get("phase_head_indices") or {}).get(phase, task_index))
    collect_vpt_input = bool(
        payload.get(
            "collect_vpt_input",
            bool(payload.get("collect_trajectory_phase")),
        )
    )
    sampling_seed = condition_sampling_seed = None
    if bool(payload.get("paired_evaluation", False)):
        sampling_seed, condition_sampling_seed = _paired_sampling_seeds(
            int(payload["seed"]), local_steps, phase_index, phase_attempt,
        )
    if central_vpt_enabled(payload):
        step_payload = dict(payload)
        step_payload["checkpoint"] = checkpoint
        step_payload["start_vpt_state_path"] = str(initial_state_path or "")
        if sampling_seed is not None:
            step_payload["policy_sampling_seed"] = sampling_seed
            step_payload["policy_condition_sampling_seed"] = condition_sampling_seed
        action, state_present, transition = sample_with_central_vpt(
            step_payload,
            episode_index=episode_index,
            phase=phase,
            obs=obs,
            aux=aux,
            reset_state=not bool(state_in),
            deterministic=deterministic,
            collect_vpt_input=collect_vpt_input,
            predict_value=bool(payload["predict_value"]),
            task_index=task_index,
            head_index=head_index,
        )
        return action, bool(state_present), transition

    if checkpoint:
        apply_checkpoint_vpt_state(vpt_policy, checkpoint)
    action, state_out, transition = sample_with_policy(
        vpt_policy,
        obs,
        aux,
        state_in,
        deterministic=deterministic,
        collect_vpt_input=collect_vpt_input,
        predict_value=bool(payload["predict_value"]),
        task_index=task_index,
        head_index=head_index,
        policy_sampling_seed=sampling_seed,
        policy_condition_sampling_seed=condition_sampling_seed,
    )
    return action, state_out, transition


def _paired_sampling_seeds(case_seed: int, step: int, phase_index: int, phase_attempt: int) -> tuple[int, int]:
    base = int(case_seed) * 1_000_000
    return base + int(step), base + 500_000 + int(phase_index) * 1000 + int(phase_attempt)


def _budget_milestone(
    info: Mapping[str, Any], *, budget: int, observed_step: int, phase: str,
    root_success: bool, episode_ended: bool, target_item: str, collection_items: Sequence[str],
) -> Dict[str, Any]:
    return {
        "budget_steps": int(budget), "observed_step": int(observed_step),
        "root_success": bool(root_success), "episode_ended": bool(episode_ended),
        "target_inventory_count": inventory_count(info, [target_item]),
        "collection_inventory_count": inventory_count(info, collection_items),
        "phase": str(phase),
    }


def _finish_budget_milestones(
    milestones: List[Dict[str, Any]], budgets: Sequence[int], info: Mapping[str, Any],
    *, step: int, phase: str, success: bool, target_item: str, collection_items: Sequence[str],
) -> None:
    for milestone in milestones:
        if milestone["observed_step"] == step:
            milestone["episode_ended"] = True
            milestone["root_success"] = bool(success)
    for budget in budgets:
        if budget > step:
            milestones.append(_budget_milestone(
                info, budget=budget, observed_step=step, phase=phase,
                root_success=success, episode_ended=True,
                target_item=target_item, collection_items=collection_items,
            ))


def _step_release_post_sample(
    env: Any, args: Any, info: Dict[str, Any], action: Mapping[str, Any], request_voxels: bool,
) -> tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Apply the released STEVE mask after joint-action decoding, not before sampling."""
    convert_action = env.sim.agent_action_to_env_action

    def masked_action(sampled: Dict[str, Any]) -> Dict[str, Any]:
        converted = convert_action(sampled)
        for slot in range(1, 10):
            converted[f"hotbar.{slot}"] = np.zeros_like(converted[f"hotbar.{slot}"])
        converted["inventory"] = np.full_like(converted["inventory"], int(info["is_gui_open"]))
        return converted

    # Inventory is exclusive in VPT's joint encoding. Re-encoding this mask
    # would erase simultaneous attack/camera when closing a GUI.
    env.sim.agent_action_to_env_action = masked_action
    try:
        return step_env(env, args, info, action, request_voxels)
    finally:
        env.sim.agent_action_to_env_action = convert_action


def _initialize_paired_case(
    env: Any, info: Mapping[str, Any], runtime_args: Any, case: Mapping[str, Any],
) -> tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Use the same released spawn and neutral camera pose in both model arms."""
    from ..benchmarks.jarvis1.environment import episode_commands

    x, y, z = case["spawn_position"]
    sim = env.sim
    for command in [*episode_commands(case), f"/tp @a {x} {y} {z} 0 0"]:
        raw_obs, _reward, _done, raw_info = sim.env.execute_cmd(command)
    for _ in range(2):
        raw_obs, _reward, _done, raw_info = sim.env.step(sim.env.action_space.no_op())
    obs, env_info = sim._wrap_obs_info(raw_obs, raw_info)
    obs, env_info = env.reset_case(case, obs, env_info)
    info = merge_environment_info(dict(info), env_info, runtime_args, allow_voxel_update=True)
    info = merge_benchmark_info(info, env_info)
    initial = {
        "world_seed": int(case["world_seed"]),
        "spawn_position": list(case["spawn_position"]),
        **_info_snapshot(info),
    }
    return obs, info, initial


def _eval_phase_episode(payload: Mapping[str, Any]) -> Dict[str, Any]:
    task_name = str(payload["task_name"])
    phases = tuple(str(phase) for phase in payload["phases"])
    seed = int(payload["seed"])
    episode_index = int(payload["episode_index"])
    max_steps = int(payload["max_steps"])
    request_voxels = bool(payload["request_voxels"])
    phase_signal_request_interval = int(
        payload["phase_signal_request_interval"]
    )
    phase_switch_source = str(payload["phase_switch_source"])
    phase_value_threshold = float(payload["phase_value_threshold"])
    phase_value_consecutive_steps = int(
        payload["phase_value_consecutive_steps"]
    )
    phase_value_min_steps = int(payload["phase_value_min_steps"])
    rl_subgoal_retry_steps = int(payload.get("rl_subgoal_retry_steps", 0))
    retry_rl_phase_until_episode_end = bool(
        payload.get("retry_rl_phase_until_episode_end", False)
    )
    retry_script_phase_until_episode_end = bool(
        payload.get("retry_script_phase_until_episode_end", False)
    )
    runtime_config = payload["phase_runtime_config"]
    tree_spec = payload["self_evolution_tree_spec"]
    tree_cursor = None
    tree_memory: Dict[str, Any] = {}
    if isinstance(tree_spec, Mapping):
        from self_evolution.components.spec_modes.tree.runtime import TreeCursor

        tree_cursor = TreeCursor(tree_spec)
    requires_vpt_policy = tree_cursor is None or any(
        str(tree_cursor.executor(phase).get("type")) != "script"
        for phase in phases
    )
    dynamic_tree_execution = tree_cursor is not None and not str(
        payload["diagnostic_phase"]
    )
    checkpoint_map = {str(key): str(value) for key, value in dict(payload["phase_checkpoint_map"]).items()}
    diagnostic_phase = str(payload["diagnostic_phase"])
    start_entry = normalize_start_state_entry(payload["start_state_entry"])
    start_checkpoint = start_state_checkpoint(start_entry)
    start_vpt_state_path = start_state_vpt_path(start_entry)
    policy_label = str(payload["policy_label"])
    env = None
    vpt_policy = None
    vpt_states: Dict[str, Any] = {phase: None for phase in phases}
    pending_vpt_states: Dict[str, Any] = {}
    pending_vpt_state_paths: Dict[str, str] = (
        {phases[0]: start_vpt_state_path} if start_vpt_state_path else {}
    )
    phase_state: Optional[Mapping[str, Any]] = None
    phase_counts: Counter[str] = Counter()
    phase_rewards: Counter[str] = Counter()
    phase_attempts: Counter[str] = Counter(
        {phase: 0 for phase in phases}
    )
    phase_attempt_successes: Counter[str] = Counter(
        {phase: 0 for phase in phases}
    )
    phase_attempt_failures: Counter[str] = Counter(
        {phase: 0 for phase in phases}
    )
    phase_resets: Counter[str] = Counter()
    phase_value_switches: Counter[str] = Counter()
    phase_end_checkpoints: Dict[str, Dict[str, Any]] = {}
    tree_route_checkpoints: List[Dict[str, Any]] = []
    action_rows: List[Dict[str, Any]] = []
    raw_action_rows: List[Dict[str, Any]] = []
    active_phase: Optional[str] = None
    phase_execution_order: List[str] = []
    active_phase_succeeded = False
    phase_index = 0
    phase_step = 0
    phase_value_streak = 0
    local_steps = 0
    voxel_request_count = 0
    failure_reason: Optional[str] = None
    first_failed_phase = ""
    diagnostic_success = False
    root_entry_info = None
    root_observation_path = ""
    collect_trajectory_phase = str(payload.get("collect_trajectory_phase") or "")
    trajectory_rows: Dict[str, List[Dict[str, Any]]] = {}
    trajectory_conditions: Dict[str, Optional[Dict[str, Any]]] = {}
    trajectory_condition_segments: Dict[str, List[Dict[str, Any]]] = {}
    active_policy_conditions: Dict[str, Dict[str, Any]] = {}
    trajectory_action_profiles: Dict[str, str] = {}
    trajectory_resets: Dict[str, List[int]] = {}
    trajectory_initial_states: Dict[str, str] = {}
    active_initial_vpt_state_path = ""
    episode_dir = _episode_artifact_dir(payload, task_name, seed, episode_index)
    video = _start_episode_video(payload, episode_dir)
    timeout_handler = arm_episode_timeout(max_steps)
    paired_initial_state = None
    milestone_budgets = (
        tuple(budget for budget in (3000, 6000, 12000) if budget <= max_steps)
        if bool(payload.get("paired_evaluation", False)) else ()
    )
    horizon_milestones: List[Dict[str, Any]] = []
    first_collection_item_step = None
    collection_items = list(runtime_config.get("wood_acquisition", {}).get("success_condition", {}).get("items", []))
    target_item = str(dict(payload.get("benchmark_case") or {}).get("target_item") or "")

    def final_success(current_info: Mapping[str, Any]) -> bool:
        if diagnostic_phase:
            return bool(diagnostic_success)
        return bool(curriculum_success(current_info, runtime_config))

    def tree_context(current_obs: Any, current_info: Mapping[str, Any], current_state: Any = None) -> Any:
        from self_evolution.components.spec_modes.tree.runtime import SelectorContext

        benchmark_case = current_info.get("benchmark_case")
        benchmark_case = benchmark_case if isinstance(benchmark_case, Mapping) else {}
        selected_task = str(benchmark_case["task_name"]) if benchmark_case else str(payload["task_name"])
        state = {**dict(phase_state or {}), "phase_step": phase_step}
        if current_state is not None:
            state["policy_recurrent_state"] = current_state
        return SelectorContext(
            task_name=selected_task,
            obs=current_obs,
            env_info=current_info,
            state=state,
            memory=tree_memory,
        )

    try:
        stagger_worker_start(
            float(payload["worker_start_stagger_seconds"]),
            episode_index,
            once=bool(payload.get("persistent_env_lanes", False)),
        )
        central_vpt = central_vpt_enabled(payload)
        if not central_vpt and requires_vpt_policy:
            device = resolve_rollout_device(
                str(payload["rollout_device"]),
                episode_index,
            )
            configure_rollout_cuda(device)
            vpt_policy = cached_vpt(
                device,
                payload["vpt_model_path"],
                payload["vpt_weights_path"],
                str(payload["policy_backend"]),
                payload["steve1_model_path"],
            )
        env, obs, info, runtime_args, _checkpoint_data = init_worker_episode(
            seed,
            max_steps,
            payload["simulator_jar"],
            request_voxels,
            payload["voxel_range"],
            int(payload["voxel_feature_interval"]),
            int(payload["voxel_feature_cache_ttl"]),
            diagnostic_phase or "phase_policy",
            start_checkpoint or None,
            int(payload["malmo_port_base"]),
            int(payload["malmo_port_pool_size"]),
            int(payload["malmo_port_stride"]),
            episode_index,
            payload["benchmark_case"],
            persistent_lane=bool(payload.get("persistent_env_lanes", False)),
        )
        if bool(payload.get("paired_evaluation", False)):
            obs, info, paired_initial_state = _initialize_paired_case(
                env, info, runtime_args, payload["benchmark_case"],
            )
        if payload.get("adaptive_codex_evidence"):
            root_entry_info = _info_snapshot(info)
            if video is not None and episode_dir is not None:
                from PIL import Image

                frame = extract_frame(obs)
                if frame is not None:
                    image_path = episode_dir / "root_observation.png"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frame).save(image_path)
                    root_observation_path = str(image_path)
        if dynamic_tree_execution:
            initial_phase = tree_cursor.current_phase(tree_context(obs, info))
            phase_index = phases.index(initial_phase)
        if milestone_budgets and inventory_count(info, collection_items) > 0:
            first_collection_item_step = 0
        _capture_eval_video_frame(video, obs, 0, phase=phases[phase_index], force=True)
        while local_steps < max_steps:
            if final_success(info):
                break
            prev_info = dict(info)
            if dynamic_tree_execution:
                routed_phase = tree_cursor.current_phase(
                    tree_context(obs, info, vpt_states.get(active_phase or "")),
                    observation_update=True,
                )
                if routed_phase is None:
                    break
                phase = str(routed_phase)
                phase_index = phases.index(phase)
            else:
                phase = phases[int(phase_index)]
            if phase != active_phase:
                rerouted = dynamic_tree_execution and active_phase is not None and not active_phase_succeeded
                if active_phase is not None and not active_phase_succeeded and not rerouted:
                    phase_attempt_failures[active_phase] += 1
                if rerouted and active_phase in vpt_states:
                    route_entry: Dict[str, Any] = {
                        "source_phase": str(active_phase),
                        "target_phase": str(phase),
                        "episode_index": int(episode_index),
                        "seed": int(seed),
                        "global_step": int(local_steps),
                        "benchmark_case": dict(info.get("benchmark_case") or {}),
                        "route": dict(tree_cursor.route_trace[-1]) if tree_cursor.route_trace else {},
                    }
                    if bool(payload["save_phase_checkpoints"]) and episode_dir is not None:
                        boundary_dir = episode_dir / "tree_routes" / f"step_{int(local_steps):06d}_{phase}"
                        source_checkpoint = checkpoint_map.get(str(active_phase), "")
                        saved_route = write_phase_end_checkpoint(
                            str(boundary_dir),
                            env,
                            seed,
                            str(phase),
                            local_steps,
                            info,
                            len(tree_route_checkpoints),
                        )
                        if active_phase_uses_vpt:
                            saved_route = attach_phase_end_vpt_state(
                                saved_route,
                                payload=dict(payload, checkpoint=source_checkpoint),
                                episode_index=episode_index,
                                phase=str(active_phase),
                                state=vpt_states.get(active_phase),
                            )
                        else:
                            saved_route["vpt_state_path"] = ""
                        route_entry.update(saved_route)
                        route_entry["start_state_entry"] = make_start_state_entry(
                            str(saved_route["checkpoint_path"]),
                            vpt_state_path=str(saved_route["vpt_state_path"]),
                            metadata={
                                "kind": "xor_route",
                                "source_phase": str(active_phase),
                                "target_phase": str(phase),
                                "seed": int(seed),
                                "episode_index": int(episode_index),
                                "global_step": int(local_steps),
                                "benchmark_case": dict(info.get("benchmark_case") or {}),
                                "selector_context": {
                                    "task_name": tree_context(
                                        obs,
                                        info,
                                    ).task_name,
                                    "memory": dict(tree_memory),
                                },
                                "route": dict(route_entry["route"]),
                            },
                        )
                    tree_route_checkpoints.append(route_entry)
                active_phase = phase
                phase_execution_order.append(phase)
                active_phase_succeeded = False
                phase_attempts[phase] += 1
                phase_state = None
                phase_step = 0
                phase_value_streak = 0
                active_initial_vpt_state_path = str(pending_vpt_state_paths.pop(phase, "") or "")
                if phase in pending_vpt_states:
                    vpt_states[phase] = pending_vpt_states.pop(phase)
                elif (
                    active_initial_vpt_state_path
                    and not central_vpt
                    and vpt_policy is not None
                ):
                    vpt_states[phase] = load_vpt_recurrent_state(
                        active_initial_vpt_state_path,
                        device=str(vpt_policy.device),
                    )
                else:
                    vpt_states[phase] = None
            if phase_state is None or int(phase_state.get("phase_step", -1)) != int(phase_step):
                phase_state = build_phase_state(phase, info, phase_state, phase_step, runtime_config)
            aux = dynamic_aux_features(
                info,
                str(phase_state["phase"]),
                phase_state,
                runtime_config,
            )
            checkpoint = checkpoint_map.get(phase, "")
            if tree_cursor is not None and tree_cursor.executor(phase).get("type") == "script":
                action, updated_memory = tree_cursor.script_action(
                    phase,
                    tree_context(obs, info, vpt_states.get(phase)),
                )
                tree_memory.clear()
                tree_memory.update(updated_memory)
                next_state = vpt_states.get(phase)
                value_prediction = None
            else:
                policy_obs = phase_policy_observation(obs, phase, runtime_config)
                if not central_vpt and vpt_states.get(phase) is not None and phase in active_policy_conditions:
                    policy_obs = dict(policy_obs, condition=active_policy_conditions[phase])
                if collect_trajectory_phase == "*" or phase == collect_trajectory_phase:
                    if vpt_states.get(phase) is None:
                        trajectory_resets.setdefault(phase, []).append(len(trajectory_rows.get(phase, [])))
                    if active_initial_vpt_state_path:
                        trajectory_initial_states[phase] = active_initial_vpt_state_path
                with torch.inference_mode():
                    action, next_state, transition = _sample_vpt_action(
                        payload,
                        checkpoint=checkpoint,
                        episode_index=episode_index,
                        phase=phase,
                        obs=policy_obs,
                        aux=aux,
                        vpt_policy=vpt_policy,
                        state_in=vpt_states.get(phase),
                        initial_state_path=active_initial_vpt_state_path,
                        local_steps=local_steps,
                        phase_index=phase_index,
                        phase_attempt=phase_attempts[phase],
                    )
                value = transition.get("value_prediction")
                value_prediction = None if value is None else float(np.asarray(value).reshape(-1)[0])
                sampled_condition = transition.pop("policy_condition", None)
                if sampled_condition is not None:
                    active_policy_conditions[phase] = sampled_condition
                if collect_trajectory_phase == "*" or phase == collect_trajectory_phase:
                    trajectory_conditions[phase] = observation_policy_condition(policy_obs)
                    if sampled_condition is not None:
                        trajectory_condition_segments.setdefault(phase, []).append({
                            "start": len(trajectory_rows.get(phase, [])),
                            "policy_condition": sampled_condition,
                        })
                    trajectory_action_profiles[phase] = observation_action_profile(policy_obs)
            active_initial_vpt_state_path = ""
            vpt_states[phase] = next_state
            step_request_voxels = bool(request_voxels)
            if (
                phase_switch_source == "environment"
                and not step_request_voxels
                and phase_signal_request_interval > 0
                and phase_step % phase_signal_request_interval == 0
            ):
                step_request_voxels = True
            if step_request_voxels:
                voxel_request_count += 1
            raw_action = {
                "buttons": int(action["buttons"]),
                "camera": int(action["camera"]),
            }
            raw_action_rows.append(
                {
                    "step": int(local_steps),
                    "task_name": task_name,
                    "phase": phase,
                    "phase_index": int(phase_index),
                    "phase_step": int(phase_step),
                    "checkpoint": checkpoint,
                    "raw_action": raw_action,
                    "request_voxels": bool(step_request_voxels),
                    "env_before": _info_snapshot(prev_info),
                }
            )
            step_function = (
                _step_release_post_sample
                if runtime_config[phase].get("action_profile") == JARVIS_RELEASE_POST_SAMPLE_PROFILE
                else step_env
            )
            obs, info, step_result = step_function(
                env,
                runtime_args,
                info,
                action,
                step_request_voxels,
            )
            local_steps += 1
            phase_step += 1
            if milestone_budgets:
                if first_collection_item_step is None and inventory_count(info, collection_items) > 0:
                    first_collection_item_step = int(local_steps)
                if local_steps in milestone_budgets:
                    horizon_milestones.append(_budget_milestone(
                        info, budget=local_steps, observed_step=local_steps, phase=phase,
                        root_success=final_success(info), episode_ended=False,
                        target_item=target_item, collection_items=collection_items,
                    ))
            if phase_state is None or int(phase_state.get("phase_step", -1)) != int(phase_step):
                phase_state = build_phase_state(phase, info, phase_state, phase_step, runtime_config)
            reward_info = dynamic_phase_reward(phase, prev_info, info, phase_state, action, runtime_config)
            script_phase = (
                tree_cursor is not None
                and tree_cursor.executor(phase).get("type") == "script"
            )
            if script_phase:
                script_complete = tree_cursor.script_complete(
                    phase,
                    tree_context(obs, info, vpt_states.get(phase)),
                )
                phase_succeeded = bool(reward_info.success) and script_complete
                phase_done = phase_succeeded or (
                    bool(reward_info.done) and not bool(reward_info.success)
                ) or phase_step >= phase_timeout(phase, runtime_config)
            elif phase_switch_source == "value":
                if phase_step >= phase_value_min_steps and value_prediction >= phase_value_threshold:
                    phase_value_streak += 1
                else:
                    phase_value_streak = 0
                phase_succeeded = phase_value_streak >= phase_value_consecutive_steps
                phase_done = phase_succeeded or phase_step >= phase_timeout(phase, runtime_config)
            else:
                phase_value_streak = 0
                phase_succeeded = bool(reward_info.success)
                phase_done = bool(reward_info.done)
            effective_reward = float(reward_info.reward)
            if script_phase and reward_info.success and not phase_succeeded:
                effective_reward = 0.0
            if (
                (collect_trajectory_phase == "*" or phase == collect_trajectory_phase)
                and not script_phase
            ):
                trajectory_rows.setdefault(phase, []).append(
                    {**transition, "reward": np.asarray(effective_reward, dtype=np.float32)}
                )
            phase_counts[phase] += 1
            phase_rewards[phase] += effective_reward
            score_so_far = float(sum(phase_rewards.values()))
            action_rows.append(
                {
                    "step": int(local_steps),
                    "task_name": task_name,
                    "phase": phase,
                    "phase_index": int(phase_index),
                    "phase_step": int(phase_step),
                    "checkpoint": checkpoint,
                    "action": raw_action,
                    "reward": effective_reward,
                    "reward_done": bool(reward_info.done),
                    "reward_success": bool(reward_info.success),
                    "reward_failure_reason": reward_info.failure_reason,
                    "phase_switch_source": phase_switch_source,
                    "phase_switch_success": bool(phase_succeeded),
                    "environment_phase_success": bool(reward_info.success),
                    "value_prediction": value_prediction,
                    "phase_value_threshold": phase_value_threshold if phase_switch_source == "value" else None,
                    "phase_value_streak": int(phase_value_streak),
                    "request_voxels": bool(step_request_voxels),
                    "terminated": bool(step_result.get("terminated")),
                    "truncated": bool(step_result.get("truncated")),
                    "env_after": _info_snapshot(info),
                }
            )
            _capture_eval_video_frame(
                video,
                obs,
                local_steps,
                phase=phase,
                reward=effective_reward,
                score=score_so_far,
            )
            if phase_succeeded:
                if not active_phase_succeeded:
                    phase_attempt_successes[phase] += 1
                    active_phase_succeeded = True
                if phase_switch_source == "value":
                    phase_value_switches[phase] += 1
                if bool(payload["save_phase_checkpoints"]):
                    checkpoint_entry: Dict[str, Any] = {
                        "phase": phase,
                        "phase_index": int(phase_index),
                        "episode_index": int(episode_index),
                        "seed": int(seed),
                        "global_step": int(local_steps),
                        "phase_step": int(phase_step),
                        "benchmark_case": dict(info.get("benchmark_case") or {}),
                    }
                    boundary_dir = (
                        episode_dir
                        / "phase_checkpoints"
                        / f"{int(phase_index):02d}_{phase}"
                        / f"step_{int(local_steps):06d}"
                    )
                    saved_checkpoint = write_phase_end_checkpoint(
                        str(boundary_dir),
                        env,
                        seed,
                        phase,
                        local_steps,
                        info,
                        phase_index,
                    )
                    if script_phase:
                        saved_checkpoint["vpt_state_path"] = ""
                    else:
                        saved_checkpoint = attach_phase_end_vpt_state(
                            saved_checkpoint,
                            payload=dict(payload, checkpoint=checkpoint),
                            episode_index=episode_index,
                            phase=phase,
                            state=next_state,
                        )
                    checkpoint_entry.update(saved_checkpoint)
                    _write_json(
                        boundary_dir / "boundary.json",
                        checkpoint_entry,
                    )
                    phase_end_checkpoints[phase] = checkpoint_entry
                if diagnostic_phase:
                    diagnostic_success = True
                    active_phase = None
                    break
                if final_success(info):
                    break
                active_phase = None
                active_phase_succeeded = False
                phase_state = None
                phase_step = 0
                phase_value_streak = 0
                if dynamic_tree_execution:
                    resolved_next = tree_cursor.mark_phase_success(
                        phase,
                        tree_context(obs, info, next_state),
                    )
                    if resolved_next is None:
                        break
                    next_phase = str(resolved_next)
                    next_phase_index = phases.index(next_phase)
                else:
                    next_phase_index = 0 if int(phase_index) >= len(phases) - 1 else int(phase_index) + 1
                    next_phase = phases[next_phase_index]
                # JARVIS resets STEVE-1 at every low-level skill boundary.
                pending_vpt_states[next_phase] = None
                vpt_states[phase] = None
                phase_index = next_phase_index
            elif phase_done and not (
                (
                    (retry_rl_phase_until_episode_end and not script_phase)
                    or (retry_script_phase_until_episode_end and script_phase)
                )
                and phase_switch_source == "environment"
                and local_steps < max_steps
                and not step_result.get("terminated")
                and not step_result.get("truncated")
                and not info.get("done")
            ):
                if active_phase == phase and not active_phase_succeeded:
                    phase_attempt_failures[phase] += 1
                phase_resets[phase] += 1
                phase_failure_reason = (
                    reward_info.failure_reason
                    if phase_switch_source == "environment"
                    else f"{phase}_value_timeout"
                )
                first_failed_phase = str(phase)
                failure_reason = phase_failure_reason or failure_reason
                active_phase = None
                break
            elif (
                not script_phase
                and phase_switch_source == "environment"
                and rl_subgoal_retry_steps > 0
                and phase_step % rl_subgoal_retry_steps == 0
                and local_steps < max_steps
                and not step_result.get("terminated")
                and not step_result.get("truncated")
                and not info.get("done")
            ):
                # JARVIS-1 runs STEVE for 600-step attempts.  A miss keeps the
                # same world/inventory but starts the low-level controller from
                # a fresh recurrent state.
                phase_attempt_failures[phase] += 1
                phase_resets[phase] += 1
                phase_attempts[phase] += 1
                vpt_states[phase] = None
            if final_success(info):
                break
            if step_result.get("terminated") or step_result.get("truncated") or info.get("done"):
                failure_reason = info.get("failure_reason") or "env_done"
                break
        if active_phase is not None and not active_phase_succeeded:
            phase_attempt_failures[active_phase] += 1
        success = final_success(info)
        if not success and not first_failed_phase:
            first_failed_phase = str(active_phase or (phase_execution_order[-1] if phase_execution_order else ""))
        result = {
            "task_name": task_name,
            "rollout_kind": "phase_diagnostic" if diagnostic_phase else "multi_phase",
            "policy_label": policy_label,
            "seed": seed,
            "episode_index": episode_index,
            "success": success,
            "steps": int(local_steps),
            "episode_score": float(sum(phase_rewards.values())),
            "failure_reason": None if success else (failure_reason or info.get("failure_reason") or "postcondition_failed"),
            "phase_steps": dict(phase_counts),
            "phase_reward_sum": {key: float(value) for key, value in phase_rewards.items()},
            "phase_attempts": dict(phase_attempts),
            "phase_attempt_successes": dict(phase_attempt_successes),
            "phase_attempt_failures": dict(phase_attempt_failures),
            "phase_execution_order": list(phase_execution_order),
            "first_failed_phase": first_failed_phase or None,
            "phase_resets": dict(phase_resets),
            "phase_switch_source": phase_switch_source,
            "phase_value_threshold": phase_value_threshold if phase_switch_source == "value" else None,
            "phase_value_consecutive_steps": phase_value_consecutive_steps if phase_switch_source == "value" else None,
            "phase_value_min_steps": phase_value_min_steps if phase_switch_source == "value" else None,
            "phase_value_switches": dict(phase_value_switches),
            "phase_end_checkpoints": dict(phase_end_checkpoints),
            "tree_route_checkpoints": list(tree_route_checkpoints),
            "request_voxels": bool(request_voxels),
            "phase_signal_request_interval": int(phase_signal_request_interval),
            "voxel_request_count": int(voxel_request_count),
            "checkpoints": checkpoint_map,
            "vpt_model_path": str(payload["vpt_model_path"] or ""),
            "vpt_weights_path": str(payload["vpt_weights_path"] or ""),
            "policy_backend": str(payload["policy_backend"]),
            "steve1_model_path": str(payload["steve1_model_path"] or ""),
            "base_vpt_only": bool(payload["base_vpt_only"]),
            "diagnostic_phase": diagnostic_phase or None,
            "start_mode": "checkpoint" if start_checkpoint else "fresh_start",
            "start_checkpoint": start_checkpoint or None,
            "start_vpt_state_path": start_vpt_state_path or None,
            "start_state_entry": start_entry if start_checkpoint else None,
            "benchmark_case": dict(info.get("benchmark_case") or {}),
            "deterministic": bool(payload["deterministic"]),
            "tree_route_trace": list(tree_cursor.route_trace) if tree_cursor is not None else [],
            "task_index": int(dict(info.get("benchmark_case") or {}).get("task_index", 0)),
            "task_id": str(dict(info.get("benchmark_case") or {}).get("task_id") or ""),
        }
        if root_entry_info is not None:
            result["root_entry_info"] = root_entry_info
            result["final_info"] = _info_snapshot(info)
            result["root_observation_path"] = root_observation_path
        if paired_initial_state is not None:
            result["paired_initial_state"] = paired_initial_state
            result["policy_action_profiles"] = {
                phase: str(runtime_config[phase]["action_profile"])
                for phase in phases if runtime_config[phase].get("action_profile")
            }
            result["policy_sampling_seed_rule"] = "case_seed * 1000000 + local_steps"
            result["policy_condition_sampling_seed_rule"] = "case_seed * 1000000 + 500000 + phase_index * 1000 + phase_attempt"
            _finish_budget_milestones(
                horizon_milestones, milestone_budgets, info, step=local_steps,
                phase=str(active_phase or (phase_execution_order[-1] if phase_execution_order else "")),
                success=success, target_item=target_item, collection_items=collection_items,
            )
            result["horizon_milestones"] = horizon_milestones
            result["first_collection_item_step"] = first_collection_item_step
            result["collection_items"] = collection_items
            if "wood_acquisition" in runtime_config:
                result["collection_target_count"] = int(
                    runtime_config["wood_acquisition"]["success_condition"]["count"]
                )
        if trajectory_rows:
            trajectories = []
            for trajectory_phase, rows in trajectory_rows.items():
                keys = [
                    "latent",
                    "aux",
                    "base_buttons",
                    "base_camera",
                    "buttons",
                    "camera",
                    "old_logprob",
                    "reward",
                ]
                keys.extend(
                    key
                    for key in ("old_buttons", "old_camera", "vpt_image", "value_latent")
                    if key in rows[0]
                )
                trajectory = {
                    key: np.stack([row[key] for row in rows])
                    for key in keys
                }
                trajectory["task_index"] = int(result["task_index"])
                trajectory["head_index"] = int(rows[0].get("head_index", result["task_index"]))
                trajectory["recurrent_reset_steps"] = trajectory_resets.get(trajectory_phase, [0])
                if trajectory_phase in trajectory_initial_states:
                    trajectory["initial_vpt_state_path"] = trajectory_initial_states[trajectory_phase]
                condition = trajectory_conditions.get(trajectory_phase)
                if condition is not None:
                    trajectory["policy_condition"] = dict(condition)
                if trajectory_phase in trajectory_condition_segments:
                    trajectory["policy_condition_segments"] = trajectory_condition_segments[trajectory_phase]
                action_profile = trajectory_action_profiles.get(trajectory_phase, "")
                if action_profile:
                    trajectory["action_profile"] = action_profile
                trajectories.append(
                    {"phase": trajectory_phase, "trajectory": trajectory}
                )
            result["trajectories"] = trajectories
            if len(trajectories) == 1:
                result["trajectory"] = trajectories[0]["trajectory"]
        result.update(_finish_episode_video(video))
        return _finalize_episode_artifacts(payload, result, episode_dir, action_rows, raw_action_rows)
    except (KeyError, ValueError, TypeError) as error:
        raise SpecExecutionError(f"{type(error).__name__}: {error}", local_steps) from error
    finally:
        clear_episode_timeout(timeout_handler)
        if env is not None:
            close_worker_env(
                env,
                persistent=bool(payload.get("persistent_env_lanes", False)),
            )
        if central_vpt_enabled(payload):
            for phase, checkpoint in checkpoint_map.items():
                if tree_cursor is not None and tree_cursor.executor(phase).get("type") == "script":
                    continue
                clear_central_vpt_episode_state(dict(payload, checkpoint=checkpoint), episode_index)


def _eval_episode(payload: Mapping[str, Any]) -> Dict[str, Any]:
    limit_torch_cpu_threads(int(payload["torch_threads"]))
    patch_minestudio_text_sample_dtype()
    return _eval_phase_episode(payload)


def _rollout_worker_failure(executor: Any) -> Optional[str]:
    """Detect a dead process pool even when its pending futures never settle."""
    processes = getattr(executor, "_processes", None)
    if processes is None:
        return None
    workers = list(processes.values())
    if workers and any(process.is_alive() for process in workers):
        return None
    exit_codes = [process.exitcode for process in workers]
    return f"rollout worker pool has no live workers (exit codes: {exit_codes})"


def _abort_rollout_executor(executor: Any) -> None:
    """Make the subsequent context-manager shutdown bounded after a pool failure."""
    processes = getattr(executor, "_processes", None) or {}
    for process in list(processes.values()):
        if process.is_alive():
            process.terminate()
    executor.shutdown(wait=False, cancel_futures=True)


def _phase_result_summary(
    results: Sequence[Mapping[str, Any]],
    phases: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    rows = [dict(item) for item in results]
    ordered_phases = list(dict.fromkeys(str(phase) for phase in phases))
    if not ordered_phases:
        discovered: set[str] = set()
        for row in rows:
            for field in ("phase_attempts", "phase_attempt_successes", "phase_steps"):
                values = row.get(field)
                if isinstance(values, Mapping):
                    discovered.update(str(key) for key in values)
        ordered_phases = sorted(discovered)

    summary: Dict[str, Dict[str, Any]] = {}
    for phase in ordered_phases:
        attempts_by_episode = [
            int((row.get("phase_attempts") or {}).get(phase, 0) or 0)
            for row in rows
        ]
        successes_by_episode = [
            int(
                (row.get("phase_attempt_successes") or {}).get(phase, 0)
                or 0
            )
            for row in rows
        ]
        failures_by_episode = [
            int(
                (row.get("phase_attempt_failures") or {}).get(phase, 0)
                or 0
            )
            for row in rows
        ]
        steps_by_episode = [
            int((row.get("phase_steps") or {}).get(phase, 0) or 0)
            for row in rows
        ]
        sample_count = sum(1 for attempts in attempts_by_episode if attempts > 0)
        success_count = sum(1 for successes in successes_by_episode if successes > 0)
        failure_count = sum(
            1
            for attempts, successes in zip(attempts_by_episode, successes_by_episode)
            if attempts > 0 and successes <= 0
        )
        checkpoint_count = 0
        checkpoint_error_count = 0
        for row in rows:
            checkpoints = row.get("phase_end_checkpoints") or {}
            entry = checkpoints.get(phase) if isinstance(checkpoints, Mapping) else None
            if not isinstance(entry, Mapping):
                continue
            if entry.get("checkpoint_path") and entry.get("vpt_state_path"):
                checkpoint_count += 1
            else:
                checkpoint_error_count += 1
        total_phase_steps = sum(steps_by_episode)
        summary[phase] = {
            "sample_count": int(sample_count),
            "success_count": int(success_count),
            "failure_count": int(failure_count),
            "conditional_success_rate": success_count / max(1, sample_count),
            "overall_success_rate": success_count / max(1, len(rows)),
            "attempt_count": int(sum(attempts_by_episode)),
            "attempt_success_count": int(sum(successes_by_episode)),
            "attempt_failure_count": int(sum(failures_by_episode)),
            "total_phase_steps": int(total_phase_steps),
            "mean_phase_steps_per_sample": total_phase_steps / max(1, sample_count),
            "checkpoint_count": int(checkpoint_count),
            "checkpoint_error_count": int(checkpoint_error_count),
        }
    return summary


def _result_summary(
    results: Sequence[Mapping[str, Any]],
    phases: Sequence[str] = (),
) -> Dict[str, Any]:
    rows = [dict(item) for item in results]
    success_count = sum(1 for item in rows if item["success"])
    steps = [int(item["steps"]) for item in rows]
    return {
        "num_episodes": len(rows),
        "success_count": int(success_count),
        "success_rate": success_count / max(1, len(rows)),
        "mean_steps": float(sum(steps) / max(1, len(steps))),
        "phases": _phase_result_summary(rows, phases),
        "benchmark": summarize_benchmark_results(rows),
    }


def _write_summary(path: Path, summary: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(summary), indent=2, sort_keys=True), encoding="utf-8")


def _configure_fixed_phase_vpt_actors(
    args: argparse.Namespace,
    checkpoint_map: Mapping[str, str],
    phases: Sequence[str],
) -> Dict[str, List[int]]:
    if not central_vpt_enabled(args):
        args.rollout_vpt_actor_checkpoint_map = {}
        return {}
    unique_checkpoints: List[str] = []
    for phase in phases:
        checkpoint = str(checkpoint_map[str(phase)])
        if checkpoint in unique_checkpoints:
            continue
        unique_checkpoints.append(checkpoint)
    requested_count = int(args.rollout_vpt_actor_count)
    actor_count = requested_count
    checkpoints = [unique_checkpoints[index % len(unique_checkpoints)] for index in range(actor_count)]
    checkpoint_actor_map: Dict[str, List[int]] = {checkpoint: [] for checkpoint in unique_checkpoints}
    for actor_index, checkpoint in enumerate(checkpoints):
        checkpoint_actor_map[checkpoint].append(actor_index)
    args.rollout_vpt_actor_count = actor_count
    args.rollout_vpt_actor_checkpoints = checkpoints
    args.rollout_vpt_actor_checkpoint_map = checkpoint_actor_map
    return checkpoint_actor_map


def _resume_result_is_complete(result: Mapping[str, Any], args: argparse.Namespace) -> bool:
    if bool(result.get("base_vpt_only", False)) != bool(args.base_vpt_only):
        return False
    if bool(args.base_vpt_only):
        checkpoints = result.get("checkpoints") or {}
        if not isinstance(checkpoints, Mapping) or any(str(value or "") for value in checkpoints.values()):
            return False
        if str(result.get("policy_backend") or "vpt") != str(args.policy_backend):
            return False
        if str(args.policy_backend) == "steve1":
            if str(result.get("steve1_model_path") or "") != str(args.steve1_model_path or ""):
                return False
        elif str(result.get("vpt_weights_path") or "") != str(args.vpt_weights_path or ""):
            return False
    if str(result.get("failure_reason") or "") == "exception":
        return False
    if bool(args.save_episode_artifacts):
        metadata_path = Path(str(result.get("metadata_path") or ""))
        if not metadata_path.is_file():
            return False
    if bool(args.save_video):
        video_path = Path(str(result.get("video") or ""))
        if result.get("video_error") or not video_path.is_file() or int(result.get("video_frame_count", 0) or 0) <= 0:
            return False
        expected_frames = int(args.video_max_frames or 0)
        if not bool(result.get("success")) and expected_frames > 0:
            if int(result.get("video_frame_count", 0) or 0) != expected_frames:
                return False
    if bool(args.save_phase_checkpoints):
        successes = result.get("phase_attempt_successes") or {}
        checkpoints = result.get("phase_end_checkpoints") or {}
        if not isinstance(successes, Mapping) or not isinstance(checkpoints, Mapping):
            return False
        for phase, count in successes.items():
            if int(count or 0) <= 0:
                continue
            entry = checkpoints.get(str(phase))
            if not isinstance(entry, Mapping):
                return False
            if not Path(str(entry.get("checkpoint_path") or "")).is_file():
                return False
            if not Path(str(entry.get("vpt_state_path") or "")).is_file():
                return False
            if not Path(str(entry.get("world_path") or "")).is_dir():
                return False
    return True


def _load_resume_results(
    progress_path: Path,
    seeds: Sequence[int],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    if not progress_path.is_file():
        return []
    data = _read_json(progress_path)
    recorded_seeds = [int(seed) for seed in data["seeds"]]
    if recorded_seeds != [int(seed) for seed in seeds]:
        return []
    results_by_index: Dict[int, Dict[str, Any]] = {}
    for raw in data["results"]:
        result = dict(raw)
        episode_index = int(result["episode_index"])
        if 0 <= episode_index < len(seeds) and int(result["seed"]) == int(seeds[episode_index]) and _resume_result_is_complete(result, args):
            results_by_index[episode_index] = result
    return [results_by_index[index] for index in sorted(results_by_index)]


def _archive_incomplete_episode_dirs(
    output_dir: Path,
    task_name: str,
    indexed_seeds: Sequence[tuple[int, int]],
) -> None:
    existing: List[Path] = []
    for episode_index, seed in indexed_seeds:
        episode_dir = output_dir / "episodes" / (
            f"episode_{int(episode_index):06d}_seed_{int(seed)}_{task_name}"
        )
        if episode_dir.exists():
            existing.append(episode_dir)
    if not existing:
        return
    archive_root = (
        output_dir
        / "interrupted_attempts"
        / time.strftime("%Y%m%d_%H%M%S")
    )
    archive_root.mkdir(parents=True, exist_ok=False)
    for episode_dir in existing:
        shutil.move(str(episode_dir), str(archive_root / episode_dir.name))


def _run_task(
    args: argparse.Namespace,
    task_plan: Any,
    seeds: Sequence[int],
    output_path: Path,
    shared_rollout_runtime: Optional[Any] = None,
    *,
    episode_indices: Optional[Sequence[int]] = None,
    initial_results: Sequence[Mapping[str, Any]] = (),
    all_seeds: Optional[Sequence[int]] = None,
    executor: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    logical_indices = (
        [int(index) for index in episode_indices]
        if episode_indices is not None
        else list(range(len(seeds)))
    )
    reported_seeds = [int(seed) for seed in (all_seeds if all_seeds is not None else seeds)]
    malmo_stride = int(args.num_workers)
    worker_kind = "multi_phase"
    diagnostic_phase = str(args.diagnostic_phase)
    eval_phases = list(task_plan.phases)
    summary_phases = eval_phases
    raw_start_pool = str(args.start_checkpoint_pool)
    start_checkpoint_pool: List[Dict[str, Any]] = (
        _resolve_start_checkpoint_pool(raw_start_pool)
        if raw_start_pool
        else []
    )
    if diagnostic_phase:
        eval_phases = [diagnostic_phase]
    central_vpt_checkpoint_actor_map: Dict[str, List[int]] = {}
    policy_eval_phases = list(eval_phases)
    curriculum_spec = args.curriculum_spec_data
    if str(curriculum_spec.get("spec_mode") or "") == "tree":
        from self_evolution.components.spec_modes.tree.model import build_tree_index

        tree_index = build_tree_index(curriculum_spec)
        policy_eval_phases = [
            phase
            for phase in eval_phases
            if tree_index.node(tree_index.leaf_node_by_phase[phase]).get("executor", {}).get("type") != "script"
        ]
    base_payload = {
        "worker_kind": worker_kind,
        "max_steps": int(args.max_steps),
        "request_voxels": bool(args.request_voxels),
        "phase_signal_request_interval": int(args.phase_signal_request_interval),
        "phase_switch_source": str(args.phase_switch_source),
        "rl_subgoal_retry_steps": int(
            getattr(args, "rl_subgoal_retry_steps", 0)
        ),
        "retry_rl_phase_until_episode_end": bool(
            getattr(args, "retry_rl_phase_until_episode_end", False)
        ),
        "retry_script_phase_until_episode_end": bool(
            getattr(args, "retry_script_phase_until_episode_end", False)
        ),
        "phase_value_threshold": float(args.phase_value_threshold),
        "phase_value_consecutive_steps": int(args.phase_value_consecutive_steps),
        "phase_value_min_steps": int(args.phase_value_min_steps),
        "phase_runtime_config": dict(args.phase_runtime_config),
        "self_evolution_tree_spec": (
            dict(args.curriculum_spec_data)
            if str(args.curriculum_spec_data["spec_mode"]) == "tree"
            else None
        ),
        "predict_value": str(args.phase_switch_source) == "value",
        "deterministic": bool(args.deterministic),
        "paired_evaluation": bool(getattr(args, "paired_evaluation", False)),
        "simulator_jar": args.simulator_jar,
        "torch_threads": int(args.torch_threads),
        "worker_start_stagger_seconds": float(args.worker_start_stagger_seconds),
        "voxel_range": list(args.voxel_range),
        "voxel_feature_interval": int(args.voxel_feature_interval),
        "voxel_feature_cache_ttl": int(args.voxel_feature_cache_ttl),
        "malmo_port_base": int(args.malmo_port_base),
        "malmo_port_pool_size": int(args.malmo_port_pool_size),
        "malmo_port_stride": int(malmo_stride),
        "rollout_device": str(args.rollout_device),
        "rollout_vpt_actor_count": int(args.rollout_vpt_actor_count),
        "vpt_model_path": args.vpt_model_path,
        "vpt_weights_path": args.vpt_weights_path,
        "policy_backend": str(args.policy_backend),
        "steve1_model_path": args.steve1_model_path,
        "base_vpt_only": bool(args.base_vpt_only),
        "task_name": task_plan.task_name,
        "policy_label": str(args.policy_label or ""),
        "phases": eval_phases,
        "diagnostic_phase": diagnostic_phase,
        "output_dir": str(args.output_dir or ""),
        "save_episode_artifacts": bool(args.save_episode_artifacts),
        "save_phase_checkpoints": bool(args.save_phase_checkpoints),
        "save_video": bool(args.save_video),
        "adaptive_codex_evidence": bool(benchmark_config(args.phase_runtime_config).get("adaptive_codex_evidence")),
        "video_frame_interval": int(args.video_frame_interval),
        "video_fps": float(args.video_fps),
        "video_max_frames": int(args.video_max_frames),
        "collect_trajectory_phase": str(getattr(args, "collect_trajectory_phase", "") or ""),
        "collect_vpt_input": str(getattr(args, "policy_train_scope", "")) in {"vpt_last", "full_vpt"},
        "persistent_env_lanes": bool(getattr(args, "persistent_env_lanes", False)),
    }
    if base_payload["adaptive_codex_evidence"]:
        base_payload["phase_head_indices"] = {
            phase: int(tree_index.node(tree_index.leaf_node_by_phase[phase])["executor"]["head_id"])
            for phase in policy_eval_phases
        }
    if bool(args.base_vpt_only):
        checkpoint_map = {str(phase): "" for phase in policy_eval_phases}
    else:
        checkpoint_data = _read_json(Path(args.checkpoint_map))
        checkpoint_map = {
            phase: str(
                Path(checkpoint_data["checkpoints"][phase]).resolve()
            )
            for phase in policy_eval_phases
        }
    multitask_rows = dict(getattr(args, "multitask_rows_by_episode", {}) or {})
    if policy_eval_phases and not multitask_rows:
        central_vpt_checkpoint_actor_map = _configure_fixed_phase_vpt_actors(args, checkpoint_map, policy_eval_phases)
    elif policy_eval_phases:
        args.rollout_vpt_actor_checkpoints = []
        args.rollout_vpt_actor_checkpoint_map = {}
    else:
        args.rollout_vpt_actor_count = 0
    base_payload["rollout_vpt_actor_count"] = int(args.rollout_vpt_actor_count)
    base_payload["phase_checkpoint_map"] = checkpoint_map
    base_payload["central_vpt_checkpoint_actor_map"] = central_vpt_checkpoint_actor_map
    payloads = []
    shared_checkpoint = next(iter(checkpoint_map.values()), "")
    for episode_index, seed in zip(logical_indices, seeds):
        start_entry = (
            normalize_start_state_entry(start_checkpoint_pool[episode_index % len(start_checkpoint_pool)])
            if start_checkpoint_pool
            else normalize_start_state_entry("")
        )
        case_config = benchmark_config(args.phase_runtime_config)
        manifest_row = dict(multitask_rows.get(int(episode_index), {}) or {})
        if manifest_row:
            case_config["task_id"] = str(manifest_row["task_id"])
        selected_benchmark_case = select_benchmark_case(
            case_config,
            episode_index=int(episode_index),
            episode_seed=int(seed),
            inherited_case=inherited_benchmark_case(start_entry),
        )
        payload = {
                **base_payload,
                "seed": int(seed),
                "episode_index": int(episode_index),
                "start_state_entry": start_entry if start_checkpoint_pool else None,
                "benchmark_case": selected_benchmark_case or None,
            }
        video_probability = float(getattr(args, "demo_video_prob", 0.0) or 0.0)
        if video_probability > 0:
            interval = max(1, round(1.0 / video_probability))
            payload["save_video"] = bool(args.save_video) or int(episode_index) % interval == 0
        if manifest_row:
            from ..training.multitask_fresh_speed import build_task_spec
            from self_evolution.components.spec_modes.tree.model import build_tree_index

            if dict(curriculum_spec.get("benchmark") or {}).get("initial_group_screen") and manifest_row["group"] == "wood":
                from ..benchmarks.jarvis1.shared_spec import compile_task_spec, initial_wood_spec

                task_spec = compile_task_spec({**manifest_row, **selected_benchmark_case}, initial_wood_spec())
            elif dict(curriculum_spec.get("benchmark") or {}).get("shared_task_spec"):
                from ..benchmarks.jarvis1.shared_spec import compile_task_spec

                task_spec = compile_task_spec(
                    {**manifest_row, **selected_benchmark_case},
                    curriculum_spec,
                )
            else:
                task_spec = build_task_spec(
                    {**manifest_row, **selected_benchmark_case},
                    getattr(args, "multitask_templates", None),
                )
            task_plan_for_case = dynamic_task_plan(task_spec)
            task_runtime = curriculum_runtime_config(task_spec)
            task_phases = list(task_plan_for_case.phases)
            task_tree = build_tree_index(task_spec)
            task_rl_phases = [
                phase
                for phase in task_phases
                if task_tree.node(task_tree.leaf_node_by_phase[phase])["executor"]["type"] == "rl"
            ]
            training_timeout_cap = int(
                getattr(args, "fresh_speed_phase_timeout_cap", 0)
            )
            if training_timeout_cap > 0:
                for phase in task_rl_phases:
                    task_runtime[phase]["timeout_steps"] = min(
                        int(task_runtime[phase]["timeout_steps"]),
                        training_timeout_cap,
                    )
            payload.update(
                {
                    "max_steps": int(selected_benchmark_case["max_steps"]),
                    "phase_runtime_config": task_runtime,
                    "self_evolution_tree_spec": task_spec,
                    "task_name": task_plan_for_case.task_name,
                    "phases": task_phases,
                    "phase_checkpoint_map": {
                        phase: shared_checkpoint for phase in task_rl_phases
                    },
                    "phase_head_indices": {
                        phase: int(dict(curriculum_spec.get("benchmark") or {}).get(
                            "common_policy_head",
                            task_tree.node(task_tree.leaf_node_by_phase[phase])["executor"].get("head_id", manifest_row["task_index"]),
                        ))
                        for phase in task_rl_phases
                    },
                }
            )
        payloads.append(payload)
    results: List[Dict[str, Any]] = [dict(result) for result in initial_results]
    if not payloads:
        return results
    external_executor = executor or (
        shared_rollout_runtime.get_executor(args, int(args.num_workers))
        if shared_rollout_runtime is not None
        else None
    )
    executor_context = (
        nullcontext(external_executor)
        if external_executor is not None
        else rollout_executor(args, int(args.num_workers))
    )
    with executor_context as executor:
        spec_errors = []
        pending = {
            executor.submit(_eval_episode, payload): (payload, 0)
            for payload in payloads
        }
        last_progress = time.monotonic()
        while pending:
            completed, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not completed:
                failure = _rollout_worker_failure(executor)
                if failure is not None:
                    _abort_rollout_executor(executor)
                    raise RuntimeError(failure)
                if time.monotonic() - last_progress > 600:
                    _abort_rollout_executor(executor)
                    raise TimeoutError(
                        f"rollout made no progress for 600 seconds with {len(pending)} episodes pending"
                    )
                continue
            last_progress = time.monotonic()
            for future in completed:
                payload, retry_count = pending.pop(future)
                try:
                    result = future.result()
                except BrokenProcessPool:
                    processes = getattr(executor, "_processes", None) or {}
                    print(json.dumps({"broken_rollout_pool_exit_codes": {
                        str(pid): process.exitcode for pid, process in processes.items()
                    }}, sort_keys=True), flush=True)
                    raise
                except SpecExecutionError as error:
                    spec_errors.append(error)
                    continue
                except TimeoutError as error:
                    retry_count += 1
                    if retry_count >= 3:
                        raise
                    print(
                        json.dumps(
                            {
                                "episode_index": int(payload["episode_index"]),
                                "error": f"{type(error).__name__}: {error}",
                                "evaluation_episode_retry": retry_count,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    pending[executor.submit(_eval_episode, payload)] = (
                        payload,
                        retry_count,
                    )
                    continue
                results.append(result)
                public_result = {
                    key: value for key, value in result.items()
                    if key not in {"trajectory", "trajectories"}
                }
                print(json.dumps(public_result, sort_keys=True), flush=True)
                if len(results) % max(1, int(args.num_workers)) and pending:
                    continue
                run_completed = (
                    not pending
                    and len(results) == len(reported_seeds)
                    and not any(item.get("exception") for item in results)
                )
                partial = {
                    "completed": run_completed,
                    "task_name": task_plan.task_name,
                    "rollout_kind": "phase_diagnostic" if diagnostic_phase else worker_kind,
                    "policy_label": str(args.policy_label or ""),
                    "base_vpt_only": bool(args.base_vpt_only),
                    "vpt_model_path": str(args.vpt_model_path or ""),
                    "vpt_weights_path": str(args.vpt_weights_path or ""),
                    "policy_backend": str(args.policy_backend),
                    "steve1_model_path": str(args.steve1_model_path or ""),
                    "task_plan": task_plan.to_dict(),
                    "seeds": reported_seeds,
                    "num_workers": int(args.num_workers),
                    "request_voxels": bool(args.request_voxels),
                    "phase_signal_request_interval": int(args.phase_signal_request_interval),
                    "phase_switch_source": str(args.phase_switch_source),
                    "phase_value_threshold": float(args.phase_value_threshold) if str(args.phase_switch_source) == "value" else None,
                    "phase_value_consecutive_steps": int(args.phase_value_consecutive_steps) if str(args.phase_switch_source) == "value" else None,
                    "phase_value_min_steps": int(args.phase_value_min_steps) if str(args.phase_switch_source) == "value" else None,
                    "central_vpt_checkpoint_actor_map": central_vpt_checkpoint_actor_map,
                    "diagnostic_phase": diagnostic_phase or None,
                    "start_checkpoint_pool": {
                        start_state_checkpoint(entry): entry
                        for entry in start_checkpoint_pool
                    },
                    "save_episode_artifacts": bool(args.save_episode_artifacts),
                    "save_phase_checkpoints": bool(args.save_phase_checkpoints),
                    "save_video": bool(args.save_video),
                    "deterministic": bool(args.deterministic),
                    "summary": _result_summary(results, summary_phases),
                    "results": sorted(
                        (
                            {
                                key: value
                                for key, value in item.items()
                                if key not in {"trajectory", "trajectories"}
                            }
                            for item in results
                        ),
                        key=lambda item: int(item["episode_index"]),
                    ),
                }
                _write_summary(output_path, partial)
    if spec_errors:
        raise SpecExecutionError(
            str(spec_errors[0]),
            sum(error.steps for error in spec_errors) + sum(int(result["steps"]) for result in results),
        )
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", required=True, choices=("dynamic_phase",))
    parser.add_argument("--checkpoint-map", help="Current-format checkpoint-map JSON file for curriculum phases.")
    parser.add_argument(
        "--base-vpt-only",
        type=boolean_argument,
        required=True,
        help=(
            "Run the VPT model/weights for the entire episode without loading any local policy checkpoint. "
            "Multi-phase boundaries remain observational and may still save world/recurrent state artifacts."
        ),
    )
    parser.add_argument("--diagnostic-phase", default="", help="Evaluate only this phase for failure analysis; never used as a training decision.")
    parser.add_argument(
        "--start-checkpoint-pool",
        default="",
        help="Optional JSON checkpoint-backed entry-state pool used to initialize episodes.",
    )
    parser.add_argument("--curriculum-spec", required=True, help="Validated curriculum JSON used for phase timeout/success/reward settings.")
    parser.add_argument("--benchmark-suite", default="", help="Override the benchmark suite stored in the curriculum spec.")
    parser.add_argument("--multitask-manifest", default="", help="Evaluate task-conditioned cases from this JARVIS manifest.")
    parser.add_argument("--persistent-env-lanes", type=boolean_argument, default=False, help="Reuse one Minecraft process per rollout worker across episodes.")
    parser.add_argument("--policy-label", required=True, help="Short label stored in summaries, e.g. vpt_bc, vpt_rl, or trained_checkpoint.")
    parser.add_argument("--paired-evaluation", action="store_true", help="Pair released world/spawn cases with a neutral camera pose and case/step-seeded stochastic actions.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--resume-existing",
        type=boolean_argument,
        required=True,
        help="Reuse the existing seed list and verified completed episodes in the output directory.",
    )
    parser.add_argument(
        "--seed-list",
        required=True,
        help="Controller-produced current-format evaluation seed JSON.",
    )
    parser.add_argument("--num-episodes", type=int, required=True)
    parser.add_argument("--num-workers", type=int, required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--deterministic", type=boolean_argument, required=True, help="Use argmax actions.")
    parser.add_argument("--request-voxels", type=boolean_argument, required=True, help="Request voxel features every step.")
    parser.add_argument("--phase-signal-request-interval", type=int, required=True, help="For multi-phase tasks, request sparse voxels every N steps when --request-voxels is off. 0 disables sparse requests.")
    parser.add_argument("--phase-switch-source", choices=("environment", "value"), required=True, help="Use environment phase-success rules or an experimental PPO value-head threshold to switch phases.")
    parser.add_argument("--phase-value-threshold", type=float, required=True, help="Denormalized value threshold used by --phase-switch-source value.")
    parser.add_argument("--phase-value-consecutive-steps", type=int, required=True, help="Consecutive value predictions at or above the threshold required to switch phases.")
    parser.add_argument("--phase-value-min-steps", type=int, required=True, help="Minimum steps in a phase before value-based switching is allowed.")
    parser.add_argument("--rl-subgoal-retry-steps", type=int, required=True, help="Reset the low-level recurrent state after this many unsuccessful steps. 0 disables resets.")
    parser.add_argument("--retry-rl-phase-until-episode-end", type=boolean_argument, required=True, help="Treat an RL phase timeout as a retry boundary and fail only at the task horizon.")
    parser.add_argument("--retry-script-phase-until-episode-end", type=boolean_argument, required=True, help="Retry craft/smelt/equip scripts until the task horizon.")
    parser.add_argument("--no-save-episode-artifacts", dest="save_episode_artifacts", type=lambda value: not boolean_argument(value), required=True, help="Disable per-episode action/raw_action/metadata files.")
    parser.add_argument(
        "--save-phase-checkpoints",
        type=boolean_argument,
        required=True,
        help="At every successful phase boundary, persist the world checkpoint and matching VPT recurrent state.",
    )
    parser.add_argument("--save-video", type=boolean_argument, required=True, help="Save a lightweight video for every episode.")
    parser.add_argument("--video-frame-interval", type=int, required=True, help="Save one video frame every N env steps.")
    parser.add_argument("--video-fps", type=float, required=True)
    parser.add_argument("--video-max-frames", type=int, required=True, help="Maximum saved frames per episode video. 0 means no explicit cap.")
    parser.add_argument("--simulator-jar", required=True)
    parser.add_argument("--torch-threads", type=int, required=True)
    parser.add_argument("--worker-start-stagger-seconds", type=float, required=True)
    parser.add_argument("--voxel-range", type=int, nargs=6, required=True)
    parser.add_argument("--voxel-feature-interval", type=int, required=True)
    parser.add_argument("--voxel-feature-cache-ttl", type=int, required=True)
    parser.add_argument("--malmo-port-base", type=int, required=True)
    parser.add_argument("--malmo-port-pool-size", type=int, required=True)
    parser.add_argument("--rollout-device", required=True)
    parser.add_argument("--rollout-vpt-actor-count", type=int, required=True)
    parser.add_argument("--rollout-vpt-actor-devices", required=True, help="Comma-separated actor devices. auto balances actor replicas across every visible GPU during evaluation.")
    parser.add_argument("--rollout-vpt-actor-batch-size", type=int, required=True)
    parser.add_argument("--rollout-vpt-actor-max-wait-seconds", type=float, required=True)
    parser.add_argument("--rollout-vpt-actor-start-timeout-seconds", type=float, required=True)
    parser.add_argument("--policy-backend", choices=POLICY_BACKENDS, required=True)
    parser.add_argument("--vpt-model-path")
    parser.add_argument("--vpt-weights-path")
    parser.add_argument("--steve1-model-path")
    parser.add_argument("--local-cache-dir", required=True)
    parser.add_argument("--mp-start-method", choices=("spawn", "fork", "forkserver"), required=True)
    parser.add_argument("--self-evolution-round", type=int, default=0)
    add_tracking_arguments(parser, required=False)
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    shared_rollout_runtime: Optional[Any] = None,
) -> int:
    args = build_parser().parse_args(argv)
    args.rollout_vpt_actor_checkpoint_map = {}
    curriculum = dict(json.loads(
        Path(args.curriculum_spec).read_text(encoding="utf-8")
    ))
    task_plan = dynamic_task_plan(curriculum)
    args.task_name = task_plan.task_name
    args.curriculum_spec_data = curriculum
    args.phase_runtime_config = curriculum_runtime_config(curriculum)
    if str(args.benchmark_suite):
        args.phase_runtime_config["__benchmark__"]["suite"] = str(args.benchmark_suite)
    if str(args.multitask_manifest):
        from ..training.multitask_fresh_speed import (
            load_multitask_manifest,
            scheduled_task_rows,
        )

        rows = load_multitask_manifest(args.multitask_manifest)
        benchmark = dict(curriculum.get("benchmark") or {})
        groups = benchmark.get("training_groups")
        if groups:
            rows = tuple(row for row in rows if row["group"] in groups)
        if benchmark.get("training_tasks"):
            rows = tuple(row for row in rows if row["task_id"] in benchmark["training_tasks"])
        args.multitask_rows_by_episode = {
            index: row
            for index, row in enumerate(
                scheduled_task_rows(rows, episode_offset=0, count=int(args.num_episodes))
            )
        }
        if not bool(args.base_vpt_only):
            checkpoint_bundle = _read_json(Path(args.checkpoint_map))
            source_manifest = str(checkpoint_bundle.get("source_manifest") or "")
            if source_manifest:
                training_manifest = _read_json(Path(source_manifest))
                args.multitask_templates = dict(
                    dict(training_manifest.get("multitask") or {}).get("templates")
                    or {}
                )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    lock_handle = (output_dir / ".evaluation.lock").open("a+", encoding="utf-8")
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    seed_path = output_dir / "seeds.json"
    requested_seeds = read_seed_list(
        args.seed_list,
        count=int(args.num_episodes),
    )
    seeds = requested_seeds
    seed_resumed = bool(args.resume_existing) and seed_path.is_file()
    _write_summary(
        seed_path,
        {
            "num_seeds": len(seeds),
            "all_unique": len(set(seeds)) == len(seeds),
            "source": "provided",
            "resumed": seed_resumed,
            "seeds": [int(seed) for seed in seeds],
        },
    )
    output_path = Path(args.output)
    rollout_kind = (
        "phase_diagnostic"
        if str(args.diagnostic_phase or "")
        else "multi_phase"
    )
    progress_path = output_dir / f"{rollout_kind}_summary.json"
    initial_results = (
        _load_resume_results(progress_path, seeds, args)
        if bool(args.resume_existing)
        else []
    )
    completed_indices = {int(result["episode_index"]) for result in initial_results}
    pending_indexed_seeds = [
        (index, int(seed))
        for index, seed in enumerate(seeds)
        if index not in completed_indices
    ]
    if bool(args.resume_existing):
        _archive_incomplete_episode_dirs(
            output_dir,
            task_plan.task_name,
            pending_indexed_seeds,
        )
    if pending_indexed_seeds:
        if shared_rollout_runtime is not None:
            shared_rollout_runtime.prepare_args(args)
    all_results = _run_task(
        args,
        task_plan,
        [seed for _index, seed in pending_indexed_seeds],
        progress_path,
        shared_rollout_runtime=shared_rollout_runtime,
        episode_indices=[index for index, _seed in pending_indexed_seeds],
        initial_results=initial_results,
        all_seeds=seeds,
    )
    failed_results = [result for result in all_results if result.get("exception")]
    if failed_results:
        print(json.dumps(failed_results[0], sort_keys=True), flush=True)
        return 1

    summary = {
        "completed": True,
        "task_name": task_plan.task_name,
        "rollout_kind": rollout_kind,
        "policy_label": str(args.policy_label or ""),
        "base_vpt_only": bool(args.base_vpt_only),
        "vpt_model_path": str(args.vpt_model_path or ""),
        "vpt_weights_path": str(args.vpt_weights_path or ""),
        "policy_backend": str(args.policy_backend),
        "steve1_model_path": str(args.steve1_model_path or ""),
        "task_plan": task_plan.to_dict(),
        "seeds": [int(seed) for seed in seeds],
        "num_workers": int(args.num_workers),
        "request_voxels": bool(args.request_voxels),
        "voxel_range": list(args.voxel_range),
        "voxel_feature_interval": int(args.voxel_feature_interval),
        "voxel_feature_cache_ttl": int(args.voxel_feature_cache_ttl),
        "phase_signal_request_interval": int(args.phase_signal_request_interval),
        "phase_switch_source": str(args.phase_switch_source),
        "phase_value_threshold": float(args.phase_value_threshold) if str(args.phase_switch_source) == "value" else None,
        "phase_value_consecutive_steps": int(args.phase_value_consecutive_steps) if str(args.phase_switch_source) == "value" else None,
        "phase_value_min_steps": int(args.phase_value_min_steps) if str(args.phase_switch_source) == "value" else None,
        "curriculum_spec": dict(args.curriculum_spec_data),
        "phase_runtime_config": dict(args.phase_runtime_config),
        "central_vpt_checkpoint_actor_map": dict(
            args.rollout_vpt_actor_checkpoint_map
        ),
        "diagnostic_phase": str(args.diagnostic_phase or "") or None,
        "start_checkpoint_pool": str(args.start_checkpoint_pool or "") or None,
        "save_episode_artifacts": bool(args.save_episode_artifacts),
        "save_phase_checkpoints": bool(args.save_phase_checkpoints),
        "save_video": bool(args.save_video),
        "deterministic": bool(args.deterministic),
        "paired_evaluation": bool(args.paired_evaluation),
        "video_frame_interval": int(args.video_frame_interval),
        "video_fps": float(args.video_fps),
        "video_max_frames": int(args.video_max_frames),
        "output_dir": str(output_dir),
        "summary": _result_summary(
            all_results,
            (
                [str(args.diagnostic_phase)]
                if str(args.diagnostic_phase or "")
                else list(task_plan.phases)
            ),
        ),
        "results": sorted(all_results, key=lambda item: int(item["episode_index"])),
    }
    summary["phase_summary"] = summary["summary"]["phases"]
    summary["xor_route_summary"] = {}
    summary["repeat_summary"] = {}
    _write_summary(output_path, summary)
    if rollout_kind == "multi_phase" and bool(args.swanlab):
        tracker = initialize_tracking(
            settings_from_args(args),
            config={
                "task_name": str(task_plan.task_name),
                "validation_kind": "fresh_start_root",
            },
        )
        tracker.log(
            {
                "round_id": int(args.self_evolution_round),
                "success_rate": float(summary["summary"]["success_rate"]),
                "episode_successes": int(
                    summary["summary"]["success_count"]
                ),
                "episode_attempts": int(
                    summary["summary"]["num_episodes"]
                ),
            },
            prefix="root_validation",
        )
        tracker.finish()
    print(json.dumps({"output": str(output_path), "summary": summary["summary"]}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    main()
