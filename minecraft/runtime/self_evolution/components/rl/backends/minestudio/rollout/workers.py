"""Rollout workers and environment interaction for RL training."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from ..benchmarks import (
    benchmark_config,
    inherited_benchmark_case,
    select_benchmark_case,
)
from ..model.policy_backend import (
    observation_policy_condition,
)
from ....checkpoint_pool import (
    make_start_state_entry,
    merge_checkpoint_entries,
    normalize_start_state_entry,
    start_state_checkpoint,
    start_state_pool_index,
    start_state_vpt_path,
)
from ..tasks.dynamic_phase import (
    curriculum_success,
    dynamic_aux_features,
    dynamic_phase_reward,
    phase_state as build_phase_state,
    phase_timeout,
)
from ..runtime.episode import (
    extract_frame,
    limit_torch_cpu_threads,
    step_env,
)
from ..vpt_state import load_vpt_recurrent_state

from .episode_runtime import (
    apply_checkpoint_vpt_state,
    arm_episode_timeout,
    attach_phase_end_vpt_state,
    cached_vpt,
    central_vpt_enabled,
    claim_phase_end_checkpoint_save,
    clear_central_vpt_episode_state,
    clear_episode_timeout,
    close_worker_env,
    configure_rollout_cuda,
    init_worker_episode,
    patch_minestudio_text_sample_dtype,
    resolve_rollout_device,
    rollout_executor,
    sample_with_central_vpt,
    sample_with_policy,
    write_phase_end_checkpoint,
    stage_file_for_workers,
    stagger_worker_start,
)


def _phase_episode_worker(payload: Mapping[str, Any]) -> Dict[str, Any]:
    limit_torch_cpu_threads(int(payload["torch_threads"]))
    patch_minestudio_text_sample_dtype()
    seed = int(payload["seed"])
    target_phase = str(payload["target_phase"])
    max_steps = int(payload["max_steps"])
    request_voxels = not bool(payload["no_request_voxels"])
    phase_signal_request_interval = int(
        payload["phase_signal_request_interval"]
    )
    deterministic = bool(payload["deterministic"])
    collect_trajectory = bool(payload["collect_trajectory"])
    policy_train_scope = str(payload["policy_train_scope"])
    collect_vpt_input = policy_train_scope in {"vpt_last", "full_vpt"}
    tree_spec = payload["self_evolution_tree_spec"]
    tree_cursor = None
    script_memory: Dict[str, Any] = {}
    if isinstance(tree_spec, Mapping):
        from self_evolution.components.spec_modes.tree.runtime import TreeCursor

        tree_cursor = TreeCursor(tree_spec)
    script_phase = (
        tree_cursor is not None
        and tree_cursor.executor(target_phase).get("type") == "script"
    )
    start_entry = normalize_start_state_entry(payload["start_state_entry"])
    start_checkpoint = start_state_checkpoint(start_entry)
    start_vpt_state_path = start_state_vpt_path(start_entry)
    runtime_config = payload["phase_runtime_config"]
    phase_step_cap = min(max_steps, phase_timeout(target_phase, runtime_config))
    checkpoint_output_dir = str(payload["checkpoint_output_dir"])
    save_phase_end_checkpoint = bool(payload["save_phase_end_checkpoint"])
    preexisting_checkpoint_skip_reason = str(
        payload["phase_end_checkpoint_skip_reason"]
    )
    checkpoint_skip_reason = ""
    checkpoint_claim_key = str(payload["phase_end_checkpoint_claim_key"])
    episode_index = int(payload["episode_index"])
    malmo_port_base_raw = payload["malmo_port_base"]
    malmo_port_base = int(malmo_port_base_raw) if malmo_port_base_raw is not None else None
    malmo_port_pool_size = int(payload["malmo_port_pool_size"])
    malmo_port_stride = int(payload["malmo_port_stride"])
    malmo_port: Optional[int] = None
    group_id = str(payload["group_id"])
    group_sample_index = int(payload["group_sample_index"])
    env = None
    vpt_policy = None
    vpt_states: Dict[str, Optional[List[torch.Tensor]]] = {}
    policy_condition: Optional[Dict[str, Any]] = None

    phase_counts: Counter[str] = Counter()
    phase_reward_sum: Counter[str] = Counter()
    phase_attempts: Counter[str] = Counter()
    phase_attempt_successes: Counter[str] = Counter()
    phase_attempt_failures: Counter[str] = Counter()
    phase_resets: Counter[str] = Counter()
    latents: List[np.ndarray] = []
    aux_rows: List[np.ndarray] = []
    base_buttons: List[np.ndarray] = []
    base_camera: List[np.ndarray] = []
    action_buttons: List[np.ndarray] = []
    action_camera: List[np.ndarray] = []
    old_logprobs: List[np.ndarray] = []
    vpt_images: List[np.ndarray] = []
    rewards: List[float] = []
    voxel_request_count = 0
    failure_reason: Optional[str] = None
    phase_end_checkpoint: Dict[str, Any] = {}
    timeout_handler = arm_episode_timeout(phase_step_cap)
    demo_video: Optional[Dict[str, Any]] = None
    try:
        stagger_worker_start(
            float(payload["worker_start_stagger_seconds"]),
            episode_index,
        )
        central_vpt = central_vpt_enabled(payload)
        if not central_vpt and not script_phase:
            device = resolve_rollout_device(
                str(payload["device"]),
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
            apply_checkpoint_vpt_state(vpt_policy, payload["checkpoint"])
        env, obs, info, runtime_args, checkpoint_data = init_worker_episode(
            seed,
            phase_step_cap,
            payload["simulator_jar"],
            request_voxels,
            payload["voxel_range"],
            int(payload["voxel_feature_interval"]),
            int(payload["voxel_feature_cache_ttl"]),
            target_phase,
            start_checkpoint or None,
            malmo_port_base,
            malmo_port_pool_size,
            malmo_port_stride,
            episode_index,
            payload["benchmark_case"],
        )
        policy_condition = observation_policy_condition(obs)
        malmo_port = int(getattr(runtime_args, "malmo_port", 0) or 0) or None
        seed = int(info.get("seed") or seed)
        demo_video = _maybe_start_demo_video(payload, seed, episode_index, target_phase)
        phase_state: Optional[Dict[str, Any]] = None
        initial_vpt_state = (
            load_vpt_recurrent_state(start_vpt_state_path, device=str(vpt_policy.device))
            if start_vpt_state_path and not central_vpt and not script_phase
            else None
        )
        vpt_states = {target_phase: initial_vpt_state}
        local_steps = 0
        checkpoint_index = episode_index

        while local_steps < phase_step_cap:
            _capture_demo_video_frame(demo_video, obs, local_steps)
            if curriculum_success(info, runtime_config):
                break
            prev_info = dict(info)
            if not phase_attempts.get(target_phase):
                phase_attempts[target_phase] = 1
            if phase_state is None or int(phase_state.get("phase_step", -1)) != int(local_steps):
                phase_state = build_phase_state(target_phase, info, phase_state, local_steps, runtime_config)
            phase = target_phase
            aux = dynamic_aux_features(info, str(phase_state["phase"]), phase_state, runtime_config)
            if script_phase:
                next_vpt_state = vpt_states.get(phase)
                from self_evolution.components.spec_modes.tree.runtime import SelectorContext

                benchmark_case = info.get("benchmark_case")
                benchmark_case = benchmark_case if isinstance(benchmark_case, Mapping) else {}
                action, updated_memory = tree_cursor.script_action(
                    phase,
                    SelectorContext(
                        task_name=(
                            str(benchmark_case["task_name"])
                            if benchmark_case
                            else str(payload["task_name"])
                        ),
                        obs=obs,
                        env_info=info,
                        state={"policy_recurrent_state": next_vpt_state},
                        memory=script_memory,
                    ),
                )
                script_memory.clear()
                script_memory.update(updated_memory)
            else:
                with torch.inference_mode():
                    if central_vpt:
                        action, next_vpt_state, transition = sample_with_central_vpt(
                            payload,
                            episode_index=episode_index,
                            phase=phase,
                            obs=obs,
                            aux=aux,
                            reset_state=vpt_states.get(phase) is None,
                            deterministic=deterministic,
                            collect_vpt_input=collect_vpt_input,
                            predict_value=False,
                        )
                    else:
                        action, next_vpt_state, transition = sample_with_policy(
                            vpt_policy,
                            obs,
                            aux,
                            vpt_states.get(phase),
                            deterministic=deterministic,
                            collect_vpt_input=collect_vpt_input,
                        )
            vpt_states[phase] = next_vpt_state

            step_request_voxels = bool(request_voxels)
            if (
                not step_request_voxels
                and phase_signal_request_interval > 0
                and local_steps % phase_signal_request_interval == 0
            ):
                step_request_voxels = True
            if step_request_voxels:
                voxel_request_count += 1
            obs, info, step_result = step_env(
                env,
                runtime_args,
                info,
                action,
                step_request_voxels,
            )
            local_steps += 1
            _capture_demo_video_frame(demo_video, obs, local_steps)
            phase_state = build_phase_state(target_phase, info, phase_state, local_steps, runtime_config)
            reward_info = dynamic_phase_reward(phase, prev_info, info, phase_state, action, runtime_config)
            reward = float(reward_info.reward)

            script_complete = True
            if tree_cursor is not None and tree_cursor.executor(phase).get("type") == "script":
                from self_evolution.components.spec_modes.tree.runtime import SelectorContext

                benchmark_case = info.get("benchmark_case")
                benchmark_case = benchmark_case if isinstance(benchmark_case, Mapping) else {}
                script_complete = tree_cursor.script_complete(
                    phase,
                    SelectorContext(
                        task_name=(
                            str(benchmark_case["task_name"])
                            if benchmark_case
                            else str(payload["task_name"])
                        ),
                        obs=obs,
                        env_info=info,
                        state={"policy_recurrent_state": next_vpt_state},
                        memory=script_memory,
                    ),
                )
            if reward_info.success and not script_complete:
                reward = 0.0

            phase_counts[phase] += 1
            phase_reward_sum[phase] += reward
            if collect_trajectory:
                latents.append(transition["latent"])
                aux_rows.append(transition["aux"])
                base_buttons.append(transition["base_buttons"])
                base_camera.append(transition["base_camera"])
                action_buttons.append(transition["buttons"])
                action_camera.append(transition["camera"])
                old_logprobs.append(transition["old_logprob"])
                if collect_vpt_input and "vpt_image" in transition:
                    vpt_images.append(transition["vpt_image"])
                rewards.append(reward)

            if reward_info.success and script_complete:
                phase_attempt_successes[phase] += 1
                if not phase_end_checkpoint:
                    if save_phase_end_checkpoint and claim_phase_end_checkpoint_save(checkpoint_output_dir, checkpoint_claim_key):
                        phase_end_checkpoint = write_phase_end_checkpoint(
                            checkpoint_output_dir,
                            env,
                            seed,
                            phase,
                            int(info.get("step", 0) or 0),
                            info,
                            checkpoint_index,
                        )
                        if script_phase:
                            phase_end_checkpoint["vpt_state_path"] = ""
                        else:
                            phase_end_checkpoint = attach_phase_end_vpt_state(
                                phase_end_checkpoint,
                                payload=payload,
                                episode_index=episode_index,
                                phase=phase,
                                state=next_vpt_state,
                            )
                        checkpoint_index += 1
                    elif preexisting_checkpoint_skip_reason:
                        checkpoint_skip_reason = preexisting_checkpoint_skip_reason
                    elif not checkpoint_skip_reason:
                        checkpoint_skip_reason = "seed_checkpoint_save_already_claimed"
                    break
            if reward_info.done and not reward_info.success:
                phase_attempt_failures[phase] += 1
                phase_resets[phase] += 1
                failure_reason = reward_info.failure_reason or failure_reason
                break

            if curriculum_success(info, runtime_config):
                break
            if step_result.get("terminated") or step_result.get("truncated") or info.get("done"):
                failure_reason = info.get("failure_reason") or "env_done"
                break

        if phase_attempts.get(target_phase) and not phase_attempt_successes.get(target_phase) and not phase_attempt_failures.get(target_phase):
            phase_attempt_failures[target_phase] += 1
        success = curriculum_success(info, runtime_config)
        result: Dict[str, Any] = {
            "seed": seed,
            "episode_index": int(episode_index),
            "malmo_port": malmo_port,
            "group_id": group_id,
            "group_sample_index": int(group_sample_index),
            "success": bool(success),
            "steps": int(local_steps),
            "global_step": int(info.get("step", 0) or 0),
            "max_steps": int(max_steps),
            "phase_step_cap": int(phase_step_cap),
            "voxel_request_count": int(voxel_request_count),
            "phase_signal_request_interval": int(phase_signal_request_interval),
            "target_phase": target_phase,
            "start_mode": "checkpoint" if start_checkpoint else "fresh_start",
            "start_checkpoint": start_checkpoint or None,
            "start_vpt_state_path": start_vpt_state_path or None,
            "start_state_entry": start_entry if start_checkpoint else None,
            "start_checkpoint_kind": checkpoint_data.get("checkpoint_kind") if isinstance(checkpoint_data, Mapping) else None,
            "benchmark_case": dict(info.get("benchmark_case") or {}),
            "target_phase_attempts": int(phase_attempts.get(target_phase, 0)),
            "target_phase_successes": int(phase_attempt_successes.get(target_phase, 0)),
            "target_phase_failures": int(phase_attempt_failures.get(target_phase, 0)),
            "target_phase_resets": int(phase_resets.get(target_phase, 0)),
            "target_phase_episode_attempted": bool(phase_attempts.get(target_phase, 0)),
            "target_phase_episode_success": bool(phase_attempt_successes.get(target_phase, 0)),
            "target_phase_reward_sum": float(phase_reward_sum.get(target_phase, 0.0)),
            "episode_score": float(sum(rewards) if rewards else phase_reward_sum.get(target_phase, 0.0)),
            "phase_counts": dict(phase_counts),
            "phase_reward_sum": {key: float(value) for key, value in phase_reward_sum.items()},
            "phase_attempts": dict(phase_attempts),
            "phase_attempt_successes": dict(phase_attempt_successes),
            "phase_attempt_failures": dict(phase_attempt_failures),
            "phase_resets": dict(phase_resets),
            "phase_end_checkpoint_path": phase_end_checkpoint.get("checkpoint_path"),
            "phase_end_vpt_state_path": phase_end_checkpoint.get("vpt_state_path"),
            "phase_end_checkpoint_entry": (
                make_start_state_entry(
                    str(phase_end_checkpoint.get("checkpoint_path")),
                    vpt_state_path=str(phase_end_checkpoint.get("vpt_state_path")),
                    metadata={
                        "curriculum_id": str(
                            payload["phase_runtime_config"][
                                "__curriculum_id__"
                            ]
                        ),
                        "phase": phase,
                        "seed": int(seed),
                        "episode_index": int(episode_index),
                        "epoch_index": int(payload["epoch_index"]),
                        "global_step": int(info.get("step", 0) or 0),
                        "benchmark_case": dict(info.get("benchmark_case") or {}),
                        "selector_context": {
                            "task_name": str(
                                (
                                    dict(info.get("benchmark_case") or {}).get(
                                        "task_name"
                                    )
                                    if isinstance(
                                        info.get("benchmark_case"),
                                        Mapping,
                                    )
                                    else ""
                                )
                                or payload["task_name"]
                            ),
                            "memory": dict(script_memory),
                        },
                    },
                )
                if phase_end_checkpoint.get("checkpoint_path")
                else None
            ),
            "phase_end_checkpoint_kind": phase_end_checkpoint.get("checkpoint_kind"),
            "phase_end_checkpoint_world_path": phase_end_checkpoint.get("world_path"),
            "phase_end_checkpoint_skip_reason": checkpoint_skip_reason or None,
            "failure_reason": None
            if success or phase_attempt_successes.get(target_phase, 0)
            else (failure_reason or info.get("failure_reason") or "postcondition_failed"),
        }
        if collect_trajectory and rewards:
            result["trajectory"] = {
                "latent": np.stack(latents).astype(np.float16),
                "aux": np.stack(aux_rows).astype(np.float32),
                "base_buttons": np.stack(base_buttons).astype(np.float16),
                "base_camera": np.stack(base_camera).astype(np.float16),
                "buttons": np.stack(action_buttons).astype(np.int64),
                "camera": np.stack(action_camera).astype(np.int64),
                "old_logprob": np.stack(old_logprobs).astype(np.float32),
                "reward": np.asarray(rewards, dtype=np.float32),
            }
            if policy_condition is not None:
                result["trajectory"]["policy_condition"] = dict(policy_condition)
            if collect_vpt_input and vpt_images:
                result["trajectory"]["vpt_image"] = np.stack(vpt_images).astype(np.uint8)
        result.update(_finish_demo_video(demo_video))
        return result
    finally:
        clear_episode_timeout(timeout_handler)
        if env is not None:
            close_worker_env(env)
        vpt_states.clear()
        vpt_policy = None
        if central_vpt_enabled(payload) and not script_phase:
            clear_central_vpt_episode_state(payload, episode_index)
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()


def _maybe_start_demo_video(payload: Mapping[str, Any], seed: int, episode_index: int, label: str) -> Optional[Dict[str, Any]]:
    probability = float(payload["demo_video_prob"])
    if probability <= 0.0:
        return None
    if random.SystemRandom().random() >= min(1.0, probability):
        return None
    root = str(payload["demo_video_dir"]).strip()
    if not root:
        return None
    epoch_index = int(payload["epoch_index"])
    sample_index = int(payload["group_sample_index"])
    video_dir = Path(root) / f"epoch_{epoch_index:04d}"
    safe_label = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(label))
    stem = f"{safe_label}_seed_{int(seed)}_episode_{int(episode_index)}_sample_{sample_index}"
    return {
        "path": video_dir / f"{stem}.mp4",
        "gif_path": video_dir / f"{stem}.gif",
        "frames": [],
        "captured_steps": set(),
        "frame_interval": int(payload["demo_video_frame_interval"]),
        "fps": float(payload["demo_video_fps"]),
        "max_frames": int(payload["demo_video_max_frames"]),
    }


def _capture_demo_video_frame(demo_video: Optional[Dict[str, Any]], obs: Any, step: int, *, force: bool = False) -> None:
    if demo_video is None:
        return
    step_index = int(step)
    if not force and step_index % int(demo_video["frame_interval"]) != 0:
        return
    captured_steps = demo_video.setdefault("captured_steps", set())
    if step_index in captured_steps:
        return
    frames = demo_video["frames"]
    max_frames = int(demo_video.get("max_frames", 0) or 0)
    if max_frames > 0 and len(frames) >= max_frames:
        return
    frame = extract_frame(obs)
    if frame is not None:
        frames.append(np.asarray(frame, dtype=np.uint8))
        captured_steps.add(step_index)


def _write_demo_video_mp4(path: Path, frames: Sequence[np.ndarray], fps: float) -> None:
    first = _demo_video_frame_array(frames[0])
    height, width = first.shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{float(fps):g}",
        "-i",
        "-",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    subprocess.run(
        cmd,
        input=b"".join(_demo_video_frame_array(frame).tobytes() for frame in frames),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _demo_video_frame_array(frame: np.ndarray) -> np.ndarray:
    array = np.asarray(frame, dtype=np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.shape[2] == 4:
        array = array[:, :, :3]
    return np.ascontiguousarray(array)


def _finish_demo_video(demo_video: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if demo_video is None:
        return {
            "demo_video": None,
            "demo_video_error": None,
            "demo_video_frame_count": 0,
        }
    frames = list(demo_video.get("frames") or [])
    result: Dict[str, Any] = {
        "demo_video": None,
        "demo_video_error": None,
        "demo_video_frame_count": int(len(frames)),
    }
    if not frames:
        return result
    path = Path(demo_video["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_demo_video_mp4(path, frames, float(demo_video["fps"]))
    result["demo_video"] = str(path)
    return result


def strip_trajectory(result: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key != "trajectory"}


def run_online_epoch(
    args: argparse.Namespace,
    checkpoint: str,
    head_name: str,
    *,
    epoch_index: int,
    seed_pool: Sequence[int],
    start_checkpoints: Any,
    checkpoint_output_dir: Path,
    collect_trajectory: bool,
    executor: Optional[ProcessPoolExecutor] = None,
) -> List[Dict[str, Any]]:
    checkpoint_for_workers = stage_file_for_workers(checkpoint, args)
    start_index = start_state_pool_index(start_checkpoints)
    start_pool = list(start_index.values())
    if start_pool:
        sample_count = int(args.num_seeds)
        selected_starts = (
            random.sample(start_pool, sample_count)
            if len(start_pool) >= sample_count
            else random.choices(start_pool, k=sample_count)
        )
        start_specs = []
        for entry in selected_starts:
            seed = int(
                json.loads(
                    Path(start_state_checkpoint(entry)).read_text(encoding="utf-8")
                )["checkpoint_source_seed"]
            )
            start_specs.append((seed, entry))
    else:
        start_specs = [
            (seed, None)
            for seed in random.SystemRandom().sample(
                [int(seed) for seed in seed_pool],
                int(args.num_seeds),
            )
        ]
    payloads = []
    episode_count = len(start_specs) * int(args.group_size)
    malmo_port_stride = min(int(args.num_workers), episode_count)
    malmo_port_base = int(args.malmo_port_base)
    malmo_port_pool_size = int(args.malmo_port_pool_size)
    demo_video_prob = float(args.demo_video_prob)
    demo_video_dir = str(args.demo_video_dir)
    worker_kind = "phase"
    max_steps = int(phase_timeout(head_name, args.phase_runtime_config))
    for group_index, (seed, raw_start_entry) in enumerate(start_specs):
        start_entry = normalize_start_state_entry(raw_start_entry or "")
        start_checkpoint = start_state_checkpoint(start_entry)
        selected_benchmark_case = select_benchmark_case(
            benchmark_config(args.phase_runtime_config),
            episode_index=group_index * int(args.group_size),
            episode_seed=int(seed),
            inherited_case=inherited_benchmark_case(start_entry),
        )
        group_id = str(start_checkpoint or seed)
        for sample_index in range(int(args.group_size)):
            episode_index = group_index * int(args.group_size) + sample_index
            benchmark_case = (
                selected_benchmark_case
                if start_checkpoint
                else select_benchmark_case(
                    benchmark_config(args.phase_runtime_config),
                    episode_index=episode_index,
                    episode_seed=int(seed),
                )
            )
            curriculum_spec = args.curriculum_spec_data
            if isinstance(curriculum_spec, Mapping) and str(curriculum_spec.get("spec_mode") or "") == "tree":
                from self_evolution.components.spec_modes.tree.routing import phase_accepts_context
                from self_evolution.components.spec_modes.tree.runtime import SelectorContext

                case = benchmark_case if isinstance(benchmark_case, Mapping) else {}
                selector_context = SelectorContext(
                    task_name=str(
                        case.get("task_name") or args.task_name
                    ),
                    env_info={"benchmark_case": dict(case)},
                    state=dict(start_entry.get("state") or {}),
                    memory=dict((start_entry.get("metadata") or {}).get("memory") or {}),
                )
                routed_target = str((start_entry.get("metadata") or {}).get("target_phase") or "")
                if not (start_checkpoint and routed_target == head_name) and not phase_accepts_context(curriculum_spec, head_name, selector_context):
                    continue
            benchmark_claim_suffix = (
                f":{benchmark_case.get('task_index')}" if benchmark_case else ""
            )
            payloads.append(
                {
                    "worker_kind": worker_kind,
                    "task_name": str(args.task_name),
                    "policy_train_scope": str(args.policy_train_scope),
                    "seed": seed,
                    "episode_index": episode_index,
                    "epoch_index": int(epoch_index),
                    "malmo_port_base": int(malmo_port_base),
                    "malmo_port_pool_size": int(malmo_port_pool_size),
                    "malmo_port_stride": int(malmo_port_stride),
                    "group_id": group_id,
                    "group_sample_index": sample_index,
                    "checkpoint": checkpoint_for_workers,
                    "start_state_entry": start_entry if start_checkpoint else None,
                    "target_phase": head_name,
                    "save_phase_end_checkpoint": True,
                    "phase_end_checkpoint_skip_reason": "",
                    "phase_end_checkpoint_claim_key": f"{head_name}:{int(seed)}{benchmark_claim_suffix}",
                    "benchmark_case": benchmark_case or None,
                    "demo_video_prob": float(demo_video_prob),
                    "demo_video_dir": demo_video_dir,
                    "demo_video_frame_interval": int(args.demo_video_frame_interval),
                    "demo_video_fps": float(args.demo_video_fps),
                    "demo_video_max_frames": int(args.demo_video_max_frames),
                    "vpt_model_path": args.vpt_model_path,
                    "vpt_weights_path": args.vpt_weights_path,
                    "policy_backend": str(args.policy_backend),
                    "steve1_model_path": args.steve1_model_path,
                    "max_steps": int(max_steps),
                    "simulator_jar": args.simulator_jar,
                    "torch_threads": int(args.torch_threads),
                    "worker_start_stagger_seconds": float(args.worker_start_stagger_seconds),
                    "voxel_range": list(args.voxel_range),
                    "voxel_feature_interval": int(
                        args.voxel_feature_interval
                    ),
                    "voxel_feature_cache_ttl": int(
                        args.voxel_feature_cache_ttl
                    ),
                    "no_request_voxels": bool(args.no_request_voxels),
                    "phase_signal_request_interval": int(args.phase_signal_request_interval),
                    "phase_runtime_config": dict(args.phase_runtime_config),
                    "self_evolution_tree_spec": (
                        dict(curriculum_spec)
                        if isinstance(curriculum_spec, Mapping) and str(curriculum_spec.get("spec_mode") or "") == "tree"
                        else None
                    ),
                    "deterministic": bool(args.deterministic_rollout),
                    "collect_trajectory": bool(collect_trajectory),
                    "device": str(args.rollout_device),
                    "rollout_vpt_actor_count": int(args.rollout_vpt_actor_count),
                    "checkpoint_output_dir": str(checkpoint_output_dir),
                }
            )
    def collect(submit_executor: ProcessPoolExecutor) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        pending = {
            submit_executor.submit(_phase_episode_worker, payload): (payload, 0)
            for payload in payloads
        }
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                payload, retry_count = pending.pop(future)
                try:
                    result = future.result()
                except TimeoutError as error:
                    retry_count += 1
                    if retry_count >= 3:
                        raise
                    print(
                        json.dumps(
                            {
                                "episode_index": int(payload["episode_index"]),
                                "error": f"{type(error).__name__}: {error}",
                                "rollout_episode_retry": retry_count,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    pending[
                        submit_executor.submit(_phase_episode_worker, payload)
                    ] = (payload, retry_count)
                    continue
                results.append(result)
                print(json.dumps(strip_trajectory(result), sort_keys=True), flush=True)
        return results

    if executor is not None:
        return collect(executor)

    workers = min(int(args.num_workers), len(payloads))
    with rollout_executor(args, workers) as local_executor:
        results = collect(local_executor)
    return results


def usable_phase_end_checkpoints(results: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for result in results:
        path = result.get("phase_end_checkpoint_path")
        if not path:
            continue
        entries.append(normalize_start_state_entry(result["phase_end_checkpoint_entry"]))
    return entries


def _checkpoint_source_key(value: Any) -> str:
    text = start_state_checkpoint(value)
    data = json.loads(Path(text).read_text(encoding="utf-8"))
    checkpoint_info = data.get("info") if isinstance(data.get("info"), Mapping) else {}
    benchmark_case = (
        checkpoint_info.get("benchmark_case")
        if isinstance(checkpoint_info.get("benchmark_case"), Mapping)
        else {}
    )
    if benchmark_case.get("task_name"):
        return "benchmark:{suite}:{task}:{config_seed}".format(
            suite=str(benchmark_case.get("suite") or ""),
            task=str(benchmark_case["task_name"]),
            config_seed=str(benchmark_case.get("config_seed") or ""),
        )
    for key in ("checkpoint_source_seed", "seed"):
        value = data.get(key)
        if value is not None:
            return f"seed:{int(value)}"
    return text


def _delete_checkpoint_artifact(value: Any) -> bool:
    # This is resource cleanup for entries evicted from a bounded pool. Cleanup
    # remains best-effort so an already-removed file does not mask training.
    if isinstance(value, Mapping):
        entry = normalize_start_state_entry(value)
        checkpoint_path = Path(start_state_checkpoint(entry))
        vpt_state_path = start_state_vpt_path(entry)
    else:
        entry = {}
        checkpoint_path = Path(str(value or ""))
        vpt_state_path = ""
    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    deleted = False
    if not vpt_state_path:
        state = data.get("state")
        vpt = state.get("vpt") if isinstance(state, Mapping) else None
        if isinstance(vpt, Mapping):
            vpt_state_path = str(vpt.get("path") or "")
    if vpt_state_path:
        Path(vpt_state_path).unlink(missing_ok=True)
        deleted = True
    checkpoint_parent = checkpoint_path.parent.resolve()

    for key in ("world_path", "restore_checkpoint_path"):
        value = data.get(key)
        if not value:
            continue
        world_path = Path(str(value))
        candidates = [world_path]
        if world_path.name == "world":
            candidates.insert(0, world_path.parent)
        for candidate in candidates:
            resolved = candidate.resolve()
            if checkpoint_parent not in resolved.parents:
                continue
            if resolved.is_dir():
                shutil.rmtree(resolved, ignore_errors=True)
                deleted = True
                break
            if resolved.is_file():
                resolved.unlink(missing_ok=True)
                deleted = True
                break

    checkpoint_path.unlink(missing_ok=True)
    deleted = True
    return deleted


def extend_start_state_pool(pool: Any, new_entries: Any, target_size: int) -> Dict[str, Dict[str, Any]]:
    combined = list(start_state_pool_index(pool).values()) + list(start_state_pool_index(new_entries).values())
    merged, removed_entries = merge_checkpoint_entries(
        (
            (
                _checkpoint_source_key(entry),
                start_state_checkpoint(entry),
                entry,
            )
            for entry in combined
        ),
        target_size=int(target_size),
    )
    kept_paths = set(merged)
    removed_by_path = {start_state_checkpoint(entry): entry for entry in removed_entries}
    for removed_path, removed in removed_by_path.items():
        if removed_path not in kept_paths:
            _delete_checkpoint_artifact(removed)
    return merged
