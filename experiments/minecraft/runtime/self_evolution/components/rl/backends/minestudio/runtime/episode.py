"""Small runtime helpers shared by MineStudio rollout and evaluation."""

from __future__ import annotations

import argparse
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .core import (
    json_safe,
    merge_environment_info,
    normalize_action,
    with_voxel_request,
)
from ..benchmarks import merge_benchmark_info


CAMERA_NULL = 60


def extract_frame(observation: Any) -> Optional[np.ndarray]:
    if isinstance(observation, Mapping):
        observation = observation.get("image", observation.get("pov"))
    if observation is None:
        return None
    frame = np.asarray(observation)
    if frame.ndim == 3 and frame.shape[-1] in {3, 4}:
        return frame[..., :3].astype(np.uint8)
    return None


def limit_torch_cpu_threads(threads: int) -> None:
    torch.set_num_threads(int(threads))
    if torch.get_num_interop_threads() != int(threads):
        torch.set_num_interop_threads(int(threads))


def runtime_args(
    seed: int,
    max_steps: int,
    simulator_jar: Optional[str],
    request_voxels: bool,
    voxel_range: Sequence[int],
    voxel_feature_interval: int,
    voxel_feature_cache_ttl: int,
    malmo_port: Optional[int] = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        mode="checkpoint_start",
        target_skill="collect_logs",
        checkpoint=None,
        checkpoint_list=None,
        seed_list=None,
        run_name="models_collect_logs",
        seed=int(seed),
        num_rollouts=1,
        num_workers=1,
        validation_type="debug",
        save_frames=False,
        frame_interval=10,
        save_failure_frame=False,
        render_video=False,
        video_fps=10.0,
        save_final_checkpoint=False,
        max_steps=int(max_steps),
        supervise_interval=500,
        voxel_range=list(voxel_range),
        voxel_feature_interval=int(voxel_feature_interval),
        voxel_feature_cache_ttl=int(voxel_feature_cache_ttl),
        save_voxel_training_samples=False,
        voxel_training_sample_interval=10,
        worker_start_stagger_seconds=0.0,
        eager_vpt_init=False,
        vpt_cuda_device=None,
        simulator_jar=simulator_jar,
        malmo_port=malmo_port,
        dry_run=False,
        save_dry_run_log=False,
        smoke=False,
        debug=False,
        debug_video=False,
        underpowered_validation=True,
        model_request_voxels=bool(request_voxels),
    )


def step_env(
    env: Any,
    args: argparse.Namespace,
    info: Dict[str, Any],
    action: Mapping[str, Any],
    request_voxels: bool,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    env_action = with_voxel_request(
        normalize_action(dict(action)),
        args.voxel_range,
        bool(request_voxels),
    )
    if dict(info.get("benchmark_case") or {}).get("adaptive_codex_evidence"):
        env_action["mobs"] = [-16, 16, -8, 8, -16, 16]
    obs, reward, terminated, truncated, env_info = env.step(env_action)
    next_info = {
        **info,
        "step": int(info.get("step", 0) or 0) + 1,
        "reward": json_safe(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    next_info = merge_environment_info(
        next_info,
        env_info,
        args,
        allow_voxel_update=True,
    )
    next_info = merge_benchmark_info(next_info, env_info)
    if terminated or truncated:
        next_info["done"] = True
        next_info["failure_reason"] = (
            next_info.get("failure_reason") or "unknown"
        )
    return obs, next_info, {
        "reward": reward,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
