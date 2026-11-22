#!/usr/bin/env python3
"""Online PPO curriculum training for MineStudio policies."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from self_evolution.components.rl.artifacts import (
    read_policy_init_checkpoint_map,
)
from self_evolution.components.rl.runtime.arguments import boolean_argument

from ..benchmarks import summarize_benchmark_results
from ..tasks.dynamic_phase import (
    TASK_FILE_NAMES,
    curriculum_runtime_config,
    dynamic_task_plan,
    task_contract,
)
from ..model.policy_backend import (
    POLICY_BACKENDS,
    load_policy,
)
from ..model.task_heads import attach_task_heads, task_head_bank
from ..model.vpt_actor import (
    VPT_TRAIN_SCOPES,
    load_vpt_state_from_checkpoint,
    save_checkpoint,
    set_vpt_train_scope,
    vpt_trainable_parameters,
)
from ..rollout.episode_runtime import (
    central_vpt_actor_devices,
    central_vpt_actor_estimated_bytes,
    random_seed_list,
    rollout_executor,
    visible_cuda_count,
)
from ..rollout.workers import (
    extend_start_state_pool,
    run_online_epoch,
    strip_trajectory,
    usable_phase_end_checkpoints,
)
from ....checkpoint_pool import (
    start_state_pool_index,
    start_state_pool_manifest,
)
from ..utils.cuda_memory import (
    prewarm_cuda_cache,
    prewarm_cuda_cache_leaving_headroom,
    prewarm_cuda_cache_to_target_leaving_headroom,
)
from ....phase_result import (
    BlockStopConfig,
    BlockStopState,
    build_phase_result,
)
from ....validation_bootstrap import (
    build_validation_prefix,
    validation_phase_rates,
)
from . import tracking
from .ppo import concat_ppo_trajectories, train_ppo_policy


@dataclass
class BestCheckpointState:
    metric_name: str = "target_phase_success_rate"
    metric_value: float = float("-inf")
    checkpoint: str = ""
    optimizer_checkpoint: str = ""
    train_head: str = ""
    epoch: int = 0
    global_epoch: int = 0

    def to_dict(self) -> Dict[str, Any]:
        metric_value = float(self.metric_value) if math.isfinite(float(self.metric_value)) else None
        return {
            "metric_name": self.metric_name,
            "metric_value": metric_value,
            "checkpoint": self.checkpoint,
            "optimizer_checkpoint": self.optimizer_checkpoint,
            "train_head": self.train_head,
            "epoch": int(self.epoch),
            "global_epoch": int(self.global_epoch),
        }


def _build_policy_optimizers(vpt_policy: torch.nn.Module, args: argparse.Namespace) -> Dict[str, torch.optim.Optimizer]:
    include_value_head = str(args.rl_algorithm) == "ppo"
    params = vpt_trainable_parameters(vpt_policy, args.policy_train_scope, include_value_head=include_value_head)
    if getattr(args, "critic_lr", None) is not None:
        trainable = {id(param) for param in params}
        backbone, heads, critic = [], [], []
        for name, param in vpt_policy.named_parameters():
            if id(param) not in trainable:
                continue
            if name.startswith("value_head.") or (name.startswith("task_heads.") and ".value." in name):
                critic.append(param)
            elif name.startswith("task_heads."):
                heads.append(param)
            else:
                backbone.append(param)
        params = [
            {"params": group, "lr": float(lr), "name": name}
            for name, group, lr in (
                ("backbone", backbone, args.vpt_lr),
                ("heads", heads, args.task_head_lr),
                ("critic", critic, args.critic_lr),
            )
            if group
        ]
    elif task_head_bank(vpt_policy) is not None and str(args.policy_train_scope) != "task_heads":
        trainable = {id(param) for param in params}
        backbone, heads = [], []
        for name, param in vpt_policy.named_parameters():
            if id(param) in trainable:
                (heads if name.startswith(("task_heads.", "value_head.")) else backbone).append(param)
        params = [
            {"params": backbone, "lr": float(args.vpt_lr), "name": "backbone"},
            {"params": heads, "lr": float(args.task_head_lr), "name": "heads"},
        ]
    return {
        "policy": torch.optim.AdamW(
            params,
            lr=float(args.vpt_lr),
            weight_decay=float(args.vpt_weight_decay),
        )
    }


def clone_policy_head(
    vpt_policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    parent_index: int,
) -> int:
    """Keep existing Adam state and initialize only a newly cloned head."""
    bank = task_head_bank(vpt_policy)
    index = bank.clone_head(parent_index)
    group = next(group for group in optimizer.param_groups if group.get("name") == "heads")
    critic_group = next((group for group in optimizer.param_groups if group.get("name") == "critic"), None)
    if critic_group is None:
        group["params"].extend(bank.heads[index].parameters())
    else:
        for name, param in bank.heads[index].named_parameters():
            (critic_group if name.startswith("value.") else group)["params"].append(param)
    return index


def _optimizer_hparam_metrics(optimizer: torch.optim.Optimizer) -> Dict[str, float]:
    groups = list(optimizer.param_groups)
    if not groups:
        return {}
    lrs = [float(group.get("lr", 0.0) or 0.0) for group in groups]
    weight_decays = [float(group.get("weight_decay", 0.0) or 0.0) for group in groups]
    metrics = {
        "learning_rate": float(lrs[0]),
        "weight_decay": float(weight_decays[0]),
    }
    metrics.update({
        f"learning_rate_{group['name']}": float(group["lr"])
        for group in groups if "name" in group
    })
    if len(groups) > 1:
        metrics.update(
            {
                "learning_rate_min": float(min(lrs)),
                "learning_rate_max": float(max(lrs)),
                "weight_decay_min": float(min(weight_decays)),
                "weight_decay_max": float(max(weight_decays)),
            }
        )
    return metrics


def _epoch_training_args(args: argparse.Namespace, global_epoch: int) -> Tuple[argparse.Namespace, Dict[str, float]]:
    base_kl_coef = float(args.kl_coef)
    kl_coef_decay = float(args.kl_coef_decay)
    effective_kl_coef = base_kl_coef * (kl_coef_decay ** max(0, int(global_epoch) - 1))
    base_pretrained_kl_coef = float(args.pretrained_kl_coef)
    pretrained_kl_coef_decay = float(args.pretrained_kl_coef_decay)
    effective_pretrained_kl_coef = base_pretrained_kl_coef * (pretrained_kl_coef_decay ** max(0, int(global_epoch) - 1))
    train_args = copy.copy(args)
    train_args.kl_coef = effective_kl_coef
    train_args.pretrained_kl_coef = effective_pretrained_kl_coef
    return train_args, {
        "kl_coef_base": base_kl_coef,
        "kl_coef_decay": kl_coef_decay,
        "effective_kl_coef": effective_kl_coef,
        "pretrained_kl_coef_base": base_pretrained_kl_coef,
        "pretrained_kl_coef_decay": pretrained_kl_coef_decay,
        "effective_pretrained_kl_coef": effective_pretrained_kl_coef,
    }


def _apply_optimizer_hparams_from_args(
    optimizers: Mapping[str, torch.optim.Optimizer],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    lr = float(args.vpt_lr)
    weight_decay = float(args.vpt_weight_decay)
    group_count = 0
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            if group.get("name") == "critic":
                group["lr"] = float(args.critic_lr)
            else:
                group["lr"] = float(args.task_head_lr) if group.get("name") == "heads" else lr
            group["weight_decay"] = weight_decay
            group_count += 1
    return {
        "optimizer_hparams_source": "args_after_resume",
        "optimizer_hparam_group_count": int(group_count),
        "optimizer_hparam_learning_rate": lr,
        "optimizer_hparam_weight_decay": weight_decay,
    }


def _prepare_optimizer_hparams_after_resume(
    optimizers: Mapping[str, torch.optim.Optimizer],
    args: argparse.Namespace,
    optimizer_resume: Mapping[str, Any],
) -> Dict[str, Any]:
    if bool(optimizer_resume.get("optimizer_resumed")) and not bool(
        args.override_optimizer_hparams
    ):
        metrics = _optimizer_hparam_metrics(next(iter(optimizers.values())))
        return {
            "optimizer_hparams_source": "optimizer_checkpoint",
            "optimizer_hparam_group_count": int(sum(len(optimizer.param_groups) for optimizer in optimizers.values())),
            "optimizer_hparam_learning_rate": metrics.get("learning_rate"),
            "optimizer_hparam_weight_decay": metrics.get("weight_decay"),
        }
    return _apply_optimizer_hparams_from_args(optimizers, args)


def save_optimizer_checkpoint(path: str | Path, optimizers: Mapping[str, torch.optim.Optimizer], metadata: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "optimizer_state_dicts": {
                head: optimizer.state_dict()
                for head, optimizer in optimizers.items()
            },
            "metadata": dict(metadata),
        },
        path,
    )


def _optimizer_checkpoint_for_model(model_checkpoint: str | Path) -> Path:
    return Path(model_checkpoint).with_name("optimizer_latest.pt")


def load_optimizer_checkpoint(
    model_checkpoint: str | Path,
    optimizers: Mapping[str, torch.optim.Optimizer],
    *,
    device: str,
) -> Dict[str, Any]:
    candidate = _optimizer_checkpoint_for_model(model_checkpoint)
    checkpoint = torch.load(candidate, map_location=device)
    raw_states = checkpoint["optimizer_state_dicts"]
    for head, optimizer in optimizers.items():
        optimizer.load_state_dict(raw_states[head])
    return {
        "optimizer_resumed": True,
        "optimizer_checkpoint": str(candidate),
        "optimizer_loaded_heads": list(optimizers),
    }


_USE_ARGS_CHECKPOINT = object()


def _init_train_vpt_policy(
    args: argparse.Namespace,
    device: str,
    *,
    checkpoint_path: Any = _USE_ARGS_CHECKPOINT,
) -> torch.nn.Module:
    policy = load_policy(
        str(args.policy_backend),
        device=device,
        vpt_model_path=args.vpt_model_path,
        vpt_weights_path=args.vpt_weights_path,
        steve1_model_path=args.steve1_model_path,
    )
    if int(args.task_head_count) > 0:
        attach_task_heads(
            policy,
            num_tasks=int(args.task_head_count),
            rank=int(args.task_head_rank),
            target_count_dim=int(getattr(args, "task_head_target_count_dim", 0)),
        )
    # Omitting checkpoint_path means "use the global resume checkpoint" during
    # initial trainer construction.  Passing None from an independent phase
    # head means "initialize from the configured base model" and must not fall
    # back to a checkpoint from an earlier phase.
    source_checkpoint = (
        args.checkpoint
        if checkpoint_path is _USE_ARGS_CHECKPOINT
        else checkpoint_path
    )
    load_info: Dict[str, Any] = {"vpt_state_loaded": False, "vpt_state_key_count": 0}
    if source_checkpoint:
        load_info = load_vpt_state_from_checkpoint(policy, source_checkpoint, device=device)
    include_value_head = str(args.rl_algorithm) == "ppo"
    selected = set_vpt_train_scope(policy, str(args.policy_train_scope), include_value_head=include_value_head)
    policy.train()
    print(
        json.dumps(
            {
                "policy_train_scope": str(args.policy_train_scope),
                "policy_backend": str(args.policy_backend),
                "rl_algorithm": str(args.rl_algorithm),
                "vpt_value_head_trainable": bool(include_value_head),
                "source_checkpoint": str(source_checkpoint or ""),
                "vpt_trainable_parameter_count": int(sum(param.numel() for param in vpt_trainable_parameters(policy, str(args.policy_train_scope), include_value_head=include_value_head))),
                "vpt_trainable_tensor_count": len(selected),
                **load_info,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return policy


def _pretrained_kl_enabled(args: argparse.Namespace) -> bool:
    return (
        float(args.pretrained_kl_coef) != 0.0
        and str(args.policy_train_scope) != "task_heads"
    )


def _resolve_pretrained_kl_device(args: argparse.Namespace, train_device: str) -> str:
    requested = str(args.pretrained_kl_device)
    if requested == "train":
        return str(train_device)
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return requested


def _init_pretrained_kl_policy(args: argparse.Namespace, train_device: str) -> Optional[torch.nn.Module]:
    if not _pretrained_kl_enabled(args):
        return None
    device = _resolve_pretrained_kl_device(args, train_device)
    if str(device).startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    policy = load_policy(
        str(args.policy_backend),
        device=device,
        vpt_model_path=args.vpt_model_path,
        vpt_weights_path=args.vpt_weights_path,
        steve1_model_path=args.steve1_model_path,
        frozen=True,
    )
    print(
        json.dumps(
            {
                "pretrained_kl_reference": str(args.policy_backend),
                "pretrained_kl_device": str(device),
                "pretrained_kl_coef": float(args.pretrained_kl_coef),
                "pretrained_kl_coef_decay": float(
                    args.pretrained_kl_coef_decay
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if str(train_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(train_device))
    return policy


def _epoch_metrics(phase: str, epoch: int, results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    full_success_count = sum(1 for result in results if result["success"])
    checkpoint_start_count = sum(1 for result in results if result["start_checkpoint"])
    vpt_state_start_count = sum(1 for result in results if result["start_vpt_state_path"])
    fresh_start_count = sum(1 for result in results if not result["start_checkpoint"])
    episode_attempts = sum(1 for result in results if result["target_phase_episode_attempted"])
    episode_successes = sum(1 for result in results if result["target_phase_episode_success"])
    attempts = sum(int(result["target_phase_attempts"]) for result in results)
    successes = sum(int(result["target_phase_successes"]) for result in results)
    target_reward = sum(float(result["target_phase_reward_sum"]) for result in results)
    target_steps = sum(
        float(result["phase_counts"].get(phase, 0.0))
        for result in results
    )
    steps = [int(result["steps"]) for result in results]
    voxel_request_count = sum(int(result["voxel_request_count"]) for result in results)
    demo_video_count = sum(1 for result in results if result["demo_video"])
    demo_video_error_count = sum(1 for result in results if result["demo_video_error"])
    demo_video_frame_count = sum(int(result["demo_video_frame_count"]) for result in results)
    checkpoint_count = sum(1 for result in results if result["phase_end_checkpoint_path"])
    world_checkpoint_count = sum(
        1
        for result in results
        if result["phase_end_checkpoint_path"]
        and result["phase_end_checkpoint_kind"] == "world"
    )
    vpt_state_checkpoint_count = sum(1 for result in results if result["phase_end_vpt_state_path"])
    checkpoint_skip_reasons = Counter(
        str(result["phase_end_checkpoint_skip_reason"] or "")
        for result in results
        if result["phase_end_checkpoint_skip_reason"]
    )
    fresh_results = [
        result for result in results if not result["start_checkpoint"]
    ]
    fresh_phase_attempts: Counter[str] = Counter()
    fresh_phase_successes: Counter[str] = Counter()
    for result in fresh_results:
        fresh_phase_attempts.update(
            {
                str(name): int(count)
                for name, count in dict(
                    result.get("phase_attempts") or {}
                ).items()
            }
        )
        fresh_phase_successes.update(
            {
                str(name): int(count)
                for name, count in dict(
                    result.get("phase_attempt_successes") or {}
                ).items()
            }
        )
    fresh_successes = sum(
        1 for result in fresh_results if result["success"]
    )
    return {
        "phase": phase,
        "epoch": int(epoch),
        "num_episodes": len(results),
        "checkpoint_start_count": int(checkpoint_start_count),
        "vpt_state_start_count": int(vpt_state_start_count),
        "fresh_start_count": int(fresh_start_count),
        "target_phase_episode_attempts": int(episode_attempts),
        "target_phase_episode_successes": int(episode_successes),
        "target_phase_success_rate": episode_successes / max(1, len(results)),
        "target_phase_attempts": int(attempts),
        "target_phase_successes": int(successes),
        "target_phase_attempt_success_rate": successes / max(1, attempts),
        "target_phase_reward_sum": float(target_reward),
        "target_phase_mean_reward": target_reward / max(1, len(results)),
        "target_phase_steps": int(target_steps),
        "target_phase_mean_reward_per_step": target_reward / max(1.0, target_steps),
        "phase_end_checkpoint_count": int(checkpoint_count),
        "phase_end_world_checkpoint_count": int(world_checkpoint_count),
        "phase_end_vpt_state_count": int(vpt_state_checkpoint_count),
        "phase_end_checkpoint_skip_count": int(sum(checkpoint_skip_reasons.values())),
        "phase_end_checkpoint_skip_reasons": dict(checkpoint_skip_reasons),
        "full_success_count": int(full_success_count),
        "full_success_rate": full_success_count / max(1, len(results)),
        "environment_steps": int(sum(steps)),
        "mean_steps": float(sum(steps) / max(1, len(steps))),
        "voxel_request_count": int(voxel_request_count),
        "mean_voxel_requests_per_episode": float(voxel_request_count / max(1, len(results))),
        "demo_video_count": int(demo_video_count),
        "demo_video_error_count": int(demo_video_error_count),
        "demo_video_frame_count": int(demo_video_frame_count),
        "failure_counts": dict(sorted(Counter(
            str(result.get("failure_reason") or "unknown")
            for result in results
            if not result["target_phase_episode_success"]
        ).items())),
        "benchmark": summarize_benchmark_results(results),
        **(
            {
                "fresh_root_evaluation": {
                    "episode_attempts": len(fresh_results),
                    "episode_successes": int(fresh_successes),
                    "success_rate": fresh_successes
                    / max(1, len(fresh_results)),
                    "phase_attempts": dict(fresh_phase_attempts),
                    "phase_successes": dict(fresh_phase_successes),
                }
            }
            if fresh_results
            else {}
        ),
        "results": sorted((strip_trajectory(result) for result in results), key=lambda item: int(item["seed"])),
    }


def _task_plan(args: argparse.Namespace):
    return dynamic_task_plan(args.curriculum_spec_data)


def _task_phases(args: argparse.Namespace) -> Tuple[str, ...]:
    return tuple(_task_plan(args).phases)


def _train_device(args: argparse.Namespace) -> str:
    requested = str(args.train_device)
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda:0"
    return requested


def _cuda_device_index(device: str) -> Optional[int]:
    if not str(device).startswith("cuda"):
        return None
    parsed = torch.device(device)
    return 0 if parsed.index is None else int(parsed.index)


def _reserve_cuda_memory(args: argparse.Namespace) -> List[torch.Tensor]:
    """Configure peak retention only on CUDA devices used by this run.

    Auto mode immediately claims the trainer's future peak in reusable cache,
    gives a separate reference GPU one inference-sized cache, and lets each
    persistent rollout actor prewarm its own estimated working set. A numeric
    value remains an explicit opt-in to fixed live guards on every visible GPU.
    """

    reserve_raw = str(args.reserve_cuda_memory_gb_per_gpu).strip().lower()
    if reserve_raw in {"", "0", "none", "off", "false"} or not torch.cuda.is_available():
        return []
    reserve_auto = reserve_raw == "auto"
    actor_count = max(0, int(args.rollout_vpt_actor_count))
    actor_devices: List[str] = []
    if reserve_auto and actor_count > 0:
        actor_devices = list(getattr(args, "_reserved_rollout_vpt_actor_devices", []) or [])
        if not actor_devices:
            actor_devices = central_vpt_actor_devices(args, actor_count)
        # The actor pool must use this same placement. Re-probing after other
        # processes change GPU usage could otherwise move actors unexpectedly.
        args._reserved_rollout_vpt_actor_devices = list(actor_devices)
    train_device = _train_device(args)
    train_device_index = _cuda_device_index(train_device)
    reference_device_index: Optional[int] = None
    if _pretrained_kl_enabled(args):
        reference_device_index = _cuda_device_index(
            _resolve_pretrained_kl_device(args, train_device)
        )

    if reserve_auto:
        estimated_actor_bytes = central_vpt_actor_estimated_bytes(args)
        prewarm_by_index: Dict[int, Dict[str, Any]] = {}
        if train_device_index is not None:
            prewarm_by_index[train_device_index] = prewarm_cuda_cache_leaving_headroom(
                train_device,
                float(args.reserve_cuda_memory_train_gb),
            )
        if reference_device_index is not None and reference_device_index != train_device_index:
            reference_device = _resolve_pretrained_kl_device(args, train_device)
            prewarm_by_index[reference_device_index] = prewarm_cuda_cache(
                reference_device,
                max(
                    estimated_actor_bytes / 1024**3,
                    float(args.reserve_cuda_memory_reference_gb),
                ),
            )
        actor_counts = Counter(
            index
            for index in (_cuda_device_index(device) for device in actor_devices)
            if index is not None
        )
        used_indices = sorted(
            set(actor_counts)
            | {
                index
                for index in (train_device_index, reference_device_index)
                if index is not None
            }
        )
        summaries: List[Dict[str, Any]] = []
        for index in used_indices:
            roles: List[str] = []
            if index == train_device_index:
                roles.append("trainer_vpt")
            if index == reference_device_index:
                roles.append("pretrained_reference")
            workers_on_device = int(actor_counts.get(index, 0))
            if workers_on_device:
                roles.append(f"rollout_vpt_actor_x{workers_on_device}")
            summaries.append(
                {
                    "device": f"cuda:{index}",
                    "mode": "auto",
                    "roles": roles,
                    "reservation_kind": "persistent_process_cuda_cache",
                    "preallocated_gb": float(
                        prewarm_by_index.get(index, {}).get("allocated_for_prewarm_gb", 0.0)
                    ),
                    "process_cache_target_gb": prewarm_by_index.get(index, {}).get("target_gb"),
                    "process_cache_reserved_gb": prewarm_by_index.get(index, {}).get("reserved_after_gb"),
                    "rollout_workers": workers_on_device,
                    "actor_cache_target_gb": round(
                        workers_on_device * estimated_actor_bytes / 1024**3,
                        3,
                    ),
                }
            )
        print(
            json.dumps(
                {
                    "cuda_memory_reservation": summaries,
                    "reserved_rollout_vpt_actor_devices": actor_devices,
                    "estimated_actor_gb": round(estimated_actor_bytes / 1024**3, 3),
                    "cpu_rollout_vpt_actor_count": sum(
                        1 for device in actor_devices if _cuda_device_index(device) is None
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return []

    fixed_target_bytes = int(float(reserve_raw) * 1024**3)
    chunk_bytes = int(256 * 1024**2)
    reservations: List[torch.Tensor] = []
    summaries = []
    current_device = torch.cuda.current_device()
    visible_count = visible_cuda_count()

    try:
        for index in range(visible_count):
            device = torch.device(f"cuda:{index}")
            torch.cuda.set_device(device)
            reserved = 0
            chunks = 0
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            target_bytes = int(fixed_target_bytes)

            device_reservations: List[torch.Tensor] = []
            while reserved < target_bytes:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                request = min(chunk_bytes, target_bytes - reserved)
                reservation = torch.empty(
                    (int(request),), dtype=torch.uint8, device=device
                )
                reservation.zero_()
                device_reservations.append(reservation)
                reserved += int(request)
                chunks += 1
            reservations.extend(device_reservations)
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            summaries.append(
                {
                    "device": str(device),
                    "mode": "fixed",
                    "reservation_kind": "live_guard",
                    "reserved_gb": round(reserved / 1024**3, 3),
                    "requested_gb": round(fixed_target_bytes / 1024**3, 3),
                    "free_gb_after": round(free_bytes / 1024**3, 3),
                    "total_gb": round(total_bytes / 1024**3, 3),
                    "chunks": chunks,
                }
            )
    finally:
        torch.cuda.set_device(current_device)

    print(
        json.dumps(
            {
                "cuda_memory_reservation": summaries,
                "fixed_live_guard_gb_per_gpu": round(fixed_target_bytes / 1024**3, 3),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return reservations


def _historical_cuda_peak_gb(args: argparse.Namespace, metric_name: str) -> float:
    """Return the largest measured CUDA peak from the resume manifest."""

    resume = _resume_manifest(args)
    if resume is None:
        return 0.0
    _candidate, manifest = resume
    peaks: List[float] = []
    for row in manifest["history"]:
        if row.get(metric_name) is None:
            continue
        peak = float(row[metric_name])
        if np.isfinite(peak) and peak > 0.0:
            peaks.append(peak)
    return float(max(peaks)) if peaks else 0.0


def _prewarm_resume_cuda_caches(
    args: argparse.Namespace,
    train_device: str,
    pretrained_reference: Optional[torch.nn.Module],
) -> None:
    summaries: List[Dict[str, Any]] = []
    train_peak = _historical_cuda_peak_gb(args, "train_cuda_max_reserved_gb")
    if train_peak > 0.0:
        summaries.append(
            prewarm_cuda_cache_to_target_leaving_headroom(
                train_device,
                train_peak,
                float(args.reserve_cuda_memory_train_gb),
            )
        )
    if pretrained_reference is not None:
        reference_device = _resolve_pretrained_kl_device(args, train_device)
        if str(reference_device) != str(train_device):
            reference_peak = _historical_cuda_peak_gb(args, "pretrained_ref_cuda_max_reserved_gb")
            if reference_peak > 0.0:
                summaries.append(prewarm_cuda_cache(reference_device, reference_peak))
    if summaries:
        print(json.dumps({"resume_cuda_cache_prewarm": summaries}, sort_keys=True), flush=True)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resume_manifest(
    args: argparse.Namespace,
) -> Optional[Tuple[Path, Dict[str, Any]]]:
    value = str(args.resume_manifest_path)
    if not value:
        return None
    path = Path(value)
    return path, _read_json(path)


def _phase_policy_checkpoints_from_manifest(manifest: Mapping[str, Any]) -> Dict[str, str]:
    return {
        str(phase): str(entry["latest_checkpoint"])
        for phase, entry in manifest["phase_policy_checkpoints"].items()
    }


def _load_resume_phase_head_checkpoints(args: argparse.Namespace) -> Tuple[Dict[str, str], Dict[str, Any]]:
    info: Dict[str, Any] = {
        "resume_phase_heads_loaded": False,
        "resume_phase_heads_manifest": "",
        "resume_phase_heads_checkpoint": str(args.checkpoint or ""),
        "resume_phase_head_count": 0,
        "resume_phase_head_checkpoints": {},
    }
    resume = _resume_manifest(args)
    if resume is None:
        return {}, info
    candidate, manifest = resume
    phase_names = set(_task_phases(args))
    available = _phase_policy_checkpoints_from_manifest(manifest)
    checkpoints = {
        phase: available[phase]
        for phase in phase_names
        if phase in available
    }
    checkpoint_sources = {phase: phase for phase in checkpoints}
    info.update(
        {
            "resume_phase_heads_loaded": True,
            "resume_phase_heads_manifest": str(candidate),
            "resume_phase_head_count": int(len(checkpoints)),
            "resume_phase_head_checkpoints": dict(checkpoints),
            "resume_phase_head_source_phases": checkpoint_sources,
        }
    )
    return checkpoints, info


def _resolve_resume_args(args: argparse.Namespace) -> None:
    resume_dir = str(args.resume_dir).strip()
    checkpoint = str(args.checkpoint or "").strip()
    resume_phase = str(args.resume_phase).strip()
    args.resume_checkpoint_from_dir = False
    args.resume_manifest_path = ""
    args.resume_interrupted = False
    if checkpoint:
        args.checkpoint = str(Path(checkpoint).expanduser().resolve())
        return
    if resume_dir:
        directory = Path(resume_dir).expanduser().resolve()
        manifest_path = directory / "manifest.json"
        manifest = _read_json(manifest_path)
        available = _phase_policy_checkpoints_from_manifest(manifest)
        if manifest.get("fresh_stream_speed_mode"):
            resolved_checkpoint = str(manifest["latest_checkpoint"])
        elif resume_phase:
            resolved_checkpoint = available.get(resume_phase)
        else:
            resolved_checkpoint = str(manifest["latest_checkpoint"])
        args.checkpoint = resolved_checkpoint
        args.resume_dir = str(directory)
        args.resume_manifest_path = str(manifest_path)
        args.resume_checkpoint_from_dir = bool(resolved_checkpoint)
        args.resume_interrupted = bool(
            not manifest["training_complete"]
            and str(manifest["active_phase"]) == resume_phase
        )
    else:
        args.checkpoint = None


def _load_resume_pool_state(
    args: argparse.Namespace,
    phase_checkpoint_pools: Mapping[str, Any],
    seed_pool: Sequence[int],
) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[int], Dict[str, Any]]:
    phases = _task_phases(args)
    pools = {phase: start_state_pool_index(phase_checkpoint_pools.get(phase, {})) for phase in phases}
    seeds = list(seed_pool)
    info: Dict[str, Any] = {
        "resume_pool_loaded": False,
        "resume_pool_manifest": "",
        "resume_pool_curriculum_id": "",
        "resume_pool_behavior_compatible": False,
        "resume_pool_checkpoint": str(args.checkpoint or ""),
        "resume_pool_checkpoint_count": 0,
        "resume_pool_seed_count": len(seeds),
    }
    resume = _resume_manifest(args)
    if resume is None:
        return pools, seeds, info
    candidate, manifest = resume
    raw_pools = manifest["start_state_pools"]
    loaded_count = 0
    for phase in phases:
        indexed = start_state_pool_index(
            raw_pools.get(phase, {})
        )
        pools[phase] = indexed
        loaded_count += len(indexed)

    seeds = [int(seed) for seed in manifest["seed_pool"]]

    previous_curriculum = manifest["curriculum_spec"]
    if isinstance(previous_curriculum, str):
        previous_curriculum = json.loads(
            Path(previous_curriculum).read_text(encoding="utf-8")
        )
    current_curriculum = args.curriculum_spec_data
    from self_evolution.core.schema import evaluation_behavior_spec

    behavior_compatible = (
        evaluation_behavior_spec(previous_curriculum)
        == evaluation_behavior_spec(current_curriculum)
    )
    info.update(
        {
            "resume_pool_loaded": True,
            "resume_pool_manifest": str(candidate),
            "resume_pool_curriculum_id": str(
                previous_curriculum["curriculum_id"]
            ),
            "resume_pool_behavior_compatible": bool(behavior_compatible),
            "resume_pool_checkpoint_count": int(loaded_count),
            "resume_pool_seed_count": len(seeds),
        }
    )
    return pools, seeds, info


def _apply_explicit_resume_pool_policy(
    args: argparse.Namespace,
    phase_checkpoint_pools: Dict[str, Dict[str, Dict[str, Any]]],
    task_phases: Sequence[str],
    resume_start_phase_index: int,
    resume_pool_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """Preserve unchanged-phase outputs while invalidating downstream state chains."""

    phase_index = int(resume_start_phase_index)
    resume_phase = str(task_phases[phase_index])
    current_curriculum = args.curriculum_spec_data
    current_curriculum_id = str(
        current_curriculum.get("curriculum_id") or ""
    ) if isinstance(current_curriculum, Mapping) else ""
    previous_curriculum_id = str(resume_pool_info.get("resume_pool_curriculum_id") or "")
    preserve_resume_phase_pool = bool(
        resume_pool_info.get("resume_pool_loaded")
        and current_curriculum_id
        and previous_curriculum_id
        and current_curriculum_id == previous_curriculum_id
    )
    preserved_count = (
        len(phase_checkpoint_pools.get(resume_phase, {}))
        if preserve_resume_phase_pool
        else 0
    )
    reset_start_index = phase_index + (1 if preserve_resume_phase_pool else 0)
    reset_pool_phases = list(task_phases[reset_start_index:])
    for reset_phase in reset_pool_phases:
        phase_checkpoint_pools[str(reset_phase)] = {}

    if preserve_resume_phase_pool:
        reset_reason = "preserve_unchanged_resume_phase_pool_and_regenerate_downstream"
    else:
        reset_reason = "regenerate_outputs_from_changed_or_unverified_curriculum"
    return {
        **dict(resume_pool_info),
        "resume_pool_current_curriculum_id": current_curriculum_id,
        "resume_phase_pool_preserved": bool(preserve_resume_phase_pool),
        "resume_phase_pool_preserved_phase": resume_phase if preserve_resume_phase_pool else "",
        "resume_phase_pool_preserved_count": int(preserved_count),
        "resume_pool_reset_from_phase": str(reset_pool_phases[0]) if reset_pool_phases else "",
        "resume_pool_reset_phases": reset_pool_phases,
        "resume_pool_reset_reason": reset_reason,
    }


def _apply_explicit_resume_head_policy(
    args: argparse.Namespace,
    phase_head_checkpoints: Dict[str, str],
    best_checkpoints: Dict[str, BestCheckpointState],
    task_phases: Sequence[str],
    resume_start_phase_index: int,
    resume_pool_info: Mapping[str, Any],
    resume_phase_head_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """Keep prior/current resume heads, but never reuse invalid downstream heads."""

    start_index = int(resume_start_phase_index)
    current_curriculum = args.curriculum_spec_data
    current_curriculum_id = str(
        current_curriculum.get("curriculum_id") or ""
    ) if isinstance(current_curriculum, Mapping) else ""
    previous_curriculum_id = str(resume_pool_info.get("resume_pool_curriculum_id") or "")
    same_curriculum = bool(
        current_curriculum_id
        and previous_curriculum_id
        and current_curriculum_id == previous_curriculum_id
    )
    behavior_compatible = bool(resume_pool_info.get("resume_pool_behavior_compatible"))
    compatible_current_head = bool(same_curriculum or behavior_compatible)
    original_checkpoints = dict(phase_head_checkpoints)
    source_phases = dict(resume_phase_head_info.get("resume_phase_head_source_phases") or {})
    allowed: Dict[str, str] = {}
    allowed_sources: Dict[str, str] = {}
    for phase_index, phase in enumerate(task_phases):
        phase = str(phase)
        checkpoint = original_checkpoints.get(phase)
        if not checkpoint:
            continue
        source_phase = str(source_phases.get(phase) or phase)
        preserve = phase_index < start_index
        if phase_index == start_index and compatible_current_head:
            preserve = True
        if preserve:
            allowed[phase] = str(checkpoint)
            allowed_sources[phase] = source_phase

    phase_head_checkpoints.clear()
    phase_head_checkpoints.update(allowed)
    allowed_best_phases = set(task_phases[:start_index])
    if compatible_current_head:
        allowed_best_phases.add(str(task_phases[start_index]))
    for phase in list(best_checkpoints):
        if phase not in allowed_best_phases:
            best_checkpoints.pop(phase, None)

    return {
        **dict(resume_phase_head_info),
        "resume_phase_head_checkpoints": dict(allowed),
        "resume_phase_head_source_phases": allowed_sources,
        "resume_phase_head_count": int(len(allowed)),
        "resume_head_same_curriculum": bool(same_curriculum),
        "resume_head_behavior_compatible": bool(behavior_compatible),
        "resume_head_preserved_through_phase": str(task_phases[start_index]),
        "resume_head_reset_phases": [
            str(phase)
            for phase in task_phases[start_index:]
            if str(phase) not in allowed
        ],
    }


def _load_resume_phase_progress(
    args: argparse.Namespace,
    stop_config: BlockStopConfig,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, List[float]], int, int, Dict[str, Any]]:
    phases = _task_phases(args)
    resume_phase_override = str(args.resume_phase).strip()
    phase_histories: Dict[str, List[Dict[str, Any]]] = {phase: [] for phase in phases}
    phase_success_rates: Dict[str, List[float]] = {phase: [] for phase in phases}
    info: Dict[str, Any] = {
        "resume_progress_loaded": False,
        "resume_progress_manifest": "",
        "resume_progress_checkpoint": str(args.checkpoint or ""),
        "resume_start_phase": phases[0],
        "resume_start_phase_index": 0,
        "resume_global_epoch": 0,
    }
    resume = _resume_manifest(args)
    if resume is None:
        return [], phase_histories, phase_success_rates, 0, 0, info
    candidate, manifest = resume
    raw_history = manifest["history"]

    epoch_records: List[Dict[str, Any]] = []
    for item in raw_history:
        phase = str(item["phase"])
        if phase not in phase_histories:
            continue
        record = dict(item)
        epoch_records.append(record)
        phase_histories[phase].append(record)
        phase_success_rates[phase].append(
            float(item["target_phase_success_rate"])
        )

    if resume_phase_override and not args.resume_interrupted:
        start_phase_index = phases.index(resume_phase_override)
        for phase in phases[start_phase_index:]:
            phase_histories[phase] = []
            phase_success_rates[phase] = []
        resume_history = [
            dict(item)
            for item in raw_history
            if (
                str(item["phase"]) in phases
                and phases.index(str(item["phase"])) < start_phase_index
            )
        ]
        global_epoch = max(int(item["global_epoch"]) for item in raw_history)
        info.update(
            {
                "resume_progress_loaded": True,
                "resume_progress_manifest": str(candidate),
                "resume_last_phase": str(raw_history[-1]["phase"]),
                "resume_start_phase": resume_phase_override,
                "resume_start_phase_index": int(start_phase_index),
                "resume_global_epoch": int(global_epoch),
                "resume_progress_reason": "explicit_bottleneck_resume",
                "resume_block_epochs": int(stop_config.block_epochs),
                "resume_reset_phases": list(phases[start_phase_index:]),
            }
        )
        return resume_history, phase_histories, phase_success_rates, start_phase_index, global_epoch, info

    if resume_phase_override:
        start_phase_index = phases.index(resume_phase_override)
        global_epoch = max(int(item["global_epoch"]) for item in raw_history)
        info.update(
            {
                "resume_progress_loaded": True,
                "resume_progress_manifest": str(candidate),
                "resume_last_phase": str(raw_history[-1]["phase"]),
                "resume_start_phase": resume_phase_override,
                "resume_start_phase_index": int(start_phase_index),
                "resume_global_epoch": int(global_epoch),
                "resume_progress_reason": "resume_interrupted_phase",
                "resume_block_epochs": int(stop_config.block_epochs),
            }
        )
        return (
            [dict(item) for item in raw_history],
            phase_histories,
            phase_success_rates,
            start_phase_index,
            global_epoch,
            info,
        )

    last = epoch_records[-1]
    last_phase = str(last["phase"])
    start_phase_index = phases.index(last_phase)
    stop_status = last["stop_status"]
    reason = "resume_latest_phase"
    if bool(stop_status.get("should_stop")) and start_phase_index + 1 < len(phases):
        start_phase_index += 1
        reason = "resume_next_phase_after_completed_phase"
    global_epoch = max(int(record["global_epoch"]) for record in epoch_records)
    resume_history = [dict(item) for item in raw_history]
    info.update(
        {
            "resume_progress_loaded": True,
            "resume_progress_manifest": str(candidate),
            "resume_last_phase": last_phase,
            "resume_last_phase_epoch": int(last["epoch"]),
            "resume_start_phase": phases[start_phase_index],
            "resume_start_phase_index": int(start_phase_index),
            "resume_global_epoch": int(global_epoch),
            "resume_progress_reason": reason,
            "resume_block_epochs": int(stop_config.block_epochs),
        }
    )
    return resume_history, phase_histories, phase_success_rates, start_phase_index, global_epoch, info


def _load_resume_best_checkpoints(args: argparse.Namespace) -> Tuple[Dict[str, BestCheckpointState], Dict[str, Any]]:
    info: Dict[str, Any] = {
        "resume_best_loaded": False,
        "resume_best_manifest": "",
        "resume_best_checkpoint": str(args.checkpoint or ""),
        "resume_best_count": 0,
    }
    resume = _resume_manifest(args)
    if resume is None:
        return {}, info
    candidate, manifest = resume
    raw = manifest["best_checkpoints"]
    states = {
        str(head): BestCheckpointState(
            metric_name=str(data["metric_name"]),
            metric_value=float(data["metric_value"]),
            checkpoint=str(data["checkpoint"]),
            optimizer_checkpoint=str(data["optimizer_checkpoint"]),
            train_head=str(data["train_head"]),
            epoch=int(data["epoch"]),
            global_epoch=int(data["global_epoch"]),
        )
        for head, data in raw.items()
    }
    info.update(
        {
            "resume_best_loaded": bool(states),
            "resume_best_manifest": str(candidate),
            "resume_best_count": int(len(states)),
        }
    )
    return states, info


def _save_train_checkpoint(
    path: str | Path,
    args: argparse.Namespace,
    metadata: Mapping[str, Any],
    vpt_policy: torch.nn.Module,
) -> None:
    include_value_head = str(args.rl_algorithm) == "ppo"
    save_checkpoint(
        path,
        vpt_policy=vpt_policy,
        vpt_train_scope=str(args.policy_train_scope),
        metadata={
            "rl_algorithm": str(args.rl_algorithm),
            "policy_backend": str(args.policy_backend),
            "vpt_value_head_included": bool(include_value_head),
            **dict(metadata),
        },
        include_value_head=include_value_head,
    )


def _maybe_save_best_checkpoint(
    output_dir: Path,
    args: argparse.Namespace,
    best_checkpoints: Dict[str, BestCheckpointState],
    *,
    train_head: str,
    epoch: int,
    global_epoch: int,
    metrics: Dict[str, Any],
    evaluated_checkpoint: str | Path,
    evaluated_optimizer_checkpoint: str | Path,
) -> None:
    metric_name = "target_phase_success_rate"
    metric_value = float(metrics[metric_name])

    state = best_checkpoints.get(train_head) or BestCheckpointState(metric_name=metric_name, train_head=train_head)
    metrics["best_checkpoint_metric_value"] = float(state.metric_value) if math.isfinite(state.metric_value) else None
    metrics["best_checkpoint_improved"] = False
    metrics["best_checkpoint_path"] = state.checkpoint
    metrics["best_optimizer_checkpoint_path"] = state.optimizer_checkpoint
    if metric_value <= float(state.metric_value):
        return

    checkpoint_path = (
        _phase_policy_checkpoint(output_dir, train_head, "best.pt")
        if bool(args.independent_phase_heads)
        else output_dir / f"phase_{train_head}_best.pt"
    )
    optimizer_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_optimizer.pt"
    )
    source_checkpoint = Path(evaluated_checkpoint)
    source_optimizer = Path(evaluated_optimizer_checkpoint)
    clean_metrics = {key: value for key, value in metrics.items() if key != "results"}
    best_metadata = {
        "stage": "best_checkpoint",
        "train_head": train_head,
        "epoch": int(epoch),
        "global_epoch": int(global_epoch),
        "metric_name": metric_name,
        "metric_value": float(metric_value),
        "source_checkpoint": str(source_checkpoint),
        "source_optimizer_checkpoint": str(source_optimizer),
        "checkpoint_semantics": "policy_and_optimizer_evaluated_by_this_epoch_rollout_before_update",
        "metrics": clean_metrics,
        "timestamp": time.time(),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_checkpoint, checkpoint_path)
    shutil.copy2(source_optimizer, optimizer_path)
    _write_json(
        checkpoint_path.with_name(f"{checkpoint_path.stem}.json"),
        best_metadata,
    )

    best_checkpoints[train_head] = BestCheckpointState(
        metric_name=metric_name,
        metric_value=float(metric_value),
        checkpoint=str(checkpoint_path),
        optimizer_checkpoint=str(optimizer_path),
        train_head=train_head,
        epoch=int(epoch),
        global_epoch=int(global_epoch),
    )
    metrics["best_checkpoint_metric_value"] = float(metric_value)
    metrics["best_checkpoint_improved"] = True
    metrics["best_checkpoint_path"] = str(checkpoint_path)
    metrics["best_optimizer_checkpoint_path"] = str(optimizer_path)


def _record_success_block_candidate(
    output_dir: Path,
    args: argparse.Namespace,
    *,
    phase: str,
    epoch: int,
    global_epoch: int,
    phase_history: Sequence[Mapping[str, Any]],
    metrics: Dict[str, Any],
    evaluated_checkpoint: str | Path,
    evaluated_optimizer_checkpoint: str | Path,
    vpt_policy: Optional[torch.nn.Module] = None,
) -> None:
    """Keep the highest-success checkpoint actually evaluated in each block."""

    block_epochs = int(args.phase_switch_block_size)
    block_index = len(phase_history) // block_epochs + 1
    success_rate = float(metrics["target_phase_success_rate"])
    prior_rows = [
        row
        for row in phase_history
        if int(row.get("success_block_index", 0) or 0) == int(block_index)
    ]
    prior_best = (
        max(float(row["success_block_best_rate"]) for row in prior_rows)
        if prior_rows
        else float("-inf")
    )
    previous = (
        max(
            prior_rows,
            key=lambda row: float(row["success_block_best_rate"]),
        )
        if prior_rows
        else None
    )
    block_dir = (
        _phase_policy_dir(output_dir, phase) / "success_blocks"
        if bool(args.independent_phase_heads)
        else output_dir / "success_blocks" / phase
    )
    stem = f"block_{block_index:04d}_best"
    checkpoint_path = block_dir / f"{stem}.pt"
    optimizer_path = block_dir / f"{stem}_optimizer.pt"
    metadata_path = block_dir / f"{stem}.json"
    # A tie is not a new best; retaining the already evaluated pair avoids a
    # multi-gigabyte model+optimizer copy with no success-rate gain.
    improved = success_rate > prior_best
    if improved:
        source_checkpoint = Path(evaluated_checkpoint)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        source_optimizer = Path(evaluated_optimizer_checkpoint)
        shutil.copy2(source_optimizer, optimizer_path)
        optimizer_value = str(optimizer_path)
        metadata = {
            "phase": str(phase),
            "block_index": int(block_index),
            "block_epochs": int(block_epochs),
            "epoch": int(epoch),
            "global_epoch": int(global_epoch),
            "success_rate": float(success_rate),
            "checkpoint": str(checkpoint_path),
            "optimizer_checkpoint": optimizer_value,
            "selection_metric": "target_phase_success_rate",
            "checkpoint_semantics": "policy_evaluated_by_this_epoch_rollout_before_optimizer_update",
        }
        if vpt_policy is None:
            shutil.copy2(source_checkpoint, checkpoint_path)
        else:
            _save_train_checkpoint(
                checkpoint_path,
                args,
                {
                    "stage": "phase_success_block_checkpoint" if phase_history else "before_epoch",
                    **metadata,
                    "timestamp": time.time(),
                },
                vpt_policy,
            )
        _write_json(metadata_path, metadata)
        best_rate = success_rate
        best_epoch = int(epoch)
        best_global_epoch = int(global_epoch)
        best_checkpoint = str(checkpoint_path)
        best_optimizer = optimizer_value
    else:
        best_rate = prior_best
        best_epoch = int(previous["success_block_best_epoch"])
        best_global_epoch = int(previous["success_block_best_global_epoch"])
        best_checkpoint = str(previous["success_block_best_checkpoint"])
        best_optimizer = str(
            previous["success_block_best_optimizer_checkpoint"]
        )

    metrics.update(
        {
            "success_block_index": int(block_index),
            "success_block_best_rate": float(best_rate),
            "success_block_best_epoch": int(best_epoch),
            "success_block_best_global_epoch": int(best_global_epoch),
            "success_block_best_checkpoint": best_checkpoint,
            "success_block_best_optimizer_checkpoint": best_optimizer,
            "success_block_best_improved": bool(improved),
        }
    )


def _build_phase_result(
    phase: str,
    phase_history: Sequence[Mapping[str, Any]],
    *,
    block_epochs: int,
) -> Dict[str, Any]:
    """Attach MineStudio checkpoints to the shared phase result."""

    rows = [row for row in phase_history if "target_phase_success_rate" in row]
    decision = build_phase_result(
        [
            float(row["target_phase_success_rate"])
            for row in rows
        ],
        block_epochs=int(block_epochs),
    )
    best_epoch_index = int(decision.pop("best_epoch_index"))
    best_row = rows[best_epoch_index]
    return {
        "phase": str(phase),
        **decision,
        "best_epoch": int(best_row["success_block_best_epoch"]),
        "best_global_epoch": int(
            best_row["success_block_best_global_epoch"]
        ),
        "resume_checkpoint": str(
            best_row["success_block_best_checkpoint"]
        ),
        "resume_optimizer_checkpoint": str(
            best_row["success_block_best_optimizer_checkpoint"]
        ),
    }


def _restore_phase_result_checkpoint(
    phase_result: Mapping[str, Any],
    *,
    latest_checkpoint: Path,
    final_checkpoint: Path,
    optimizer_checkpoint: Path,
) -> None:
    source = Path(str(phase_result["resume_checkpoint"]))
    optimizer_source = Path(str(phase_result["resume_optimizer_checkpoint"]))
    latest_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    final_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, latest_checkpoint)
    shutil.copy2(source, final_checkpoint)
    optimizer_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(optimizer_source, optimizer_checkpoint)


def _write_phase_resume_bundle(
    output_dir: Path,
    args: argparse.Namespace,
    *,
    phase: str,
    phase_index: int,
    status: str,
    policy_checkpoint: str | Path,
    optimizer_checkpoint: str | Path,
    seed_pool: Sequence[int],
    entry_world_checkpoints: Any,
    phase_end_world_checkpoints: Any,
    phase_result: Mapping[str, Any] | None,
) -> str:
    """Persist the exact model and world-state boundary needed to resume a phase."""

    curriculum = args.curriculum_spec_data
    curriculum_id = str(curriculum.get("curriculum_id") or "") if isinstance(curriculum, Mapping) else ""
    policy_path = Path(policy_checkpoint)
    optimizer_path = Path(optimizer_checkpoint)
    phase_order = _task_phases(args)
    source_phase = phase_order[int(phase_index) - 1] if int(phase_index) > 0 else ""
    entry_pool = start_state_pool_manifest(
        entry_world_checkpoints,
        metadata={
            "curriculum_id": curriculum_id,
            "kind": "phase_start",
            "phase": str(phase),
            "source_phase": source_phase,
        },
    )
    phase_end_pool = start_state_pool_manifest(
        phase_end_world_checkpoints,
        metadata={
            "curriculum_id": curriculum_id,
            "kind": "phase_end",
            "phase": str(phase),
        },
    )
    bundle = {
        "bundle_version": 3,
        "curriculum_id": curriculum_id,
        "phase": str(phase),
        "phase_index": int(phase_index),
        "status": str(status),
        "policy_checkpoint": str(policy_path),
        "policy_checkpoint_exists": policy_path.is_file(),
        "optimizer_checkpoint": str(optimizer_path),
        "optimizer_checkpoint_exists": optimizer_path.is_file(),
        "start_state": (
            {"type": "seed_pool", "seed_count": len(seed_pool), "seeds": [int(seed) for seed in seed_pool]}
            if int(phase_index) == 0
            else {
                "type": "previous_phase_pool",
                "source_phase": source_phase,
                "pool": entry_pool,
            }
        ),
        "phase_end_state_pool": phase_end_pool,
        "phase_result": dict(phase_result or {}),
        "resume_semantics": {
            "retrain_this_phase_from": "seed_pool" if int(phase_index) == 0 else "start_state.pool.entries",
            "initialize_policy_from": "policy_checkpoint",
            "restore_optimizer_from": "optimizer_checkpoint",
            "train_next_phase_from": "phase_end_state_pool.entries",
        },
    }
    path = output_dir / "phase_resume_bundles" / f"{int(phase_index):02d}_{phase}.json"
    _write_json(path, bundle)
    return str(path)


def _attempt_environment_steps(
    history: Sequence[Mapping[str, Any]],
    self_evolution_round: int,
) -> int:
    return sum(
        int(row.get("environment_steps", 0))
        for row in history
        if row.get("self_evolution_round") == self_evolution_round
    )


def _write_manifest(
    output_dir: Path,
    args: argparse.Namespace,
    history: Sequence[Mapping[str, Any]],
    latest_checkpoint: str,
    phase_checkpoint_pools: Mapping[str, Any],
    seed_pool: Sequence[int],
    best_checkpoints: Optional[Mapping[str, BestCheckpointState]] = None,
    resume_pool_info: Optional[Mapping[str, Any]] = None,
    resume_phase_head_info: Optional[Mapping[str, Any]] = None,
    resume_best_info: Optional[Mapping[str, Any]] = None,
    phase_results: Optional[Mapping[str, Mapping[str, Any]]] = None,
    phase_resume_bundles: Optional[Mapping[str, str]] = None,
) -> None:
    task_plan = _task_plan(args)
    tbptt_t = int(args.ppo_mini_batch_size) if int(args.tbptt_t) <= 0 else min(int(args.tbptt_t), int(args.ppo_mini_batch_size))
    requested_tbptt_optimizer_b = int(args.tbptt_optimizer_b)
    effective_tbptt_optimizer_b = max(
        1,
        requested_tbptt_optimizer_b
        or max(int(args.tbptt_b), int(args.ppo_mini_batch_size) // max(1, tbptt_t)),
    )
    manifest = {
        "backend": "minestudio",
        "curriculum_id": str(args.curriculum_spec_data["curriculum_id"]),
        "training_complete": bool(args.training_complete),
        "active_phase": str(args.active_phase),
        "budget_exhausted": bool(args.budget_exhausted),
        "base_checkpoint": str(args.base_checkpoint),
        "task_name": str(args.task_name),
        "task_plan": task_plan.to_dict(),
        "policy_backend": str(args.policy_backend),
        "steve1_model_path": str(args.steve1_model_path or "") if str(args.policy_backend) == "steve1" else "",
        "vpt_model_path": str(args.vpt_model_path or "") if str(args.policy_backend) == "vpt" else "",
        "vpt_weights_path": str(args.vpt_weights_path or "") if str(args.policy_backend) == "vpt" else "",
        "policy_train_scope": str(args.policy_train_scope),
        "independent_phase_heads": bool(args.independent_phase_heads),
        "selected_task": task_plan.to_dict(),
        "algorithm": str(args.rl_algorithm),
        "value_head_trained": str(args.rl_algorithm) == "ppo",
        "phase_order": list(task_plan.phases),
        "train_heads": list(task_plan.phases),
        "tasks": task_contract(),
        "curriculum_spec": dict(args.curriculum_spec_data),
        "phase_runtime_config": dict(args.phase_runtime_config),
        "policy_init_checkpoint_map": str(
            Path(args.policy_init_checkpoint_map).resolve()
            if args.policy_init_checkpoint_map
            else ""
        ),
        "phase_policy_initializations": dict(
            args.phase_policy_initializations
        ),
        "latest_checkpoint": str(latest_checkpoint),
        "latest_optimizer_checkpoint": str(output_dir / "optimizer_latest.pt"),
        "best_checkpoints": {
            head: state.to_dict()
            for head, state in (best_checkpoints or {}).items()
            if state.checkpoint
        },
        "resume_pool": dict(resume_pool_info or {}),
        "resume_phase_heads": dict(resume_phase_head_info or {}),
        "resume_best_checkpoints": dict(resume_best_info or {}),
        "resume_progress": dict(args.resume_progress_info),
        "phase_results": {
            str(phase): dict(result)
            for phase, result in (phase_results or {}).items()
        },
        "phase_resume_bundles": {str(phase): str(path) for phase, path in (phase_resume_bundles or {}).items()},
        "phase_policy_checkpoints": _phase_policy_manifest(output_dir, args),
        "phase_policy_bundle": str(output_dir / "phase_policy_checkpoints.json") if bool(args.independent_phase_heads) else "",
        "seed_pool": [int(seed) for seed in seed_pool],
        "num_seed_groups_per_epoch": int(args.num_seeds),
        "group_size": int(args.group_size),
        "num_episodes_per_epoch": int(args.num_seeds) * int(args.group_size),
        "num_workers": int(args.num_workers),
        "ppo_mini_batch_size": int(args.ppo_mini_batch_size),
        "ppo_micro_batch_size": int(args.ppo_micro_batch_size),
        "ppo_target_chunk_size": int(args.ppo_target_chunk_size),
        "ppo_gamma": float(args.ppo_gamma),
        "ppo_gae_lambda": float(args.ppo_gae_lambda),
        "ppo_advantage_norm": not bool(args.no_ppo_advantage_norm),
        "value_loss_coef": float(args.value_loss_coef),
        "value_clip_ratio": float(args.value_clip_ratio),
        "tbptt_t": int(tbptt_t),
        "tbptt_b": int(args.tbptt_b),
        "tbptt_optimizer_b": int(args.tbptt_optimizer_b),
        "tbptt_effective_optimizer_b": int(effective_tbptt_optimizer_b),
        "tbptt_loss_normalization": str(args.tbptt_loss_normalization),
        "rollout_vpt_actor_count": int(args.rollout_vpt_actor_count),
        "rollout_vpt_actor_devices": str(args.rollout_vpt_actor_devices),
        "rollout_vpt_actor_batch_size": int(args.rollout_vpt_actor_batch_size),
        "phase_signal_request_interval": int(args.phase_signal_request_interval),
        "start_state_pool_size": int(args.start_state_pool_size),
        "start_state_pools": {
            phase: start_state_pool_manifest(
                pool,
                metadata={
                    "curriculum_id": str(
                        args.curriculum_spec_data["curriculum_id"]
                    ),
                    "kind": "phase_end",
                    "phase": str(phase),
                },
            )
            for phase, pool in phase_checkpoint_pools.items()
        },
        "phase_entry_pools": dict(args.phase_entry_pools),
        "phase_entry_sample_counts": {
            phase: len(pool.get("entries", pool))
            for phase, pool in args.phase_entry_pools.items()
        },
        "phase_action_required_sample_counts": {
            phase: sum(
                int(row.get("target_phase_episode_attempts", 0))
                for row in history
                if row.get("phase") == phase
            )
            for phase in task_plan.phases
        },
        "sample_budget": {
            "attempt_environment_steps": _attempt_environment_steps(
                history,
                int(args.self_evolution_round),
            ),
            "training_environment_steps_before": int(
                args.training_environment_steps_before
            ),
            "max_training_environment_steps": int(
                args.max_training_environment_steps
            ),
        },
        "stop_config": {
            **asdict(BlockStopConfig(
                block_epochs=int(args.phase_switch_block_size),
                max_blocks=int(args.max_blocks_per_stage),
                plateau_patience=args.plateau_patience,
            )),
            "block_aggregation": "mean",
        },
        "history": list(history),
    }
    if bool(args.independent_phase_heads):
        _write_json(output_dir / "phase_policy_checkpoints.json", _phase_policy_bundle_manifest(output_dir, args))
    _write_json(Path(args.output), manifest)


def _phase_policy_dir(output_dir: Path, phase: str) -> Path:
    return output_dir / "phase_heads" / str(phase)


def _phase_policy_checkpoint(output_dir: Path, phase: str, name: str = "latest.pt") -> Path:
    return _phase_policy_dir(output_dir, phase) / name


def _phase_optimizer_checkpoint(output_dir: Path, phase: str) -> Path:
    return _phase_policy_dir(output_dir, phase) / "optimizer_latest.pt"


def _phase_policy_manifest(output_dir: Path, args: argparse.Namespace) -> Dict[str, Dict[str, str]]:
    data: Dict[str, Dict[str, str]] = {}
    phases = _task_phases(args)
    resume_start_phase_index = int(args.resume_start_phase_index)
    resume_sources = dict(args.resume_phase_head_checkpoints)
    for phase_index, phase in enumerate(phases):
        if phase_index < resume_start_phase_index and resume_sources.get(phase):
            source = str(resume_sources[phase])
            optimizer_checkpoint = _optimizer_checkpoint_for_model(source)
            data[phase] = {
                "latest_checkpoint": source,
                "optimizer_checkpoint": str(optimizer_checkpoint),
                "final_checkpoint": source,
            }
            continue
        latest_checkpoint = _phase_policy_checkpoint(output_dir, phase)
        optimizer_checkpoint = _phase_optimizer_checkpoint(output_dir, phase)
        final_checkpoint = _phase_policy_checkpoint(
            output_dir,
            phase,
            f"phase_{phase}_final.pt",
        )
        if not latest_checkpoint.is_file():
            continue
        data[phase] = {
            "latest_checkpoint": str(latest_checkpoint),
            "optimizer_checkpoint": str(optimizer_checkpoint),
            "final_checkpoint": (
                str(final_checkpoint) if final_checkpoint.is_file() else ""
            ),
        }
    return data


def _phase_policy_bundle_manifest(output_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    phase_manifest = _phase_policy_manifest(output_dir, args)
    return {
        "mode": "phase_policy_bundle",
        "task_name": str(args.task_name),
        "policy_backend": str(args.policy_backend),
        "policy_train_scope": str(args.policy_train_scope),
        "phase_order": list(_task_phases(args)),
        "checkpoints": {phase: data["latest_checkpoint"] for phase, data in phase_manifest.items()},
        "optimizer_checkpoints": {phase: data["optimizer_checkpoint"] for phase, data in phase_manifest.items()},
        "final_checkpoints": {phase: data["final_checkpoint"] for phase, data in phase_manifest.items()},
        "manifest": str(Path(args.output)),
    }


def _materialize_validation_prefix(
    output_dir: Path,
    args: argparse.Namespace,
    *,
    validation_prefix: Sequence[Mapping[str, Any]],
    phase_checkpoint_pools: Dict[str, Dict[str, Dict[str, Any]]],
    seed_pool: Sequence[int],
    policy_checkpoint: str,
    optimizer_checkpoint: Path,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, str],
    Dict[str, str],
]:
    if not validation_prefix:
        return {}, {}, {}
    results: Dict[str, Dict[str, Any]] = {}
    bundles: Dict[str, str] = {}
    policy_sources: Dict[str, str] = {}
    for validated_phase in validation_prefix:
        phase_index = int(validated_phase["phase_index"])
        phase = str(validated_phase["phase"])
        end_pool = dict(validated_phase["end_pool"])
        phase_checkpoint_pools[phase] = dict(end_pool)
        results[phase] = dict(validated_phase["result"])
        entry_pool = dict(validated_phase["entry_pool"] or {})
        bundles[phase] = _write_phase_resume_bundle(
            output_dir,
            args,
            phase=phase,
            phase_index=phase_index,
            status="initial_validation_phase_measured",
            policy_checkpoint=policy_checkpoint,
            optimizer_checkpoint=optimizer_checkpoint,
            seed_pool=seed_pool,
            entry_world_checkpoints=entry_pool,
            phase_end_world_checkpoints=end_pool,
            phase_result=results[phase],
        )
        policy_sources[phase] = str(policy_checkpoint)
    return results, bundles, policy_sources


def _train_main(
    args: argparse.Namespace,
    rollout_stack: ExitStack,
    shared_rollout_runtime: Optional[Any] = None,
) -> int:
    if bool(args.fresh_stream_speed_mode):
        from .fresh_speed import train_fresh_speed

        return train_fresh_speed(args, rollout_stack, shared_rollout_runtime)
    curriculum = dict(json.loads(
        Path(args.curriculum_spec).read_text(encoding="utf-8")
    ))
    policy_init_entries = read_policy_init_checkpoint_map(
        args.policy_init_checkpoint_map,
        curriculum,
    )
    task_plan = dynamic_task_plan(curriculum)
    args.task_name = task_plan.task_name
    args.task_phases = list(task_plan.phases)
    args.task_plan = task_plan.to_dict()
    args.curriculum_spec_data = curriculum
    args.phase_runtime_config = curriculum_runtime_config(curriculum)
    _resolve_resume_args(args)
    args.rollout_vpt_actor_checkpoints = []
    args.rollout_vpt_actor_checkpoint_map = {}
    task_phases = tuple(task_plan.phases)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _train_device(args)
    independent_phase_heads = bool(args.independent_phase_heads)
    args.independent_phase_heads = independent_phase_heads
    if policy_init_entries and not independent_phase_heads:
        raise ValueError(
            "bottleneck plateau initialization requires independent phase heads"
        )
    args.phase_policy_initializations = {}
    args.training_complete = False
    args.active_phase = ""
    args.budget_exhausted = False
    args.base_checkpoint = ""
    args.phase_entry_pools = {}
    vpt_policy = _init_train_vpt_policy(args, device)
    pretrained_kl_policy = _init_pretrained_kl_policy(args, device)
    policy_optimizers = _build_policy_optimizers(vpt_policy, args)
    optimizer_resume = load_optimizer_checkpoint(
        args.checkpoint,
        policy_optimizers,
        device=device,
    ) if bool(args.resume_checkpoint_from_dir) else {
        "optimizer_resumed": False,
        "optimizer_resume_reason": "weights_only_initialization",
    }
    optimizer_resume.update(_prepare_optimizer_hparams_after_resume(policy_optimizers, args, optimizer_resume))
    optimizer_checkpoint = output_dir / "optimizer_latest.pt"
    _prewarm_resume_cuda_caches(args, device, pretrained_kl_policy)
    if shared_rollout_runtime is not None:
        shared_rollout_runtime.prepare_args(args)
    # Auto mode returns no live guards. Numeric overrides return fixed guards
    # that must stay referenced for the whole training process.
    cuda_memory_reservation = _reserve_cuda_memory(args)
    # Keep centralized actors and their CUDA caches alive across rollout and
    # PPO phases. Recreating them every epoch released the actor peak long
    # enough for unrelated processes to occupy those cards.
    persistent_rollout_executor = (
        shared_rollout_runtime.get_executor(args, int(args.num_workers))
        if shared_rollout_runtime is not None
        else rollout_stack.enter_context(
            rollout_executor(args, int(args.num_workers))
        )
    )
    # Network-backed experiment tracking can take several seconds to start.
    # Claim every CUDA role first so that startup latency does not reopen the
    # gap between loading the models and retaining their future peaks.
    logger = tracking.init(args, {
        **vars(args),
        "phase_order": list(task_plan.phases),
        "phase_id_map": {
            str(index): phase
            for index, phase in enumerate(task_plan.phases)
        },
        "task_plan": task_plan.to_dict(),
        "tasks": task_contract(),
        "selected_task": task_plan.to_dict(),
        "curriculum_spec": dict(args.curriculum_spec_data),
        "phase_runtime_config": dict(args.phase_runtime_config),
    })
    history: List[Dict[str, Any]] = []
    latest_checkpoint = str(output_dir / "initial.pt")
    if args.checkpoint:
        latest_checkpoint = str(output_dir / "latest.pt")
        _save_train_checkpoint(
            latest_checkpoint,
            args,
            {
                "phase": "loaded_initial",
                "source_checkpoint": str(args.checkpoint),
                "optimizer_resume": optimizer_resume,
                "timestamp": time.time(),
            },
            vpt_policy,
        )
    else:
        _save_train_checkpoint(latest_checkpoint, args, {"phase": "initial", "timestamp": time.time()}, vpt_policy)
    args.base_checkpoint = latest_checkpoint
    save_optimizer_checkpoint(
        optimizer_checkpoint,
        policy_optimizers,
        {
            "stage": "initial",
            "model_checkpoint": latest_checkpoint,
            "optimizer_resume": optimizer_resume,
            "timestamp": time.time(),
        },
    )

    global_epoch = 0
    phase_checkpoint_pools: Dict[str, Dict[str, Dict[str, Any]]] = {phase: {} for phase in task_phases}
    external_phase_entry_pools: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if str(args.phase_entry_pool_map).strip():
        from self_evolution.components.spec_modes.tree.routing import load_route_checkpoint_pool_map

        external_phase_entry_pools = load_route_checkpoint_pool_map(args.phase_entry_pool_map)
    seed_pool = random_seed_list(int(args.start_state_pool_size))
    phase_checkpoint_pools, seed_pool, resume_pool_info = _load_resume_pool_state(args, phase_checkpoint_pools, seed_pool)
    if resume_pool_info.get("resume_pool_loaded"):
        print(json.dumps(resume_pool_info, sort_keys=True), flush=True)
    phase_head_resume_checkpoints, phase_head_resume_info = (
        _load_resume_phase_head_checkpoints(args)
        if independent_phase_heads
        else (
            {},
            {
                "resume_phase_heads_loaded": False,
                "resume_phase_heads_manifest": "",
                "resume_phase_heads_checkpoint": str(args.checkpoint or ""),
                "resume_phase_head_count": 0,
                "resume_phase_head_checkpoints": {},
            },
        )
    )
    if phase_head_resume_info.get("resume_phase_heads_loaded"):
        print(json.dumps(phase_head_resume_info, sort_keys=True), flush=True)
    best_checkpoints, resume_best_info = _load_resume_best_checkpoints(args)
    if resume_best_info.get("resume_best_loaded"):
        print(json.dumps(resume_best_info, sort_keys=True), flush=True)
    stop_config = BlockStopConfig(
        block_epochs=int(args.phase_switch_block_size),
        max_blocks=int(args.max_blocks_per_stage),
        plateau_patience=args.plateau_patience,
    )
    max_epochs = int(stop_config.block_epochs) * int(stop_config.max_blocks)
    resume_phase_histories: Dict[str, List[Dict[str, Any]]] = {phase: [] for phase in task_phases}
    resume_phase_success_rates: Dict[str, List[float]] = {phase: [] for phase in task_phases}
    resume_start_phase_index = 0
    resume_progress_info: Dict[str, Any] = {"resume_progress_loaded": False}
    resume_history, resume_phase_histories, resume_phase_success_rates, resume_start_phase_index, resume_global_epoch, resume_progress_info = _load_resume_phase_progress(args, stop_config)
    if resume_progress_info.get("resume_progress_loaded"):
        history = resume_history
        global_epoch = int(resume_global_epoch)
        print(json.dumps(resume_progress_info, sort_keys=True), flush=True)
    initial_start_phase = str(getattr(args, "start_phase", "")).strip()
    if initial_start_phase:
        resume_start_phase_index = task_phases.index(
            initial_start_phase
        )
        resume_progress_info = {
            "resume_progress_loaded": False,
            "resume_start_phase": initial_start_phase,
            "resume_start_phase_index": int(
                resume_start_phase_index
            ),
            "resume_global_epoch": 0,
            "resume_progress_reason": "initial_validation_bottleneck",
        }
    if str(args.resume_phase).strip():
        resume_pool_info = _apply_explicit_resume_pool_policy(
            args,
            phase_checkpoint_pools,
            task_phases,
            int(resume_start_phase_index),
            resume_pool_info,
        )
        phase_head_resume_info = _apply_explicit_resume_head_policy(
            args,
            phase_head_resume_checkpoints,
            best_checkpoints,
            task_phases,
            int(resume_start_phase_index),
            resume_pool_info,
            phase_head_resume_info,
        )
        print(
            json.dumps(
                {
                    "resume_phase_pool_preserved": resume_pool_info.get("resume_phase_pool_preserved"),
                    "resume_phase_pool_preserved_phase": resume_pool_info.get("resume_phase_pool_preserved_phase"),
                    "resume_phase_pool_preserved_count": resume_pool_info.get("resume_phase_pool_preserved_count"),
                    "resume_pool_reset_from_phase": resume_pool_info.get("resume_pool_reset_from_phase"),
                    "resume_pool_reset_phases": resume_pool_info.get("resume_pool_reset_phases"),
                    "resume_pool_reset_reason": resume_pool_info.get("resume_pool_reset_reason"),
                    "resume_phase_head_checkpoints": phase_head_resume_info.get("resume_phase_head_checkpoints"),
                    "resume_head_reset_phases": phase_head_resume_info.get("resume_head_reset_phases"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    resume = _resume_manifest(args)
    preserved = set(task_phases[:resume_start_phase_index])
    resume_manifest = resume[1] if resume is not None else {}
    phase_results = (
        {
            phase: dict(resume_manifest["phase_results"][phase])
            for phase in preserved
            if phase in resume_manifest["phase_results"]
        }
        if resume is not None
        else {}
    )
    phase_resume_bundles = (
        {
            phase: str(resume_manifest["phase_resume_bundles"][phase])
            for phase in preserved
            if phase in resume_manifest["phase_resume_bundles"]
        }
        if resume is not None
        else {}
    )
    if (
        initial_start_phase
        and resume is None
        and str(args.phase_entry_pool_map).strip()
    ):
        validation_prefix = build_validation_prefix(
            phases=task_phases,
            start_phase=initial_start_phase,
            phase_entry_pools=external_phase_entry_pools,
            phase_success_rates=(
                {}
                if int(resume_start_phase_index) == 0
                else validation_phase_rates(
                    args.phase_entry_pool_map
                )
            ),
            policy_checkpoint=latest_checkpoint,
            optimizer_checkpoint=str(optimizer_checkpoint),
        )
        (
            initial_results,
            initial_bundles,
            initial_policy_sources,
        ) = _materialize_validation_prefix(
            output_dir,
            args,
            validation_prefix=validation_prefix,
            phase_checkpoint_pools=phase_checkpoint_pools,
            seed_pool=seed_pool,
            policy_checkpoint=latest_checkpoint,
            optimizer_checkpoint=Path(optimizer_checkpoint),
        )
        phase_results.update(initial_results)
        phase_resume_bundles.update(initial_bundles)
        phase_head_resume_checkpoints.update(initial_policy_sources)
        phase_head_resume_info.update(
            {
                "resume_phase_heads_loaded": bool(
                    initial_policy_sources
                ),
                "resume_phase_head_count": len(
                    initial_policy_sources
                ),
                "resume_phase_head_checkpoints": dict(
                    initial_policy_sources
                ),
                "resume_phase_head_source_phases": {
                    phase: "initial_validation"
                    for phase in initial_policy_sources
                },
            }
        )
    args.resume_phase_head_checkpoints = dict(phase_head_resume_checkpoints)
    args.resume_progress_info = resume_progress_info
    args.resume_start_phase_index = int(resume_start_phase_index)

    for phase_index, phase in enumerate(task_phases):
        if phase_index < int(resume_start_phase_index):
            continue
        args.active_phase = phase
        tree_spec = args.curriculum_spec_data
        tree_mode = isinstance(tree_spec, Mapping) and str(tree_spec.get("spec_mode") or "") == "tree"
        if tree_mode:
            from self_evolution.components.spec_modes.tree.model import build_tree_index
            from self_evolution.components.spec_modes.tree.routing import phase_start_pool, phase_starts_fresh

            tree_index = build_tree_index(tree_spec)
            start_checkpoints = phase_start_pool(tree_spec, phase, phase_checkpoint_pools)
            if not start_checkpoints:
                start_checkpoints = dict(
                    external_phase_entry_pools.get(phase, {})
                )
            first_rl_phase = next(
                candidate
                for candidate in task_phases
                if tree_index.node(
                    tree_index.leaf_node_by_phase[candidate]
                ).get("executor", {}).get("type") != "script"
            )
            phase_uses_seed_pool = not start_checkpoints and (
                phase_starts_fresh(tree_spec, phase)
                or phase == first_rl_phase
                or (
                    resume is None
                    and not external_phase_entry_pools
                    and phase_index == int(resume_start_phase_index)
                )
            )
            script_phase = (
                tree_index.node(tree_index.leaf_node_by_phase[phase]).get("executor", {}).get("type")
                == "script"
            )
        else:
            start_checkpoints = {} if phase_index == 0 else dict(phase_checkpoint_pools[task_phases[phase_index - 1]])
            phase_uses_seed_pool = phase_index == 0
            script_phase = False
        args.phase_entry_pools[phase] = start_state_pool_manifest(
            start_checkpoints,
            metadata={
                "curriculum_id": str(args.curriculum_spec_data["curriculum_id"]),
                "kind": "phase_entry",
                "phase": phase,
            },
        )
        if independent_phase_heads:
            phase_dir = _phase_policy_dir(output_dir, phase)
            phase_dir.mkdir(parents=True, exist_ok=True)
            explicit_init_checkpoint = (
                args.checkpoint
                if args.checkpoint and not bool(args.resume_checkpoint_from_dir)
                else None
            )
            policy_init_entry = policy_init_entries.get(phase)
            source_checkpoint = (
                phase_head_resume_checkpoints.get(phase)
                or (
                    policy_init_entry["checkpoint"]
                    if policy_init_entry is not None
                    else None
                )
                or explicit_init_checkpoint
            )
            if phase in phase_head_resume_checkpoints:
                source_kind = "phase_head_resume"
            elif policy_init_entry is not None:
                source_kind = policy_init_entry["type"]
            elif explicit_init_checkpoint:
                source_kind = "explicit_checkpoint"
            else:
                source_kind = "fresh_start"
            args.phase_policy_initializations[phase] = {
                "type": source_kind,
                "source_phase": (
                    policy_init_entry["source_phase"]
                    if policy_init_entry is not None
                    else (
                        phase
                        if source_kind == "phase_head_resume"
                        else ""
                    )
                ),
                "checkpoint": str(source_checkpoint or ""),
            }
            vpt_policy = _init_train_vpt_policy(args, device, checkpoint_path=source_checkpoint)
            policy_optimizers = _build_policy_optimizers(vpt_policy, args)
            head_optimizer_resume = load_optimizer_checkpoint(
                source_checkpoint,
                policy_optimizers,
                device=device,
            ) if source_kind == "phase_head_resume" else {
                "optimizer_resumed": False,
                "optimizer_resume_reason": (
                    "weights_only_initialization"
                    if source_checkpoint
                    else "fresh_start"
                ),
            }
            head_optimizer_resume.update(_prepare_optimizer_hparams_after_resume(policy_optimizers, args, head_optimizer_resume))
            optimizer_checkpoint = _phase_optimizer_checkpoint(output_dir, phase)
            latest_checkpoint = str(_phase_policy_checkpoint(output_dir, phase, "initial.pt"))
            _save_train_checkpoint(
                latest_checkpoint,
                args,
                {
                    "stage": "phase_head_initial",
                    "train_head": phase,
                    "independent_phase_heads": True,
                    "source_checkpoint": str(source_checkpoint or ""),
                    "source_checkpoint_kind": source_kind,
                    "optimizer_resume": head_optimizer_resume,
                    "timestamp": time.time(),
                },
                vpt_policy,
            )
            save_optimizer_checkpoint(
                optimizer_checkpoint,
                policy_optimizers,
                {
                    "stage": "phase_head_initial",
                    "train_head": phase,
                    "model_checkpoint": latest_checkpoint,
                    "source_checkpoint": str(source_checkpoint or ""),
                    "source_checkpoint_kind": source_kind,
                    "optimizer_resume": head_optimizer_resume,
                    "timestamp": time.time(),
                },
            )
        else:
            optimizer_checkpoint = output_dir / "optimizer_latest.pt"
        prior_phase_success_rates = list(resume_phase_success_rates.get(phase, [])) if phase_index == int(resume_start_phase_index) else []
        stop_state = BlockStopState()
        resume_stop_status: Dict[str, Any] = {}
        for prior_success_rate in prior_phase_success_rates:
            resume_stop_status = stop_state.update(
                float(prior_success_rate),
                stop_config,
            )
        phase_history: List[Dict[str, Any]] = list(resume_phase_histories.get(phase, [])) if phase_index == int(resume_start_phase_index) else []
        start_epoch = max([int(item.get("epoch", 0) or 0) for item in phase_history] or [0]) + 1
        resume_should_stop = bool(resume_stop_status.get("should_stop")) or (
            script_phase and bool(phase_history)
        )
        phase_stop_reason = (
            (
                "deterministic_script_validation_batch_complete"
                if script_phase
                else str(resume_stop_status.get("reason") or "resume_history_stop")
            )
            if resume_should_stop
            else "max_blocks"
        )
        if not phase_uses_seed_pool and not start_checkpoints:
            phase_stop_reason = "no_start_checkpoints"
            if independent_phase_heads:
                phase_results[phase] = {
                    "phase": str(phase),
                    **build_phase_result(
                        [],
                        block_epochs=int(stop_config.block_epochs),
                    ),
                    "best_epoch": 0,
                    "best_global_epoch": 0,
                    "resume_checkpoint": str(phase_head_resume_checkpoints.get(phase) or ""),
                    "resume_optimizer_checkpoint": "",
                }
            phase_summary = {
                "phase": phase,
                "phase_index": int(phase_index),
                "stop_reason": phase_stop_reason,
                "independent_phase_heads": bool(independent_phase_heads),
                "epoch_count": len(phase_history),
                "start_mode": "empty_start_state_pool",
                "start_state_count": 0,
                "target_start_state_pool_size": int(args.start_state_pool_size),
                "current_start_pool_size": len(seed_pool) if phase_uses_seed_pool else 0,
                "start_seed_pool_size": 0,
                "start_checkpoint_pool_size": 0,
                "checkpoint_pool_size": 0,
                "next_start_state_count": 0,
                "next_start_state_checkpoints": [],
                "best_checkpoint": (best_checkpoints.get(phase) or BestCheckpointState()).to_dict(),
                "phase_result": dict(phase_results.get(phase) or {}),
            }
            history.append({"global_epoch": int(global_epoch), **phase_summary})
            phase_resume_bundles[phase] = _write_phase_resume_bundle(
                output_dir,
                args,
                phase=phase,
                phase_index=phase_index,
                status="failed_no_start_checkpoints",
                policy_checkpoint=latest_checkpoint,
                optimizer_checkpoint=optimizer_checkpoint,
                seed_pool=seed_pool,
                entry_world_checkpoints=start_checkpoints,
                phase_end_world_checkpoints=phase_checkpoint_pools[phase],
                phase_result=phase_results.get(phase),
            )
            _write_json(output_dir / f"phase_{phase}_summary.json", phase_summary)
            _write_manifest(output_dir, args, history, latest_checkpoint, phase_checkpoint_pools, seed_pool, best_checkpoints, resume_pool_info, phase_head_resume_info, resume_best_info, phase_results, phase_resume_bundles)
            tracking.log(logger, phase_summary, prefix="train", step=global_epoch)
            print(json.dumps(phase_summary, sort_keys=True), flush=True)
            break
        for epoch in (() if resume_should_stop else range(start_epoch, max_epochs + 1)):
            epoch_wall_start = time.time()
            global_epoch += 1
            latest_path = _phase_policy_checkpoint(output_dir, phase) if independent_phase_heads else output_dir / "latest.pt"
            _save_train_checkpoint(latest_path, args, {"stage": "before_epoch", "train_head": phase, "epoch": epoch, "timestamp": time.time()}, vpt_policy)
            latest_checkpoint = str(latest_path)
            checkpoint_output_dir = output_dir / "phase_end_checkpoints" / phase / f"epoch_{epoch:04d}"
            rollout_wall_start = time.time()
            results = run_online_epoch(
                args,
                latest_checkpoint,
                phase,
                epoch_index=global_epoch,
                seed_pool=seed_pool,
                start_checkpoints=start_checkpoints,
                checkpoint_output_dir=checkpoint_output_dir,
                collect_trajectory=not script_phase,
                executor=persistent_rollout_executor,
            )
            rollout_wall_seconds = time.time() - rollout_wall_start
            new_phase_end_checkpoints = usable_phase_end_checkpoints(results)
            phase_checkpoint_pools[phase] = extend_start_state_pool(
                phase_checkpoint_pools[phase],
                new_phase_end_checkpoints,
                int(args.start_state_pool_size),
            )
            metrics = _epoch_metrics(phase, epoch, results)
            metrics["curriculum_id"] = str(
                args.curriculum_spec_data["curriculum_id"]
            )
            metrics["global_epoch"] = int(global_epoch)
            metrics.update({
                "phase_index": int(phase_index),
                "phase_id": int(phase_index),
            })
            metrics["self_evolution_round"] = int(args.self_evolution_round)
            metrics["task_name"] = task_plan.task_name
            metrics["task"] = next(
                task.to_dict()
                for task in task_plan.family.variants
                if task.train_head == phase
            )
            args.budget_exhausted = (
                int(args.max_training_environment_steps) > 0
                and int(args.training_environment_steps_before)
                + _attempt_environment_steps(
                    history,
                    int(args.self_evolution_round),
                )
                + int(metrics["environment_steps"])
                >= int(args.max_training_environment_steps)
            )
            if independent_phase_heads:
                _record_success_block_candidate(
                    output_dir,
                    args,
                    phase=phase,
                    epoch=epoch,
                    global_epoch=global_epoch,
                    phase_history=phase_history,
                    metrics=metrics,
                    evaluated_checkpoint=latest_path,
                    evaluated_optimizer_checkpoint=optimizer_checkpoint,
                    vpt_policy=vpt_policy,
                )
            stop_status = stop_state.update(
                float(metrics["target_phase_success_rate"]),
                stop_config,
            )
            if script_phase:
                stop_status = {
                    **stop_status,
                    "should_stop": True,
                    "reason": "deterministic_script_validation_batch_complete",
                }
                data, algorithm_metrics = None, {"script_executor": True}
            else:
                data, algorithm_metrics = concat_ppo_trajectories(
                    results,
                    args,
                )
            train_args, kl_metrics = _epoch_training_args(args, global_epoch)
            reference_cuda_device = (
                _resolve_pretrained_kl_device(args, device)
                if pretrained_kl_policy is not None
                else ""
            )
            track_reference_cuda = bool(
                str(reference_cuda_device).startswith("cuda")
                and str(reference_cuda_device) != str(device)
                and torch.cuda.is_available()
            )
            if track_reference_cuda:
                torch.cuda.reset_peak_memory_stats(torch.device(reference_cuda_device))
            if script_phase:
                update_metrics = {
                    "trained_head": phase,
                    "rl_algorithm": "script",
                    "transition_count": 0,
                    "loss": None,
                    "update_skipped": True,
                    "skip_reason": "validated_deterministic_script_without_policy_update",
                }
            elif bool(stop_status.get("should_stop")):
                update_metrics = {
                    "trained_head": phase,
                    "rl_algorithm": str(args.rl_algorithm),
                    "transition_count": (
                        int(np.asarray(data["reward"]).shape[0])
                        if data is not None
                        else 0
                    ),
                    "loss": None,
                    "update_skipped": True,
                    "skip_reason": f"robust_stop_before_policy_update:{stop_status.get('reason')}",
                }
            elif data is None:
                update_metrics = {
                    "trained_head": phase,
                    "rl_algorithm": str(args.rl_algorithm),
                    "transition_count": 0,
                    "loss": None,
                    "update_skipped": True,
                    "skip_reason": "no_target_phase_transitions",
                }
            else:
                update_metrics = train_ppo_policy(
                    vpt_policy,
                    phase,
                    data,
                    train_args,
                    device,
                    policy_optimizers["policy"],
                    reference_policy=pretrained_kl_policy,
                )
                update_metrics["update_skipped"] = False
            if track_reference_cuda:
                update_metrics["pretrained_ref_cuda_max_reserved_gb"] = float(
                    torch.cuda.max_memory_reserved(torch.device(reference_cuda_device)) / 1024**3
                )
            metrics.update(algorithm_metrics)
            metrics.update(kl_metrics)
            metrics.update(update_metrics)
            metrics.update(_optimizer_hparam_metrics(policy_optimizers["policy"]))
            epoch_wall_seconds = time.time() - epoch_wall_start
            metrics["rollout_wall_seconds"] = rollout_wall_seconds
            metrics["epoch_wall_seconds"] = epoch_wall_seconds
            metrics["episodes_per_hour"] = float(metrics.get("num_episodes", 0) or 0) * 3600.0 / max(epoch_wall_seconds, 1e-6)
            metrics["transitions_per_second"] = float(metrics.get("transition_count", 0) or 0) / max(epoch_wall_seconds, 1e-6)
            metrics["stop_status"] = stop_status
            metrics["checkpoint_before_epoch"] = latest_checkpoint
            metrics["start_mode"] = "fresh_start" if not start_checkpoints else "mixed_start_state_pool"
            metrics["start_state_pool_size"] = len(start_checkpoints)
            metrics["target_start_state_pool_size"] = int(args.start_state_pool_size)
            metrics["current_start_pool_size"] = len(seed_pool) if phase_uses_seed_pool else len(start_checkpoints)
            metrics["start_seed_pool_size"] = len(seed_pool) if phase_uses_seed_pool else 0
            metrics["start_checkpoint_pool_size"] = len(start_checkpoints)
            metrics["new_phase_end_checkpoint_count"] = len(new_phase_end_checkpoints)
            metrics["next_start_state_pool_size"] = len(phase_checkpoint_pools[phase])
            metrics["checkpoint_pool_size"] = len(phase_checkpoint_pools[phase])
            _maybe_save_best_checkpoint(
                output_dir,
                args,
                best_checkpoints,
                train_head=phase,
                epoch=epoch,
                global_epoch=global_epoch,
                metrics=metrics,
                evaluated_checkpoint=latest_path,
                evaluated_optimizer_checkpoint=optimizer_checkpoint,
            )
            phase_history.append(metrics)
            history.append(metrics)

            print(json.dumps({key: value for key, value in metrics.items() if key != "results"}, sort_keys=True), flush=True)
            _save_train_checkpoint(
                latest_path,
                args,
                {
                    "stage": f"online_{args.rl_algorithm}_epoch",
                    "train_head": phase,
                    "epoch": epoch,
                    "global_epoch": global_epoch,
                    "metrics": {key: value for key, value in metrics.items() if key != "results"},
                    "timestamp": time.time(),
                },
                vpt_policy,
            )
            save_optimizer_checkpoint(
                optimizer_checkpoint,
                policy_optimizers,
                {
                    "stage": f"online_{args.rl_algorithm}_epoch",
                    "train_head": phase,
                    "epoch": epoch,
                    "global_epoch": global_epoch,
                    "model_checkpoint": str(latest_path),
                    "metrics": {key: value for key, value in metrics.items() if key != "results"},
                    "timestamp": time.time(),
                },
            )
            latest_checkpoint = str(latest_path)
            _write_manifest(output_dir, args, history, latest_checkpoint, phase_checkpoint_pools, seed_pool, best_checkpoints, resume_pool_info, phase_head_resume_info, resume_best_info, phase_results, phase_resume_bundles)
            tracking.log(logger, {key: value for key, value in metrics.items() if key != "results"}, prefix="train", step=global_epoch)
            if bool(stop_status.get("should_stop")):
                phase_stop_reason = str(stop_status["reason"])
                break
            if args.budget_exhausted:
                phase_stop_reason = "training_environment_step_budget"
                break

        phase_checkpoint = (
            _phase_policy_checkpoint(output_dir, phase, f"phase_{phase}_final.pt")
            if independent_phase_heads
            else output_dir / f"phase_{phase}_final.pt"
        )
        latest_path = _phase_policy_checkpoint(output_dir, phase) if independent_phase_heads else output_dir / "latest.pt"
        phase_result: Dict[str, Any] = {}
        phase_result_checkpoint_restored = False
        if independent_phase_heads:
            phase_result = _build_phase_result(
                phase,
                phase_history,
                block_epochs=int(stop_config.block_epochs),
            )
            phase_result["all_success_rates"] = [
                float(item["target_phase_success_rate"])
                for item in phase_history
            ]
            phase_result["stop_reason"] = phase_stop_reason
            _restore_phase_result_checkpoint(
                phase_result,
                latest_checkpoint=latest_path,
                final_checkpoint=phase_checkpoint,
                optimizer_checkpoint=Path(optimizer_checkpoint),
            )
            phase_result_checkpoint_restored = True
            phase_result["checkpoint_restored"] = True
            phase_results[phase] = dict(phase_result)
        phase_summary = {
            "phase": phase,
            "phase_index": int(phase_index),
            "stop_reason": phase_stop_reason,
            "independent_phase_heads": bool(independent_phase_heads),
            "epoch_count": len(phase_history),
            "start_mode": "fresh_start" if phase_uses_seed_pool else "mixed_start_state_pool",
            "start_state_count": len(start_checkpoints),
            "target_start_state_pool_size": int(args.start_state_pool_size),
            "current_start_pool_size": len(seed_pool) if phase_uses_seed_pool else len(start_checkpoints),
            "start_seed_pool_size": len(seed_pool) if phase_uses_seed_pool else 0,
            "start_checkpoint_pool_size": len(start_checkpoints),
            "success_rate_history": [float(item["target_phase_success_rate"]) for item in phase_history],
            "block_success_rate_history": list(stop_state.block_values),
            "block_success_rate_aggregation": "mean",
            "next_start_state_count": len(phase_checkpoint_pools[phase]),
            "checkpoint_pool_size": len(phase_checkpoint_pools[phase]),
            "next_start_state_checkpoints": list(
                start_state_pool_index(phase_checkpoint_pools[phase])
            ),
            "next_start_state_entries": dict(start_state_pool_index(phase_checkpoint_pools[phase])),
            "final_checkpoint": str(phase_checkpoint),
            "optimizer_checkpoint": str(optimizer_checkpoint),
            "best_checkpoint": (best_checkpoints.get(phase) or BestCheckpointState()).to_dict(),
            "phase_result": dict(phase_result),
            "phase_result_mean_success_rate": phase_result.get("mean_success_rate"),
            "phase_result_credited_success_rate": phase_result.get(
                "credited_success_rate"
            ),
            "phase_result_best_success_rate": phase_result.get("best_success_rate"),
            "phase_result_selected_block": phase_result.get("selected_block"),
        }
        if not phase_result_checkpoint_restored:
            _save_train_checkpoint(phase_checkpoint, args, {"stage": "phase_final", "train_head": phase, "summary": phase_summary, "timestamp": time.time()}, vpt_policy)
            _save_train_checkpoint(latest_path, args, {"stage": "after_phase", "train_head": phase, "summary": phase_summary, "timestamp": time.time()}, vpt_policy)
            save_optimizer_checkpoint(
                optimizer_checkpoint,
                policy_optimizers,
                {
                    "stage": "after_phase",
                    "train_head": phase,
                    "model_checkpoint": str(latest_path),
                    "summary": phase_summary,
                    "timestamp": time.time(),
                },
            )
        latest_checkpoint = str(latest_path)
        phase_resume_bundles[phase] = _write_phase_resume_bundle(
            output_dir,
            args,
            phase=phase,
            phase_index=phase_index,
            status=(
                "measured"
                if phase_result
                else "completed_without_phase_result"
            ),
            policy_checkpoint=latest_path,
            optimizer_checkpoint=optimizer_checkpoint,
            seed_pool=seed_pool,
            entry_world_checkpoints=start_checkpoints,
            phase_end_world_checkpoints=phase_checkpoint_pools[phase],
            phase_result=phase_result,
        )
        _write_json(output_dir / f"phase_{phase}_summary.json", phase_summary)
        _write_manifest(output_dir, args, history, latest_checkpoint, phase_checkpoint_pools, seed_pool, best_checkpoints, resume_pool_info, phase_head_resume_info, resume_best_info, phase_results, phase_resume_bundles)
        tracking.log(logger, phase_summary, prefix="train", step=global_epoch)
        print(json.dumps({"phase_result": phase_result}, sort_keys=True), flush=True)
        if args.budget_exhausted or bool(args.require_round_planning):
            break

    args.training_complete = not args.budget_exhausted
    args.active_phase = ""
    _write_manifest(output_dir, args, history, latest_checkpoint, phase_checkpoint_pools, seed_pool, best_checkpoints, resume_pool_info, phase_head_resume_info, resume_best_info, phase_results, phase_resume_bundles)
    cuda_memory_reservation.clear()
    logger.finish()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-name", required=True, choices=TASK_FILE_NAMES)
    parser.add_argument("--resume-dir", default="", help="Resume only from this run directory's manifest.json, including model, optimizer, phase progress, results, and state pools.")
    parser.add_argument("--resume-phase", default="", help="With --resume-dir, reset phase progress from this bottleneck onward while restoring phase heads, start-state pools, and optimizer states.")
    parser.add_argument("--start-phase", default="", help="For a fresh run, preserve phases validated before this initial bottleneck and train from its saved entry-state pool.")
    parser.add_argument("--require-round-planning", type=boolean_argument, required=True, help="Return each completed phase to the controller for round-end planning.")
    parser.add_argument("--training-environment-steps-before", type=int, required=True)
    parser.add_argument("--max-training-environment-steps", type=int, required=True)
    parser.add_argument("--checkpoint", help="Optional model checkpoint file for weights-only initialization; directories are rejected and optimizer/progress are not restored.")
    parser.add_argument("--curriculum-spec", required=True, help="Validated curriculum JSON whose registered timeout/success/reward settings are applied by phase workers.")
    parser.add_argument("--independent-phase-heads", type=boolean_argument, required=True, help="Train/save a separate policy and optimizer for each curriculum phase.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-seeds", type=int, required=True, help="Seed/start-state groups sampled from the seed pool per epoch.")
    parser.add_argument("--group-size", type=int, required=True, help="Rollouts per seed/checkpoint start for group-relative advantages.")
    parser.add_argument("--num-workers", type=int, required=True, help="Parallel rollout workers.")
    parser.add_argument("--max-steps", type=int, required=True, help="Global hard cap per phase-start episode; actual phase cap is min(this, current phase timeout).")
    parser.add_argument("--phase-switch-block-size", type=int, required=True, help="Epochs per phase-decision block.")
    parser.add_argument("--fresh-stream-speed-mode", type=boolean_argument, required=True, help="Train one shared policy from complete fresh-root task rollouts without world checkpoints or SL.")
    parser.add_argument("--multitask-manifest", default="", help="JARVIS task manifest used to mix task-conditioned episodes in fresh-stream speed mode.")
    parser.add_argument("--persistent-env-lanes", type=boolean_argument, default=False, help="Keep one Minecraft process alive in each rollout worker across PPO waves.")
    parser.add_argument("--model-checkpoint-interval-updates", type=int, default=20, help="Write a numbered model and optimizer checkpoint every N PPO updates.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--multitask-codex-enabled", type=boolean_argument, default=False)
    parser.add_argument("--multitask-codex-max-calls", type=int, default=30)
    parser.add_argument("--multitask-codex-model", default="gpt-5.6-sol")
    parser.add_argument("--multitask-codex-reasoning-effort", default="high")
    parser.add_argument("--multitask-codex-proxy", default="")
    parser.add_argument("--multitask-codex-timeout-seconds", type=int, default=1800)
    parser.add_argument("--fresh-speed-phase-timeout-cap", type=int, required=True, help="Training-only cap for the selected RL leaf; benchmark evaluation keeps the curriculum timeout.")
    parser.add_argument("--rl-subgoal-retry-steps", type=int, required=True, help="Reset low-level recurrent state at this many unsuccessful steps.")
    parser.add_argument("--retry-rl-phase-until-episode-end", type=boolean_argument, required=True, help="Retry timed-out RL phases until the environment horizon.")
    parser.add_argument("--retry-script-phase-until-episode-end", type=boolean_argument, required=True, help="Retry timed-out script phases until the environment horizon.")
    parser.add_argument("--minimum-episodes-per-update", type=int, required=True, help="Minimum complete fresh-root episodes collected before each PPO update.")
    parser.add_argument("--plateau-patience", type=json.loads, default=2, help="Integer stale blocks or a fractional share of completed phase blocks.")
    parser.add_argument("--max-blocks-per-stage", type=int, required=True, help="Maximum success-rate blocks per curriculum phase.")
    parser.add_argument("--start-state-pool-size", type=int, required=True, help="Target number of distinct seed start-state checkpoints to keep per phase.")
    parser.add_argument("--phase-entry-pool-map", default="", help="Controller-produced explicit phase entry pools, used for dynamic branch handoffs.")
    parser.add_argument("--policy-init-checkpoint-map", default="", help="Controller-produced child policy weight initialization map.")
    parser.add_argument("--policy-train-scope", choices=VPT_TRAIN_SCOPES, required=True, help="Trainable VPT actor scope: pi_head, last actor layers, or full actor path.")
    parser.add_argument("--task-head-count", type=int, default=0)
    parser.add_argument("--task-head-rank", type=int, default=16)
    parser.add_argument("--task-head-target-count-dim", type=int, default=0, help="One-hot collection-count input width for the residual actor and critic heads; Wood uses 4.")
    parser.add_argument("--rl-algorithm", choices=("ppo",), required=True)
    parser.add_argument("--vpt-lr", type=float, required=True, help="Learning rate for trainable VPT actor parameters.")
    parser.add_argument("--task-head-lr", type=float, default=1.0e-4, help="Learning rate for residual actor heads; also used by their value heads unless --critic-lr is set.")
    parser.add_argument("--critic-lr", type=float, default=None, help="Separate learning rate for value parameters; omitted retains the existing optimizer groups and checkpoint layout.")
    parser.add_argument("--vpt-weight-decay", type=float, required=True, help="Weight decay for VPT parameters.")
    parser.add_argument(
        "--override-optimizer-hparams",
        type=boolean_argument,
        required=True,
        help="After loading an optimizer checkpoint, replace its lr/weight_decay groups with the configured backbone, task-head, critic and weight-decay values.",
    )
    parser.add_argument("--ppo-mini-batch-size", dest="ppo_mini_batch_size", type=int, required=True, help="PPO minibatch size for policy updates.")
    parser.add_argument("--ppo-micro-batch-size", type=int, required=True, help="Feed-forward PPO backward micro-batch size for gradient accumulation. 0 uses --ppo-mini-batch-size directly.")
    parser.add_argument("--ppo-target-chunk-size", type=int, required=True, help="No-grad recurrent sequence chunk used to compute value/GAE targets. 0 follows --tbptt-t, then --ppo-mini-batch-size.")
    parser.add_argument("--tbptt-t", type=int, required=True, help="Recurrent TBPTT time length per backward chunk. 0 uses --ppo-mini-batch-size directly.")
    parser.add_argument("--ppo-visual-checkpoint-frames", type=int, default=0, help="STEVE-1 CNN activation recomputation in frame chunks; recurrent BPTT length is unchanged. 0 disables.")
    parser.add_argument("--tbptt-b", type=int, required=True, help="Episode sequences replayed together per recurrent TBPTT backward chunk.")
    parser.add_argument("--tbptt-optimizer-b", type=int, required=True, help="Episode sequences per recurrent PPO optimizer step, or context fragments per step in context mode. 0 derives max(tbptt_b, ppo_mini_batch_size / tbptt_t).")
    parser.add_argument("--tbptt-loss-normalization", choices=("task_episode", "sequence", "token", "context"), required=True, help="task_episode balances task root counts without inverse-length weights; sequence weights phase trajectories equally; token weights timesteps; context averages valid timesteps in fixed-context optimizer minibatches.")
    parser.add_argument("--ppo-epochs", dest="ppo_epochs", type=int, required=True, help="Number of PPO passes over each rollout batch.")
    parser.add_argument("--ppo-gradient-accumulation-steps", type=int, default=1, help="Context minibatches accumulated per Adam step; normalize by their total valid transitions and clip once after accumulation.")
    parser.add_argument("--ppo-max-optimizer-steps-per-epoch", type=int, default=0, help="In context replay, increase accumulation to use at most this many Adam steps per data pass without dropping samples. 0 leaves accumulation uncapped.")
    parser.add_argument("--ppo-clip-ratio", type=float, required=True)
    parser.add_argument("--ppo-gamma", type=float, required=True)
    parser.add_argument("--ppo-gae-lambda", type=float, required=True)
    parser.add_argument("--value-loss-coef", type=float, required=True)
    parser.add_argument("--value-clip-ratio", type=float, required=True)
    parser.add_argument("--ppo-detach-value-backbone", type=boolean_argument, default=False, help="In TBPTT PPO, train the critic head on detached value latents without sending value-loss gradients into the shared actor backbone.")
    parser.add_argument("--ppo-post-update-prefix-diagnostic", type=boolean_argument, default=False, help="After each TBPTT update, measure policy movement on stored root prefixes of at most 64 frames without changing training.")
    parser.add_argument("--ppo-post-update-prefix-roots", type=int, default=4, help="Number of evenly spaced task/root prefixes included in the post-update diagnostic.")
    parser.add_argument("--no-ppo-advantage-norm", type=boolean_argument, required=True, help="Disable PPO advantage normalization after GAE.")
    parser.add_argument("--kl-coef", type=float, required=True)
    parser.add_argument("--kl-coef-decay", type=float, required=True, help="Per-global-epoch multiplicative decay for --kl-coef. 1.0 keeps the KL penalty fixed.")
    parser.add_argument("--pretrained-kl-coef", type=float, required=True, help="Auxiliary KL coefficient anchoring the policy to the frozen pretrained controller.")
    parser.add_argument("--pretrained-kl-direction", choices=("current_reference", "reference_current"), default="current_reference", help="Argument order of pretrained KL; reference_current matches the VPT paper.")
    parser.add_argument("--pretrained-kl-coef-decay", type=float, required=True, help="Per-global-epoch multiplicative decay for --pretrained-kl-coef.")
    parser.add_argument("--pretrained-kl-device", required=True, help="Device for the frozen VPT BC reference policy: cpu, train, auto, or an explicit cuda:N.")
    parser.add_argument("--entropy-coef", type=float, required=True)
    parser.add_argument("--grad-clip", type=float, required=True)
    parser.add_argument("--simulator-jar", required=True)
    parser.add_argument("--torch-threads", type=int, required=True)
    parser.add_argument("--worker-start-stagger-seconds", type=float, required=True, help="Delay rollout worker starts by worker_index * this many seconds to reduce MineStudio reset storms.")
    parser.add_argument("--voxel-range", type=int, nargs=6, required=True, help="Relative MineStudio voxel request bounds: x0 x1 y0 y1 z0 z1.")
    parser.add_argument("--voxel-feature-interval", type=int, required=True, help="Steps between configured voxel feature refreshes.")
    parser.add_argument("--voxel-feature-cache-ttl", type=int, required=True, help="Maximum age in steps for a cached voxel feature.")
    parser.add_argument("--malmo-port-base", type=int, required=True, help="Base port for slot-partitioned Malmo EnvServer port selection.")
    parser.add_argument("--malmo-port-pool-size", type=int, required=True, help="Number of ports reserved from --malmo-port-base for rollout workers. Each worker slot randomly samples from its own sub-pool.")
    parser.add_argument("--demo-video-prob", type=float, required=True, help="Per-rollout probability of saving a lightweight demo video. 0 disables demo videos.")
    parser.add_argument("--demo-video-dir", required=True, help="Directory for sampled rollout demo videos.")
    parser.add_argument("--demo-video-frame-interval", type=int, required=True, help="Save one demo frame every N env steps.")
    parser.add_argument("--demo-video-fps", type=float, required=True)
    parser.add_argument("--demo-video-max-frames", type=int, required=True, help="Maximum frames per demo video. 0 means no explicit cap.")
    parser.add_argument("--no-request-voxels", type=boolean_argument, required=True)
    parser.add_argument("--phase-signal-request-interval", type=int, required=True, help="When --no-request-voxels is set, request voxels every N target-phase steps to refresh tree/log signals. 0 disables sparse requests.")
    parser.add_argument("--deterministic-rollout", type=boolean_argument, required=True)
    parser.add_argument("--policy-backend", choices=POLICY_BACKENDS, required=True, help="MineStudio base policy implementation.")
    parser.add_argument("--vpt-model-path", help="Explicit base VPT model architecture path. When paired with --vpt-weights-path, these assets initialize the train and rollout policies.")
    parser.add_argument("--vpt-weights-path", help="Explicit base VPT weights path, typically the VPT BC checkpoint.")
    parser.add_argument("--steve1-model-path")
    parser.add_argument("--rollout-device", required=True)
    parser.add_argument("--rollout-vpt-actor-count", type=int, required=True, help="Use this many centralized VPT inference actors. 0 uses per-worker inference.")
    parser.add_argument("--rollout-vpt-actor-devices", required=True, help="Comma-separated devices for centralized VPT actors, e.g. cuda:1,cuda:2. During training, auto balances over visible GPUs other than --train-device, sharing only when one GPU is visible.")
    parser.add_argument("--rollout-vpt-actor-batch-size", type=int, required=True, help="Maximum number of env-step inference requests batched per centralized VPT actor forward.")
    parser.add_argument("--rollout-vpt-actor-max-wait-seconds", type=float, required=True, help="Maximum wait to gather a centralized VPT inference batch.")
    parser.add_argument("--rollout-vpt-actor-start-timeout-seconds", type=float, required=True, help="Seconds to wait for centralized VPT actors to load and accept RPCs.")
    parser.add_argument("--reserve-cuda-memory-gb-per-gpu", required=True, help="Keep the CUDA peak reserved on devices used by this run. Pass 0/off to disable, or a numeric value for a fixed live guard on every visible GPU.")
    parser.add_argument("--reserve-cuda-memory-worker-gb", type=float, required=True, help="Minimum auto-reservation estimate for each rollout actor; serialized VPT size may raise it.")
    parser.add_argument("--reserve-cuda-memory-train-gb", type=float, required=True, help="Driver-level GB left free after auto mode prewarms the trainer's reusable CUDA cache.")
    parser.add_argument("--reserve-cuda-memory-reference-gb", type=float, required=True, help="Reusable CUDA cache target for the frozen PPO reference policy and its training batches.")
    parser.add_argument("--train-device", required=True)
    parser.add_argument("--local-cache-dir", required=True)
    parser.add_argument("--mp-start-method", choices=("spawn", "fork", "forkserver"), required=True)
    tracking.add_tracking_arguments(parser)
    parser.add_argument("--self-evolution-round", type=int, required=True)
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    shared_rollout_runtime: Optional[Any] = None,
) -> int:
    args = build_parser().parse_args(argv)
    with ExitStack() as rollout_stack:
        return _train_main(args, rollout_stack, shared_rollout_runtime)


if __name__ == "__main__":
    main()
