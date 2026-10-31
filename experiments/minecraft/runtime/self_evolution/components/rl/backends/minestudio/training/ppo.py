"""PPO update with VPT value head and GAE."""

from __future__ import annotations

import json
import time
from itertools import islice
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..model.vpt_actor import set_vpt_train_scope, vpt_trainable_parameters
from ..model.policy_backend import (
    apply_action_profiles,
    expand_action_profile_logits,
    forward_policy,
    policy_input_from_images,
)
from ..utils.cuda_memory import prewarm_cuda_cache_leaving_headroom
from ..vpt_state import map_vpt_state


def _rewarm_auto_cuda_cache_after_empty_cache(args: Any, device: str) -> Dict[str, Any]:
    """Restore the trainer cache claim after an intentional allocator flush."""

    reserve_raw = str(args.reserve_cuda_memory_gb_per_gpu).strip().lower()
    if reserve_raw != "auto" or not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    summary = prewarm_cuda_cache_leaving_headroom(
        str(device),
        float(args.reserve_cuda_memory_train_gb),
    )
    print(
        json.dumps({"cuda_memory_rewarm_after_cache_clear": summary}, sort_keys=True),
        flush=True,
    )
    return summary
from .algo_common import (
    action_for_logits,
    detach_vpt_state,
    explained_variance,
    module_device,
    sequence_initial_vpt_state,
    sequence_policy_condition,
    tbptt_reference_logits,
    tbptt_state_for_batch,
    vpt_base_logits_from_batch,
    policy_value_norm_from_latent,
)


def concat_ppo_trajectories(results: Sequence[Mapping[str, Any]], args: Any) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    keys = [
        "latent",
        "value_latent",
        "aux",
        "base_buttons",
        "base_camera",
        "buttons",
        "camera",
        "old_logprob",
        "reward",
        "old_buttons",
        "old_camera",
        "task_index",
        "head_index",
        "target_count",
    ]
    needs_vpt_image = str(args.policy_train_scope) in {"vpt_last", "full_vpt"}
    if needs_vpt_image:
        keys.append("vpt_image")
    chunks: Dict[str, List[np.ndarray]] = {key: [] for key in keys}
    sequences: List[Dict[str, Any]] = []
    skipped_transitions = 0
    scores: List[float] = []

    for result_index, result in enumerate(results):
        trajectory = result.get("trajectory")
        if trajectory is None:
            continue
        rewards = np.asarray(trajectory["reward"], dtype=np.float32).reshape(-1)
        score = float(result["episode_score"])
        initial_state_path = result["start_vpt_state_path"]
        sequence = {
            "latent": np.asarray(trajectory["latent"]),
            "value_latent": np.asarray(trajectory.get("value_latent", trajectory["latent"])),
            "base_buttons": np.asarray(trajectory["base_buttons"]),
            "base_camera": np.asarray(trajectory["base_camera"]),
            "buttons": np.asarray(trajectory["buttons"]),
            "camera": np.asarray(trajectory["camera"]),
            "old_logprob": np.asarray(trajectory["old_logprob"], dtype=np.float32),
            "reward": rewards,
            "initial_vpt_state_path": initial_state_path or "",
            "policy_condition": trajectory.get("policy_condition"),
            "policy_condition_segments": list(trajectory.get("policy_condition_segments", [])),
            "action_profile": str(trajectory.get("action_profile") or ""),
            "initial_vpt_state": trajectory.get("initial_vpt_state"),
            "recurrent_reset_steps": list(trajectory.get("recurrent_reset_steps", [])),
        }
        task_index = int(trajectory.get("task_index", dict(result.get("benchmark_case") or {}).get("task_index", 0)))
        sequence["task_index"] = np.full(rewards.shape, task_index, dtype=np.int64)
        sequence["task_id"] = str(result.get("task_id") or task_index)
        sequence["phase"] = str(result.get("phase") or "")
        sequence["head_index"] = np.broadcast_to(
            np.asarray(trajectory.get("head_index", task_index), dtype=np.int64), rewards.shape,
        ).copy()
        sequence["old_buttons"] = np.asarray(trajectory.get("old_buttons", trajectory["base_buttons"]))
        sequence["old_camera"] = np.asarray(trajectory.get("old_camera", trajectory["base_camera"]))
        sequence["episode_index"] = int(result.get("episode_index", result_index))
        sequence["target_count"] = np.full(
            rewards.shape, int((sequence["policy_condition"] or {}).get("target_count", 0)), dtype=np.int64,
        )
        if needs_vpt_image:
            sequence["vpt_image"] = np.asarray(trajectory["vpt_image"], dtype=np.uint8)
        sequences.append(sequence)
        scores.append(score)
        for key in ("latent", "aux", "base_buttons", "base_camera", "buttons", "camera", "old_logprob"):
            chunks[key].append(np.asarray(trajectory[key]))
        for key in ("value_latent", "old_buttons", "old_camera", "task_index", "head_index", "target_count"):
            chunks[key].append(sequence[key])
        chunks["reward"].append(rewards)
        if needs_vpt_image:
            chunks["vpt_image"].append(np.asarray(trajectory["vpt_image"], dtype=np.uint8))

    if not chunks["reward"]:
        return None, {
            "ppo_sequence_count": 0,
            "ppo_initial_vpt_state_sequence_count": 0,
            "ppo_kept_transition_count": 0,
            "ppo_filtered_transition_count": int(skipped_transitions),
        }

    data = {key: np.concatenate(values, axis=0) for key, values in chunks.items()}
    if sequences:
        task_episodes: Dict[int, set[int]] = {}
        for sequence in sequences:
            task_index = int(np.asarray(sequence["task_index"]).reshape(-1)[0])
            episode_index = int(sequence["episode_index"])
            task_episodes.setdefault(task_index, set()).add(episode_index)
        task_count = len(task_episodes)
        total_items = sum(len(sequence["reward"]) for sequence in sequences)
        task_weights = {
            task_index: 1.0 / (task_count * len(episodes))
            for task_index, episodes in task_episodes.items()
        }
        # Balance root counts without dividing by action-dependent episode lengths.
        weight_mean = sum(
            len(sequence["reward"]) * task_weights[int(sequence["task_index"][0])]
            for sequence in sequences
        ) / total_items
        weights = []
        for sequence in sequences:
            task_index = int(np.asarray(sequence["task_index"]).reshape(-1)[0])
            weight = task_weights[task_index] / weight_mean
            sequence["loss_weight"] = np.full(
                len(sequence["reward"]),
                weight,
                dtype=np.float32,
            )
            weights.append(sequence["loss_weight"])
        data["loss_weight"] = np.concatenate(weights, axis=0)
    data["sequences"] = sequences
    score_np = np.asarray(scores, dtype=np.float32)
    metrics = {
        "ppo_sequence_count": int(len(sequences)),
        "ppo_initial_vpt_state_sequence_count": int(
            sum(1 for sequence in sequences if sequence.get("initial_vpt_state_path"))
        ),
        "ppo_kept_transition_count": int(data["reward"].shape[0]),
        "ppo_filtered_transition_count": int(skipped_transitions),
        "ppo_episode_score_mean": float(score_np.mean()) if score_np.size else 0.0,
        "ppo_episode_score_std": float(score_np.std()) if score_np.size else 0.0,
    }
    return data, metrics


def _gae_returns(rewards: np.ndarray, values: np.ndarray, gamma: float, gae_lambda: float) -> Tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    next_value = 0.0
    for step in range(rewards.shape[0] - 1, -1, -1):
        delta = rewards[step] + float(gamma) * next_value - values[step]
        last_gae = delta + float(gamma) * float(gae_lambda) * last_gae
        advantages[step] = last_gae
        next_value = values[step]
    returns = advantages + values
    return advantages.astype(np.float32), returns.astype(np.float32)


def _normalize_sequence_advantages(sequences: Sequence[Dict[str, np.ndarray]]) -> Tuple[float, float]:
    advantage_rows = [
        np.asarray(sequence["advantage"], dtype=np.float32).reshape(-1)
        for sequence in sequences
        if np.asarray(sequence["advantage"]).size > 0
    ]
    advantages = np.concatenate(advantage_rows)
    weights = np.concatenate([sequence["loss_weight"] for sequence in sequences])
    mean = float(np.average(advantages, weights=weights))
    variance = float(np.average(np.square(advantages - mean), weights=weights))
    std = float(np.sqrt(max(0.0, variance)))
    denom = std if std > 1e-8 else 1.0
    for sequence in sequences:
        sequence["advantage"] = ((np.asarray(sequence["advantage"], dtype=np.float32) - mean) / denom).astype(np.float32)
    return mean, std


def _flatten_sequence_field(sequences: Sequence[Mapping[str, np.ndarray]], key: str) -> np.ndarray:
    return np.concatenate([np.asarray(sequence[key]) for sequence in sequences], axis=0)


def _value_output_metrics(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if not values.size:
        return {
            "old_value_mean": 0.0,
            "old_value_std": 0.0,
            "old_value_min": 0.0,
            "old_value_p10": 0.0,
            "old_value_p50": 0.0,
            "old_value_p90": 0.0,
            "old_value_max": 0.0,
        }
    return {
        "old_value_mean": float(values.mean()),
        "old_value_std": float(values.std()),
        "old_value_min": float(values.min()),
        "old_value_p10": float(np.quantile(values, 0.10)),
        "old_value_p50": float(np.quantile(values, 0.50)),
        "old_value_p90": float(np.quantile(values, 0.90)),
        "old_value_max": float(values.max()),
    }


def _target_group_diagnostic(
    sequences: Sequence[Mapping[str, Any]], raw_advantages: Sequence[np.ndarray],
    *, task_episode_weights: bool,
) -> Dict[str, Any]:
    """Summarize existing CPU targets; signed advantage mass is not a gradient."""
    groups = {"by_task": {}, "by_condition_text": {}}
    total_items = sum(len(sequence["reward"]) for sequence in sequences)
    for sequence, raw in zip(sequences, raw_advantages):
        condition_text = str((sequence["policy_condition"] or {}).get("text", ""))
        for grouping, key in (("by_task", sequence["task_id"]), ("by_condition_text", condition_text)):
            groups[grouping].setdefault(key, []).append((sequence, raw))

    result = {
        "scope": "pre-update targets; transition means/fractions; not per-task gradients",
        "task_episode_weights_reported": task_episode_weights,
        "task_episode_weight_semantics": "full-batch w/N; negative advantage mass is signed" if task_episode_weights else None,
    }
    for grouping, entries in groups.items():
        summaries = {}
        for key, rows in entries.items():
            count = sum(len(sequence["reward"]) for sequence, _ in rows)
            value_mean = sum(float(np.sum(sequence["old_value"], dtype=np.float64)) for sequence, _ in rows) / count
            return_mean = sum(float(np.sum(sequence["return"], dtype=np.float64)) for sequence, _ in rows) / count
            summary = {
                "root_count": len({(int(sequence["task_index"][0]), sequence["episode_index"]) for sequence, _ in rows}),
                "sequence_count": len(rows),
                "transition_count": count,
                "phases": sorted({sequence["phase"] for sequence, _ in rows}),
                "old_value_mean": value_mean,
                "return_mean": return_mean,
                "value_minus_return_mean": value_mean - return_mean,
            }
            for label, arrays in (
                ("raw_advantage", [raw for _, raw in rows]),
                ("normalized_advantage", [sequence["advantage"] for sequence, _ in rows]),
            ):
                summary[f"{label}_mean"] = sum(float(np.sum(array, dtype=np.float64)) for array in arrays) / count
                summary[f"{label}_positive_fraction"] = sum(int(np.count_nonzero(array > 0)) for array in arrays) / count
                summary[f"{label}_negative_fraction"] = sum(int(np.count_nonzero(array < 0)) for array in arrays) / count
            if task_episode_weights:
                weight_sum = sum(float(np.sum(sequence["loss_weight"], dtype=np.float64)) for sequence, _ in rows)
                summary["task_episode_loss_weight_sum"] = weight_sum
                summary["task_episode_loss_weight_share"] = weight_sum / total_items
                for sign, clip in (("positive", np.maximum), ("negative", np.minimum)):
                    summary[f"task_episode_{sign}_advantage_mass"] = sum(
                        float(np.sum(sequence["loss_weight"] * clip(sequence["advantage"], 0.0), dtype=np.float64))
                        for sequence, _ in rows
                    ) / total_items
            summaries[key] = summary
        result[grouping] = summaries
    return result


def _attach_flat_ppo_targets(vpt_policy: torch.nn.Module, data: Dict[str, Any], args: Any, device: str) -> Dict[str, Any]:
    sequences = [dict(sequence) for sequence in data["sequences"]]

    set_vpt_train_scope(vpt_policy, str(args.policy_train_scope), include_value_head=True)
    vpt_policy.eval()
    gamma = float(args.ppo_gamma)
    gae_lambda = float(args.ppo_gae_lambda)
    all_old_values: List[np.ndarray] = []
    all_returns: List[np.ndarray] = []
    with torch.no_grad():
        for sequence in sequences:
            latent = torch.as_tensor(np.asarray(sequence["value_latent"], dtype=np.float32), dtype=torch.float32, device=device)
            task_indices = torch.as_tensor(sequence["head_index"], dtype=torch.long, device=device)
            vpred_norm = policy_value_norm_from_latent(
                vpt_policy,
                latent,
                task_indices,
                int((sequence.get("policy_condition") or {}).get("target_count", 0)),
            ).reshape(-1)
            old_value_norm = vpred_norm.detach().cpu().numpy().astype(np.float32)
            old_value = vpt_policy.value_head.denormalize(vpred_norm.reshape(-1, 1)).reshape(-1).detach().cpu().numpy().astype(np.float32)
            advantage, returns = _gae_returns(np.asarray(sequence["reward"], dtype=np.float32), old_value, gamma, gae_lambda)
            sequence["old_value_norm"] = old_value_norm
            sequence["old_value"] = old_value
            sequence["advantage"] = advantage
            sequence["return"] = returns
            all_old_values.append(old_value)
            all_returns.append(returns)
    raw_advantages = [sequence["advantage"] for sequence in sequences]
    advantage_mean, advantage_std = _normalize_sequence_advantages(sequences) if not bool(args.no_ppo_advantage_norm) else (0.0, 1.0)
    grouped_targets = _target_group_diagnostic(
        sequences, raw_advantages,
        task_episode_weights=(
            str(args.policy_train_scope) in {"vpt_last", "full_vpt"}
            and str(args.tbptt_loss_normalization) in {"task_episode", "context"}
        ),
    )

    data["sequences"] = sequences
    data["old_value_norm"] = _flatten_sequence_field(sequences, "old_value_norm").astype(np.float32)
    data["old_value"] = _flatten_sequence_field(sequences, "old_value").astype(np.float32)
    data["advantage"] = _flatten_sequence_field(sequences, "advantage").astype(np.float32)
    data["return"] = _flatten_sequence_field(sequences, "return").astype(np.float32)
    return_np = data["return"]
    value_np = data["old_value"]
    return {
        "ppo_target_ready": True,
        "ppo_gamma": gamma,
        "ppo_gae_lambda": gae_lambda,
        "ppo_advantage_normalized": not bool(args.no_ppo_advantage_norm),
        "ppo_advantage_pre_norm_mean": float(advantage_mean),
        "ppo_advantage_pre_norm_std": float(advantage_std),
        "return_mean": float(return_np.mean()) if return_np.size else 0.0,
        "return_std": float(return_np.std()) if return_np.size else 0.0,
        "value_explained_variance_before": explained_variance(value_np, return_np),
        "target_group_diagnostic": grouped_targets,
        **_value_output_metrics(value_np),
    }


def _attach_tbptt_ppo_targets(vpt_policy: torch.nn.Module, data: Dict[str, Any], args: Any, device: str) -> Dict[str, Any]:
    # Rollouts and this pre-update critic share weights. Use the recorded
    # conditional critic latent, not CFG's guided actor latent, to avoid a
    # redundant full image replay solely for GAE. RNN resets do not terminate
    # an episode or truncate the return chain.
    return _attach_flat_ppo_targets(vpt_policy, data, args, device)


def _value_loss_vec(
    vpt_policy: torch.nn.Module,
    vpred_norm: torch.Tensor,
    old_value_norm: torch.Tensor,
    returns: torch.Tensor,
    args: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vpred_norm = vpred_norm.reshape(*returns.shape, 1)
    old_value_norm = old_value_norm.reshape(*returns.shape, 1)
    returns_for_loss = returns.reshape(*returns.shape, 1)
    normalized_returns = vpt_policy.value_head.normalize(returns_for_loss)
    value_loss = 0.5 * (vpred_norm - normalized_returns).square().reshape(returns.shape)
    clip_ratio = float(args.value_clip_ratio)
    if clip_ratio > 0.0:
        clipped_norm = old_value_norm + torch.clamp(vpred_norm - old_value_norm, -clip_ratio, clip_ratio)
        clipped_loss = 0.5 * (clipped_norm - normalized_returns).square().reshape(returns.shape)
        value_loss = torch.maximum(value_loss, clipped_loss)
    value_denorm = vpt_policy.value_head.denormalize(vpred_norm).reshape(returns.shape)
    return value_loss, value_denorm


def _pretrained_kl(policy: torch.nn.Module, current: Any, reference: Any, args: Any) -> torch.Tensor:
    if str(getattr(args, "pretrained_kl_direction", "current_reference")) == "reference_current":
        return policy.pi_head.kl_divergence(reference, current)
    return policy.pi_head.kl_divergence(current, reference)


def _tbptt_optimizer_batches(
    sequences: Sequence[Mapping[str, Any]],
    order: Sequence[int],
    context: int,
    microbatch: int,
    optimizer_batch: int,
    normalization: str,
):
    """Yield root indices and valid (indices, start, length) training fragments.

    Context mode advances at most ``optimizer_batch`` recurrent streams once
    per minibatch, replacing finished roots on the next minibatch. Short fragments
    end at the true RNN reset or episode boundary; no padded item enters loss.
    Return/GAE targets have already been computed over complete trajectories.
    """
    lengths = [len(sequence["advantage"]) for sequence in sequences]
    if normalization == "context":
        pending = iter(int(index) for index in order)
        active = [(index, 0) for index in list(order)[:optimizer_batch]]
        for _ in active:
            next(pending)
        while active:
            fragments = []
            following = []
            for index, start in active:
                end = min(start + context, lengths[index])
                resets = [int(step) for step in sequences[index]["recurrent_reset_steps"] if start < int(step) < end]
                if resets:
                    end = min(resets)
                fragments.append(([int(index)], start, end - start))
                if end < lengths[index]:
                    following.append((index, end))
                else:
                    replacement = next(pending, None)
                    if replacement is not None:
                        following.append((replacement, 0))
            yield [int(index) for index, _ in active], fragments
            active = following
        return
    for offset in range(0, len(order), optimizer_batch):
        indices = [int(index) for index in order[offset:offset + optimizer_batch]]
        fragments = []
        for sequence_start in range(0, len(indices), microbatch):
            selected = indices[sequence_start:sequence_start + microbatch]
            max_length = max(lengths[index] for index in selected)
            boundaries = sorted({
                *range(0, max_length, context), max_length,
                *(int(step) for index in selected for step in sequences[index]["recurrent_reset_steps"] if 0 <= int(step) < lengths[index]),
            })
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                groups: Dict[int, List[int]] = {}
                for index in selected:
                    if start < lengths[index]:
                        groups.setdefault(min(end - start, lengths[index] - start), []).append(index)
                for length, group in sorted(groups.items(), reverse=True):
                    fragments.append((group, start, length))
        yield indices, fragments


def _tbptt_accumulation_groups(batches: Any, accumulation_steps: int, max_optimizer_steps: int = 0):
    """Group existing minibatches without buffering any model activations."""
    if max_optimizer_steps > 0:
        batches = list(batches)  # Fragment indices only; every transition is still replayed once.
        accumulation_steps = max(accumulation_steps, (len(batches) + max_optimizer_steps - 1) // max_optimizer_steps)
    iterator = iter(batches)
    while group := list(islice(iterator, accumulation_steps)):
        yield group


def _tbptt_ppo_chunk_loss(
    vpt_policy: torch.nn.Module,
    sequences: Sequence[Mapping[str, np.ndarray]],
    sequence_indices: Sequence[int],
    start: int,
    chunk_length: int,
    states: Sequence[Any],
    reference_policy: Optional[torch.nn.Module],
    reference_states: Sequence[Any],
    sequence_lengths: Sequence[int],
    batch_items: int,
    batch_sequence_count: int,
    batch_loss_scale: float,
    args: Any,
    device: str,
    record_gradient_diagnostic: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any], Any, Optional[Any], int]:
    batch = len(sequence_indices)
    steps = int(chunk_length)
    image_np = np.stack(
        [np.asarray(sequences[index]["vpt_image"][start : start + steps], dtype=np.uint8) for index in sequence_indices],
        axis=0,
    )
    image = torch.as_tensor(image_np, dtype=torch.uint8, device=device)
    conditions = [sequence_policy_condition(sequences[index], start) for index in sequence_indices]
    state_in = tbptt_state_for_batch(vpt_policy, states, conditions)
    head_indices = torch.as_tensor(
        np.stack([sequences[index]["head_index"][start : start + steps] for index in sequence_indices]),
        dtype=torch.long,
        device=device,
    )
    output = forward_policy(
        vpt_policy,
        policy_input_from_images(vpt_policy, image, conditions),
        state_in,
        head_indices=head_indices,
    )
    state_out = output.state_out
    profiles = [str(sequences[index].get("action_profile") or "") for index in sequence_indices]
    logits = apply_action_profiles(output.logits, profiles)
    vpred_norm = output.value_norm.reshape(batch, steps)
    detach_value_backbone = bool(getattr(args, "ppo_detach_value_backbone", False))
    if detach_value_backbone:
        vpred_norm = policy_value_norm_from_latent(
            vpt_policy, output.value_latent.detach(), head_indices,
            [int((condition or {}).get("target_count", 0)) for condition in conditions],
        ).reshape(batch, steps)

    buttons_np = np.stack([np.asarray(sequences[index]["buttons"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    camera_np = np.stack([np.asarray(sequences[index]["camera"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    buttons = torch.as_tensor(buttons_np, dtype=torch.long, device=device).reshape(batch, steps)
    camera = torch.as_tensor(camera_np, dtype=torch.long, device=device).reshape(batch, steps)
    actions = {
        "buttons": action_for_logits(buttons, logits["buttons"]),
        "camera": action_for_logits(camera, logits["camera"]),
    }
    old_logprob_np = np.stack([np.asarray(sequences[index]["old_logprob"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    advantage_np = np.stack([np.asarray(sequences[index]["advantage"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    return_np = np.stack([np.asarray(sequences[index]["return"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    old_value_norm_np = np.stack([np.asarray(sequences[index]["old_value_norm"][start : start + steps]).reshape(-1) for index in sequence_indices], axis=0)
    old_logprob = torch.as_tensor(old_logprob_np, dtype=torch.float32, device=device).reshape(batch, steps)
    advantage = torch.as_tensor(advantage_np, dtype=torch.float32, device=device).reshape(batch, steps)
    returns = torch.as_tensor(return_np, dtype=torch.float32, device=device).reshape(batch, steps)
    old_value_norm = torch.as_tensor(old_value_norm_np, dtype=torch.float32, device=device).reshape(batch, steps)

    logprob = vpt_policy.pi_head.logprob(actions, logits).reshape(batch, steps)
    ratio = torch.exp(torch.clamp(logprob - old_logprob, min=-20.0, max=20.0))
    clipped = torch.clamp(ratio, 1.0 - float(args.ppo_clip_ratio), 1.0 + float(args.ppo_clip_ratio))
    pg_loss_vec = torch.maximum(-advantage * ratio, -advantage * clipped)
    value_loss_vec, value_denorm = _value_loss_vec(vpt_policy, vpred_norm, old_value_norm, returns, args)
    clipfrac = (torch.abs(ratio - 1.0) > float(args.ppo_clip_ratio)).float().mean()
    entropy_vec = vpt_policy.pi_head.entropy(logits).reshape(batch, steps)
    base_buttons_np = np.stack(
        [np.asarray(sequences[index]["old_buttons"][start : start + steps]).astype(np.float32) for index in sequence_indices],
        axis=0,
    )
    base_camera_np = np.stack(
        [np.asarray(sequences[index]["old_camera"][start : start + steps]).astype(np.float32) for index in sequence_indices],
        axis=0,
    )
    stored_buttons = torch.as_tensor(base_buttons_np, dtype=torch.float32, device=device)
    old_logits = {
        "buttons": torch.log_softmax(
            expand_action_profile_logits(stored_buttons, logits["buttons"]),
            dim=-1,
        ),
        "camera": torch.log_softmax(torch.as_tensor(base_camera_np, dtype=torch.float32, device=device), dim=-1),
    }
    kl_vec = vpt_policy.pi_head.kl_divergence(logits, old_logits).reshape(batch, steps)
    pretrained_kl_vec = torch.zeros_like(kl_vec)
    reference_state_out: Optional[Any] = None
    if reference_policy is not None and float(args.pretrained_kl_coef) != 0.0:
        reference_logits_raw, reference_state_out = tbptt_reference_logits(
            reference_policy,
            image_np,
            reference_states,
            conditions,
        )
        reference_logits = apply_action_profiles({
            key: torch.log_softmax(
                value.to(device=device, dtype=logits[key].dtype),
                dim=-1,
            ).clone().detach()
            for key, value in reference_logits_raw.items()
        }, profiles)
        pretrained_kl_vec = _pretrained_kl(vpt_policy, logits, reference_logits, args).reshape(batch, steps)
    loss_vec = (
        pg_loss_vec
        + float(args.value_loss_coef) * value_loss_vec
        + float(args.kl_coef) * kl_vec
        + float(args.pretrained_kl_coef) * pretrained_kl_vec
        - float(args.entropy_coef) * entropy_vec
    )
    item_count = int(loss_vec.numel())
    if str(args.tbptt_loss_normalization) in {"task_episode", "context"}:
        weights = torch.as_tensor(
            np.stack([sequences[index]["loss_weight"][start : start + steps] for index in sequence_indices]),
            dtype=torch.float32, device=device,
        )
        loss = (loss_vec * weights).sum() / max(1, int(batch_items))
    elif str(args.tbptt_loss_normalization) == "sequence":
        sequence_weights = torch.as_tensor(
            [1.0 / max(1, int(batch_sequence_count)) / max(1, int(sequence_lengths[index])) for index in sequence_indices],
            dtype=torch.float32,
            device=device,
        ).reshape(batch, 1)
        loss = (loss_vec * sequence_weights).sum()
    else:
        loss = loss_vec.sum() / max(1, int(batch_items))
    loss = loss * float(batch_loss_scale)
    metrics = {
        "loss_sum": float(loss_vec.detach().sum().item()),
        "pg_loss_sum": float(pg_loss_vec.detach().sum().item()),
        "value_loss_sum": float(value_loss_vec.detach().sum().item()),
        "kl_sum": float(kl_vec.detach().sum().item()),
        "pretrained_kl_sum": float(pretrained_kl_vec.detach().sum().item()),
        "entropy_sum": float(entropy_vec.detach().sum().item()),
        "clipfrac_sum": float(clipfrac.detach().item()) * item_count,
        "objective_loss_sum": float(loss.detach().item()),
        "value_pred_sum": float(value_denorm.detach().sum().item()),
        "return_sum": float(returns.detach().sum().item()),
        "logprob_abs_error_sum": float((logprob.detach() - old_logprob).abs().sum().item()),
        "logprob_abs_error_max": float((logprob.detach() - old_logprob).abs().max().item()),
        "ratio_sum": float(ratio.detach().sum().item()),
    }
    if detach_value_backbone and record_gradient_diagnostic:
        # These gradients describe only this chunk and the final layer's bias.
        # Reuse dL/dV for the virtual attached critic; do not normalize twice.
        if str(args.tbptt_loss_normalization) in {"task_episode", "context"}:
            diagnostic_weights = weights / max(1, int(batch_items))
        elif str(args.tbptt_loss_normalization) == "sequence":
            diagnostic_weights = sequence_weights
        else:
            diagnostic_weights = torch.ones_like(loss_vec) / max(1, int(batch_items))
        diagnostic_weights = diagnostic_weights * float(batch_loss_scale)
        bias = vpt_policy.net.final_ln.bias
        actor_objective = (pg_loss_vec * diagnostic_weights).sum()
        critic_objective = float(args.value_loss_coef) * (value_loss_vec * diagnostic_weights).sum()
        kl_objective = ((float(args.kl_coef) * kl_vec + float(args.pretrained_kl_coef) * pretrained_kl_vec) * diagnostic_weights).sum()
        critic_prediction_gradient = torch.autograd.grad(critic_objective, vpred_norm, retain_graph=True)[0]
        gradients = {
            "actor": torch.autograd.grad(actor_objective, bias, retain_graph=True)[0],
            "critic_virtual": torch.autograd.grad(
                output.value_norm, bias,
                grad_outputs=critic_prediction_gradient.detach().reshape(output.value_norm.shape),
                retain_graph=True,
            )[0],
            "kl": torch.autograd.grad(kl_objective, bias, retain_graph=True)[0],
        }
        actual_critic_gradient = torch.autograd.grad(critic_objective, bias, retain_graph=True, allow_unused=True)[0]
        norms = {name: float(gradient.norm().item()) for name, gradient in gradients.items()}
        diagnostic = {
            "scope": "first TBPTT chunk only; not the full batch or whole backbone",
            "parameter": "net.final_ln.bias",
            "episode_indices": [int(sequences[index]["episode_index"]) for index in sequence_indices],
            "start": int(start), "steps": steps,
            **{f"{name}_grad_norm": norm for name, norm in norms.items()},
            "critic_actual_grad_norm": 0.0 if actual_critic_gradient is None else float(actual_critic_gradient.norm().item()),
        }
        for left, right in (("actor", "critic_virtual"), ("actor", "kl"), ("critic_virtual", "kl")):
            norm_product = norms[left] * norms[right]
            diagnostic[f"{left}_{right}_cosine"] = (
                float(torch.dot(gradients[left], gradients[right]).item()) / norm_product
                if norm_product > 0.0 else None
            )
        metrics["first_chunk_gradient_diagnostic"] = diagnostic
    return loss, metrics, state_out, reference_state_out, item_count


def _post_update_prefix_diagnostic(
    policy: torch.nn.Module, sequences: Sequence[Mapping[str, Any]], args: Any, device: str,
) -> Dict[str, Any]:
    """Compare updated policy with recorded behavior on short root prefixes."""
    modes = [(module, module.training) for module in policy.modules()]
    rows, all_values = [], []
    root_sequences = {}
    for sequence in sequences:
        root = (int(sequence["task_index"][0]), int(sequence["episode_index"]))
        root_sequences.setdefault(root, sequence)
    roots = sorted(root_sequences)
    root_count = min(int(getattr(args, "ppo_post_update_prefix_roots", 4)), len(roots))
    selected_roots = [roots[index * len(roots) // root_count] for index in range(root_count)]

    def summarize(values):
        return {
            key: float((value.max() if key.endswith("_max") else value.mean()).item())
            for key, value in values.items()
        }

    try:
        policy.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):
            for root in selected_roots:
                sequence = root_sequences[root]
                steps = min(64, len(sequence["reward"]))
                profiles = [str(sequence.get("action_profile") or "")]
                state = sequence_initial_vpt_state(sequence, policy, device)
                resets = set(sequence["recurrent_reset_steps"])
                boundaries = sorted({0, steps, *(int(step) for step in resets if 0 < int(step) < steps)})
                parts = []
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    conditions = [sequence_policy_condition(sequence, start)]
                    if start in resets:
                        state = None
                    image = torch.as_tensor(sequence["vpt_image"][start:end][None], dtype=torch.uint8, device=device)
                    output = forward_policy(
                        policy, policy_input_from_images(policy, image, conditions),
                        tbptt_state_for_batch(policy, [state], conditions),
                        head_indices=torch.as_tensor(sequence["head_index"][start:end][None], dtype=torch.long, device=device),
                    )
                    state = output.state_out
                    parts.append(apply_action_profiles(output.logits, profiles))
                new_logits = {key: torch.cat([part[key] for part in parts], dim=1) for key in ("buttons", "camera")}
                old_logits = {
                    key: torch.log_softmax(
                        expand_action_profile_logits(
                            torch.as_tensor(sequence[f"old_{key}"][:steps][None], dtype=torch.float32, device=device),
                            new_logits[key],
                        ), dim=-1,
                    )
                    for key in new_logits
                }
                actions = {
                    key: action_for_logits(
                        torch.as_tensor(sequence[key][:steps], dtype=torch.long, device=device).reshape(1, steps),
                        new_logits[key],
                    )
                    for key in new_logits
                }
                old_logprob = torch.as_tensor(sequence["old_logprob"][:steps], dtype=torch.float32, device=device).reshape(-1)
                new_logprob = policy.pi_head.logprob(actions, new_logits).reshape(-1)
                logratio = new_logprob - old_logprob
                ratio = torch.exp(logratio.clamp(-20.0, 20.0))
                clip = float(args.ppo_clip_ratio)
                advantage = torch.as_tensor(sequence["advantage"][:steps], dtype=torch.float32, device=device).reshape(-1)
                error = (policy.pi_head.logprob(actions, old_logits).reshape(-1) - old_logprob).abs()
                values = {
                    "kl_old_new_mean": policy.pi_head.kl_divergence(old_logits, new_logits).reshape(-1),
                    "sample_ratio_mean": ratio,
                    "sample_ratio_clipfrac": ((ratio < 1.0 - clip) | (ratio > 1.0 + clip)).float(),
                    "sample_logratio_abs_max": logratio.abs(),
                    "entropy_old_mean": policy.pi_head.entropy(old_logits).reshape(-1),
                    "entropy_new_mean": policy.pi_head.entropy(new_logits).reshape(-1),
                    "stored_logprob_reconstruction_abs_error_mean": error,
                    "stored_logprob_reconstruction_abs_error_max": error,
                    "clipped_surrogate_before_mean": advantage,
                    "clipped_surrogate_after_mean": torch.minimum(ratio * advantage, ratio.clamp(1.0 - clip, 1.0 + clip) * advantage),
                }
                all_values.append({key: value.cpu() for key, value in values.items()})
                rows.append({"task_index": root[0], "episode_index": root[1], "steps": steps, **summarize(values)})
    finally:
        for module, training in modes:
            module.training = training
    return {
        "scope": f"first RL-phase prefixes of {len(rows)} roots; not full-episode evaluation",
        "root_count": len(rows), "transition_count": sum(row["steps"] for row in rows),
        "by_root": rows,
        **summarize({key: torch.cat([values[key] for values in all_values]) for key in all_values[0]}),
    }


def _train_ppo_tbptt_policy(
    vpt_policy: torch.nn.Module,
    head_name: str,
    data: Dict[str, Any],
    args: Any,
    device: str,
    optimizer: torch.optim.Optimizer,
    reference_policy: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    target_metrics = _attach_tbptt_ppo_targets(vpt_policy, data, args, device)
    # Target generation walks long recurrent sequences under no_grad and can
    # leave most of a 24 GiB device held by inactive caching-allocator blocks.
    # Release those blocks before the substantially larger backward pass.
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        # ``empty_cache`` is needed here to defragment the recurrent target
        # workload before backward, but it also releases auto-mode's claimed
        # memory to unrelated jobs. Rebuild a fresh reusable cache immediately;
        # backward can consume these blocks normally while the driver-level
        # reservation remains held between PPO steps.
        _rewarm_auto_cuda_cache_after_empty_cache(args, device)
    vpt_scope = str(args.policy_train_scope)
    set_vpt_train_scope(vpt_policy, vpt_scope, include_value_head=True)
    vpt_policy.train()
    trainable = vpt_trainable_parameters(vpt_policy, vpt_scope, include_value_head=True)

    sequences = list(data["sequences"])
    advantages_np = np.asarray(data["advantage"], dtype=np.float32)
    returns_np = np.asarray(data["return"], dtype=np.float32)
    sequence_lengths = [int(np.asarray(sequence["advantage"]).shape[0]) for sequence in sequences]
    sequence_indices = np.arange(len(sequences))
    effective_batch_size = int(args.ppo_mini_batch_size)
    requested_tbptt_t = int(args.tbptt_t)
    tbptt_t = effective_batch_size if requested_tbptt_t <= 0 else min(requested_tbptt_t, effective_batch_size)
    tbptt_b = int(args.tbptt_b)
    requested_tbptt_optimizer_b = int(args.tbptt_optimizer_b)
    derived_tbptt_optimizer_b = max(tbptt_b, effective_batch_size // max(1, tbptt_t))
    tbptt_optimizer_b = max(1, requested_tbptt_optimizer_b or derived_tbptt_optimizer_b)
    if str(args.tbptt_loss_normalization) == "task_episode":
        # A structural split must not increase a root episode's update count.
        # Accumulate the task/root-equal objective across every phase before
        # stepping Adam; only the TBPTT micro-batch occupies accelerator memory.
        tbptt_optimizer_b = len(sequences)

    total_loss = 0.0
    total_pg_loss = 0.0
    total_value_loss = 0.0
    total_kl = 0.0
    total_pretrained_kl = 0.0
    total_entropy = 0.0
    total_clipfrac = 0.0
    total_objective_loss = 0.0
    total_value_pred = 0.0
    total_return = 0.0
    replay_error_sum = 0.0
    replay_error_max = 0.0
    replay_ratio_sum = 0.0
    replay_items = 0
    backbone_grad_norm_sum = 0.0
    gradient_diagnostic = None
    total_items = 0
    optimizer_steps = 0
    max_gradient_accumulation_steps = 0
    max_actual_tbptt_b = 0
    max_actual_tbptt_optimizer_b = 0
    fragment_count = 0
    optimizer_fragment_counts: List[int] = []
    optimizer_transition_counts: List[int] = []
    optimizer_minibatch_counts: List[int] = []
    minibatch_transition_counts: List[int] = []
    context_mode = str(args.tbptt_loss_normalization) == "context"
    context_accumulation_steps = int(getattr(args, "ppo_gradient_accumulation_steps", 1)) if context_mode else 1
    context_max_optimizer_steps = int(getattr(args, "ppo_max_optimizer_steps_per_epoch", 0)) if context_mode else 0
    track_cuda_memory = str(device).startswith("cuda") and torch.cuda.is_available()
    cuda_device = torch.device(device) if track_cuda_memory else None
    if cuda_device is not None:
        torch.cuda.reset_peak_memory_stats(cuda_device)

    update_started = time.monotonic()
    last_progress_at = update_started
    for _epoch in range(int(args.ppo_epochs)):
        np.random.shuffle(sequence_indices)
        states: Dict[int, Any] = {}
        reference_states: Dict[int, Any] = {}
        batches = _tbptt_optimizer_batches(
            sequences, sequence_indices, tbptt_t, tbptt_b, tbptt_optimizer_b,
            str(args.tbptt_loss_normalization),
        )
        for group in _tbptt_accumulation_groups(batches, context_accumulation_steps, context_max_optimizer_steps):
            batch_indices = list(dict.fromkeys(index for indices, _fragments in group for index in indices))
            fragments = [fragment for _indices, batch_fragments in group for fragment in batch_fragments]
            minibatch_transition_counts.extend(
                sum(len(indices) * length for indices, _start, length in batch_fragments)
                for _indices, batch_fragments in group
            )
            # Every fragment contributes weighted transition sums divided by
            # this group's actual valid count, including the final short group.
            # No padding, per-minibatch mean, or episode-length factor enters.
            batch_items = sum(len(indices) * length for indices, _start, length in fragments)
            accumulation_steps = 0
            optimizer.zero_grad(set_to_none=True)
            batch_sequence_count = len(batch_indices)
            max_actual_tbptt_optimizer_b = max(max_actual_tbptt_optimizer_b, *(len(indices) for indices, _fragments in group))
            if str(args.tbptt_loss_normalization) in {"task_episode", "context"}:
                batch_loss_scale = 1.0
            elif str(args.tbptt_loss_normalization) == "sequence":
                batch_loss_scale = float(batch_sequence_count) / max(1, tbptt_optimizer_b)
            else:
                batch_loss_scale = min(1.0, float(batch_items) / max(1, effective_batch_size))
            for selected_sequence_indices, start, chunk_length in fragments:
                for index in selected_sequence_indices:
                    if start == 0:
                        states[index] = sequence_initial_vpt_state(sequences[index], vpt_policy, device)
                        reference_states[index] = (
                            sequence_initial_vpt_state(sequences[index], reference_policy, module_device(reference_policy))
                            if reference_policy is not None else None
                        )
                    if start in sequences[index]["recurrent_reset_steps"]:
                        states[index] = None
                        reference_states[index] = None
                selected_states = [states[index] for index in selected_sequence_indices]
                selected_reference_states = [reference_states[index] for index in selected_sequence_indices]
                if context_mode:
                    selected_states = [map_vpt_state(state, lambda tensor: tensor.to(device)) for state in selected_states]
                    if reference_policy is not None:
                        reference_device = module_device(reference_policy)
                        selected_reference_states = [map_vpt_state(state, lambda tensor: tensor.to(reference_device)) for state in selected_reference_states]
                max_actual_tbptt_b = max(max_actual_tbptt_b, len(selected_sequence_indices))
                loss, chunk_metrics, state_out, reference_state_out, item_count = _tbptt_ppo_chunk_loss(
                    vpt_policy, sequences, selected_sequence_indices, start, chunk_length,
                    selected_states, reference_policy, selected_reference_states,
                    sequence_lengths, batch_items, batch_sequence_count, batch_loss_scale,
                    args, device,
                    record_gradient_diagnostic=bool(getattr(args, "ppo_detach_value_backbone", False)) and total_items == 0,
                )
                if "first_chunk_gradient_diagnostic" in chunk_metrics:
                    gradient_diagnostic = chunk_metrics["first_chunk_gradient_diagnostic"]
                    print(json.dumps({"ppo_first_chunk_gradients": gradient_diagnostic}, sort_keys=True), flush=True)
                loss.backward()
                split_states = vpt_policy.split_state(state_out, len(selected_sequence_indices))
                for index, state in zip(selected_sequence_indices, split_states):
                    states[index] = (
                        map_vpt_state(state, lambda tensor: tensor.detach().cpu())
                        if context_mode else detach_vpt_state(state)
                    )
                del split_states, state
                if reference_policy is not None and reference_state_out is not None:
                    split_reference_states = reference_policy.split_state(reference_state_out, len(selected_sequence_indices))
                    for index, state in zip(selected_sequence_indices, split_reference_states):
                        reference_states[index] = (
                            map_vpt_state(state, lambda tensor: tensor.detach().cpu())
                            if context_mode else detach_vpt_state(state)
                        )
                    del split_reference_states, state
                # The detached state cache owns what replay still needs. Drop
                # GPU input/output views before the next fragment's forward.
                del loss, state_out, reference_state_out, selected_states, selected_reference_states
                for index in selected_sequence_indices:
                    if start + chunk_length == sequence_lengths[index]:
                        states.pop(index)
                        reference_states.pop(index)
                accumulation_steps += 1
                fragment_count += len(selected_sequence_indices)
                total_items += item_count
                total_loss += chunk_metrics["loss_sum"]
                total_pg_loss += chunk_metrics["pg_loss_sum"]
                total_value_loss += chunk_metrics["value_loss_sum"]
                total_kl += chunk_metrics["kl_sum"]
                total_pretrained_kl += chunk_metrics["pretrained_kl_sum"]
                total_entropy += chunk_metrics["entropy_sum"]
                total_clipfrac += chunk_metrics["clipfrac_sum"]
                total_objective_loss += chunk_metrics["objective_loss_sum"]
                total_value_pred += chunk_metrics["value_pred_sum"]
                total_return += chunk_metrics["return_sum"]
                if optimizer_steps == 0:
                    replay_error_sum += chunk_metrics["logprob_abs_error_sum"]
                    replay_error_max = max(replay_error_max, chunk_metrics["logprob_abs_error_max"])
                    replay_ratio_sum += chunk_metrics["ratio_sum"]
                    replay_items += item_count
                now = time.monotonic()
                if now - last_progress_at >= 60.0:
                    print(json.dumps({"ppo_progress": {
                        "head": head_name, "epoch": _epoch + 1, "epochs": int(args.ppo_epochs),
                        "transitions_processed": total_items,
                        "transitions_total": len(advantages_np) * int(args.ppo_epochs),
                        "fragments_processed": fragment_count, "optimizer_steps": optimizer_steps,
                        "minibatches_scheduled": len(minibatch_transition_counts),
                        "current_accumulation_minibatches": len(group),
                        "current_accumulation_valid_transitions": batch_items,
                        "elapsed_seconds": now - update_started,
                        "training_transitions_per_second": total_items / (now - update_started),
                        **({
                            "cuda_allocated_gb": float(torch.cuda.memory_allocated(cuda_device) / 1024**3),
                            "cuda_reserved_gb": float(torch.cuda.memory_reserved(cuda_device) / 1024**3),
                            "cuda_peak_allocated_gb": float(torch.cuda.max_memory_allocated(cuda_device) / 1024**3),
                            "cuda_peak_reserved_gb": float(torch.cuda.max_memory_reserved(cuda_device) / 1024**3),
                        } if cuda_device is not None else {}),
                    }}, sort_keys=True), flush=True)
                    last_progress_at = now
            backbone_grads = [param.grad.detach().norm().square() for name, param in vpt_policy.named_parameters() if name.startswith("net.") and param.grad is not None]
            if backbone_grads:
                backbone_grad_norm_sum += float(torch.stack(backbone_grads).sum().sqrt().item())
            torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
            optimizer.step()
            optimizer_steps += 1
            optimizer_fragment_counts.append(sum(len(indices) for indices, _start, _length in fragments))
            optimizer_transition_counts.append(batch_items)
            optimizer_minibatch_counts.append(len(group))
            max_gradient_accumulation_steps = max(max_gradient_accumulation_steps, accumulation_steps)

    prefix_diagnostic = None
    if bool(getattr(args, "ppo_post_update_prefix_diagnostic", False)):
        prefix_diagnostic = _post_update_prefix_diagnostic(vpt_policy, sequences, args, device)
        print(json.dumps({"ppo_post_update_prefix_diagnostic": prefix_diagnostic}, sort_keys=True), flush=True)

    cuda_max_allocated_gb = 0.0
    cuda_max_reserved_gb = 0.0
    if cuda_device is not None:
        cuda_max_allocated_gb = float(torch.cuda.max_memory_allocated(cuda_device) / 1024**3)
        cuda_max_reserved_gb = float(torch.cuda.max_memory_reserved(cuda_device) / 1024**3)

    value_pred_mean = total_value_pred / max(1, total_items)
    return_mean = total_return / max(1, total_items)
    return {
        "trained_head": head_name,
        "rl_algorithm": "ppo",
        "policy_train_scope": vpt_scope,
        "vpt_value_head_trainable": True,
        "vpt_trainable_parameter_count": int(sum(param.numel() for param in trainable)),
        "transition_count": int(len(advantages_np)),
        "sequence_count": int(len(sequences)),
        "tbptt_sequence_replay": True,
        "tbptt_t": int(tbptt_t),
        "tbptt_b": int(tbptt_b),
        "tbptt_actual_b": int(max_actual_tbptt_b),
        "tbptt_optimizer_b": int(tbptt_optimizer_b),
        "tbptt_actual_optimizer_b": int(max_actual_tbptt_optimizer_b),
        "ppo_optimizer_batch_unit": "context_fragments" if str(args.tbptt_loss_normalization) == "context" else "root_sequences",
        "ppo_fragment_count": fragment_count,
        "ppo_optimizer_fragment_counts": optimizer_fragment_counts,
        "ppo_optimizer_transition_counts": optimizer_transition_counts,
        "ppo_optimizer_minibatch_counts": optimizer_minibatch_counts,
        "ppo_minibatch_transition_counts": minibatch_transition_counts,
        "ppo_minibatch_count": len(minibatch_transition_counts),
        "ppo_gradient_accumulation_steps": context_accumulation_steps,
        "ppo_max_optimizer_steps_per_epoch": context_max_optimizer_steps,
        "ppo_actual_max_accumulated_minibatches": max(optimizer_minibatch_counts, default=0),
        "pretrained_kl_direction": str(getattr(args, "pretrained_kl_direction", "current_reference")),
        "tbptt_loss_normalization": str(args.tbptt_loss_normalization),
        "ppo_loss_normalization": str(args.tbptt_loss_normalization),
        "behavior_logprob_abs_error_before_mean": replay_error_sum / max(1, replay_items),
        "behavior_logprob_abs_error_before_max": replay_error_max,
        "behavior_ratio_before_mean": replay_ratio_sum / max(1, replay_items),
        "backbone_grad_norm": backbone_grad_norm_sum / max(1, optimizer_steps),
        "ppo_detach_value_backbone": bool(getattr(args, "ppo_detach_value_backbone", False)),
        "first_chunk_gradient_diagnostic": gradient_diagnostic,
        "post_update_prefix_diagnostic": prefix_diagnostic,
        "ppo_update_seconds": time.monotonic() - update_started,
        "training_transitions_per_second": total_items / max(1.0e-6, time.monotonic() - update_started),
        "loss": total_loss / max(1, total_items),
        "objective_loss": total_objective_loss / max(1, optimizer_steps),
        "pg_loss": total_pg_loss / max(1, total_items),
        "value_loss": total_value_loss / max(1, total_items),
        "kl": total_kl / max(1, total_items),
        "pretrained_kl": total_pretrained_kl / max(1, total_items),
        "entropy": total_entropy / max(1, total_items),
        "clipfrac": total_clipfrac / max(1, total_items),
        "advantage_mean": float(advantages_np.mean()) if advantages_np.size else 0.0,
        "advantage_std": float(advantages_np.std()) if advantages_np.size else 0.0,
        "return_mean": float(returns_np.mean()) if returns_np.size else 0.0,
        "return_std": float(returns_np.std()) if returns_np.size else 0.0,
        "value_pred_mean": float(value_pred_mean),
        "value_target_mean": float(return_mean),
        "optimizer_steps": int(optimizer_steps),
        "ppo_mini_batch_size": int(effective_batch_size),
        "gradient_accumulation_steps": int(max_gradient_accumulation_steps),
        "train_cuda_max_allocated_gb": cuda_max_allocated_gb,
        "train_cuda_max_reserved_gb": cuda_max_reserved_gb,
        **target_metrics,
    }


def train_ppo_policy(
    vpt_policy: torch.nn.Module,
    head_name: str,
    data: Mapping[str, Any],
    args: Any,
    device: str,
    optimizer: torch.optim.Optimizer,
    reference_policy: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    data = dict(data)
    vpt_scope = str(args.policy_train_scope)
    if vpt_scope in {"vpt_last", "full_vpt"}:
        return _train_ppo_tbptt_policy(vpt_policy, head_name, data, args, device, optimizer, reference_policy=reference_policy)

    target_metrics = _attach_flat_ppo_targets(vpt_policy, data, args, device)
    set_vpt_train_scope(vpt_policy, vpt_scope, include_value_head=True)
    vpt_policy.train()
    trainable = vpt_trainable_parameters(vpt_policy, vpt_scope, include_value_head=True)

    advantages_np = np.asarray(data["advantage"], dtype=np.float32)
    returns_np = np.asarray(data["return"], dtype=np.float32)
    indices = np.arange(len(advantages_np))
    total_loss = 0.0
    total_pg_loss = 0.0
    total_value_loss = 0.0
    total_kl = 0.0
    total_pretrained_kl = 0.0
    total_entropy = 0.0
    total_clipfrac = 0.0
    total_items = 0
    optimizer_steps = 0
    effective_batch_size = int(args.ppo_mini_batch_size)
    requested_micro_batch_size = int(args.ppo_micro_batch_size)
    micro_batch_size = effective_batch_size if requested_micro_batch_size <= 0 else min(requested_micro_batch_size, effective_batch_size)
    max_gradient_accumulation_steps = 0
    track_cuda_memory = str(device).startswith("cuda") and torch.cuda.is_available()
    cuda_device = torch.device(device) if track_cuda_memory else None
    if cuda_device is not None:
        torch.cuda.reset_peak_memory_stats(cuda_device)

    for _epoch in range(int(args.ppo_epochs)):
        np.random.shuffle(indices)
        for start in range(0, len(indices), effective_batch_size):
            batch_idx = indices[start : start + effective_batch_size]
            effective_items = int(batch_idx.size)
            batch_loss = 0.0
            batch_pg_loss = 0.0
            batch_value_loss = 0.0
            batch_kl = 0.0
            batch_pretrained_kl = 0.0
            batch_entropy = 0.0
            batch_clipfrac = 0.0
            accumulation_steps = 0
            optimizer.zero_grad(set_to_none=True)
            for micro_start in range(0, effective_items, micro_batch_size):
                micro_idx = batch_idx[micro_start : micro_start + micro_batch_size]
                micro_items = int(micro_idx.size)
                loss_weight = float(micro_items) / max(1, effective_items)
                latent, logits = vpt_base_logits_from_batch(vpt_policy, data, micro_idx, args, device)
                task_indices = (
                    torch.as_tensor(data["head_index"][micro_idx], dtype=torch.long, device=device)
                    if vpt_scope == "task_heads"
                    else None
                )
                vpred_norm = policy_value_norm_from_latent(
                    vpt_policy,
                    torch.as_tensor(data["value_latent"][micro_idx], dtype=torch.float32, device=device),
                    task_indices,
                    data["target_count"][micro_idx],
                ).reshape(-1)
                buttons = torch.as_tensor(data["buttons"][micro_idx], dtype=torch.long, device=device)
                camera = torch.as_tensor(data["camera"][micro_idx], dtype=torch.long, device=device)
                actions = {
                    "buttons": action_for_logits(buttons, logits["buttons"]),
                    "camera": action_for_logits(camera, logits["camera"]),
                }
                old_logprob = torch.as_tensor(data["old_logprob"][micro_idx], dtype=torch.float32, device=device).reshape(-1)
                advantage = torch.as_tensor(advantages_np[micro_idx], dtype=torch.float32, device=device)
                returns = torch.as_tensor(returns_np[micro_idx], dtype=torch.float32, device=device)
                old_value_norm = torch.as_tensor(data["old_value_norm"][micro_idx], dtype=torch.float32, device=device).reshape(-1)
                loss_weights = (
                    torch.as_tensor(data["loss_weight"][micro_idx], dtype=torch.float32, device=device)
                    if vpt_scope == "task_heads"
                    else None
                )

                def loss_mean(values: torch.Tensor) -> torch.Tensor:
                    if loss_weights is None:
                        return values.mean()
                    return (values.reshape(-1) * loss_weights).sum() / max(1, micro_items)

                logprob = vpt_policy.pi_head.logprob(actions, logits).reshape(-1)
                ratio = torch.exp(torch.clamp(logprob - old_logprob, min=-20.0, max=20.0))
                clipped = torch.clamp(ratio, 1.0 - float(args.ppo_clip_ratio), 1.0 + float(args.ppo_clip_ratio))
                pg_loss = loss_mean(torch.maximum(-advantage * ratio, -advantage * clipped))
                value_loss_vec, _value_denorm = _value_loss_vec(vpt_policy, vpred_norm, old_value_norm, returns, args)
                value_loss = loss_mean(value_loss_vec)
                clipfrac = (torch.abs(ratio - 1.0) > float(args.ppo_clip_ratio)).float().mean()
                entropy = loss_mean(vpt_policy.pi_head.entropy(logits).reshape(-1))
                old_prefix = "old" if vpt_scope == "task_heads" else "base"
                old_logits = {
                    "buttons": torch.log_softmax(
                        torch.as_tensor(data[f"{old_prefix}_buttons"][micro_idx].astype(np.float32), dtype=torch.float32, device=device),
                        dim=-1,
                    ),
                    "camera": torch.log_softmax(
                        torch.as_tensor(data[f"{old_prefix}_camera"][micro_idx].astype(np.float32), dtype=torch.float32, device=device),
                        dim=-1,
                    ),
                }
                kl = loss_mean(vpt_policy.pi_head.kl_divergence(logits, old_logits).reshape(-1))
                pretrained_kl = torch.zeros_like(kl)
                if vpt_scope == "task_heads":
                    base_logits = {
                        "buttons": torch.log_softmax(
                            torch.as_tensor(data["base_buttons"][micro_idx].astype(np.float32), dtype=torch.float32, device=device),
                            dim=-1,
                        ),
                        "camera": torch.log_softmax(
                            torch.as_tensor(data["base_camera"][micro_idx].astype(np.float32), dtype=torch.float32, device=device),
                            dim=-1,
                        ),
                    }
                    pretrained_kl = loss_mean(_pretrained_kl(vpt_policy, logits, base_logits, args).reshape(-1))
                loss = (
                    pg_loss
                    + float(args.value_loss_coef) * value_loss
                    + float(args.kl_coef) * kl
                    + float(args.pretrained_kl_coef) * pretrained_kl
                    - float(args.entropy_coef) * entropy
                )
                (loss * loss_weight).backward()
                accumulation_steps += 1
                batch_loss += float(loss.item()) * micro_items
                batch_pg_loss += float(pg_loss.item()) * micro_items
                batch_value_loss += float(value_loss.item()) * micro_items
                batch_kl += float(kl.item()) * micro_items
                batch_pretrained_kl += float(pretrained_kl.item()) * micro_items
                batch_entropy += float(entropy.item()) * micro_items
                batch_clipfrac += float(clipfrac.item()) * micro_items
            torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
            optimizer.step()
            optimizer_steps += 1
            max_gradient_accumulation_steps = max(max_gradient_accumulation_steps, accumulation_steps)
            total_loss += batch_loss
            total_pg_loss += batch_pg_loss
            total_value_loss += batch_value_loss
            total_kl += batch_kl
            total_pretrained_kl += batch_pretrained_kl
            total_entropy += batch_entropy
            total_clipfrac += batch_clipfrac
            total_items += effective_items

    cuda_max_allocated_gb = 0.0
    cuda_max_reserved_gb = 0.0
    if cuda_device is not None:
        cuda_max_allocated_gb = float(torch.cuda.max_memory_allocated(cuda_device) / 1024**3)
        cuda_max_reserved_gb = float(torch.cuda.max_memory_reserved(cuda_device) / 1024**3)

    return {
        "trained_head": head_name,
        "rl_algorithm": "ppo",
        "policy_train_scope": vpt_scope,
        "vpt_value_head_trainable": True,
        "vpt_trainable_parameter_count": int(sum(param.numel() for param in trainable)),
        "transition_count": int(len(advantages_np)),
        "loss": total_loss / max(1, total_items),
        "pg_loss": total_pg_loss / max(1, total_items),
        "value_loss": total_value_loss / max(1, total_items),
        "kl": total_kl / max(1, total_items),
        "pretrained_kl": total_pretrained_kl / max(1, total_items),
        "entropy": total_entropy / max(1, total_items),
        "clipfrac": total_clipfrac / max(1, total_items),
        "advantage_mean": float(advantages_np.mean()) if advantages_np.size else 0.0,
        "advantage_std": float(advantages_np.std()) if advantages_np.size else 0.0,
        "return_mean": float(returns_np.mean()) if returns_np.size else 0.0,
        "return_std": float(returns_np.std()) if returns_np.size else 0.0,
        "optimizer_steps": int(optimizer_steps),
        "ppo_effective_batch_size": int(effective_batch_size),
        "ppo_micro_batch_size": int(micro_batch_size),
        "gradient_accumulation_steps": int(max_gradient_accumulation_steps),
        "ppo_loss_normalization": "task_episode" if vpt_scope == "task_heads" else "transition",
        "train_cuda_max_allocated_gb": cuda_max_allocated_gb,
        "train_cuda_max_reserved_gb": cuda_max_reserved_gb,
        **target_metrics,
    }
