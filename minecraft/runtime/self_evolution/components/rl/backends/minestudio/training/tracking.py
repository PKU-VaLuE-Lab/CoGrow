"""MineStudio metric names mapped onto the shared RL tracker."""

from __future__ import annotations

import argparse
from typing import Any, Mapping

from .... import tracking as shared_tracking

add_tracking_arguments = shared_tracking.add_tracking_arguments


ALIASES = {
    "global_epoch": "global_epoch",
    "epoch": "phase_epoch",
    "phase_index": "phase_index",
    "phase_id": "phase_id",
    "self_evolution_round": "round_id",
    "num_episodes": "episodes",
    "target_phase_success_rate": "success_rate",
    "target_phase_mean_reward": "mean_reward",
    "raw_target_phase_mean_reward": "raw/mean_reward",
    "mean_steps": "mean_steps",
    "mean_voxel_requests_per_episode": "voxel/requests_per_episode",
    "loss": "loss",
    "pg_loss": "policy_loss",
    "value_loss": "value_loss",
    "kl": "kl",
    "pretrained_kl": "pretrained_kl",
    "effective_kl_coef": "effective_kl_coef",
    "effective_pretrained_kl_coef": "effective_pretrained_kl_coef",
    "entropy": "entropy",
    "clipfrac": "clipfrac",
    "learning_rate": "learning_rate",
    "transition_count": "environment_steps",
    "sequence_count": "sequence_count",
    "optimizer_steps": "optimizer_steps",
    "ppo_episode_score_std": "ppo/score_std",
    "value_explained_variance_before": "ppo/value_explained_variance_before",
    "return_mean": "ppo/return_mean",
    "return_std": "ppo/return_std",
    "old_value_mean": "ppo/old_value_mean",
    "old_value_std": "ppo/old_value_std",
    "old_value_min": "ppo/old_value_min",
    "old_value_p10": "ppo/old_value_p10",
    "old_value_p50": "ppo/old_value_p50",
    "old_value_p90": "ppo/old_value_p90",
    "old_value_max": "ppo/old_value_max",
    "value_pred_mean": "ppo/value_pred_mean",
    "value_target_mean": "ppo/value_target_mean",
    "train_cuda_max_allocated_gb": "cuda/max_allocated_gb",
    "rollout_wall_seconds": "time/rollout_seconds",
    "epoch_wall_seconds": "time/epoch_seconds",
    "transitions_per_second": "throughput/transitions_per_second",
    "start_checkpoint_pool_size": "pool/start_checkpoint_size",
    "vpt_state_start_count": "pool/vpt_state_starts",
    "new_phase_end_checkpoint_count": "pool/new_checkpoints",
    "phase_end_vpt_state_count": "pool/new_vpt_states",
    "ppo_initial_vpt_state_sequence_count": "pool/ppo_initial_vpt_state_sequences",
    "checkpoint_pool_size": "pool/checkpoint_size",
    "best_checkpoint_metric_value": "best/success_rate",
    "best_checkpoint_improved": "best/improved",
    "phase_result_mean_success_rate": "phase_result/mean_success_rate",
    "phase_result_credited_success_rate": "phase_result/credited_success_rate",
    "phase_result_best_success_rate": "phase_result/best_success_rate",
    "phase_result_selected_block": "phase_result/selected_block",
    "update_skipped": "update_skipped",
}


def init(
    args: argparse.Namespace,
    config: Mapping[str, Any],
) -> shared_tracking.SwanLabTracker:
    return shared_tracking.initialize_tracking(
        shared_tracking.settings_from_args(args),
        config={
            "FRAMEWORK": f"vpt_actor_{args.rl_algorithm}",
            **dict(config),
        },
    )


def log(
    logger: shared_tracking.SwanLabTracker,
    metrics: Mapping[str, Any],
    *,
    prefix: str,
    step: int,
) -> None:
    logger.log(
        metrics,
        prefix=prefix,
        step=int(step),
        aliases=ALIASES,
    )
