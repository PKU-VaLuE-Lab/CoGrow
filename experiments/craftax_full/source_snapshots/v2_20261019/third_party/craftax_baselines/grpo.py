"""GRPO-style native-reward baseline for Full Craftax.

The implementation is deliberately critic-free.  Each rollout lane receives
the native-reward score accumulated over one rollout segment.  Scores are
standardized within contiguous groups of lanes and used as trajectory-level
advantages in a clipped policy update.  The environment reward is never
modified.  All Full Craftax achievements are logged, including the paper's
derived ``unlock_gnomish_ladder`` event.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from craftax.craftax_env import make_craftax_env_from_name
from flax.training import orbax_utils
from flax.training.train_state import TrainState
from orbax.checkpoint import (
    CheckpointManager,
    CheckpointManagerOptions,
    PyTreeCheckpointer,
)

from full_craftax import (
    FullCraftaxLogWrapper,
    RunLogger,
    aggregate_completed_episodes,
)
from models.discrete import (
    PolicyNetwork,
    categorical_entropy,
    categorical_log_prob,
    categorical_sample,
)
from wrappers import OptimisticResetVecEnvWrapper
from checkpointing import PeriodicCheckpointWriter, restore_checkpoint


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: dict


class PolicyBatch(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    log_prob: jnp.ndarray
    valid: jnp.ndarray


def make_train(config, logger, checkpoint_writer=None):
    num_updates = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    minibatch_size = batch_size // config["NUM_MINIBATCHES"]
    if batch_size % config["NUM_MINIBATCHES"]:
        raise ValueError("NUM_STEPS * NUM_ENVS must divide NUM_MINIBATCHES")
    if config["NUM_ENVS"] % config["GROUP_SIZE"]:
        raise ValueError("NUM_ENVS must be divisible by GROUP_SIZE")

    env = make_craftax_env_from_name(config["ENV_NAME"], False)
    env_params = env.default_params
    env = FullCraftaxLogWrapper(env)
    env = OptimisticResetVecEnvWrapper(
        env,
        num_envs=config["NUM_ENVS"],
        reset_ratio=config["OPTIMISTIC_RESET_RATIO"],
    )
    num_actions = env.action_space(env_params).n
    obs_shape = env.observation_space(env_params).shape
    network = PolicyNetwork(num_actions, config["LAYER_SIZE"])
    checkpoint_every_updates = max(
        1,
        (
            config["CHECKPOINT_INTERVAL_STEPS"]
            + config["NUM_STEPS"] * config["NUM_ENVS"]
            - 1
        )
        // (config["NUM_STEPS"] * config["NUM_ENVS"]),
    )

    def linear_schedule(count):
        total_optimizer_steps = (
            num_updates * config["UPDATE_EPOCHS"] * config["NUM_MINIBATCHES"]
        )
        frac = 1.0 - count / jnp.maximum(total_optimizer_steps, 1)
        return config["LR"] * jnp.maximum(frac, 0.0)

    def initialize(rng):
        rng, init_rng = jax.random.split(rng)
        params = network.init(init_rng, jnp.zeros((1, *obs_shape)))
        learning_rate = linear_schedule if config["ANNEAL_LR"] else config["LR"]
        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate, eps=1e-5),
        )
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=params,
            tx=tx,
        )

        rng, reset_rng = jax.random.split(rng)
        obs, env_state = env.reset(reset_rng, env_params)

        return (train_state, env_state, obs, rng, jnp.int32(0))

    def train(runner_state, remaining_updates):

        def update_step(runner_state, _):
            train_state, env_state, last_obs, rng, update_index = runner_state

            if config["CLONE_GROUP_STARTS"]:
                num_groups = config["NUM_ENVS"] // config["GROUP_SIZE"]

                def clone_group_leaders(value):
                    grouped = value.reshape(
                        (num_groups, config["GROUP_SIZE"]) + value.shape[1:]
                    )
                    leaders = grouped[:, :1]
                    return jnp.broadcast_to(leaders, grouped.shape).reshape(
                        value.shape
                    )

                env_state = jax.tree.map(clone_group_leaders, env_state)
                last_obs = clone_group_leaders(last_obs)

            grouped_start_obs = last_obs.reshape(
                (
                    config["NUM_ENVS"] // config["GROUP_SIZE"],
                    config["GROUP_SIZE"],
                )
                + last_obs.shape[1:]
            )
            group_start_obs_max_diff = jnp.max(
                jnp.abs(grouped_start_obs - grouped_start_obs[:, :1])
            )

            def env_step(step_state, _):
                env_state, obs, rng = step_state
                rng, action_rng, env_rng = jax.random.split(rng, 3)
                logits = network.apply(train_state.params, obs)
                action = categorical_sample(logits, action_rng)
                log_prob = categorical_log_prob(logits, action)
                next_obs, env_state, reward, done, info = env.step(
                    env_rng, env_state, action, env_params
                )
                transition = Transition(
                    done=done,
                    action=action,
                    reward=reward,
                    log_prob=log_prob,
                    obs=obs,
                    info=info,
                )
                return (env_state, next_obs, rng), transition

            (env_state, last_obs, rng), trajectory = jax.lax.scan(
                env_step,
                (env_state, last_obs, rng),
                None,
                config["NUM_STEPS"],
            )

            # GRPO assigns one score to each first-episode segment, analogous
            # to one response reward.  Auto-reset transitions after the first
            # terminal event are excluded from both score and policy loss.
            valid = jnp.concatenate(
                (
                    jnp.ones((1, config["NUM_ENVS"]), dtype=jnp.float32),
                    jnp.cumprod(
                        1.0 - trajectory.done[:-1].astype(jnp.float32), axis=0
                    ),
                ),
                axis=0,
            )
            scores = (trajectory.reward * valid).sum(axis=0)
            grouped_scores = scores.reshape(
                config["NUM_ENVS"] // config["GROUP_SIZE"],
                config["GROUP_SIZE"],
            )
            group_mean = grouped_scores.mean(axis=-1, keepdims=True)
            group_std = grouped_scores.std(axis=-1, keepdims=True)
            grouped_advantages = (grouped_scores - group_mean) / (
                group_std + config["GRPO_EPSILON"]
            )
            if config["FILTER_SAME_REWARD_GROUPS"]:
                grouped_advantages = jnp.where(
                    group_std > config["GRPO_EPSILON"],
                    grouped_advantages,
                    0.0,
                )
            trajectory_advantages = jnp.broadcast_to(
                grouped_advantages.reshape(1, config["NUM_ENVS"]),
                (config["NUM_STEPS"], config["NUM_ENVS"]),
            )

            policy_batch = PolicyBatch(
                obs=trajectory.obs,
                action=trajectory.action,
                log_prob=trajectory.log_prob,
                valid=valid,
            )
            flat_policy_batch = jax.tree.map(
                lambda x: x.reshape((batch_size,) + x.shape[2:]), policy_batch
            )
            flat_advantages = trajectory_advantages.reshape(batch_size)

            def update_epoch(epoch_state, _):
                train_state, rng = epoch_state
                rng, perm_rng = jax.random.split(rng)
                permutation = jax.random.permutation(perm_rng, batch_size)
                shuffled = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=0),
                    (flat_policy_batch, flat_advantages),
                )
                minibatches = jax.tree.map(
                    lambda x: x.reshape(
                        (config["NUM_MINIBATCHES"], minibatch_size) + x.shape[1:]
                    ),
                    shuffled,
                )

                def update_minibatch(train_state, minibatch):
                    mb_trajectory, mb_advantage = minibatch

                    def loss_fn(params):
                        logits = network.apply(params, mb_trajectory.obs)
                        log_prob = categorical_log_prob(
                            logits, mb_trajectory.action
                        )
                        log_ratio = log_prob - mb_trajectory.log_prob
                        ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
                        unclipped = ratio * mb_advantage
                        clipped = jnp.clip(
                            ratio,
                            1.0 - config["CLIP_EPS"],
                            1.0 + config["CLIP_EPS"],
                        ) * mb_advantage
                        valid_count = jnp.maximum(mb_trajectory.valid.sum(), 1.0)
                        policy_loss = -(
                            jnp.minimum(unclipped, clipped) * mb_trajectory.valid
                        ).sum() / valid_count
                        entropy = (
                            categorical_entropy(logits) * mb_trajectory.valid
                        ).sum() / valid_count
                        approx_kl = (
                            ((ratio - 1.0) - log_ratio) * mb_trajectory.valid
                        ).sum() / valid_count
                        clip_fraction = ((
                            jnp.abs(ratio - 1.0) > config["CLIP_EPS"]
                        ).astype(jnp.float32) * mb_trajectory.valid).sum() / valid_count
                        total_loss = (
                            policy_loss
                            + config["KL_COEF"] * approx_kl
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (
                            policy_loss,
                            entropy,
                            approx_kl,
                            clip_fraction,
                        )

                    (loss, aux), grads = jax.value_and_grad(
                        loss_fn, has_aux=True
                    )(train_state.params)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, (loss, *aux)

                train_state, losses = jax.lax.scan(
                    update_minibatch, train_state, minibatches
                )
                return (train_state, rng), losses

            (train_state, rng), losses = jax.lax.scan(
                update_epoch,
                (train_state, rng),
                None,
                config["UPDATE_EPOCHS"],
            )

            metrics = aggregate_completed_episodes(trajectory.info)
            metrics.update(
                {
                    "native_reward_mean": trajectory.reward.mean(),
                    "grpo/score_mean": scores.mean(),
                    "grpo/score_std": scores.std(),
                    "grpo/group_std_mean": group_std.mean(),
                    "grpo/zero_variance_group_fraction": (
                        group_std <= config["GRPO_EPSILON"]
                    ).mean(),
                    "grpo/group_start_obs_max_diff": group_start_obs_max_diff,
                    "grpo/valid_transition_fraction": valid.mean(),
                    "loss/total": losses[0].mean(),
                    "loss/policy": losses[1].mean(),
                    "policy/entropy": losses[2].mean(),
                    "policy/approx_kl": losses[3].mean(),
                    "policy/clip_fraction": losses[4].mean(),
                }
            )
            env_steps = (
                update_index + 1
            ) * config["NUM_STEPS"] * config["NUM_ENVS"]

            def log_callback(steps, values):
                logger.log(int(steps), values)

            should_log = jnp.logical_or(
                update_index == 0,
                (update_index + 1) % config["LOG_INTERVAL_UPDATES"] == 0,
            )

            def do_log(_):
                jax.debug.callback(log_callback, env_steps, metrics)
                return jnp.int32(0)

            jax.lax.cond(
                should_log,
                do_log,
                lambda _: jnp.int32(0),
                operand=jnp.int32(0),
            )

            if checkpoint_writer is not None and config["CHECKPOINT_INTERVAL_STEPS"] > 0:
                should_checkpoint = (
                    (update_index + 1) % checkpoint_every_updates == 0
                )
                checkpoint_bundle = {
                    "train_state": train_state,
                    "rng": rng,
                    "update_index": update_index + 1,
                }

                def do_checkpoint(_):
                    jax.debug.callback(
                        checkpoint_writer.save,
                        env_steps,
                        checkpoint_bundle,
                        ordered=True,
                    )
                    return jnp.int32(0)

                jax.lax.cond(
                    should_checkpoint,
                    do_checkpoint,
                    lambda _: jnp.int32(0),
                    operand=jnp.int32(0),
                )

            return (
                train_state,
                env_state,
                last_obs,
                rng,
                update_index + 1,
            ), None

        final_state, _ = jax.lax.scan(
            update_step,
            runner_state,
            None,
            remaining_updates,
        )
        return {
            "train_state": final_state[0],
            "rng": final_state[3],
            "update_index": final_state[4],
            "env_steps": final_state[4] * config["NUM_STEPS"] * config["NUM_ENVS"],
        }

    return initialize, train, num_updates


def save_policy(output_dir, result, config):
    path = os.path.abspath(os.path.join(output_dir, "policy"))
    checkpointer = PyTreeCheckpointer()
    manager = CheckpointManager(
        path,
        checkpointer,
        CheckpointManagerOptions(max_to_keep=1, create=True),
    )
    target = {
        "params": result["train_state"].params,
    }
    manager.save(
        int(result["env_steps"]),
        target,
        save_kwargs={"save_args": orbax_utils.save_args_from_target(target)},
    )
    manager.wait_until_finished()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", default="Craftax-Symbolic-v1")
    parser.add_argument("--total_timesteps", type=lambda x: int(float(x)), default=int(8e8))
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--num_steps", type=int, default=64)
    parser.add_argument("--group_size", type=int, default=16)
    parser.add_argument(
        "--clone_group_starts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Clone each group leader's full state so group rollouts share an exact start.",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--update_epochs", type=int, default=4)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--kl_coef", type=float, default=0.0)
    parser.add_argument("--grpo_epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--filter_same_reward_groups",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--layer_size", type=int, default=512)
    parser.add_argument(
        "--anneal_lr", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--optimistic_reset_ratio", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_interval_updates", type=int, default=8)
    parser.add_argument(
        "--checkpoint_interval_steps", type=lambda x: int(float(x)), default=int(5e7)
    )
    parser.add_argument("--resume_checkpoint", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--use_wandb", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--wandb_project", default="craftax_base")
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--save_policy", action=argparse.BooleanOptionalAction, default=True)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        raise ValueError(f"Unknown args: {unknown}")
    if args.env_name != "Craftax-Symbolic-v1":
        raise ValueError("This baseline is intentionally restricted to Full Craftax symbolic observations")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = {key.upper(): value for key, value in vars(args).items()}
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_manifest.json"), "w") as handle:
        json.dump({"algorithm": "grpo", "config": config}, handle, indent=2, sort_keys=True)
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=config,
            name=args.run_name or f"FullCraftax-GRPO-seed{args.seed}",
            tags=["full-craftax", "native-reward", "grpo", "fc"],
        )
    logger = RunLogger(args.output_dir, config, args.use_wandb)
    checkpoint_writer = (
        PeriodicCheckpointWriter(args.output_dir, "grpo")
        if args.checkpoint_interval_steps > 0
        else None
    )
    initialize, train_loop, num_updates = make_train(
        config, logger, checkpoint_writer
    )
    runner_state = jax.jit(initialize)(jax.random.PRNGKey(args.seed))
    if args.resume_checkpoint:
        template = {
            "train_state": runner_state[0],
            "rng": runner_state[3],
            "update_index": runner_state[4],
        }
        restored, restored_path = restore_checkpoint(args.resume_checkpoint, template)
        runner_state = (
            restored["train_state"],
            runner_state[1],
            runner_state[2],
            restored["rng"],
            restored["update_index"],
        )
        print(f"Resumed GRPO checkpoint: {restored_path}", flush=True)
    start_update = int(np.asarray(jax.device_get(runner_state[4])))
    remaining_updates = num_updates - start_update
    if remaining_updates < 0:
        raise ValueError("Resume checkpoint is beyond TOTAL_TIMESTEPS")
    train = jax.jit(train_loop, static_argnums=(1,))
    started = time.time()
    result = train(runner_state, remaining_updates)
    jax.block_until_ready(result["train_state"].params)
    elapsed = time.time() - started
    executed_steps = remaining_updates * args.num_steps * args.num_envs
    with open(os.path.join(args.output_dir, "completed.json"), "w") as handle:
        json.dump(
            {
                "algorithm": "grpo",
                "env_steps": int(result["env_steps"]),
                "elapsed_seconds": elapsed,
                "sps": executed_steps / elapsed,
                "resumed_from_update": start_update,
            },
            handle,
            indent=2,
        )
    if args.save_policy:
        save_policy(args.output_dir, result, config)
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main(sys.argv[1:])
