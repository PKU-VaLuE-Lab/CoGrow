"""Categorical Discrete SAC baseline for native-reward Full Craftax."""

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
    WindowedRunLogger,
    aggregate_completed_episodes,
    maybe_add_beat_nearest_offsets,
)
from models.discrete import PolicyNetwork, TwinQNetwork, categorical_sample
from wrappers import OptimisticResetVecEnvWrapper
from checkpointing import PeriodicCheckpointWriter, restore_checkpoint


class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    next_obs: jnp.ndarray
    info: dict


class ReplayBuffer(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    next_obs: jnp.ndarray
    position: jnp.ndarray
    size: jnp.ndarray


def clamp_log_alpha(log_alpha, min_alpha=0.0, max_alpha=0.0):
    """Apply optional positive lower/upper bounds in log-temperature space."""

    if min_alpha > 0:
        log_alpha = jnp.maximum(log_alpha, jnp.log(min_alpha))
    if max_alpha > 0:
        log_alpha = jnp.minimum(log_alpha, jnp.log(max_alpha))
    return log_alpha


def create_replay_buffer(capacity, obs_shape):
    return ReplayBuffer(
        obs=jnp.zeros((capacity, *obs_shape), dtype=jnp.float16),
        action=jnp.zeros((capacity,), dtype=jnp.int16),
        reward=jnp.zeros((capacity,), dtype=jnp.float32),
        done=jnp.zeros((capacity,), dtype=jnp.bool_),
        next_obs=jnp.zeros((capacity, *obs_shape), dtype=jnp.float16),
        position=jnp.int32(0),
        size=jnp.int32(0),
    )


def add_to_replay(buffer, transition, capacity):
    flat = jax.tree.map(
        lambda x: x.reshape((-1,) + x.shape[2:]),
        Transition(
            obs=transition.obs,
            action=transition.action,
            reward=transition.reward,
            done=transition.done,
            next_obs=transition.next_obs,
            info={},
        ),
    )
    count = flat.action.shape[0]
    indexes = (jnp.arange(count, dtype=jnp.int32) + buffer.position) % capacity
    return ReplayBuffer(
        obs=buffer.obs.at[indexes].set(flat.obs.astype(jnp.float16)),
        action=buffer.action.at[indexes].set(flat.action.astype(jnp.int16)),
        reward=buffer.reward.at[indexes].set(flat.reward),
        done=buffer.done.at[indexes].set(flat.done),
        next_obs=buffer.next_obs.at[indexes].set(flat.next_obs.astype(jnp.float16)),
        position=(buffer.position + count) % capacity,
        size=jnp.minimum(buffer.size + count, capacity),
    )


def sample_replay(buffer, rng, batch_size):
    indexes = jax.random.randint(rng, (batch_size,), 0, buffer.size)
    return Transition(
        obs=buffer.obs[indexes].astype(jnp.float32),
        action=buffer.action[indexes].astype(jnp.int32),
        reward=buffer.reward[indexes],
        done=buffer.done[indexes],
        next_obs=buffer.next_obs[indexes].astype(jnp.float32),
        info={},
    )


def make_train(config, logger, checkpoint_writer=None):
    transitions_per_update = config["NUM_ENVS"] * config["NUM_STEPS"]
    if transitions_per_update > config["REPLAY_CAPACITY"]:
        raise ValueError("REPLAY_CAPACITY must hold at least one rollout batch")
    if config["BATCH_SIZE"] > config["LEARNING_STARTS"]:
        raise ValueError("BATCH_SIZE must not exceed LEARNING_STARTS")
    num_updates = config["TOTAL_TIMESTEPS"] // transitions_per_update

    env = make_craftax_env_from_name(config["ENV_NAME"], False)
    env = maybe_add_beat_nearest_offsets(
        env, config["NEAREST_OFFSET_RADIUS"]
    )
    env_params = env.default_params
    env = FullCraftaxLogWrapper(env)
    env = OptimisticResetVecEnvWrapper(
        env,
        num_envs=config["NUM_ENVS"],
        reset_ratio=config["OPTIMISTIC_RESET_RATIO"],
    )
    num_actions = env.action_space(env_params).n
    obs_shape = env.observation_space(env_params).shape
    actor = PolicyNetwork(num_actions, config["LAYER_SIZE"])
    critic = TwinQNetwork(num_actions, config["LAYER_SIZE"])
    target_entropy = config["TARGET_ENTROPY_SCALE"] * np.log(num_actions)
    checkpoint_every_updates = max(
        1,
        (config["CHECKPOINT_INTERVAL_STEPS"] + transitions_per_update - 1)
        // transitions_per_update,
    )

    def initialize(rng):
        dummy_obs = jnp.zeros((1, *obs_shape), dtype=jnp.float32)

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)
        actor_params = actor.init(actor_rng, dummy_obs)
        critic_params = critic.init(critic_rng, dummy_obs)
        actor_state = TrainState.create(
            apply_fn=actor.apply,
            params=actor_params,
            tx=optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["ACTOR_LR"], eps=1e-5),
            ),
        )
        critic_state = TrainState.create(
            apply_fn=critic.apply,
            params=critic_params,
            tx=optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["CRITIC_LR"], eps=1e-5),
            ),
        )
        target_critic_params = critic_params
        log_alpha_state = TrainState.create(
            apply_fn=lambda variables: variables["params"]["log_alpha"],
            params={"log_alpha": jnp.asarray(np.log(config["INIT_ALPHA"]), dtype=jnp.float32)},
            tx=optax.adam(config["ALPHA_LR"], eps=1e-5),
        )
        replay = create_replay_buffer(config["REPLAY_CAPACITY"], obs_shape)

        rng, reset_rng = jax.random.split(rng)
        obs, env_state = env.reset(reset_rng, env_params)

        return (
            actor_state,
            critic_state,
            target_critic_params,
            log_alpha_state,
            replay,
            env_state,
            obs,
            rng,
            jnp.int32(0),
        )

    def train(runner_state, remaining_updates):

        def update_step(runner_state, _):
            (
                actor_state,
                critic_state,
                target_critic_params,
                log_alpha_state,
                replay,
                env_state,
                last_obs,
                rng,
                update_index,
            ) = runner_state

            use_random_actions = replay.size < config["LEARNING_STARTS"]

            def env_step(step_state, _):
                env_state, obs, rng = step_state
                rng, action_rng, env_rng = jax.random.split(rng, 3)
                logits = actor.apply(actor_state.params, obs)
                policy_action = categorical_sample(logits, action_rng)
                random_action = jax.random.randint(
                    action_rng, (config["NUM_ENVS"],), 0, num_actions
                )
                action = jnp.where(use_random_actions, random_action, policy_action)
                next_obs, env_state, reward, done, info = env.step(
                    env_rng, env_state, action, env_params
                )
                transition = Transition(
                    obs=obs,
                    action=action,
                    reward=reward,
                    done=done,
                    next_obs=next_obs,
                    info=info,
                )
                return (env_state, next_obs, rng), transition

            (env_state, last_obs, rng), trajectory = jax.lax.scan(
                env_step,
                (env_state, last_obs, rng),
                None,
                config["NUM_STEPS"],
            )
            replay = add_to_replay(replay, trajectory, config["REPLAY_CAPACITY"])
            can_update = replay.size >= config["LEARNING_STARTS"]

            empty_losses = (
                jnp.float32(0),
                jnp.float32(0),
                jnp.float32(0),
                jnp.float32(0),
                jnp.float32(0),
                jnp.float32(0),
            )

            def gradient_step(gradient_state, _):
                (
                    actor_state,
                    critic_state,
                    target_critic_params,
                    log_alpha_state,
                    rng,
                ) = gradient_state
                rng, sample_rng = jax.random.split(rng)
                batch = sample_replay(
                    replay, sample_rng, config["BATCH_SIZE"]
                )
                bounded_log_alpha = clamp_log_alpha(
                    log_alpha_state.params["log_alpha"],
                    config["MIN_ALPHA"],
                    config["MAX_ALPHA"],
                )
                learned_alpha = jnp.exp(bounded_log_alpha)
                alpha = jnp.where(
                    config["AUTO_ALPHA"], learned_alpha, config["INIT_ALPHA"]
                )

                next_logits = actor.apply(actor_state.params, batch.next_obs)
                next_probs = jax.nn.softmax(next_logits, axis=-1)
                next_log_probs = jax.nn.log_softmax(next_logits, axis=-1)
                target_q1, target_q2 = critic.apply(
                    target_critic_params, batch.next_obs
                )
                target_min_q = jnp.minimum(target_q1, target_q2)
                next_v = (
                    next_probs * (target_min_q - alpha * next_log_probs)
                ).sum(axis=-1)
                target = batch.reward + config["GAMMA"] * (
                    1.0 - batch.done.astype(jnp.float32)
                ) * next_v
                target = jax.lax.stop_gradient(target)

                def critic_loss_fn(params):
                    q1, q2 = critic.apply(params, batch.obs)
                    q1_action = jnp.take_along_axis(
                        q1, batch.action[:, None], axis=-1
                    ).squeeze(-1)
                    q2_action = jnp.take_along_axis(
                        q2, batch.action[:, None], axis=-1
                    ).squeeze(-1)
                    q1_loss = jnp.square(q1_action - target).mean()
                    q2_loss = jnp.square(q2_action - target).mean()
                    return q1_loss + q2_loss, (q1_loss, q2_loss, target.mean())

                (critic_loss, critic_aux), critic_grads = jax.value_and_grad(
                    critic_loss_fn, has_aux=True
                )(critic_state.params)
                critic_state = critic_state.apply_gradients(grads=critic_grads)

                def actor_loss_fn(params):
                    logits = actor.apply(params, batch.obs)
                    probs = jax.nn.softmax(logits, axis=-1)
                    log_probs = jax.nn.log_softmax(logits, axis=-1)
                    q1, q2 = critic.apply(critic_state.params, batch.obs)
                    min_q = jax.lax.stop_gradient(jnp.minimum(q1, q2))
                    loss = (probs * (alpha * log_probs - min_q)).sum(axis=-1).mean()
                    entropy = -(probs * log_probs).sum(axis=-1).mean()
                    return loss, entropy

                (actor_loss, entropy), actor_grads = jax.value_and_grad(
                    actor_loss_fn, has_aux=True
                )(actor_state.params)
                actor_state = actor_state.apply_gradients(grads=actor_grads)

                def alpha_loss_fn(params):
                    log_alpha = params["log_alpha"]
                    return log_alpha * jax.lax.stop_gradient(
                        entropy - target_entropy
                    )

                if config["AUTO_ALPHA"]:
                    alpha_loss, alpha_grads = jax.value_and_grad(alpha_loss_fn)(
                        log_alpha_state.params
                    )
                    log_alpha_state = log_alpha_state.apply_gradients(
                        grads=alpha_grads
                    )
                    log_alpha_state = log_alpha_state.replace(
                        params={
                            "log_alpha": clamp_log_alpha(
                                log_alpha_state.params["log_alpha"],
                                config["MIN_ALPHA"],
                                config["MAX_ALPHA"],
                            )
                        }
                    )
                    reported_alpha = jnp.exp(
                        log_alpha_state.params["log_alpha"]
                    )
                else:
                    alpha_loss = jnp.float32(0.0)
                    reported_alpha = jnp.float32(config["INIT_ALPHA"])
                target_critic_params = optax.incremental_update(
                    critic_state.params,
                    target_critic_params,
                    config["TAU"],
                )
                losses = (
                    critic_loss,
                    actor_loss,
                    alpha_loss,
                    entropy,
                    critic_aux[2],
                    reported_alpha,
                )
                return (
                    actor_state,
                    critic_state,
                    target_critic_params,
                    log_alpha_state,
                    rng,
                ), losses

            def perform_updates(state):
                state, losses = jax.lax.scan(
                    gradient_step,
                    state,
                    None,
                    config["GRADIENT_STEPS"],
                )
                return state, jax.tree.map(lambda x: x.mean(), losses)

            gradient_state = (
                actor_state,
                critic_state,
                target_critic_params,
                log_alpha_state,
                rng,
            )
            gradient_state, losses = jax.lax.cond(
                can_update,
                perform_updates,
                lambda state: (state, empty_losses),
                gradient_state,
            )
            (
                actor_state,
                critic_state,
                target_critic_params,
                log_alpha_state,
                rng,
            ) = gradient_state

            metrics = aggregate_completed_episodes(trajectory.info)
            metrics.update(
                {
                    "native_reward_mean": trajectory.reward.mean(),
                    "replay/size": replay.size.astype(jnp.float32),
                    "loss/critic": losses[0],
                    "loss/actor": losses[1],
                    "loss/alpha": losses[2],
                    "policy/entropy": losses[3],
                    "critic/target_mean": losses[4],
                    "policy/alpha": losses[5],
                }
            )
            env_steps = (update_index + 1) * transitions_per_update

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
                    "actor_state": actor_state,
                    "critic_state": critic_state,
                    "target_critic_params": target_critic_params,
                    "log_alpha_state": log_alpha_state,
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
                actor_state,
                critic_state,
                target_critic_params,
                log_alpha_state,
                replay,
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
            "actor_state": final_state[0],
            "critic_state": final_state[1],
            "target_critic_params": final_state[2],
            "log_alpha_state": final_state[3],
            "rng": final_state[7],
            "update_index": final_state[8],
            "env_steps": final_state[8] * transitions_per_update,
        }

    return initialize, train, num_updates


def save_policy(output_dir, result, config):
    path = os.path.abspath(os.path.join(output_dir, "checkpoint"))
    checkpointer = PyTreeCheckpointer()
    manager = CheckpointManager(
        path,
        checkpointer,
        CheckpointManagerOptions(max_to_keep=1, create=True),
    )
    target = {
        "actor_params": result["actor_state"].params,
        "critic_params": result["critic_state"].params,
        "target_critic_params": result["target_critic_params"],
        "log_alpha": result["log_alpha_state"].params["log_alpha"],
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
    parser.add_argument("--num_steps", type=int, default=8)
    parser.add_argument("--replay_capacity", type=int, default=65536)
    parser.add_argument("--learning_starts", type=int, default=65536)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--gradient_steps", type=int, default=8)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--init_alpha", type=float, default=0.2)
    parser.add_argument(
        "--auto_alpha", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--min_alpha",
        type=float,
        default=0.0,
        help="Optional lower bound for learned alpha; 0 disables the bound.",
    )
    parser.add_argument(
        "--max_alpha",
        type=float,
        default=0.0,
        help="Optional upper bound for learned alpha; 0 disables the bound.",
    )
    parser.add_argument("--target_entropy_scale", type=float, default=0.98)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--layer_size", type=int, default=512)
    parser.add_argument("--nearest_offset_radius", type=int, default=0)
    parser.add_argument("--optimistic_reset_ratio", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_interval_updates", type=int, default=64)
    parser.add_argument("--metric_window_updates", type=int, default=1)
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
    if args.min_alpha < 0 or args.max_alpha < 0:
        raise ValueError("Alpha bounds must be non-negative; 0 disables a bound")
    if args.max_alpha > 0 and args.min_alpha > args.max_alpha:
        raise ValueError("min_alpha must not exceed max_alpha")
    if args.min_alpha > 0 and args.init_alpha < args.min_alpha:
        raise ValueError("init_alpha must not be below min_alpha")
    if args.max_alpha > 0 and args.init_alpha > args.max_alpha:
        raise ValueError("init_alpha must not exceed max_alpha")
    return args


def main(argv=None):
    args = parse_args(argv)
    config = {key.upper(): value for key, value in vars(args).items()}
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_manifest.json"), "w") as handle:
        json.dump({"algorithm": "discrete_sac", "config": config}, handle, indent=2, sort_keys=True)
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=config,
            name=args.run_name or f"FullCraftax-DiscreteSAC-seed{args.seed}",
            tags=["full-craftax", "native-reward", "discrete-sac", "fc"],
        )
    logger = (
        WindowedRunLogger(
            args.output_dir,
            config,
            args.use_wandb,
            args.metric_window_updates,
        )
        if args.metric_window_updates > 1
        else RunLogger(args.output_dir, config, args.use_wandb)
    )
    checkpoint_writer = (
        PeriodicCheckpointWriter(args.output_dir, "discrete_sac")
        if args.checkpoint_interval_steps > 0
        else None
    )
    initialize, train_loop, num_updates = make_train(
        config, logger, checkpoint_writer
    )
    runner_state = jax.jit(initialize)(jax.random.PRNGKey(args.seed))
    if args.resume_checkpoint:
        template = {
            "actor_state": runner_state[0],
            "critic_state": runner_state[1],
            "target_critic_params": runner_state[2],
            "log_alpha_state": runner_state[3],
            "rng": runner_state[7],
            "update_index": runner_state[8],
        }
        restored, restored_path = restore_checkpoint(args.resume_checkpoint, template)
        runner_state = (
            restored["actor_state"],
            restored["critic_state"],
            restored["target_critic_params"],
            restored["log_alpha_state"],
            runner_state[4],
            runner_state[5],
            runner_state[6],
            restored["rng"],
            restored["update_index"],
        )
        print(f"Resumed SAC checkpoint: {restored_path}", flush=True)
    start_update = int(np.asarray(jax.device_get(runner_state[8])))
    remaining_updates = num_updates - start_update
    if remaining_updates < 0:
        raise ValueError("Resume checkpoint is beyond TOTAL_TIMESTEPS")
    train = jax.jit(train_loop, static_argnums=(1,))
    started = time.time()
    result = train(runner_state, remaining_updates)
    jax.block_until_ready(result["actor_state"].params)
    elapsed = time.time() - started
    executed_steps = remaining_updates * args.num_steps * args.num_envs
    with open(os.path.join(args.output_dir, "completed.json"), "w") as handle:
        json.dump(
            {
                "algorithm": "discrete_sac",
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
