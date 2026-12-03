"""Common held-out fresh-start evaluator for reference SAC and GRPO actors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
import optax
from craftax.craftax.constants import Achievement, MONSTERS_KILLED_TO_CLEAR_LEVEL
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
from flax.training.train_state import TrainState
from orbax.checkpoint import (
    CheckpointManager,
    CheckpointManagerOptions,
    PyTreeCheckpointer,
)

from checkpointing import resolve_checkpoint
from full_craftax import maybe_add_cogrow_nearest_offsets
from models.discrete import PolicyNetwork, categorical_sample
from models.actor_critic import ActorCritic


TASKS = (
    "Achievements/collect_diamond",
    "Achievements/enter_dungeon",
    "Tasks/unlock_gnomish_ladder",
    "Achievements/enter_gnomish_mines",
)


def load_actor(checkpoint, algorithm):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if checkpoint.is_dir():
        manager = CheckpointManager(
            str(checkpoint),
            PyTreeCheckpointer(),
            CheckpointManagerOptions(create=False),
        )
        step = manager.latest_step()
        target = manager.restore(step)
        params = target["actor_params"] if algorithm == "sac" else target["params"]
        return params, int(step), checkpoint / str(step)
    path = resolve_checkpoint(checkpoint)
    state = serialization.msgpack_restore(path.read_bytes())
    if algorithm == "sac":
        params = state["actor_state"]["params"]
    else:
        params = state["train_state"]["params"]
    training_steps = int(state.get("env_steps", 0))
    if training_steps == 0:
        match = re.fullmatch(r"step_(\d+)\.msgpack", path.name)
        if match is not None:
            training_steps = int(match.group(1))
    return params, training_steps, path


def load_ppo_actor(checkpoint, policy, obs_shape, layer_size):
    path = Path(checkpoint).expanduser().resolve()
    config_path = path.parent / "config.json"
    config = json.loads(config_path.read_text())
    num_updates = (
        int(config["TOTAL_TIMESTEPS"])
        // int(config["NUM_STEPS"])
        // int(config["NUM_ENVS"])
    )

    def linear_schedule(count):
        updates = count // (
            int(config["NUM_MINIBATCHES"]) * int(config["UPDATE_EPOCHS"])
        )
        return float(config["LR"]) * (1.0 - updates / num_updates)

    manager = CheckpointManager(
        str(path),
        PyTreeCheckpointer(),
        CheckpointManagerOptions(create=False),
    )
    step = manager.latest_step()
    if step is None:
        raise FileNotFoundError(f"No PPO checkpoint under {path}")
    params = policy.init(jax.random.PRNGKey(0), jnp.zeros((1, *obs_shape)))
    template = TrainState.create(
        apply_fn=policy.apply,
        params=params,
        tx=optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(linear_schedule, eps=1e-5),
        ),
    )
    state = manager.restore(step, items=template)
    return state.params, int(step), path / str(step)


def task_events(state):
    return jnp.stack(
        (
            state.achievements[..., Achievement.COLLECT_DIAMOND.value],
            state.player_level >= 1,
            state.monsters_killed[..., 1] >= MONSTERS_KILLED_TO_CLEAR_LEVEL,
            state.player_level >= 2,
        ),
        axis=-1,
    ).astype(bool)


def make_evaluator(
    env, env_params, policy, episodes, max_steps, deterministic, algorithm
):
    reset_many = jax.vmap(env.reset, in_axes=(0, None))
    step_many = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    @jax.jit
    def evaluate(params, world_seed, policy_seed):
        reset_keys = jax.random.split(jax.random.PRNGKey(world_seed), episodes)
        obs, state = reset_many(reset_keys, env_params)
        active = jnp.ones((episodes,), dtype=bool)
        seen = task_events(state)
        lengths = jnp.zeros((episodes,), dtype=jnp.int32)

        def condition(carry):
            return jnp.any(carry[2]) & (carry[6] < max_steps)

        def step(carry):
            obs, state, active, seen, lengths, rng, iteration = carry
            rng, action_rng, env_rng = jax.random.split(rng, 3)
            output = policy.apply(params, obs)
            if algorithm == "pqn":
                action = jnp.argmax(output, axis=-1)
            elif algorithm == "ppo":
                distribution, _ = output
                action = (
                    jnp.argmax(distribution.logits, axis=-1)
                    if deterministic
                    else distribution.sample(seed=action_rng)
                )
            else:
                logits = output
                action = (
                    jnp.argmax(logits, axis=-1)
                    if deterministic
                    else categorical_sample(logits, action_rng)
                )
            next_obs, next_state, _, done, _ = step_many(
                jax.random.split(env_rng, episodes), state, action, env_params
            )
            seen = seen | (active[:, None] & task_events(next_state))
            next_obs, next_state = jax.tree.map(
                lambda new, old: jnp.where(
                    active.reshape((episodes,) + (1,) * (new.ndim - 1)), new, old
                ),
                (next_obs, next_state),
                (obs, state),
            )
            return (
                next_obs,
                next_state,
                active & ~done,
                seen,
                lengths + active.astype(jnp.int32),
                rng,
                iteration + 1,
            )

        result = jax.lax.while_loop(
            condition,
            step,
            (
                obs,
                state,
                active,
                seen,
                lengths,
                jax.random.PRNGKey(policy_seed),
                jnp.int32(0),
            ),
        )
        return result[3], result[4]

    return evaluate


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("sac", "grpo", "ppo", "pqn"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--world_seed", type=int, default=80000000)
    parser.add_argument("--policy_seed", type=int, default=80000001)
    parser.add_argument("--max_episode_steps", type=int, default=100000)
    parser.add_argument("--layer_size", type=int, default=512)
    parser.add_argument("--nearest_offset_radius", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    env = make_craftax_env_from_name("Craftax-Symbolic-v1", False)
    env = maybe_add_cogrow_nearest_offsets(env, args.nearest_offset_radius)
    env_params = env.default_params.replace(max_timesteps=args.max_episode_steps)
    if args.algorithm == "pqn":
        from pqn import QNetwork
        from types import SimpleNamespace
        checkpoint = Path(args.checkpoint).resolve()
        payload = serialization.msgpack_restore(checkpoint.read_bytes())
        config = payload["config"]
        network = QNetwork(action_dim=env.action_space(env_params).n,
            hidden_size=config["HIDDEN_SIZE"], num_layers=config["NUM_LAYERS"],
            norm_type=config["NORM_TYPE"], norm_input=config["NORM_INPUT"])
        policy = SimpleNamespace(apply=lambda variables, obs: network.apply(variables, obs, train=False))
        params = {"params": payload["params"], "batch_stats": payload["batch_stats"]}
        training_steps = payload["steps"]
    elif args.algorithm == "ppo":
        policy = ActorCritic(env.action_space(env_params).n, args.layer_size)
        params, training_steps, checkpoint = load_ppo_actor(
            args.checkpoint,
            policy,
            env.observation_space(env_params).shape,
            args.layer_size,
        )
    else:
        policy = PolicyNetwork(env.action_space(env_params).n, args.layer_size)
        params, training_steps, checkpoint = load_actor(
            args.checkpoint, args.algorithm
        )
    evaluate = make_evaluator(
        env,
        env_params,
        policy,
        args.episodes,
        args.max_episode_steps,
        args.deterministic,
        args.algorithm,
    )
    seen, lengths = jax.device_get(
        evaluate(params, args.world_seed, args.policy_seed)
    )
    counts = np.asarray(seen, dtype=np.int32).sum(axis=0)
    rates = counts.astype(np.float64) * 100.0 / args.episodes
    result = {
        "algorithm": args.algorithm,
        "checkpoint": str(checkpoint),
        "training_env_steps": training_steps,
        "episodes": args.episodes,
        "world_seed": args.world_seed,
        "policy_seed": args.policy_seed,
        "max_episode_steps": args.max_episode_steps,
        "deterministic": args.deterministic,
        "mean_episode_length": float(np.asarray(lengths).mean()),
        "counts": {key: int(value) for key, value in zip(TASKS, counts)},
        "rates_pct": {key: float(value) for key, value in zip(TASKS, rates)},
    }
    result["counts"]["Achievements/unlock_gnomish_ladder"] = result[
        "counts"
    ]["Tasks/unlock_gnomish_ladder"]
    result["rates_pct"]["Achievements/unlock_gnomish_ladder"] = result[
        "rates_pct"
    ]["Tasks/unlock_gnomish_ladder"]
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
