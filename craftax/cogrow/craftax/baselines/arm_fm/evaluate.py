#!/usr/bin/env python3
"""Evaluate an ARM-FM checkpoint on independent fresh Full Craftax worlds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from cogrow.craftax.baselines.arm_fm.arm_model import ArmFmActorCritic
from cogrow.craftax.baselines.arm_fm.embedding import state_embedding_matrix
from cogrow.craftax.baselines.arm_fm.machine import load_machine, machine_skills
from cogrow.craftax.baselines.arm_fm.runtime import phase_train_module


def run(args: argparse.Namespace) -> dict[str, object]:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    machine_path = Path(args.machine).resolve()
    machine = load_machine(machine_path, expected_task=args.task or None)
    payload = serialization.msgpack_restore(Path(args.checkpoint).read_bytes())
    phase_train = phase_train_module()
    skills = machine_skills(machine)
    environment = make_craftax_env_from_name(str(config["env_id"]), auto_reset=False)
    environment_params = environment.default_params.replace(
        max_timesteps=int(config["max_episode_steps"]),
        always_diamond=bool(config["always_diamond"]),
    )
    model_config = payload["model_config"]
    observe = phase_train.make_observer(
        environment,
        radius=int(model_config["nearest_offset_radius"]),
        block_names=str(model_config["nearest_offset_blocks"]).split(","),
        entity_names=str(model_config["nearest_offset_entities"]).split(","),
    )
    _targets, advance_satisfied, _reward, goal_complete = phase_train.make_skill_runtime(
        skills,
        radius=int(model_config["nearest_offset_radius"]),
        dense_reward_scale=float(config["dense_reward_scale"]),
        health_penalty_scale=float(config["health_penalty_scale"]),
    )
    network = ArmFmActorCritic(
        action_dim=int(model_config["action_dim"]),
        skill_count=len(skills),
        state_embeddings=state_embedding_matrix(machine),
        layer_width=int(model_config["layer_width"]),
    )
    evaluator = phase_train.make_evaluator(
        environment=environment,
        environment_params=environment_params,
        network=network,
        observe=observe,
        advance_satisfied=advance_satisfied,
        goal_complete=goal_complete,
        max_steps=int(config["max_episode_steps"]),
        deterministic=bool(config["deterministic_evaluation"]),
    )
    reset = jax.vmap(environment.reset, in_axes=(0, None))
    if args.seed_list:
        evaluation_seeds = json.loads(Path(args.seed_list).read_text(encoding="utf-8"))["seeds"]
        reset_keys = jax.vmap(jax.random.PRNGKey)(
            jnp.asarray(evaluation_seeds, dtype=jnp.int32)
        )
    else:
        reset_keys = jax.random.split(
            jax.random.PRNGKey(int(args.seed)), int(args.episodes)
        )
        evaluation_seeds = []
    _observation, initial_states = reset(reset_keys, environment_params)
    success, furthest, steps, entry_satisfied = evaluator(
        payload["params"],
        jax.random.PRNGKey(int(args.seed) + 1),
        initial_states,
        jnp.zeros((len(reset_keys),), dtype=jnp.int32),
        jnp.asarray(len(skills) - 1, dtype=jnp.int32),
    )
    success = np.asarray(jax.device_get(success), dtype=bool)
    furthest = np.asarray(jax.device_get(furthest), dtype=np.int32)
    steps = np.asarray(jax.device_get(steps), dtype=np.int32)
    entry_satisfied = np.asarray(jax.device_get(entry_satisfied), dtype=bool)
    action_required = np.logical_not(entry_satisfied)
    trials = int(action_required.sum())
    successes = int(success[action_required].sum())
    result = {
        "format": "arm_fm_craftax_evaluation",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "machine": str(machine_path),
        "task": machine["task"],
        "episodes": int(len(reset_keys)),
        "seed": int(args.seed),
        "seed_list": str(Path(args.seed_list).resolve()) if args.seed_list else "",
        "entry_satisfied": int(entry_satisfied.sum()),
        "action_required_successes": successes,
        "action_required_trials": trials,
        "action_required_success_rate": successes / trials if trials else 1.0,
        "mean_steps": float(steps.mean()),
        "completion_rates": {
            str(state["id"]): float((furthest > index).mean())
            for index, state in enumerate(machine["states"])
        },
    }
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
    print(encoded, flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", default="")
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=60000000)
    parser.add_argument("--seed-list", default="")
    parser.add_argument("--output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
