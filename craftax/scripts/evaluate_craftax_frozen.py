"""Evaluate one already-selected Craftax checkpoint and retain paired world results."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from cogrow.craftax.adaptive import make_tree_evaluator
from cogrow.craftax.baselines.arm_fm.arm_model import ArmFmActorCritic
from cogrow.craftax.baselines.arm_fm.embedding import state_embedding_matrix
from cogrow.craftax.baselines.arm_fm.machine import load_machine, machine_skills
from cogrow.craftax.model import PhaseActorCritic
from cogrow.craftax.native_experiment import make_evaluator as make_native_evaluator
from cogrow.craftax.run import METHODS, TASKS
from cogrow.craftax.train import make_evaluator, make_observer, make_skill_runtime
from cogrow.craftax.tree import compile_tree_runtime, make_initial_curriculum

NATIVE = {"ppo", "pqn", "sac", "grpo", "weak_prior"}


def evaluate_native(args):
    document = json.loads(args.config.read_text())
    config = document if args.method == "pqn" else document["config"]
    payload = serialization.msgpack_restore(args.checkpoint.read_bytes())
    variables = (dict(params=payload["params"], batch_stats=payload["batch_stats"])
                 if args.method == "pqn" else payload["params"])
    evaluator = make_native_evaluator(args.method, config, episodes=args.episodes,
                                      max_steps=100_000)
    success, steps = jax.device_get(evaluator(variables, args.world_seed))
    index = TASKS.index(args.task)
    return success[:, index], steps[:, index], dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_frames=int(payload["steps"]),
        config=str(args.config.resolve()), training_seed=int(config["SEED"]),
        max_steps=100_000,
    )


def evaluate_manifest(args):
    manifest = json.loads(args.best_manifest.read_text())
    config = json.loads(Path(manifest["config"]).read_text())
    checkpoint = Path(manifest["latest_checkpoint"])
    payload = serialization.msgpack_restore(checkpoint.read_bytes())
    model = payload["model_config"]
    environment = make_craftax_env_from_name(config["env_id"], auto_reset=False)
    params = environment.default_params.replace(
        max_timesteps=config["max_episode_steps"], always_diamond=config["always_diamond"])
    observe = make_observer(
        environment, radius=model["nearest_offset_radius"],
        block_names=model["nearest_offset_blocks"].split(","),
        entity_names=model["nearest_offset_entities"].split(","))
    details = dict(
        checkpoint=str(checkpoint.resolve()),
        checkpoint_frames=int(payload["metadata"]["total_frames"]),
        best_manifest=str(args.best_manifest.resolve()), config=manifest["config"],
        training_seed=int(config["seed"]), max_steps=int(config["max_episode_steps"]),
    )
    if args.method == "arm_fm":
        machine = load_machine(args.machine, expected_task=args.task)
        skills = machine_skills(machine)
        _, advance, _, goal_complete = make_skill_runtime(
            skills, radius=model["nearest_offset_radius"],
            dense_reward_scale=config["dense_reward_scale"],
            health_penalty_scale=config["health_penalty_scale"])
        network = ArmFmActorCritic(
            action_dim=model["action_dim"], skill_count=len(skills),
            state_embeddings=state_embedding_matrix(machine), layer_width=model["layer_width"])
        evaluator = make_evaluator(
            environment=environment, environment_params=params, network=network,
            observe=observe, advance_satisfied=advance, goal_complete=goal_complete,
            max_steps=config["max_episode_steps"], deterministic=config["deterministic_evaluation"])
        details.update(machine=str(args.machine.resolve()),
                       final_goal_condition=skills[-1]["success_condition"])
    else:
        curriculum = manifest.get("curriculum")
        if curriculum is None:
            curriculum = make_initial_curriculum(
                json.loads(Path(manifest["skills"]).read_text())["skills"])
        runtime = compile_tree_runtime(
            curriculum, radius=config["nearest_offset_radius"],
            dense_reward_scale=config["dense_reward_scale"],
            health_penalty_scale=config["health_penalty_scale"],
            reward_clip=config.get("reward_clip", 1.0),
            kill_progress_scale=float(config.get("kill_progress_scale", 1.0)))
        network = PhaseActorCritic(
            action_dim=model["action_dim"], skill_count=model["skill_count"],
            layer_width=model["layer_width"], architecture=model["architecture"])
        evaluator = make_tree_evaluator(
            environment=environment, environment_params=params, network=network,
            observe=observe, runtime=runtime, max_steps=config["max_episode_steps"],
            deterministic=config["deterministic_evaluation"])
        details["final_goal_condition"] = curriculum["final_goal_condition"]
    _, states = jax.vmap(environment.reset, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(args.world_seed), args.episodes), params)
    action_key = jax.random.PRNGKey(args.world_seed + 1)
    if args.method == "arm_fm":
        success, _, steps, _ = evaluator(
            payload["params"], action_key, states,
            jnp.zeros(args.episodes, dtype=jnp.int32), jnp.asarray(len(skills) - 1))
    else:
        result = evaluator(
            payload["params"], action_key, states, runtime.root_skill(states),
            runtime.target(curriculum, curriculum["stage_node_ids"][-1]))
        success, steps = result.success, result.steps
    success, steps = jax.device_get((success, steps))
    return success, steps, details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--best-manifest", type=Path,
                          help="Selected phase/ARM best manifest, including its matching tree.")
    selected.add_argument("--checkpoint", type=Path, help="Already-selected native checkpoint.")
    parser.add_argument("--config", type=Path,
                        help="Native only: PQN config.json; other native methods run_manifest.json.")
    parser.add_argument("--machine", type=Path, help="ARM-FM's frozen reward-machine JSON.")
    parser.add_argument("--world-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--holdout-index", type=int, help="Optional label; never determines a seed.")
    parser.add_argument("--output", type=Path, required=True, help="New result file; never overwritten.")
    args = parser.parse_args(argv)
    if args.method in NATIVE:
        if args.checkpoint is None or args.config is None:
            parser.error("native methods require --checkpoint and --config")
        success, steps, details = evaluate_native(args)
    else:
        if args.best_manifest is None:
            parser.error("phase and ARM methods require --best-manifest")
        if args.method == "arm_fm" and args.machine is None:
            parser.error("ARM-FM requires --machine")
        success, steps, details = evaluate_manifest(args)
    success = np.asarray(success, dtype=bool)
    steps = np.asarray(steps, dtype=np.int32)
    result = dict(
        method=args.method, task=args.task, world_seed=args.world_seed,
        holdout_index=args.holdout_index, **details,
        episodes=args.episodes, successes=int(success.sum()),
        success_rate=float(success.mean()), mean_steps=float(steps.mean()),
        worlds=[dict(episode_index=index, success=bool(hit), steps=int(length))
                for index, (hit, length) in enumerate(zip(success, steps, strict=True))],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "worlds"}), flush=True)
    return result


if __name__ == "__main__":
    main()
