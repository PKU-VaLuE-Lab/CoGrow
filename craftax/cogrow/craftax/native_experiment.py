"""Released native learners with fresh-root checkpoint selection for all four goals."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from cogrow import ROOT
from .native_parameters import PARAMETERS
from .run import TASKS, native_command


def source(method):
    directory = ROOT / "third_party/craftax_baselines"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("native_" + method, directory / f"{method}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def train(method, seed, output):
    import jax
    from flax import serialization

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    def save(steps, params):
        payload = dict(params=jax.device_get(params), steps=int(steps))
        (checkpoints / f"{int(steps):012d}.msgpack").write_bytes(
            serialization.msgpack_serialize(serialization.to_state_dict(payload)))
        print(json.dumps(dict(event="inference_checkpoint", frames=int(steps))), flush=True)

    if method == "pqn":
        from .pqn import run
        run(seed, output)
    elif method in ("ppo", "weak_prior"):
        learner = source("ppo")
        config = dict(PARAMETERS["ppo"], SEED=seed, OUTPUT_DIR=str(output), USE_WANDB=False,
                      SAVE_POLICY=False, WANDB_PROJECT=None, WANDB_ENTITY=None, RUN_NAME=None)
        if method == "weak_prior":
            config["WEAK_PRIOR_SPEC"] = str(ROOT / "assets/craftax/weak_prior.json")
        learner.run_ppo(SimpleNamespace(**{k.lower(): v for k, v in config.items()}),
                        checkpoint_writer=save)
    else:
        learner = source(method)
        state_key = "actor_state" if method == "sac" else "train_state"
        learner.PeriodicCheckpointWriter = lambda *args: SimpleNamespace(
            save=lambda steps, bundle: save(steps, bundle[state_key].params))
        learner.save_policy = lambda directory, result, config: save(
            result["env_steps"], result[state_key].params)
        command = native_command(method, seed, output)
        learner.main([*command[2:], "--checkpoint_interval_steps", "9961472"])


def make_evaluator(method, config, episodes=256, max_steps=100_000):
    import jax
    import jax.numpy as jnp
    from craftax.craftax_env import make_craftax_env_from_name

    environment = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
    env_params = environment.default_params.replace(max_timesteps=max_steps, always_diamond=False)
    action_dim = environment.action_space(env_params).n
    if method == "pqn":
        learner = source("pqn")
        network = learner.QNetwork(action_dim, config["HIDDEN_SIZE"], config["NUM_LAYERS"],
                                   config["NORM_TYPE"], config["NORM_INPUT"])
        def act(variables, observations, rng):
            return jnp.argmax(network.apply(variables, observations, train=False), axis=-1)
    elif method in ("ppo", "weak_prior"):
        learner = source("ppo")
        network = learner.ActorCritic(action_dim, config["LAYER_SIZE"])
        def act(variables, observations, rng):
            return network.apply(variables, observations)[0].sample(seed=rng)
    else:
        learner = source(method)
        network = learner.PolicyNetwork(action_dim, config["LAYER_SIZE"])
        def act(variables, observations, rng):
            return jax.random.categorical(rng, network.apply(variables, observations), axis=-1)

    def goals(state):
        kills = jnp.take_along_axis(state.monsters_killed, state.player_level[:, None], axis=1)[:, 0]
        return jnp.stack((state.inventory.diamond >= 1, state.player_level >= 1,
                         (state.player_level == 1) & (kills >= 8), state.player_level >= 2), axis=1)

    @jax.jit
    def evaluate(variables, seed):
        observations, states = jax.vmap(environment.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(seed), episodes), env_params)
        initial = (observations, states, jnp.zeros(episodes, dtype=bool), goals(states),
                   jnp.zeros((episodes, 4), dtype=jnp.int32), jax.random.PRNGKey(seed + 1), 0)
        def condition(carry):
            return (carry[-1] < max_steps) & ~jnp.all(carry[2])
        def step(carry):
            obs, state, done, success, lengths, rng, count = carry
            rng, action_key, env_key = jax.random.split(rng, 3)
            action = act(variables, obs, action_key)
            next_obs, next_state, _, ended, _ = jax.vmap(environment.step, in_axes=(0, 0, 0, None))(
                jax.random.split(env_key, episodes), state, action, env_params)
            lengths += (~success & ~done[:, None]).astype(jnp.int32)
            success |= goals(next_state) & ~done[:, None]
            return next_obs, next_state, done | ended | success.all(axis=1), success, lengths, rng, count + 1
        result = jax.lax.while_loop(condition, step, initial)
        return result[3], result[4]
    return evaluate


def evaluate_checkpoints(method, seed, output):
    import jax
    import numpy as np
    from flax import serialization

    config = (json.loads((output / "config.json").read_text()) if method == "pqn"
              else json.loads((output / "run_manifest.json").read_text())["config"])
    evaluate = make_evaluator(method, config)
    files = sorted((output / "checkpoints").glob("*.msgpack"))
    best = {}
    def load(path):
        payload = serialization.msgpack_restore(path.read_bytes())
        return (dict(params=payload["params"], batch_stats=payload["batch_stats"])
                if method == "pqn" else payload["params"])
    def rows(path, world_seed):
        success, lengths = jax.device_get(evaluate(load(path), world_seed))
        return {task: dict(checkpoint=str(path), frames=int(path.stem), seed=world_seed,
                    episodes=256, successes=int(success[:, index].sum()),
                    success_rate=float(success[:, index].mean()), mean_steps=float(lengths[:, index].mean()))
                for index, task in enumerate(TASKS)}
    with (output / "evaluation_history.jsonl").open("w") as history:
        for path in files:
            measured = rows(path, 70_000_000)
            for task, row in measured.items():
                history.write(json.dumps(dict(task=task, **row)) + "\n")
                if task not in best or row["successes"] > best[task]["successes"]:
                    best[task] = row
                    directory = output / task
                    directory.mkdir(exist_ok=True)
                    (directory / "best.json").write_text(json.dumps(row, indent=2) + "\n")
            history.flush()
            print(json.dumps(dict(event="fresh_root_evaluation", frames=int(path.stem),
                                  successes={task: row["successes"] for task, row in measured.items()})), flush=True)
    test_seed = 80_000_000 + seed * 10_000
    for checkpoint in dict.fromkeys(row["checkpoint"] for row in best.values()):
        measured = rows(Path(checkpoint), test_seed)
        for task in TASKS:
            if best[task]["checkpoint"] == checkpoint:
                row = dict(measured[task], selected_frames=best[task]["frames"],
                           development_success_rate=best[task]["success_rate"])
                (output / task / "test.json").write_text(json.dumps(row, indent=2) + "\n")
                print(json.dumps(dict(event="independent_test", task=task, **row)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo", "pqn", "sac", "grpo", "weak_prior"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("all", "train", "evaluate"), default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase == "all":
        for phase in ("train", "evaluate"):
            subprocess.run([sys.executable, "-u", "-m", "cogrow.craftax.native_experiment",
                "--method", args.method, "--seed", str(args.seed), "--output", str(output),
                "--phase", phase], check=True)
    elif args.phase == "train":
        train(args.method, args.seed, output)
    else:
        evaluate_checkpoints(args.method, args.seed, output)


if __name__ == "__main__":
    main()
