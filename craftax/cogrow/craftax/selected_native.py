"""Checkpointed official native learners for the selected three-seed study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import zlib

from cogrow import ROOT
from .native_experiment import source, make_evaluator as feedforward_evaluator, TASKS
from .native_parameters import PARAMETERS


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def make_evaluator(method, config, episodes=256, max_steps=100_000):
    if method != "ppo_rnn":
        return feedforward_evaluator(method, config, episodes, max_steps)
    import jax
    import jax.numpy as jnp
    from craftax.craftax_env import make_craftax_env_from_name

    learner = source("ppo_rnn")
    env = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
    env_params = env.default_params.replace(max_timesteps=max_steps, always_diamond=False)
    net = learner.ActorCriticRNN(env.action_space(env_params).n, config=config)

    def goals(state):
        return jnp.stack((
            state.inventory.diamond >= 1, state.player_level >= 1,
            (state.player_level == 1) & (state.monsters_killed[:, 1] >= 8),
            state.player_level >= 2), axis=1)

    @jax.jit
    def evaluate(variables, seed):
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(seed), episodes), env_params)
        initial = (obs, state, jnp.zeros(episodes, bool), goals(state),
                   jnp.zeros((episodes, 4), jnp.int32),
                   jax.random.PRNGKey(seed + 1), jnp.int32(0),
                   learner.ScannedRNN.initialize_carry(episodes, config["LAYER_SIZE"]))

        def step(carry):
            obs, state, done, success, lengths, rng, count, hidden = carry
            rng, action_key, env_key = jax.random.split(rng, 3)
            hidden, policy, _ = net.apply(variables, hidden, (obs[None], done[None]))
            action = policy.sample(seed=action_key)[0]
            next_obs, next_state, _, ended, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                jax.random.split(env_key, episodes), state, action, env_params)
            lengths += (~success & ~done[:, None]).astype(jnp.int32)
            success |= goals(next_state) & ~done[:, None]
            return (next_obs, next_state, done | ended | success.all(axis=1), success,
                    lengths, rng, count + 1, hidden)

        result = jax.lax.while_loop(
            lambda c: (c[6] < max_steps) & ~jnp.all(c[2]), step, initial)
        return result[3], result[4]
    return evaluate


def run(args):
    import jax
    import numpy as np
    from flax import serialization

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    recovery_file = output / "recovery.msgpack.z"
    recovery = (serialization.msgpack_restore(zlib.decompress(recovery_file.read_bytes()))
                if recovery_file.exists() else None)
    parent = args.extend_run.resolve() if args.extend_run else None
    prefix = 0
    payload = None
    if args.method == "pqn":
        from .pqn import PARAMETERS as PQN_PARAMETERS
        config = dict(PQN_PARAMETERS, WANDB_MODE="disabled")
    else:
        config = dict(PARAMETERS["ppo"], DEBUG=False, USE_WANDB=False)
    if parent:
        parent_config = json.loads((parent / ("config.json" if args.method == "pqn"
                                             else "run_manifest.json")).read_text())
        config.update(parent_config if args.method == "pqn" else parent_config["config"])
        last = max((parent / "checkpoints").glob("[0-9]*.msgpack"), key=lambda p: int(p.stem))
        payload = serialization.msgpack_restore(last.read_bytes())
        prefix = int(payload["steps"])
        if not (parent / "completed.json").exists() and args.method != "pqn":
            raise ValueError("The parent learner has not completed its training stage")
        if prefix < 799_000_000:
            raise ValueError("Refusing to extend an incomplete 800M prefix")
    remaining = args.total_frames - prefix
    if remaining <= 0:
        raise ValueError("Requested budget must exceed the existing checkpoint")
    config.update(SEED=args.seed, TOTAL_TIMESTEPS=remaining, TOTAL_TIMESTEPS_DECAY=remaining,
                  OUTPUT_DIR=str(output), RETURN_RUNNER_STEP=True, USE_WANDB=False,
                  WANDB_MODE="disabled", DEBUG=False)
    if parent:
        # Continue along the last 20% of a 1B linear schedule, not a full-LR restart.
        config["LR"] *= remaining / args.total_frames
        if args.method == "pqn":
            config["EPS_START"] = config["EPS_FINISH"]
    if args.method == "weak_prior":
        config["WEAK_PRIOR_SPEC"] = str(ROOT / "assets/craftax/weak_prior.json")
    write_json(output / "config.json", config)
    write_json(output / "run_manifest.json", dict(
        algorithm=args.method, config=config, parent_run=str(parent) if parent else None,
        prefix_frames=prefix, target_frames=args.total_frames,
        continuation="policy_only; optimizer/environment/RNG restarted" if parent else "from_scratch",
        learning_rate_schedule="linear tail of extended total budget" if parent else "linear"))

    learner = source("pqn" if args.method == "pqn" else
                     "ppo_rnn" if args.method == "ppo_rnn" else "ppo")
    rng = jax.random.PRNGKey(args.seed)
    if args.method != "pqn":
        rng = jax.random.split(rng, 1)[0]  # Official NUM_REPEATS=1 seed convention.
    if parent:
        rng = jax.random.fold_in(rng, prefix)
    runner, update = learner.make_train(config)(rng)
    if payload:
        fields = dict(params=jax.device_put(payload["params"]))
        if args.method == "pqn":
            fields["batch_stats"] = jax.device_put(payload["batch_stats"])
        runner = (runner[0].replace(**fields), *runner[1:])
    batch = config["NUM_ENVS"] * config["NUM_STEPS"]
    done_updates = 0
    if recovery:
        runner = jax.device_put(serialization.from_state_dict(runner, recovery["runner"]))
        done_updates = int(recovery["updates"])
    total_updates = remaining // batch
    period = max(1, 10_000_000 // batch)
    compiled = {}
    history_path = output / "evaluation_history.jsonl"
    if parent and not history_path.exists():
        history_path.write_text((parent / "evaluation_history.jsonl").read_text())
    measured = set()
    best = {}
    if history_path.exists():
        for line in history_path.read_text().splitlines():
            row = json.loads(line)
            measured.add(int(row["frames"]))
            if row["task"] not in best or row["successes"] > best[row["task"]]["successes"]:
                best[row["task"]] = row
    for task, row in best.items():
        write_json(output / task / "best.json", row)
    evaluator = make_evaluator(args.method, config)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    start = time.monotonic()

    def checkpoint():
        frames = prefix + done_updates * batch
        params = jax.device_get(runner[0].params)
        saved = dict(params=params, steps=frames)
        variables = params
        if args.method == "pqn":
            saved["batch_stats"] = jax.device_get(runner[0].batch_stats)
            variables = dict(params=params, batch_stats=saved["batch_stats"])
        path = checkpoints / f"{frames:012d}.msgpack"
        temp = path.with_suffix(".tmp")
        temp.write_bytes(serialization.msgpack_serialize(serialization.to_state_dict(saved)))
        temp.replace(path)
        state = dict(updates=done_updates,
                     runner=serialization.to_state_dict(jax.device_get(runner)))
        temp = recovery_file.with_suffix(".tmp")
        temp.write_bytes(zlib.compress(serialization.msgpack_serialize(state), level=1))
        temp.replace(recovery_file)
        if frames not in measured:
            success, lengths = jax.device_get(evaluator(variables, 70_000_000))
            with history_path.open("a") as history:
                for i, task in enumerate(TASKS):
                    row = dict(task=task, checkpoint=str(path), frames=frames, seed=70_000_000,
                               episodes=256, successes=int(success[:, i].sum()),
                               success_rate=float(success[:, i].mean()),
                               mean_steps=float(lengths[:, i].mean()))
                    history.write(json.dumps(row) + "\n")
                    if task not in best or row["successes"] > best[task]["successes"]:
                        best[task] = row
                        write_json(output / task / "best.json", row)
            measured.add(frames)
        print(json.dumps(dict(event="selected_native_checkpoint", method=args.method,
                              frames=frames, elapsed_seconds=time.monotonic() - start)), flush=True)

    if not recovery:
        checkpoint()
    while done_updates < total_updates:
        count = min(period - done_updates % period, total_updates - done_updates)
        if count not in compiled:
            def chunk(state, count=count):
                # Discard per-update metrics; optimizer/environment/RNG/GRU remain in the carry.
                return jax.lax.scan(lambda c, _: (update(c, None)[0], None),
                                    state, None, length=count)[0]
            compiled[count] = jax.jit(chunk)
        runner = jax.block_until_ready(compiled[count](runner))
        done_updates += count
        checkpoint()
    write_json(output / "completed.json", dict(
        algorithm=args.method, env_steps=prefix + done_updates * batch,
        prefix_frames=prefix, new_env_steps=done_updates * batch,
        elapsed_seconds=time.monotonic() - start))
    evaluate_final(args.method, args.seed, output, args.final_output, config)


def evaluate_final(method, seed, output, final_output, config):
    import jax
    from flax import serialization

    evaluator = make_evaluator(method, config, episodes=1024)
    selected = {task: json.loads((output / task / "best.json").read_text()) for task in TASKS}
    destination = final_output or output / "final_tests"
    world_seed = 110_000_000 + seed * 10_000
    study = next((p for p in (output, *output.parents)
                  if (p / "run_index.json").exists()), None)
    if study:
        index = json.loads((study / "run_index.json").read_text())
        for row in index:
            if row["method"] != method or row["seed"] != seed:
                continue
            task = row["task"]
            previous_path = Path(row.get("original_final_test", ""))
            if previous_path.is_file():
                previous = json.loads(previous_path.read_text())
                if (previous.get("checkpoint") == selected[task]["checkpoint"]
                        and previous.get("episodes") == 1024
                        and previous.get("world_seed") == world_seed):
                    write_json(destination / task / f"s{seed}.json", previous)
    for path in dict.fromkeys(x["checkpoint"] for x in selected.values()):
        pending = [t for t in TASKS if selected[t]["checkpoint"] == path
                   and not (destination / t / f"s{seed}.json").exists()]
        if not pending:
            continue
        payload = serialization.msgpack_restore(Path(path).read_bytes())
        variables = (dict(params=payload["params"], batch_stats=payload["batch_stats"])
                     if method == "pqn" else payload["params"])
        hits, lengths = jax.device_get(evaluator(variables, world_seed))
        for task in pending:
            i = TASKS.index(task)
            result = dict(method=method, task=task, training_seed=seed, world_seed=world_seed,
                          holdout_index=seed, episodes=1024, successes=int(hits[:, i].sum()),
                          success_rate=float(hits[:, i].mean()), mean_steps=float(lengths[:, i].mean()),
                          checkpoint=path, checkpoint_frames=int(payload["steps"]), max_steps=100_000,
                          worlds=[dict(episode_index=j, success=bool(hits[j, i]),
                                       steps=int(lengths[j, i])) for j in range(1024)])
            write_json(destination / task / f"s{seed}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ppo", "pqn", "weak_prior", "ppo_rnn"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extend-run", type=Path)
    parser.add_argument("--final-output", type=Path)
    parser.add_argument("--total-frames", type=int, default=1_000_000_000)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
