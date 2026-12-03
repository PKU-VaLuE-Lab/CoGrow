"""Run the released SCALAR PPO recipe with matched fresh-root evaluation."""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zlib

from prepare_scalar_runtime import prepare, make_task_module, ROOT


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def archive_file(source, destination):
    """Bound outstanding NFS writes instead of flooding its RPC queue."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".archive.tmp")
    with source.open("rb") as reader, temp.open("wb") as writer:
        while chunk := reader.read(1024 * 1024):
            writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
    temp.replace(destination)


def restore_runner(initial_runner, state):
    """Restore dynamic carry keys while preserving nested environment types."""
    import jax
    from flax import serialization

    extra_template = dict(state["3"])
    extra_template.update(initial_runner[3])
    template = (*initial_runner[:3], extra_template, *initial_runner[4:])
    return jax.device_put(serialization.from_state_dict(template, state))


def evaluator(config, task, episodes, max_steps=100_000):
    import jax
    import jax.numpy as jnp
    from craftax.craftax_env import make_craftax_flow_env_from_name
    from flowrl.cogrow_training import make_train

    spec = importlib.util.spec_from_file_location("scalar_reward", config["MODULE_PATH"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = make_craftax_flow_env_from_name("Craftax-Symbolic-v1", False, vars(module))
    env_params = env.default_params.replace(max_timesteps=max_steps, always_diamond=False)
    network = make_train(dict(config), return_test_network=True)
    skill_map = jnp.asarray(env.task_to_skill_index)

    def goal(states):
        if task == "collect_diamond":
            return states.inventory.diamond >= 1
        if task == "enter_dungeon":
            return states.player_level >= 1
        if task == "unlock_gnomish_ladder":
            return (states.player_level == 1) & (states.monsters_killed[:, 1] >= 8)
        return states.player_level >= 2

    @jax.jit
    def evaluate(params, seed):
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(seed), episodes), env_params)
        initial = (obs, state, jnp.zeros(episodes, bool), goal(state),
                   jnp.zeros(episodes, jnp.int32), jax.random.PRNGKey(seed+1), jnp.int32(0))

        def step(carry):
            obs, state, done, success, lengths, rng, count = carry
            rng, action_key, env_key = jax.random.split(rng, 3)
            skill = skill_map[jnp.minimum(state.player_state, len(skill_map)-1)]
            policy, _ = network.apply(params, obs, skill)
            action = policy.sample(seed=action_key)
            next_obs, next_state, _, ended, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                jax.random.split(env_key, episodes), state, action, env_params)
            lengths += (~done & ~success).astype(jnp.int32)
            success |= goal(next_state) & ~done
            return next_obs, next_state, done | ended | success, success, lengths, rng, count+1

        result = jax.lax.while_loop(lambda c: (c[6] < max_steps) & ~jnp.all(c[2]), step, initial)
        return result[3], result[4]
    return evaluate


def run(args):
    runtime = args.runtime_dir.resolve() if getattr(args, "runtime_dir", None) else prepare()
    sys.path[:0] = [str(runtime / "Craftax"), str(runtime)]
    import jax
    import numpy as np
    from flax import serialization
    from flowrl.cogrow_training import make_train

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    module = output / "inputs/reward_module.py"
    if getattr(args, "reward_module", None):
        source = args.reward_module.resolve()
        module.parent.mkdir(parents=True, exist_ok=True)
        for original, destination in ((source, module), (source.with_suffix('.json'), module.with_suffix('.json'))):
            if destination.exists() and destination.read_bytes() != original.read_bytes():
                raise ValueError(f"Refusing to replace a run's frozen reward module: {destination}")
            if not destination.exists():
                shutil.copy2(original, destination)
    else:
        module = make_task_module(args.task, module)
    config = dict(
        ENV_NAME="Craftax-Symbolic-v1", NUM_ENVS=1024, NUM_STEPS=64,
        TOTAL_TIMESTEPS=args.total_frames, LR=2e-4, UPDATE_EPOCHS=4, NUM_MINIBATCHES=8,
        GAMMA=.99, GAE_LAMBDA=.8, CLIP_EPS=.2, ENT_COEF=.01, VF_COEF=.5, MAX_GRAD_NORM=1.,
        ANNEAL_LR=True, LAYER_SIZE=512, USE_OPTIMISTIC_RESETS=True, OPTIMISTIC_RESET_RATIO=16,
        NETWORK_TYPE="moe_shared", NUM_SHARED_LAYERS=1, LATEST_RESET_PROB=.9,
        PROGRESSIVE_RESET_CURRICULUM=True, PROGRESSIVE_RESET_THRESHOLD=.3,
        SUCCESS_RATE_EMA_ALPHA=.10, PER_SKILL_BALANCE=True, PER_SKILL_BALANCE_THRESHOLD=64,
        PER_SKILL_BALANCE_CAP=4., USE_GLOBAL_VALUE=False, GAE_USE_EPISODE_DONE=True,
        INTRINSICS_REWARD=False, DEBUG=False, USE_WANDB=False, SUCCESS_STATE_RATE=1.01,
        RETURN_RUNNER_STEP=True, SEED=args.seed, MODULE_PATH=str(module), NUM_REPEATS=1)
    if args.smoke:
        config.update(NUM_ENVS=4, NUM_STEPS=2, TOTAL_TIMESTEPS=16, LAYER_SIZE=8,
                      NUM_MINIBATCHES=2, UPDATE_EPOCHS=1, OPTIMISTIC_RESET_RATIO=2)
    execution_limit = int(config["TOTAL_TIMESTEPS"])
    if getattr(args, "stop_after_frames", None) is not None:
        if not 0 < args.stop_after_frames <= args.total_frames:
            raise ValueError("stop_after_frames must be positive and <= total_frames")
        execution_limit = min(execution_limit, args.stop_after_frames)
        config["STOP_AFTER_FRAMES"] = execution_limit
    import ast
    config["SUCCESS_STATE_INDEX"] = sum(
        isinstance(n, ast.FunctionDef) and n.name.endswith("_is_done")
        for n in ast.parse(module.read_text()).body)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed; use a new output directory instead of altering a recovery schedule")
    write_json(config_path, config)
    write_json(output / "method.json", dict(
        method="SCALAR (released recipe)", online_llm_refinement=False,
        recipe="scripts/ablations/network_ablations/run_craftax_enter_gnomish_shared1.sh",
        paper="https://arxiv.org/html/2603.09036v1#A4.SS2",
        recipe_override="frontier reset probability 0.9, matching paper Sections D.2/D.4",
        source=json.loads((runtime / "COGROW_READY_V1.json").read_text()),
        runtime=str(runtime), schedule_frames=int(config["TOTAL_TIMESTEPS"]),
        execution_limit=execution_limit,
        skill_module_source=json.loads(module.with_suffix(".json").read_text())))
    rng = jax.random.split(jax.random.PRNGKey(args.seed), 1)[0]
    runner, update = make_train(config)(rng)
    # Frequent full-runner snapshots stay on a local filesystem when requested.
    # The canonical snapshot is retained and refreshed on successful completion.
    recovery_file = output / "recovery.msgpack.z"
    canonical_recovery = recovery_file
    if args.recovery_dir is not None:
        args.recovery_dir.mkdir(parents=True, exist_ok=True)
        recovery_file = args.recovery_dir / "recovery.msgpack.z"
        if not recovery_file.exists() and canonical_recovery.exists():
            temp = recovery_file.with_suffix(".tmp")
            shutil.copyfile(canonical_recovery, temp)
            temp.replace(recovery_file)
    completed = 0
    if recovery_file.exists():
        recovery = serialization.msgpack_restore(zlib.decompress(recovery_file.read_bytes()))
        runner = restore_runner(runner, recovery["runner"])
        completed = int(recovery["updates"])
    batch = config["NUM_ENVS"] * config["NUM_STEPS"]
    total_updates = execution_limit // batch
    if total_updates < 1:
        raise ValueError("Execution limit must allow at least one rollout batch")
    if completed > total_updates:
        raise ValueError("Recovery state already exceeds this execution limit")
    period = max(1, 10_000_000 // batch)
    history_file = output / "manifest.json"
    previous = json.loads(history_file.read_text()) if history_file.exists() else {}
    history = previous.get("root_goal_history", [])
    best_file = output / "best_manifest.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else None
    evaluate = evaluator(config, args.task, 4 if args.smoke else 256,
                         max_steps=16 if args.smoke else 100_000)
    started = time.monotonic()
    checkpoint_dir = (args.recovery_dir or output) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        nonlocal best
        frames = completed * batch
        params = jax.device_get(runner[0].params)
        path = checkpoint_dir / f"{frames:012d}.msgpack"
        temp = path.with_suffix(".tmp")
        temp.write_bytes(serialization.msgpack_serialize(dict(params=params, steps=frames)))
        temp.replace(path)
        success, lengths = jax.device_get(evaluate(params, 70_000_000))
        row = dict(total_frames=frames, episodes=len(success), successes=int(success.sum()),
                   success_rate=float(success.mean()), mean_steps=float(lengths.mean()))
        if not history or history[-1]["total_frames"] != frames:
            history.append(row)
        manifest = dict(method="scalar", task=args.task, seed=args.seed, total_frames=frames,
                        config=str(output / "config.json"), latest_checkpoint=str(path),
                        root_goal_history=history, elapsed_seconds=time.monotonic()-started,
                        status="complete" if completed == total_updates else "running")
        extra = runner[3]
        manifest["training_diagnostics"] = {
            key: np.asarray(jax.device_get(extra[key])).tolist()
            for key in ("progressive_reset_state", "per_skill_success_rate_ema") if key in extra}
        if best is None or row["success_rate"] > best["selection_success_rate"]:
            best = dict(manifest, selection_success_rate=row["success_rate"])
            write_json(best_file, best)
        state = dict(updates=completed, runner=serialization.to_state_dict(jax.device_get(runner)))
        temp = recovery_file.with_suffix(".tmp")
        with temp.open("wb") as handle:
            handle.write(zlib.compress(serialization.msgpack_serialize(state), level=1))
            handle.flush()
            if args.recovery_dir is not None:
                os.fsync(handle.fileno())
        temp.replace(recovery_file)
        if args.recovery_dir is not None:
            write_json(output / "recovery_location.json", dict(
                local_path=str(recovery_file), canonical_path=str(canonical_recovery),
                local_checkpoint_directory=str(checkpoint_dir),
                total_frames=frames, updated_at=time.time(),
                policy="local checkpoints; archive selected/final policies and full state at completion"))
        write_json(history_file, manifest)
        if getattr(args, "checkpoint_retention", "all") == "selected":
            keep = {path.resolve(), Path(best["latest_checkpoint"]).resolve()}
            for old in checkpoint_dir.glob("*.msgpack"):
                if old.stem.isdigit() and old.resolve() not in keep:
                    old.unlink()
        print(json.dumps(dict(event="scalar_checkpoint", task=args.task, **row)), flush=True)

    if completed == 0:
        checkpoint()
        # Upstream initializes EMA/curriculum carry fields during its first update.
        runner = jax.block_until_ready(jax.jit(lambda r: update(r, None)[0])(runner))
        completed = 1
        if completed == total_updates:
            checkpoint()
    elif not history or history[-1]["total_frames"] < completed * batch:
        # A maintenance stop can land after the snapshot write but before the
        # history rename. Re-evaluate that same state without repeating training.
        checkpoint()
    chunks = {}
    while completed < total_updates:
        count = min(period-completed % period, total_updates-completed)
        if count not in chunks:
            chunks[count] = jax.jit(lambda r, count=count:
                jax.lax.scan(lambda c, _: (update(c, None)[0], None), r, None, length=count)[0])
        runner = jax.block_until_ready(chunks[count](runner))
        completed += count
        checkpoint()
    if args.smoke:
        print(f"SCALAR training and fresh-root evaluation smoke passed: {completed} updates", flush=True)
        return
    final = evaluator(config, args.task, 1024)
    selected = serialization.msgpack_restore(Path(best["latest_checkpoint"]).read_bytes())
    world_seed = 110_000_000 + args.seed * 10_000
    success, lengths = jax.device_get(final(selected["params"], world_seed))
    if recovery_file != canonical_recovery:
        # Keep dense intermediate checkpoints locally. Export all information
        # needed for final evaluation and exact continuation to the shared run.
        lock_path = ROOT / "runs" / f"selected_archive_{os.getuid()}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as archive_lock:
            fcntl.flock(archive_lock, fcntl.LOCK_EX)
            manifest = json.loads(history_file.read_text())
            for checkpoint in dict.fromkeys([
                    best["latest_checkpoint"], manifest["latest_checkpoint"]]):
                source = Path(checkpoint)
                if source.parent == checkpoint_dir:
                    destination = output / "checkpoints" / source.name
                    archive_file(source, destination)
                    if best["latest_checkpoint"] == checkpoint:
                        best["latest_checkpoint"] = str(destination)
                    if manifest["latest_checkpoint"] == checkpoint:
                        manifest["latest_checkpoint"] = str(destination)
            archive_file(recovery_file, canonical_recovery)
            write_json(best_file, best)
            write_json(history_file, manifest)
            write_json(output / "recovery_location.json", dict(
                local_path=str(recovery_file), canonical_path=str(canonical_recovery),
                local_checkpoint_directory=str(checkpoint_dir),
                total_frames=completed * batch, updated_at=time.time(),
                archived=True, policy="selected/final policies and full state archived; intermediates retained locally"))
    result = dict(method="scalar", task=args.task, training_seed=args.seed,
                  world_seed=world_seed, holdout_index=args.seed, episodes=1024,
                  successes=int(success.sum()), success_rate=float(success.mean()),
                  mean_steps=float(lengths.mean()), max_steps=100_000,
                  checkpoint=best["latest_checkpoint"], checkpoint_frames=int(selected["steps"]),
                  worlds=[dict(episode_index=i, success=bool(hit), steps=int(n))
                          for i, (hit, n) in enumerate(zip(success, lengths))])
    destination = args.final_output or output / "test.json"
    write_json(destination, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=(
        "collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-frames", type=int, default=1_000_000_000)
    parser.add_argument("--final-output", type=Path)
    parser.add_argument("--recovery-dir", type=Path,
                        help="Durable local directory for snapshots and intermediate policies")
    parser.add_argument("--runtime-dir", type=Path, help="Frozen, prepared SCALAR runtime")
    parser.add_argument("--reward-module", type=Path, help="Frozen module with an adjacent provenance JSON")
    parser.add_argument("--stop-after-frames", type=int,
                        help="Execution cap; total-frames still determines the original LR schedule")
    parser.add_argument("--checkpoint-retention", choices=("all", "selected"), default="all",
                        help="selected retains the best and latest policy plus full recovery state")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
