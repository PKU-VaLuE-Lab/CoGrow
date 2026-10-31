"""Differential recovery check using real Craftax and one compiled PPO update."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np

from beat.craftax.adaptive import _make_optimizer
from beat.craftax.model import PhaseActorCritic, initial_memory
from beat.craftax.online import read_recovery, restore_recovery, save_recovery
from beat.craftax.train import RunnerState, initial_visited, make_observer, make_train_step
from beat.craftax.tree import compile_tree_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = read_recovery(args.snapshot)
    meta = json.loads(payload["metadata"])
    config = dict(meta["config_values"])
    # This is a validation branch, not additional study training. Use a nonzero
    # learning rate even when the supplied tiny smoke run reached its budget.
    config["total_frames"] = 1024
    batch = config["num_envs"]*config["rollout_steps"]
    env = make_craftax_env_from_name(config["env_id"], auto_reset=False)
    ep = env.default_params.replace(max_timesteps=config["max_episode_steps"],
                                    always_diamond=config["always_diamond"])
    observe = make_observer(env, radius=config["nearest_offset_radius"],
                            block_names=config["nearest_offset_blocks"],
                            entity_names=config["nearest_offset_entities"])
    runtime = compile_tree_runtime(meta["curriculum"], radius=config["nearest_offset_radius"],
        dense_reward_scale=config["dense_reward_scale"], health_penalty_scale=config["health_penalty_scale"],
        reward_clip=None, kill_progress_scale=config.get("kill_progress_scale", 1.0))
    network = PhaseActorCritic(env.action_space(ep).n, len(runtime.skills),
                               config["layer_width"], config["model_architecture"])
    state = TrainState.create(apply_fn=network.apply, params=payload["state"]["train_state"]["params"],
                               tx=_make_optimizer(config, remaining_frames=1024, batch_size=batch))
    _, worlds = jax.vmap(env.reset, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(0), config["num_envs"]), ep)
    runner = RunnerState(worlds, jax.vmap(observe)(worlds), runtime.root_skill(worlds), worlds,
        jnp.zeros(config["num_envs"], dtype=bool), jax.random.PRNGKey(0),
        initial_memory(network, config["num_envs"]), initial_visited(worlds, False))
    state, runner, window = restore_recovery(payload, state, runner)
    train = make_train_step(environment=env, environment_params=ep, network=network,
        observe=observe, advance_satisfied=runtime.advance, skill_reward=runtime.skill_runtime.reward,
        goal_complete=runtime.goal_complete, config=config,
        tree_routing=(runtime.root_skill, runtime.target_entry_skill, runtime.crossed_target_entry))
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / "roundtrip.msgpack"
    save_recovery(snapshot, state, runner, window, meta)
    saved = read_recovery(snapshot)
    copied_state, copied_runner, _ = restore_recovery(saved, state, runner)
    target = runtime.target(meta["curriculum"], meta["focus_node_ids"][0])
    inputs = (target, jnp.asarray(config["frontier_reset_probability"]), jnp.asarray(meta["total_frames"]))
    uninterrupted = train(state, runner, *inputs)
    restored = train(copied_state, copied_runner, *inputs)
    count = 0
    for left, right in zip(jax.tree.leaves(uninterrupted), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(jax.device_get(left), jax.device_get(right))
        count += 1
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(state.params),
                                                      jax.tree.leaves(uninterrupted[0].params), strict=True))
    result = dict(status="passed", compared_leaves=count, bitwise_identical=True,
                  nonzero_parameter_update=True, frames_per_branch=batch,
                  source=str(args.snapshot), note="Real Craftax, same saved initial state and compiled PPO update.")
    (args.output / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
