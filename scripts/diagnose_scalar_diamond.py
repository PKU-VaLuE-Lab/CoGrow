"""Measure where existing SCALAR Diamond policies stall, without selecting on test scores."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from prepare_scalar_runtime import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=256)
    args = parser.parse_args()
    runtime = prepare()
    sys.path[:0] = [str(runtime / 'Craftax'), str(runtime)]
    from craftax.craftax_env import make_craftax_flow_env_from_name
    from craftax.craftax.constants import Achievement, Action
    from flowrl.beat_training import make_train
    from flax import serialization
    import jax
    import jax.numpy as jnp
    import numpy as np

    root = args.study.resolve() / 'scalar/collect_diamond'
    config = json.loads((root / 's0/config.json').read_text())
    module_path = Path(config['MODULE_PATH'])
    module_hash = hashlib.sha256(module_path.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location('diagnostic_reward', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = make_craftax_flow_env_from_name('Craftax-Symbolic-v1', False, vars(module))
    env_params = env.default_params.replace(max_timesteps=100_000, always_diamond=False)
    network = make_train(dict(config), return_test_network=True)
    skill_map = jnp.asarray(env.task_to_skill_index)
    stages, actions = env.num_tasks + 1, env.action_space(env_params).n
    fields = ['wood', 'stone', 'coal', 'iron', 'diamond', 'pickaxe', 'sword', 'torches', 'arrows', 'bow']
    plan = json.loads(module_path.with_suffix('.json').read_text())['execution_plan']

    def inventory(state):
        return jnp.stack([getattr(state.inventory, name) for name in fields], axis=-1)

    @jax.jit
    def evaluate(params):
        seed = 70_000_000
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(
            jax.random.split(jax.random.PRNGKey(seed), args.episodes), env_params)
        initial = (obs, state, jnp.zeros(args.episodes, bool), state.inventory.diamond >= 1,
                   jnp.zeros(args.episodes, jnp.int32), jax.random.PRNGKey(seed + 1), jnp.int32(0),
                   state.player_state, inventory(state), jnp.zeros((stages, actions), jnp.int32),
                   state.achievements)

        def step(carry):
            obs, state, done, success, lengths, rng, count, max_stage, max_inventory, histogram, achievements = carry
            active = ~done & ~success
            rng, action_key, env_key = jax.random.split(rng, 3)
            skill = skill_map[jnp.minimum(state.player_state, len(skill_map) - 1)]
            policy, _ = network.apply(params, obs, skill)
            action = policy.sample(seed=action_key)
            next_obs, next_state, _, ended, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                jax.random.split(env_key, args.episodes), state, action, env_params)
            histogram += jnp.bincount(jnp.minimum(state.player_state, stages - 1) * actions + action,
                                     weights=active.astype(jnp.int32), length=stages * actions).reshape(stages, actions)
            lengths += active.astype(jnp.int32)
            success |= (next_state.inventory.diamond >= 1) & ~done
            max_stage = jnp.maximum(max_stage, jnp.where(active, next_state.player_state, 0))
            max_inventory = jnp.maximum(max_inventory, jnp.where(active[:, None], inventory(next_state), 0))
            achievements |= next_state.achievements & active[:, None]
            return (next_obs, next_state, done | ended | success, success, lengths, rng, count + 1,
                    max_stage, max_inventory, histogram, achievements)

        result = jax.lax.while_loop(lambda c: (c[6] < 100_000) & ~jnp.all(c[2]), step, initial)
        return result[3], result[4], result[7], result[8], result[9], result[10]

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in range(3):
        run = root / f's{seed}'
        c = json.loads((run / 'config.json').read_text())
        assert hashlib.sha256(Path(c['MODULE_PATH']).read_bytes()).hexdigest() == module_hash
        directories = [run / 'checkpoints']
        location = run / 'recovery_location.json'
        if location.exists():
            directories.append(Path(json.loads(location.read_text())['local_checkpoint_directory']))
        checkpoints = [p for d in directories for p in d.glob('*.msgpack')
                       if p.stem.isdigit() and int(p.stem) <= 800_000_000]
        checkpoint = max(checkpoints, key=lambda p: int(p.stem))
        payload = serialization.msgpack_restore(checkpoint.read_bytes())
        success, lengths, max_stage, max_inventory, histogram, achievements = jax.device_get(evaluate(payload['params']))
        stage_data = []
        for i, (name, count) in enumerate(plan):
            top_actions = sorted(enumerate(histogram[i]), key=lambda x: -int(x[1]))[:5]
            stage_data.append(dict(index=i, name=name, required_count=count,
                                   entered=int((max_stage >= i).sum()), completed=int((max_stage > i).sum()),
                                   sampled_steps=int(histogram[i].sum()),
                                   top_actions={Action(a).name: int(n) for a, n in top_actions}))
        result = dict(training_seed=seed, checkpoint=str(checkpoint), frames=int(payload['steps']),
                      evaluation_kind='diagnostic on development worlds, not held-out selection', world_seed=70_000_000,
                      episodes=args.episodes, successes=int(success.sum()), mean_steps=float(lengths.mean()),
                      max_stage_histogram=np.bincount(max_stage, minlength=stages).tolist(),
                      inventory_maxima={name: dict(mean=float(max_inventory[:, i].mean()),
                                                   maximum=int(max_inventory[:, i].max())) for i, name in enumerate(fields)},
                      achievements={a.name: int(achievements[:, a.value].sum()) for a in Achievement},
                      stages=stage_data, module_sha256=module_hash)
        (args.output / f'diagnostic_s{seed}.json').write_text(json.dumps(result, indent=2) + '\n')
        results.append(result)
        print(json.dumps({k: result[k] for k in ('training_seed', 'frames', 'successes', 'mean_steps', 'max_stage_histogram')}), flush=True)
        del payload
    (args.output / 'diagnostics.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
