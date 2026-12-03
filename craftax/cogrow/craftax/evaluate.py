"""Evaluate a CoGrow or fixed-prior checkpoint on 256 independent fresh worlds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import numpy as np

from .adaptive import make_tree_evaluator
from .model import PhaseActorCritic
from .tree import compile_tree_runtime, make_initial_curriculum
from .train import make_observer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='best_manifest.json, or a manifest matching the selected checkpoint.')
    parser.add_argument('--seed', type=int, default=80_000_000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config = json.loads(Path(manifest['config']).read_text())
    if 'curriculum' in manifest:
        curriculum = manifest['curriculum']
    else:
        curriculum = make_initial_curriculum(json.loads(Path(manifest['skills']).read_text())['skills'])
    payload = serialization.msgpack_restore(Path(manifest['latest_checkpoint']).read_bytes())
    model = payload['model_config']
    environment = make_craftax_env_from_name(config['env_id'], auto_reset=False)
    params = environment.default_params.replace(max_timesteps=config['max_episode_steps'],
                                               always_diamond=config['always_diamond'])
    observe = make_observer(environment, radius=model['nearest_offset_radius'],
                           block_names=model['nearest_offset_blocks'].split(','),
                           entity_names=model['nearest_offset_entities'].split(','))
    runtime = compile_tree_runtime(curriculum, radius=config['nearest_offset_radius'],
        dense_reward_scale=config['dense_reward_scale'], health_penalty_scale=config['health_penalty_scale'],
        reward_clip=config.get('reward_clip', 1.0),
        kill_progress_scale=float(config.get('kill_progress_scale', 1.0)))
    network = PhaseActorCritic(action_dim=model['action_dim'], skill_count=model['skill_count'],
                              layer_width=model['layer_width'], architecture=model['architecture'])
    evaluator = make_tree_evaluator(environment=environment, environment_params=params,
        network=network, observe=observe, runtime=runtime, max_steps=config['max_episode_steps'],
        deterministic=config['deterministic_evaluation'])
    _, states = jax.vmap(environment.reset, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(args.seed), 256), params)
    result = evaluator(payload['params'], jax.random.PRNGKey(args.seed + 1), states,
                       runtime.root_skill(states), runtime.target(curriculum, curriculum['stage_node_ids'][-1]))
    success = np.asarray(jax.device_get(result.success))
    row = dict(checkpoint=manifest['latest_checkpoint'], seed=args.seed, episodes=256,
               successes=int(success.sum()), success_rate=float(success.mean()),
               mean_steps=float(np.asarray(jax.device_get(result.steps)).mean()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
