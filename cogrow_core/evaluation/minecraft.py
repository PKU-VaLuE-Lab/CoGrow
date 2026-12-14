"""Evaluate the full Minecraft tree with its trained per-phase checkpoints."""
from pathlib import Path

from Minecraft.rl_bottleneck import (
    SEED_START, actor_args, batch, episode_cases, phase_actor_map, phase_pool_state,
    rollout_executor, suite_entries, task_visits, training_complete, variants,
)
from cogrow_core.evaluation import save_result


def evaluate_phase_map(cli, spec, phase_map, directory, seed_start, episodes):
    checkpoint = next(iter(phase_map.values()))
    runtime = actor_args(cli)
    runtime.rollout_vpt_actor_batch_size = 16
    runtime.rollout_vpt_actor_max_wait_seconds = 0.01
    actor_map = phase_actor_map(runtime, phase_map, checkpoint)
    cases = episode_cases(variants(cli.task), seed_start, episodes)
    options = {"phase_head_indices": {p["name"]: 0 for p in spec["phases"]},
               "rl_reward_mode": "completion"}
    with rollout_executor(runtime, cli.workers) as executor:
        summary, _ = batch(cli, spec, checkpoint, directory, seed_start, episodes,
                           False, executor, cases=cases, phase_checkpoints=phase_map,
                           checkpoint_actor_map=actor_map, payload_options=options)
    return summary


def test_run(cli):
    visits = task_visits(cli.test_from, cli.task)
    for _, visit in visits:
        if not training_complete(visit):
            raise ValueError(f"A completed ten-update visit is required in {visit}")
    entry = next(row for row in suite_entries() if row["task"] == cli.task)
    spec, phase_map, _, _, _ = phase_pool_state(cli.test_from, entry, visits[-1][0] + 1)
    for checkpoint in phase_map.values():
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    cli.output.mkdir(parents=True, exist_ok=False)
    seed_start = SEED_START[cli.task] + 1_000_000 + cli.seed
    scores = evaluate_phase_map(cli, spec, phase_map, cli.output, seed_start, cli.test_episodes)
    save_result(cli.output / "evaluation.json", env="minecraft", task=cli.task,
                method="cogrow", seed=cli.seed, **scores)
    return scores
