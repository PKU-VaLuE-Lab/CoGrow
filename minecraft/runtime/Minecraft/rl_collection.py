"""Collect one fixed wave of on-policy rollouts without refilling workers."""

from concurrent.futures import FIRST_COMPLETED, wait
import json
import random
import time

from .extra_baselines import case_for
from .rl_finetune import episode_payload, write_json
from .runner import run_episode


def collect_batch(cli, spec, checkpoint, directory, seed_start, executor, *,
                   selection, phase_checkpoints, checkpoint_actor_map, payload_options):
    directory.mkdir(parents=True, exist_ok=True)
    phase = selection["phase"]
    names = selection["training_variants"]
    started = time.monotonic()
    next_seed = seed_start
    pending, rows = set(), []
    trajectories = []
    peak_pending = 0
    timeout_episodes = 0

    def submit():
        nonlocal next_seed, peak_pending
        index = next_seed - seed_start
        variant = names[(next_seed - 1) % len(names)]
        case = case_for(cli.task, next_seed, variant)
        next_seed += 1
        options = {**payload_options, "stop_after_collect_phase": True}
        target = directory / f"episode_{index:05d}"
        payload = episode_payload(
            cli, spec, checkpoint, target, index, case, True,
            phase_checkpoints=phase_checkpoints, checkpoint_actor_map=checkpoint_actor_map,
            collect_phases=[phase], payload_options=options)
        pending.add(executor.submit(run_episode, payload))
        peak_pending = max(peak_pending, len(pending))

    for _ in range(cli.episodes):
        submit()
    while pending:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in completed:
            pending.remove(future)
            try:
                row = future.result()
            except TimeoutError as error:
                # Omit the failed rollout without replacing it.
                timeout_episodes += 1
                print(json.dumps({"rollout_timeout": str(error),
                                  "timeout_episodes": timeout_episodes}), flush=True)
                continue
            trajectories.extend(row.pop("trajectories", []))
            rows.append(row)
            print(json.dumps({"batch": directory.name, "finished": len(rows),
                              "episodes": cli.episodes,
                              "fresh_phase_episodes": len(trajectories), "checkpoint_phase_episodes": 0,
                              "in_flight": len(pending), "next_seed": next_seed}), flush=True)

    # Keep every valid trajectory, including slow failures; never refill the batch.
    random.shuffle(trajectories)
    for index, row in enumerate(trajectories):
        row["episode_index"] = index
    summary = {
        "episodes": len(rows), "successes": sum(r["success"] for r in rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows) if rows else 0.0,
        "environment_steps": sum(r["steps"] for r in rows),
        "checkpoint": str(checkpoint), "seed_start": seed_start, "next_seed": next_seed,
        "variants": list(names), "codex_calls": 0,
        "phase_checkpoints": phase_checkpoints,
        "by_variant": {name: {"episodes": sum(r["case"]["start_variant"] == name for r in rows),
                              "successes": sum(r["success"] for r in rows if r["case"]["start_variant"] == name)}
                       for name in names},
        "by_phase": {phase: {"sequences": len(trajectories),
                             "transitions": sum(len(r["trajectory"]["reward"]) for r in trajectories),
                             "reward_sum": sum(r["episode_score"] for r in trajectories)}},
        "sampling": {"mode": "fixed_batch", "workers": cli.workers,
                     "scheduled_episodes": cli.episodes,
                     "peak_in_flight": peak_pending, "fresh_collected": len(trajectories),
                     "checkpoint_collected": 0, "selected": len(trajectories),
                     "fresh_selected": len(trajectories),
                     "checkpoint_selected": 0,
                     "timeout_episodes": timeout_episodes,
                     "world_checkpoint_enabled": False,
                     "wall_seconds": time.monotonic() - started},
    }
    write_json(directory / "summary.json", summary)
    return summary, trajectories
