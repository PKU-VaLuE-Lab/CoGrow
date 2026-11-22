"""Per-task full-phase PPO on the frozen trees used in the 30-task table."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import torch

from self_evolution.components.rl.base import TrackingRun
from self_evolution.components.rl.tracking import initialize_tracking
from self_evolution.components.rl.backends.minestudio.model.policy_backend import checkpoint_steve_visual_encoder
from self_evolution.components.rl.backends.minestudio.model.task_heads import attach_task_heads, task_head_bank
from self_evolution.components.rl.backends.minestudio.model.vpt_actor import save_checkpoint
from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor
from self_evolution.components.rl.backends.minestudio.training.ppo import concat_ppo_trajectories, train_ppo_policy
from self_evolution.components.rl.backends.minestudio.training.vpt_actor_rl import (
    _build_policy_optimizers, _init_pretrained_kl_policy, _init_train_vpt_policy,
    save_optimizer_checkpoint,
)
from self_evolution.components.spec_modes.tree.model import build_tree_index

from .extra_baselines import ALL_TASKS, SEED_START, variants
from .rl_finetune import batch, capture_training_rng, restore_training_rng, training_args, write_json
from .rl_collection import collect_batch
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args
from .paths import RL_ROOT, INITIAL_CHECKPOINT


REPO = Path(__file__).resolve().parents[1]
OUTPUT = RL_ROOT
CONFIG = REPO / "self_evolution/config/minestudio_sheep_single_seed_h600_b32.yaml"
INITIAL = INITIAL_CHECKPOINT


def suite_entries():
    with (REPO / "Minecraft/paper/minecraft_task_results.csv").open() as handle:
        rows = {row["task"]: row for row in csv.DictReader(handle) if row["method"] == "beat"}
    entries = []
    for task in ALL_TASKS:
        source = Path(rows[task]["source"])
        revision = source.name.split("_")[-1].removeprefix("r")
        spec_dir = os.environ.get("BEAT_MINECRAFT_SPEC_DIR")
        path = (Path(spec_dir) / f"{task}.json") if spec_dir else source.parent / f"spec_r{revision}.json"
        spec = json.loads(path.read_text())
        build_tree_index(spec)
        entries.append({"task": task, "spec": str(path), "tier": rows[task]["tier"],
                        "horizon": spec["max_steps"], "rl_phases": [
                            {key: phase[key] for key in ("name", "item", "count", "timeout_steps")}
                            for phase in spec["phases"] if phase["kind"] == "mine"]})
    return entries


def episode_cases(names, seed_start, count):
    return [(names[i % len(names)], seed_start + i // len(names)) for i in range(count)]


def read_rows(directory):
    return [json.loads(path.read_text()) for path in sorted(directory.glob("*/result.json"))]


def select_bottleneck(rows, spec, *, excluded=(), failed_only=False):
    """Choose the leaf with most failed attempts; break ties by elapsed actions."""
    stats = {p["name"]: Counter() for p in spec["phases"]
             if p["kind"] == "mine" and p["name"] not in excluded}
    for row in rows:
        if failed_only and row["success"]:
            continue
        for name, values in row["rl_phase_stats"].items():
            if name in stats:
                stats[name].update(values)
    reached = [name for name, values in stats.items() if values["attempts"]
               and (not failed_only or values["attempts"] > values["successes"])]
    if not reached:
        return None
    phase = max(reached, key=lambda name: (
        stats[name]["attempts"] - stats[name]["successes"], stats[name]["steps"], name))
    names = tuple(name for name in variants(rows[0]["task"]) if any(
        row["case"]["start_variant"] == name
        and row["rl_phase_stats"].get(phase, {}).get("attempts", 0) for row in rows))
    return {"phase": phase, "training_variants": names, "phase_statistics": stats,
            "selection": ("most failed attempts in unsuccessful latest development episodes, excluding trained RL leaves; tie: most steps"
                          if failed_only else "most failed attempts in fresh u0 development; tie: most steps")}


def task_output(root, task, bottleneck_round=0):
    if bottleneck_round:
        root = root / "bottleneck_rounds" / f"round_{bottleneck_round:03d}"
    return root / task


def training_complete(output):
    return (output / "eval_u010" / "summary.json").exists() and (
        json.loads((output / "history.json").read_text())[-1]["update"] >= 10)


def task_visits(root, task):
    visits = [(0, task_output(root, task))]
    for directory in sorted((root / "bottleneck_rounds").glob("round_*")):
        output = directory / task
        if (output / "bottleneck.json").exists():
            visits.append((int(directory.name.removeprefix("round_")), output))
    return visits


def task_update_count(root, task):
    return sum(json.loads((output / "history.json").read_text())[-1]["update"]
               for _, output in task_visits(root, task) if (output / "history.json").exists())


def phase_pool_state(root, entry, bottleneck_round):
    primary = task_output(root, entry["task"])
    spec = json.loads(Path(entry["spec"]).read_text())
    initial = str(primary / "initial.pt")
    phase_map = {p["name"]: initial for p in spec["phases"] if p["kind"] == "mine"}
    sources, histories = {}, {}
    baseline_dir = primary / "eval_u010"
    for index, previous in task_visits(root, entry["task"]):
        if index >= bottleneck_round:
            continue
        assert training_complete(previous), f"unfinished bottleneck: {previous}"
        phase = json.loads((previous / "bottleneck.json").read_text())["phase"]
        sources[phase] = previous
        histories.setdefault(phase, []).extend(json.loads((previous / "history.json").read_text()))
        phase_map[phase] = str(previous / "checkpoints" / "u010.pt")
        baseline_dir = previous / "eval_u010"
    return spec, phase_map, sources, histories, baseline_dir


def pool_scores(rows, spec, histories):
    """Score failure burden per episode, target yield, learning evidence, and exploration."""
    scores = {}
    for phase in spec["phases"]:
        if phase["kind"] != "mine":
            continue
        name = phase["name"]
        reached = [r for r in rows if r["rl_phase_stats"].get(name, {}).get("attempts", 0)]
        names = {r["case"]["start_variant"] for r in reached}
        eligible = [r for r in rows if r["case"]["start_variant"] in names]
        failed_weight = sum(1 - r["rl_phase_stats"][name]["successes"] / r["rl_phase_stats"][name]["attempts"]
                            for r in reached if not r["success"])
        # Half an episode of prior mass keeps a small perfect sample eligible for exploration.
        burden = (failed_weight + 0.5) / (len(rows) + 1) if reached else 0.0
        history = histories.get(name, [])
        recent, previous = history[-3:], history[-6:-3]
        samples = sum(r["train"]["phase_episodes"] for r in recent)
        successes = sum(round(r["train"]["success_rate"] * r["train"]["phase_episodes"])
                        for r in recent)
        probability = (successes + 1) / (samples + 2)
        yield_fraction = (samples / sum(sum(b["episodes"] for b in r["rollouts"]) for r in recent)
                          if recent else len(reached) / len(eligible) if eligible else 0)
        trend = 0.0
        if previous:
            old_samples = sum(r["train"]["phase_episodes"] for r in previous)
            old_successes = sum(round(r["train"]["success_rate"] * r["train"]["phase_episodes"])
                                for r in previous)
            trend = max(-0.25, min(0.25, probability - (old_successes + 1) / (old_samples + 2)))
        updates = len(history)
        exploration = 0.25 / math.sqrt(1 + updates / 10)
        learnability = (0.25 + 0.75 * probability) * (1 + trend) + exploration
        scores[name] = {"score": burden * yield_fraction * learnability,
                       "failure_burden": burden, "failed_episode_weight": failed_weight,
                       "training_yield": yield_fraction,
                       "training_success_posterior": probability, "recent_trend": trend,
                       "exploration": exploration, "phase_updates_before": updates,
                       "reached_episodes": len(reached),
                       "phase_passed_episodes": sum(r["rl_phase_stats"][name]["successes"] > 0 for r in reached),
                       "training_variants": sorted(names)}
    return scores


def next_bottleneck(root, entry, bottleneck_round):
    output = task_output(root, entry["task"], bottleneck_round)
    if (output / "bottleneck.json").exists():
        return json.loads((output / "bottleneck.json").read_text())
    spec, phase_map, sources, histories, baseline_dir = phase_pool_state(root, entry, bottleneck_round)
    probe = output / "pool_eval"
    scores = pool_scores(read_rows(probe), spec, histories)
    candidates = [name for name, values in scores.items() if values["score"] > 0]
    if not candidates:
        return None
    phase = max(candidates, key=lambda name: (scores[name]["score"], name))
    source = sources.get(phase)
    return {"phase": phase, "round": bottleneck_round,
            "training_variants": scores[phase]["training_variants"], "pool_scores": scores,
            "selection": "episode failure burden * target yield * learning evidence and exploration",
            "phase_checkpoints": phase_map, "initial_checkpoint": phase_map[phase],
            "resume_directory": str(source) if source else "",
            "phase_update_offset": scores[phase]["phase_updates_before"],
            "baseline_directory": str(baseline_dir), "selection_evaluation": str(probe)}


def evaluate_pool(cli):
    entry = next(row for row in suite_entries() if row["task"] == cli.task)
    output = task_output(cli.output, cli.task, cli.bottleneck_round)
    directory = output / "pool_eval"
    if (output / "bottleneck.json").exists() or (directory / "summary.json").exists():
        return
    spec, phase_map, _, _, _ = phase_pool_state(cli.output, entry, cli.bottleneck_round)
    checkpoint = next(iter(phase_map.values()))
    runtime = actor_args(cli)
    runtime.rollout_vpt_actor_batch_size = 16
    runtime.rollout_vpt_actor_max_wait_seconds = 0.01
    actor_map = phase_actor_map(runtime, phase_map, checkpoint)
    seed_start = SEED_START[cli.task] + (4 + cli.bottleneck_round) * 1_000_000 + 900_000
    cases = episode_cases(variants(cli.task), seed_start, cli.eval_episodes)
    options = {"phase_head_indices": {p["name"]: 0 for p in spec["phases"]},
               "rl_reward_mode": "completion"}
    with rollout_executor(runtime, cli.workers) as executor:
        summary, _ = batch(cli, spec, checkpoint, directory, seed_start, cli.eval_episodes,
                           False, executor, cases=cases, phase_checkpoints=phase_map,
                           checkpoint_actor_map=actor_map, payload_options=options)
    print(json.dumps({"pool_evaluation_complete": cli.task, "bottleneck_round": cli.bottleneck_round,
                      "success_rate": summary["success_rate"]}), flush=True)


def phase_actor_map(runtime, phase_map, latest):
    # A checkpoint gets its own actor so switching leaves never clears another
    # live rollout's recurrent state. Only the target actor reloads updated weights.
    paths = list(dict.fromkeys([str(latest), *phase_map.values()]))
    runtime.rollout_vpt_actor_count = len(paths)
    runtime.rollout_vpt_actor_checkpoint_map = {path: [index] for index, path in enumerate(paths)}
    return runtime.rollout_vpt_actor_checkpoint_map


def train_task_pools(root, entries, launch, evaluate, task_updates=30):
    """Finish each task's cumulative budget before advancing to the next task."""
    assert task_updates >= 10 and task_updates % 10 == 0
    for entry in entries:
        output = task_output(root, entry["task"])
        if (output / "not_trainable.json").exists():
            continue
        if not training_complete(output) and not (output / "not_trainable.json").exists():
            launch(entry["task"], 0)
        assert training_complete(output), f"primary u10 unfinished: {entry['task']}"
        while True:
            visits = task_visits(root, entry["task"])
            pending = [index for index, previous in visits if index and not training_complete(previous)]
            total = task_update_count(root, entry["task"])
            if not pending and total >= task_updates:
                break
            bottleneck_round = pending[0] if pending else visits[-1][0] + 1
            evaluate(entry["task"], bottleneck_round)
            selection = next_bottleneck(root, entry, bottleneck_round)
            if selection is None:
                print(json.dumps({"task_pool_no_reachable_rl_phase": entry["task"],
                                  "task_updates": total}), flush=True)
                break
            output = task_output(root, entry["task"], bottleneck_round)
            write_json(output / "bottleneck.json", selection)
            print(json.dumps({"pool_selected": entry["task"], "phase": selection["phase"],
                              "task_updates_before": total, "task_update_budget": task_updates,
                              "resume_directory": selection.get("resume_directory", ""),
                              "pool_scores": selection.get("pool_scores", {})}), flush=True)
            launch(entry["task"], bottleneck_round)
            assert training_complete(output), f"pool visit unfinished: {output}"
        print(json.dumps({"task_pool_finished": entry["task"],
                          "task_updates": task_update_count(root, entry["task"])}), flush=True)
    print(json.dumps({"task_pool_training_complete": True, "task_update_budget": task_updates}), flush=True)


def resume_optimizer(optimizers, path, phase_update):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    metadata = saved["metadata"]
    assert metadata.get("phase_update", metadata["update"]) == phase_update
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved["optimizer_state_dicts"][name])
    restore_training_rng(metadata["rng_state"])
    print(json.dumps({"optimizer_resumed": str(path), "phase_update": phase_update}), flush=True)


def evaluation_metrics(summary, rows, phase):
    reached = [r["rl_phase_stats"][phase] for r in rows
               if r["rl_phase_stats"].get(phase, {}).get("attempts", 0)]
    metrics = {"success_rate": summary["success_rate"], "successes": summary["successes"],
               "episodes": summary["episodes"],
               "mean_steps": summary["environment_steps"] / summary["episodes"],
               "phase_reached_episodes": len(reached)}
    if reached:
        metrics["phase_success_rate"] = sum(r["successes"] > 0 for r in reached) / len(reached)
    return metrics


def run_task(cli):
    output = task_output(cli.output, cli.task, cli.bottleneck_round)
    output.mkdir(parents=True, exist_ok=True)
    entry = next(row for row in suite_entries() if row["task"] == cli.task)
    spec = json.loads(Path(entry["spec"]).read_text())
    args = training_args(cli, spec)
    args.task_head_count = 1
    args.task_head_target_count_dim = max(4, *(p["count"] for p in spec["phases"] if p["kind"] == "mine"))
    args.max_steps = spec["max_steps"]
    args.tbptt_t = max(p["timeout_steps"] for p in spec["phases"] if p["kind"] == "mine")
    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    start = history[-1]["update"] if history else 0
    if (start >= cli.updates and (output / f"eval_u{cli.updates:03d}" / "summary.json").exists()) or (output / "not_trainable.json").exists():
        return
    selection_path = output / "bottleneck.json"
    prepared = json.loads(selection_path.read_text()) if cli.bottleneck_round else None
    initial_source = prepared["initial_checkpoint"] if prepared else INITIAL
    phase_update_offset = prepared.get("phase_update_offset", 0) if prepared else 0
    torch.set_num_threads(1)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    initial, latest = output / "initial.pt", output / "latest.pt"
    optimizer_path = output / "optimizer_latest.pt"
    policy = _init_train_vpt_policy(args, cli.train_device,
                                   checkpoint_path=latest if latest.exists() else initial_source)
    if not latest.exists() and task_head_bank(policy).target_count_dim != args.task_head_target_count_dim:
        attach_task_heads(policy, num_tasks=1, rank=args.task_head_rank,
                          target_count_dim=args.task_head_target_count_dim)
    assert getattr(policy, "_heuristic_agent_native_value_head", False)
    reference = _init_pretrained_kl_policy(args, cli.train_device)
    for model in (policy, reference):
        checkpoint_steve_visual_encoder(model, args.ppo_visual_checkpoint_frames)
    optimizers = _build_policy_optimizers(policy, args)
    if history:
        resume_optimizer(optimizers, optimizer_path, phase_update_offset + start)
    elif prepared and prepared.get("resume_directory"):
        resume_optimizer(optimizers, Path(prepared["resume_directory"]) / "optimizer_latest.pt",
                         phase_update_offset)

    def save(path, update):
        save_checkpoint(path, vpt_policy=policy, vpt_train_scope="full_vpt", include_value_head=True,
                        metadata={"task": cli.task, "update": update,
                                  "phase_update": phase_update_offset + update, "reward_mode": "completion"})

    if not initial.exists():
        save(initial, 0)
        save(latest, 0)
    write_json(output / "final_spec.json", spec)
    setting = {"task": cli.task, "source_spec": entry["spec"], "ppo": vars(args),
               "rollout_episodes_per_batch": cli.episodes,
               "batch_phase_episodes": "actual valid trajectories from the fixed rollout batch",
               "optimizer_steps_per_batch": 1,
               "reward": "1 on selected phase completion, otherwise 0; no shaping",
               "backpropagation": "complete selected phase trajectory including retries; no artificial time cuts",
               "recurrent_resets": "only resets actually performed by the unchanged executor",
               "other_rl_leaves": "preserved earlier trained leaf checkpoints; otherwise initial STEVE-1",
               "script_leaves": "unchanged; no PPO transitions",
               "controller_and_tree_prompts": "unchanged", "codex_calls": 0,
               "dev_seed_start": SEED_START[cli.task] + 3_000_000,
               "train_seed_start": SEED_START[cli.task] + (4 + cli.bottleneck_round) * 1_000_000,
               "workers": 32, "simultaneous_resets": 8, "stage_end": cli.updates,
               "phase_update_offset": phase_update_offset,
               "optimizer_resume_directory": prepared.get("resume_directory", "") if prepared else ""}
    setting["bottleneck_round"] = cli.bottleneck_round
    if prepared:
        setting["baseline_directory"] = prepared["baseline_directory"]
        setting["preserved_phase_checkpoints"] = prepared["phase_checkpoints"]
    setting.update(sampling="fixed_batch", world_checkpoint_enabled=False,
                   checkpoint_episodes_per_update_max=0,
                   fresh_rollouts_per_batch_min=cli.episodes,
                   fresh_phase_fraction_min=1.0)
    write_json(output / "setting.json", setting)
    logger = initialize_tracking(TrackingRun(
        True, "minecraft-tree-bottleneck-fullbptt",
        f"{cli.task}_round{cli.bottleneck_round}_{prepared['phase']}" if prepared else cli.task, "",
        str(output / "swanlab_receipt.json"), str(output / "swanlog"), "online", "", ""), config=setting)
    runtime = actor_args(cli)
    runtime.rollout_vpt_actor_batch_size = 16
    runtime.rollout_vpt_actor_max_wait_seconds = 0.01
    # Route models to separate actors, but leave checkpoint loading dynamic:
    # fixed-checkpoint actors load once and would keep the stale u0 weights.
    phase_map = (dict(prepared["phase_checkpoints"]) if prepared else
                 {p["name"]: str(initial) for p in spec["phases"] if p["kind"] == "mine"})
    if prepared:
        phase_map[prepared["phase"]] = str(latest)
    actor_map = phase_actor_map(runtime, phase_map, latest)
    options = {"phase_head_indices": {p["name"]: 0 for p in spec["phases"]},
               "rl_reward_mode": "completion"}
    dev_cases = episode_cases(variants(cli.task), setting["dev_seed_start"], cli.eval_episodes)
    try:
        with rollout_executor(runtime, cli.workers) as executor:
            baseline_dir = output / "eval_u000"
            if not (baseline_dir / "summary.json").exists():
                if prepared:
                    source = Path(prepared["baseline_directory"])
                    for path in source.glob("*/result.json"):
                        target = baseline_dir / path.parent.name / path.name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, target)
                    baseline = json.loads((source / "summary.json").read_text())
                    baseline["source_evaluation"] = str(source)
                    write_json(baseline_dir / "summary.json", baseline)
                else:
                    batch(cli, spec, initial, baseline_dir, setting["dev_seed_start"], cli.eval_episodes,
                          False, executor, cases=dev_cases, phase_checkpoints=phase_map,
                          checkpoint_actor_map=actor_map, payload_options=options)
            baseline = json.loads((baseline_dir / "summary.json").read_text())
            selection = (json.loads(selection_path.read_text()) if selection_path.exists()
                         else select_bottleneck(read_rows(baseline_dir), spec))
            if selection is None:
                write_json(output / "not_trainable.json", {"reason": "no RL leaf reached in 32 development episodes"})
                return
            write_json(selection_path, selection)
            phase = selection["phase"]
            phase_map[phase] = str(latest)
            logger.log(evaluation_metrics(baseline, read_rows(baseline_dir), phase), prefix="eval", step=0)
            print(json.dumps({"bottleneck_selected": selection}), flush=True)
            seed_start = history[-1]["next_seed"] if history else setting["train_seed_start"]
            for update in range(start + 1, cli.updates + 1):
                rollouts, trajectories = [], []
                while not trajectories:
                    directory = output / f"train_u{update:03d}" / f"batch_{len(rollouts) + 1:03d}"
                    summary, trajectories = collect_batch(
                        cli, spec, latest, directory, seed_start, executor, selection=selection,
                        phase_checkpoints=phase_map, checkpoint_actor_map=actor_map, payload_options=options)
                    seed_start = summary["next_seed"]
                    rollouts.append(summary)
                    if not trajectories:
                        print(json.dumps({"empty_rollout_batch": directory.name, "update": update,
                                          "next_seed": seed_start}), flush=True)
                assert 0 < len(trajectories) <= cli.episodes
                assert {row["phase"] for row in trajectories} == {phase}
                # A real retry resets the behavior controller and samples a new
                # condition. Replay those same resets, not synthetic TBPTT cuts.
                natural_segments = sum(1 + len({i for i in row["trajectory"]["recurrent_reset_steps"] if i > 0})
                                       for row in trajectories)
                # The legacy PPO path caps T by minibatch size: raise both to
                # cover the longest actual phase episode, never shorten it.
                args.tbptt_t = max(len(row["trajectory"]["reward"]) for row in trajectories)
                args.ppo_mini_batch_size = max(args.ppo_mini_batch_size, args.tbptt_t)
                args.pretrained_kl_coef = 0.2 * args.pretrained_kl_coef_decay ** (phase_update_offset + update - 1)
                data, collection = concat_ppo_trajectories(trajectories, args)
                metrics = train_ppo_policy(policy, "policy", data, args, cli.train_device,
                                           optimizers["policy"], reference_policy=reference)
                assert metrics["optimizer_steps"] == 1
                assert metrics["ppo_fragment_count"] == natural_segments
                train_metrics = {"phase_update": phase_update_offset + update,
                                 "success_rate": sum(row["episode_score"] > 0 for row in trajectories) / len(trajectories),
                                 "phase_episodes": len(trajectories),
                                 "mean_phase_steps": sum(len(row["trajectory"]["reward"]) for row in trajectories) / len(trajectories),
                                 "full_bptt_steps": args.tbptt_t, **metrics}
                train_metrics["natural_recurrent_segments"] = natural_segments
                train_metrics.update({f"sampling_{key}": value for key, value in summary["sampling"].items()
                                      if isinstance(value, (int, float))})
                save(latest, update)
                metadata = {"update": update, "phase_update": phase_update_offset + update,
                            "rng_state": capture_training_rng((cli.train_device, cli.reference_device))}
                save_optimizer_checkpoint(optimizer_path, optimizers, metadata)
                if update % 5 == 0:
                    save(output / "checkpoints" / f"u{update:03d}.pt", update)
                record = {"update": update, "phase_update": phase_update_offset + update,
                          "phase": phase, "rollouts": rollouts,
                          "next_seed": seed_start, "collection": collection, "train": train_metrics}
                history.append(record)
                write_json(history_path, history)
                logger.log(train_metrics, prefix="train", step=update)
                print(json.dumps({"update_complete": update, "train": train_metrics}), flush=True)
                del data, trajectories
                if update in (5, 10, 20):
                    directory = output / f"eval_u{update:03d}"
                    summary, _ = batch(cli, spec, latest, directory, setting["dev_seed_start"],
                                       cli.eval_episodes, False, executor, cases=dev_cases,
                                       phase_checkpoints=phase_map, checkpoint_actor_map=actor_map,
                                       payload_options=options)
                    record["evaluation"] = evaluation_metrics(summary, read_rows(directory), phase)
                    record["gain_pp"] = 100 * (summary["success_rate"] - baseline["success_rate"])
                    write_json(history_path, history)
                    logger.log(record["evaluation"], prefix="eval", step=update)
                    print(json.dumps({"evaluation_update": update, **record["evaluation"]}), flush=True)
            # A previous interruption can leave the final weights saved before evaluation.
            final_directory = output / f"eval_u{cli.updates:03d}"
            if not (final_directory / "summary.json").exists():
                summary, _ = batch(cli, spec, latest, final_directory, setting["dev_seed_start"],
                                   cli.eval_episodes, False, executor, cases=dev_cases,
                                   phase_checkpoints=phase_map, checkpoint_actor_map=actor_map,
                                   payload_options=options)
                history[-1]["evaluation"] = evaluation_metrics(summary, read_rows(final_directory), phase)
                history[-1]["gain_pp"] = 100 * (summary["success_rate"] - baseline["success_rate"])
                write_json(history_path, history)
                logger.log(history[-1]["evaluation"], prefix="eval", step=cli.updates)
    finally:
        logger.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--task", choices=ALL_TASKS)
    parser.add_argument("--bottleneck-round", type=int, default=0,
                        help="0 trains the original primary; positive indices select or resume a leaf from the task pool")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--pool-evaluate", action="store_true")
    parser.add_argument("--task-updates", type=int, default=30,
                        help="Cumulative updates across all bottlenecks of each task, including existing training")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--episodes", type=int, choices=(32,), default=32)
    parser.add_argument("--eval-episodes", type=int, choices=(32,), default=32)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--actor-count", type=int, choices=(2,), default=2)
    parser.add_argument("--actor-device", default="cuda:2,cuda:3")
    parser.add_argument("--train-device", default="cuda:0")
    parser.add_argument("--reference-device", default="cuda:1")
    parser.add_argument("--train-scope", default="full_vpt", choices=("full_vpt",))
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--port-base", type=int, default=61000)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()
    if cli.task:
        if cli.pool_evaluate:
            evaluate_pool(cli)
            return
        run_task(cli)
        return
    entries = suite_entries()
    priority = ("bucket", "iron_nugget", "bread", "shield_tree_routes8",
                "tripwire_hook_tree8", "jukebox_tree_routes8", "crossbow_combat16")
    entries.sort(key=lambda row: priority.index(row["task"]) if row["task"] in priority else len(priority))
    write_json(cli.output / "suite.json", {"tasks": entries, "stages": [10],
               "schedule": "finish_each_task_cumulative_u30_with_dynamic_bottleneck_pool",
               "task_update_budget": cli.task_updates,
               "updates_per_bottleneck": 10,
               "secondary_selection": "fresh selection evaluation; episode failure burden * target yield * learning evidence and exploration",
               "repeated_bottleneck_optimizer_resume": True,
               "script_phases_trained": False,
               "config": cli.config, "initial_checkpoint": str(INITIAL),
               "environment_limit": cli.workers, "concurrent_tasks": 1})
    if cli.prepare:
        print(json.dumps({"tasks": len(entries), "max_phase_steps": max(
            p["timeout_steps"] for row in entries for p in row["rl_phases"]), "output": str(cli.output)}))
        return
    def launch(task, bottleneck_round):
        directory = task_output(cli.output, task, bottleneck_round).parent
        directory.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"starting_task": task, "target_update": 10,
                          "bottleneck_round": bottleneck_round}), flush=True)
        with (directory / f"{task}_to_u010.log").open("a") as log:
            result = subprocess.run([sys.executable, "-u", "-m", "Minecraft.rl_bottleneck",
                "--task", task, "--updates", "10", "--bottleneck-round", str(bottleneck_round),
                "--output", str(cli.output), "--config", cli.config],
                stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
        write_json(directory / f"{task}_stage_10.json", {"returncode": result.returncode})
        if result.returncode:
            raise RuntimeError(f"task failed: {task}, visit {bottleneck_round}, returncode {result.returncode}")

    def evaluate(task, bottleneck_round):
        output = task_output(cli.output, task, bottleneck_round)
        if (output / "bottleneck.json").exists() or (output / "pool_eval" / "summary.json").exists():
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"starting_pool_evaluation": task, "bottleneck_round": bottleneck_round}), flush=True)
        with (output.parent / f"{task}_to_u010.log").open("a") as log:
            subprocess.run([sys.executable, "-u", "-m", "Minecraft.rl_bottleneck",
                "--task", task, "--pool-evaluate", "--bottleneck-round", str(bottleneck_round),
                "--output", str(cli.output), "--config", cli.config],
                stdout=log, stderr=subprocess.STDOUT, cwd=REPO, check=True)

    train_task_pools(cli.output, entries, launch, evaluate, cli.task_updates)


if __name__ == "__main__":
    main()
