"""Continue Shield with independent wood/iron models and phase-only PPO data."""

from __future__ import annotations

import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from self_evolution.components.rl.backends.minestudio.model.vpt_actor import save_checkpoint
from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor
from self_evolution.components.rl.backends.minestudio.training.ppo import concat_ppo_trajectories, train_ppo_policy
from self_evolution.components.rl.backends.minestudio.training.vpt_actor_rl import (
    _build_policy_optimizers, _init_pretrained_kl_policy, _init_train_vpt_policy,
    _prepare_optimizer_hparams_after_resume, save_optimizer_checkpoint,
)

from .extra_baselines import SEED_START
from .rl_finetune import batch, capture_training_rng, restore_training_rng, training_args, write_json
from .rl_trajectory import REWARD_MODE
from .runner import actor_args


EXPERT_PHASES = {"wood": "collect_two_oak_logs", "iron": "collect_exposed_iron_block"}


def expert_cases(expert: str, seed_start: int, episodes: int) -> list[tuple[str, int]]:
    """Keep each specialist's u011-u015 conditional start distribution."""
    assert episodes > 0 and episodes % 8 == 0
    weights = ({"iron_ingot__tree_near": 1, "iron_ingot__tree_wide": 3,
                "iron_block__tree_near": 1, "iron_block__tree_wide": 3}
               if expert == "wood" else {"iron_world__tree_near": 4, "iron_world__tree_wide": 4})
    counts = {name: episodes // 8 * weight for name, weight in weights.items()}
    return [(name, seed_start + index) for index in range(max(counts.values()))
            for name in counts if index < counts[name]]


def expert_actor_args(cli, phase_checkpoints):
    """Pin each checkpoint to its own actor so switching phases cannot erase RNN state."""
    runtime = actor_args(cli)
    checkpoints = list(dict.fromkeys(phase_checkpoints.values()))
    assert len(checkpoints) <= cli.actor_count
    runtime.rollout_vpt_actor_checkpoints = [checkpoints[i % len(checkpoints)] for i in range(cli.actor_count)]
    runtime.rollout_vpt_actor_checkpoint_map = {
        checkpoint: [i for i, value in enumerate(runtime.rollout_vpt_actor_checkpoints) if value == checkpoint]
        for checkpoint in checkpoints
    }
    return runtime


def collect_batch(cli, spec, phase_checkpoints, directory, seed_start, *, expert=None):
    runtime = expert_actor_args(cli, phase_checkpoints)
    episodes = cli.episodes if expert else cli.eval_episodes
    cases = expert_cases(expert, seed_start, episodes) if expert else None
    with rollout_executor(runtime, cli.workers) as executor:
        summary, trajectories = batch(
            cli, spec, next(iter(phase_checkpoints.values())), directory, seed_start,
            episodes, expert is not None, executor, cases=cases,
            phase_checkpoints=phase_checkpoints,
            checkpoint_actor_map=runtime.rollout_vpt_actor_checkpoint_map,
            collect_phases=[EXPERT_PHASES[expert]] if expert else None,
        )
    rows = [json.loads(path.read_text()) for path in directory.glob("*/result.json")]
    summary["phase_completions"] = {
        name: sum(any(event["phase"].endswith(f"_mine_{item}") and event["result"] == "success"
                      for event in row["events"]) for row in rows)
        for name, item in (("wood", "oak_log"), ("iron", "iron_block"))
    }
    summary["training_expert"] = expert
    write_json(directory / "summary.json", summary)
    return summary, trajectories


def update_expert(cli, spec, expert, checkpoint, trajectories, update, output):
    args = training_args(cli, spec)
    args.ppo_epochs = cli.ppo_epochs
    args.pretrained_kl_coef *= args.pretrained_kl_coef_decay ** (update - 1)
    policy = _init_train_vpt_policy(args, cli.train_device, checkpoint_path=checkpoint)
    optimizers = _build_policy_optimizers(policy, args)
    saved = torch.load(Path(checkpoint).with_suffix(".optimizer.pt"), map_location="cpu", weights_only=False)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(saved["optimizer_state_dicts"][name])
    resumed_rng = saved["metadata"].get("rng_state")
    del saved, optimizer
    resume = _prepare_optimizer_hparams_after_resume(optimizers, args, {"optimizer_resumed": True})
    reference = _init_pretrained_kl_policy(args, cli.train_device)
    if resumed_rng is not None:
        restore_training_rng(resumed_rng)
    print(json.dumps({"expert": expert, "resume_checkpoint": str(checkpoint), **resume,
                      "epochs": args.ppo_epochs, "rollout_episodes": cli.episodes,
                      "rng_restored": resumed_rng is not None,
                      "optimizer_param_groups": [{"name": g["name"], "lr": g["lr"]}
                                                 for g in optimizers["policy"].param_groups]}), flush=True)
    assert trajectories and {row["phase"] for row in trajectories} == {EXPERT_PHASES[expert]}
    data, collection = concat_ppo_trajectories(trajectories, args)
    metrics = train_ppo_policy(policy, "policy", data, args, cli.train_device,
                               optimizers["policy"], reference_policy=reference)
    new_checkpoint = output / expert / "checkpoints" / f"u{update:03d}.pt"
    metadata = {"task": cli.task, "expert": expert, "phase": EXPERT_PHASES[expert],
                "update": update, "reward_mode": REWARD_MODE}
    save_checkpoint(new_checkpoint, vpt_policy=policy, vpt_train_scope=cli.train_scope,
                    include_value_head=True, metadata=metadata)
    save_optimizer_checkpoint(new_checkpoint.with_suffix(".optimizer.pt"), optimizers, {
        **metadata, "rng_state": capture_training_rng((cli.train_device, cli.reference_device)),
    })
    result = {"checkpoint": str(new_checkpoint), "collection": collection, "ppo": metrics,
              "ppo_epochs": args.ppo_epochs, "resume_checkpoint": str(checkpoint)}
    del policy, reference, optimizers, data
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-update", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-update", type=int)
    parser.add_argument("--updates", type=int, default=16, choices=range(1, 21))
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--config", default="self_evolution/config/minestudio_shield_rl_boost.yaml")
    parser.add_argument("--evaluation-control", type=Path, required=True)
    options = parser.parse_args()
    source, output = options.source, options.output
    original = json.loads((source / "setting.json").read_text())
    cli = SimpleNamespace(**{**original, "output": str(output), "config": options.config,
                             "episodes": options.episodes, "ppo_epochs": options.ppo_epochs,
                             "train_device": "cuda:7", "reference_device": "cuda:0",
                             "actor_device": "cuda:0", "actor_count": 2})
    assert cli.task == "shield_tree_routes8" and cli.workers == cli.eval_episodes == 32
    spec = json.loads((source / "final_spec.json").read_text())
    start = options.resume_update if options.resume_update is not None else options.source_update
    assert options.source_update <= start < options.updates
    output.mkdir(parents=True, exist_ok=options.resume_update is not None)
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    torch.set_num_threads(1)
    shared_checkpoint = source / "checkpoints" / f"u{options.source_update:03d}.pt"
    phase_checkpoints = {
        phase: str(shared_checkpoint if start == options.source_update
                   else output / expert / "checkpoints" / f"u{start:03d}.pt")
        for expert, phase in EXPERT_PHASES.items()
    }
    previous_rollout = next(row["rollout"] for row in json.loads((source / "history.json").read_text())
                            if row["update"] == options.source_update)
    first_seed = previous_rollout["next_seed"]
    seed_starts = {
        expert: (first_seed if start == options.source_update else
                 json.loads((output / expert / f"update_u{start:03d}.json").read_text())["rollout"]["next_seed"])
        for expert in EXPERT_PHASES
    }
    ppo = training_args(cli, spec)
    ppo.ppo_epochs = cli.ppo_epochs
    settings = {**vars(cli), "source_run": str(source), "source_update": options.source_update,
                "updates": options.updates, "resume_update": options.resume_update,
                "train_seed_start": first_seed,
                "evaluation_control": str(options.evaluation_control),
                "expert_phases": EXPERT_PHASES, "ppo": vars(ppo),
                "reward_mode": REWARD_MODE, "simultaneous_environment_resets": 8,
                "training_variant_counts": {expert: dict(Counter(name for name, _ in
                                           expert_cases(expert, seed_starts[expert], cli.episodes)))
                                            for expert in EXPERT_PHASES}}
    write_json(output / ("setting.json" if options.resume_update is None else f"resume_u{start:03d}.json"), settings)
    write_json(output / "final_spec.json", spec)
    baseline = json.loads((options.evaluation_control / "eval_u000" / "summary.json").read_text())
    source_evaluation = json.loads((source / f"eval_u{options.source_update:03d}" / "summary.json").read_text())
    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    assert not history or history[-1]["update"] == start
    for update in range(start + 1, options.updates + 1):
        record = {"update": update, "experts": {}}
        for expert, phase in EXPERT_PHASES.items():
            report = output / expert / f"update_u{update:03d}.json"
            # A completed expert and its optimizer survive a later expert's interruption.
            if report.exists():
                result = json.loads(report.read_text())
            else:
                print(json.dumps({"starting_expert": expert, "update": update,
                                  "seed_start": seed_starts[expert], "episodes": cli.episodes,
                                  "phase_checkpoints": phase_checkpoints}), flush=True)
                summary, trajectories = collect_batch(
                    cli, spec, phase_checkpoints, output / expert / f"train_u{update:03d}",
                    seed_starts[expert], expert=expert,
                )
                result = update_expert(cli, spec, expert, phase_checkpoints[phase], trajectories, update, output)
                result.update(update=update, expert=expert, rollout=summary, reward_mode=REWARD_MODE)
                del trajectories
                gc.collect()
                write_json(report, result)
                print(json.dumps({"expert_update_complete": result}), flush=True)
            phase_checkpoints[phase] = result["checkpoint"]
            seed_starts[expert] = result["rollout"]["next_seed"]
            record["experts"][expert] = result
            write_json(output / "phase_checkpoints.json", phase_checkpoints)
            from .plot_rl_training import plot_split_run
            print(json.dumps({"training_curve": plot_split_run(output, output / "plots")}), flush=True)
        evaluation, _ = collect_batch(cli, spec, phase_checkpoints, output / f"eval_u{update:03d}",
                                      SEED_START[cli.task])
        record.update(evaluation=evaluation,
                      development_gain_pp=100 * (evaluation["success_rate"] - baseline["success_rate"]),
                      gain_from_source_pp=100 * (evaluation["success_rate"] - source_evaluation["success_rate"]))
        history.append(record)
        write_json(history_path, history)
        print(json.dumps({"training_curve": plot_split_run(output, output / "plots")}), flush=True)
        print(json.dumps({"split_update_complete": record}), flush=True)


if __name__ == "__main__":
    main()
