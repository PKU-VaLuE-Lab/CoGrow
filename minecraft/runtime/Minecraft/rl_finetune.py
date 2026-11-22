"""Fine-tune per-phase STEVE-1 heads on a frozen main-table ROOT spec."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from self_evolution.components.rl.backends.minestudio.model.vpt_actor import save_checkpoint
from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor
from self_evolution.components.rl.backends.minestudio.training.ppo import (
    concat_ppo_trajectories, train_ppo_policy,
)
from self_evolution.components.rl.backends.minestudio.training.vpt_actor_rl import (
    _build_policy_optimizers, _init_pretrained_kl_policy, _init_train_vpt_policy,
    _prepare_optimizer_hparams_after_resume,
    build_parser, save_optimizer_checkpoint,
)
from self_evolution.components.spec_modes.tree.model import build_tree_index

from .extra_baselines import SEED_START, case_for, variants
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode
from .rl_trajectory import REWARD_MODE


TASKS = (
    "bucket", "iron_nugget", "shield_tree_routes8", "tripwire_hook_tree8",
    "jukebox_tree_routes8", "crossbow_combat16",
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def capture_training_rng(devices: tuple[str, ...]) -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": {device: torch.cuda.get_rng_state(device) for device in dict.fromkeys(devices)
                 if device.startswith("cuda")},
    }


def restore_training_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    for device, value in state["cuda"].items():
        torch.cuda.set_rng_state(value, device)


def training_args(cli, spec: dict) -> SimpleNamespace:
    config = yaml.safe_load(Path(cli.config).read_text())
    values = {action.dest: action.default for action in build_parser()._actions}
    for section in ("algorithm", "trainer"):
        for key, value in config["rl"][section]["arguments"].items():
            values[key.removeprefix("--").replace("-", "_")] = value
    values.update(
        policy_backend="steve1", steve1_model_path=cli.steve,
        vpt_model_path=None, vpt_weights_path=None, checkpoint=None,
        rl_algorithm="ppo", policy_train_scope=cli.train_scope,
        task_head_count=len(spec["phases"]),
        task_head_target_count_dim=max(4, max(int(p["count"]) for p in spec["phases"])),
        train_device=cli.train_device, pretrained_kl_device=cli.reference_device,
        minimum_episodes_per_update=cli.episodes,
        reserve_cuda_memory_gb_per_gpu="0", torch_threads=1,
    )
    return SimpleNamespace(**values)


def batch_variants(task: str, collect: bool) -> tuple[str, ...]:
    if collect and task == "bucket":
        return ("vein",)
    if collect and task == "iron_nugget":
        return ("ore", "block")
    return variants(task)


def batch_cases(task: str, seed_start: int, episodes: int, collect: bool) -> list[tuple[str, int]]:
    names = batch_variants(task, collect)
    counts = {name: episodes // len(names) for name in names}
    if collect and task == "shield_tree_routes8":
        assert episodes % 16 == 0, "Shield training needs complete 16-episode cycles"
        # Half world-iron starts; half carried-iron wood starts, biased toward wide trees.
        counts = {name: episodes // 16 * (
                      4 if name.startswith("iron_world__") else
                      0 if name.startswith("iron_ore__") else
                      3 if name.endswith("tree_wide") else 1)
                  for name in names}
    # Count seeds separately per variant so weighted sampling never repeats an output path.
    return [(name, seed_start + index) for index in range(max(counts.values()))
            for name in names if index < counts[name]]


def episode_payload(cli, spec, checkpoint, directory, index, case, collect, *,
                    phase_checkpoints=None, checkpoint_actor_map=None, collect_phases=None,
                    payload_options=None):
    return {
        "method": "root", "task": cli.task, "case": case,
        "root_spec": spec, "episode_index": index, "output": str(directory),
        "jar": cli.jar, "proxy": "", "workers": cli.workers,
        "port_base": cli.port_base, "port_pool_size": cli.workers * 3,
        "structured_only": True, "save_feedback_frame": False,
        "rl_checkpoint": str(checkpoint),
        "phase_head_indices": {p["name"]: i for i, p in enumerate(spec["phases"])},
        "collect_rl": collect, "policy_train_scope": cli.train_scope,
        "phase_checkpoints": phase_checkpoints or {},
        "central_vpt_checkpoint_actor_map": checkpoint_actor_map or {},
        "collect_phases": collect_phases,
        **(payload_options or {}),
    }


def batch(cli, spec, checkpoint, directory, seed_start, episodes, collect, executor, *,
          cases=None, phase_checkpoints=None, checkpoint_actor_map=None, collect_phases=None,
          payload_options=None):
    if cases is None:
        cases = batch_cases(cli.task, seed_start, episodes, collect)
        names = batch_variants(cli.task, collect)
    else:
        names = tuple(dict.fromkeys(name for name, _ in cases))
    futures = []
    for index, (variant, seed) in enumerate(cases):
        futures.append(executor.submit(run_episode, episode_payload(
            cli, spec, checkpoint, directory / f"{variant}_{seed}", index,
            case_for(cli.task, seed, variant), collect,
            phase_checkpoints=phase_checkpoints, checkpoint_actor_map=checkpoint_actor_map,
            collect_phases=collect_phases, payload_options=payload_options)))
    rows, trajectories = [], []
    for future in as_completed(futures):
        row = future.result()
        trajectories.extend(row.pop("trajectories", []))
        rows.append(row)
        print(json.dumps({
            "batch": directory.name, "finished": len(rows), "episodes": episodes,
            "successes": sum(r["success"] for r in rows),
        }), flush=True)
    summary = {
        "episodes": len(rows), "successes": sum(r["success"] for r in rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "environment_steps": sum(r["steps"] for r in rows),
        "checkpoint": str(checkpoint), "seed_start": seed_start,
        "variants": names, "next_seed": max(seed for _, seed in cases) + 1,
        "codex_calls": sum(r["codex_calls"] for r in rows),
    }
    if phase_checkpoints:
        summary["phase_checkpoints"] = phase_checkpoints
    summary["by_variant"] = {
        name: {
            "episodes": sum(r["case"]["start_variant"] == name for r in rows),
            "successes": sum(r["success"] for r in rows if r["case"]["start_variant"] == name),
        }
        for name in names
    }
    if collect:
        summary["by_phase"] = {}
        for phase in sorted({t["phase"] for t in trajectories}):
            selected = [t for t in trajectories if t["phase"] == phase]
            rewards = [t["episode_score"] for t in selected]
            summary["by_phase"][phase] = {
                "sequences": len(selected),
                "transitions": sum(len(t["trajectory"]["reward"]) for t in selected),
                "reward_sum": float(sum(rewards)),
                "reward_mean": float(np.mean(rewards)),
                "reward_std": float(np.std(rewards)),
            }
    write_json(directory / "summary.json", summary)
    return summary, trajectories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume-update", type=int)
    parser.add_argument("--evaluation-control",
                        help="directory for corrected-executor u000 evaluation; preserve the original control")
    parser.add_argument("--config", default="self_evolution/config/minestudio_jarvis_wood_dense_safe.yaml")
    parser.add_argument("--train-scope", choices=("full_vpt", "task_heads"), default="full_vpt")
    parser.add_argument("--updates", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--confirmation-episodes", type=int, default=128,
                        help="extra paired confirmation cases; 0 skips this optional evaluation")
    parser.add_argument("--workers", type=int, choices=(32,), default=32)
    parser.add_argument("--actor-count", type=int, default=2)
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--train-device", default="cuda:6")
    parser.add_argument("--reference-device", default="cuda:0")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--port-base", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    cli = parser.parse_args()
    # Read the supplied final spec before creating outputs or loading the model.
    spec = json.loads(Path(cli.spec).read_text())
    build_tree_index(spec)
    for size in (cli.episodes, cli.eval_episodes):
        if size <= 0 or size % len(variants(cli.task)):
            parser.error("episode counts must include complete, balanced variant cycles")
    if cli.confirmation_episodes < 0 or cli.confirmation_episodes % len(variants(cli.task)):
        parser.error("confirmation episodes must be zero or complete, balanced variant cycles")
    output = Path(cli.output)
    if output.exists() and cli.resume_update is None:
        parser.error("use a new output directory to preserve previous runs")
    output.mkdir(parents=True, exist_ok=True)
    args = training_args(cli, spec)
    training_counts = dict(Counter(name for name, _ in batch_cases(cli.task, 0, cli.episodes, True)))
    if cli.resume_update is None:
        write_json(output / "final_spec.json", spec)
    else:
        assert spec == json.loads((output / "final_spec.json").read_text())
    settings_name = "setting.json" if cli.resume_update is None else f"resume_u{cli.resume_update:03d}.json"
    write_json(output / settings_name, {
        **vars(cli), "ppo": vars(args),
        "simultaneous_environment_resets": 8,
        "training_variants": batch_variants(cli.task, True),
        "training_variant_counts": training_counts,
        "phase_head_indices": {p["name"]: i for i, p in enumerate(spec["phases"])},
        "reward": "0.8 * new best capped inventory progress / target + 0.2 * first phase completion",
        "reward_mode": REWARD_MODE,
        "checkpoint_selection": "predeclared final update; intermediate evaluations are diagnostic",
        "train_seed_start": SEED_START[cli.task] + 1_000_000,
        "confirmation_seed_start": SEED_START[cli.task] + 2_000_000,
    })
    # Stagger client startup after observed GLFW failures; keep 32 rollout workers.
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    torch.set_num_threads(1)
    torch.manual_seed(cli.seed + (cli.resume_update or 0))
    np.random.seed(cli.seed + (cli.resume_update or 0))
    checkpoint = (output / "checkpoints" / f"u{cli.resume_update:03d}.pt"
                  if cli.resume_update is not None else None)
    policy = _init_train_vpt_policy(args, cli.train_device, checkpoint_path=checkpoint)
    # Match the successful zero-critic initialization in the dense-safe pilots.
    if cli.resume_update is None:
        with torch.no_grad():
            for key, value in policy.state_dict().items():
                if key.startswith("value_head.") or (key.startswith("task_heads.") and ".value." in key):
                    value.zero_()
    reference = _init_pretrained_kl_policy(args, cli.train_device)
    optimizers = _build_policy_optimizers(policy, args)
    resumed_rng = None
    if cli.resume_update is not None:
        saved = torch.load(checkpoint.with_suffix(".optimizer.pt"), map_location="cpu", weights_only=False)
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizer_state_dicts"][name])
        # Existing first-pass checkpoints predate RNG-state saving.
        resumed_rng = saved["metadata"].get("rng_state")
        del saved
        optimizer_resume = _prepare_optimizer_hparams_after_resume(
            optimizers, args, {"optimizer_resumed": True})
        print(json.dumps({"resumed_update": cli.resume_update, "optimizer_resumed": True,
                          **optimizer_resume,
                          "optimizer_param_groups": [
                              {"name": group["name"], "lr": group["lr"]}
                              for group in optimizers["policy"].param_groups],
                          "training_variants": batch_variants(cli.task, True),
                          "training_variant_counts": training_counts}), flush=True)

    def save(update):
        checkpoint = output / "checkpoints" / f"u{update:03d}.pt"
        save_checkpoint(checkpoint, vpt_policy=policy, vpt_train_scope=cli.train_scope,
                        include_value_head=True,
                        metadata={"task": cli.task, "update": update, "reward_mode": REWARD_MODE})
        save_optimizer_checkpoint(checkpoint.with_suffix(".optimizer.pt"), optimizers, {
            "update": update, "reward_mode": REWARD_MODE,
            "rng_state": capture_training_rng((cli.train_device, cli.reference_device)),
        })
        return checkpoint

    initial = output / "checkpoints" / "u000.pt"
    if cli.resume_update is None:
        checkpoint = save(0)
        history = []
        seed_start = SEED_START[cli.task] + 1_000_000
    elif cli.resume_update == 0:
        # Iron Nugget was interrupted during its initial evaluation, before PPO.
        assert not (output / "history.json").exists()
        history = []
        seed_start = SEED_START[cli.task] + 1_000_000
    else:
        history = json.loads((output / "history.json").read_text())
        assert history[-1]["update"] == cli.resume_update
        last = history[-1]["rollout"]
        seed_start = last.get("next_seed", last["seed_start"] + last["episodes"] // len(variants(cli.task)))
    with rollout_executor(actor_args(cli), cli.workers) as executor:
        control = Path(cli.evaluation_control) if cli.evaluation_control else output
        baseline_directory = control / "eval_u000"
        if cli.resume_update in (None, 0) or (cli.evaluation_control and not (baseline_directory / "summary.json").exists()):
            baseline, _ = batch(cli, spec, initial, baseline_directory, SEED_START[cli.task],
                                cli.eval_episodes, False, executor)
        else:
            baseline = json.loads((baseline_directory / "summary.json").read_text())
        if cli.resume_update is not None:
            if resumed_rng is not None:
                restore_training_rng(resumed_rng)
            print(json.dumps({"training_rng_restored": resumed_rng is not None}), flush=True)
        for update in range((cli.resume_update or 0) + 1, cli.updates + 1):
            summary, trajectories = batch(cli, spec, checkpoint, output / f"train_u{update:03d}",
                                          seed_start, cli.episodes, True, executor)
            seed_start = summary["next_seed"]
            data, collection_metrics = concat_ppo_trajectories(trajectories, args)
            if data is None:
                raise RuntimeError("the frozen spec produced no RL transitions")
            args.pretrained_kl_coef = float(training_args(cli, spec).pretrained_kl_coef) * args.pretrained_kl_coef_decay ** (update - 1)
            metrics = train_ppo_policy(policy, "policy", data, args, cli.train_device,
                                       optimizers["policy"], reference_policy=reference)
            checkpoint = save(update)
            record = {"update": update, "rollout": summary, "collection": collection_metrics,
                      "ppo": metrics, "reward_mode": REWARD_MODE}
            if cli.evaluation_control:
                record["evaluation_control"] = str(control)
            del data, trajectories
            if update % cli.eval_every == 0 or update == cli.updates:
                evaluation, _ = batch(cli, spec, checkpoint, output / f"eval_u{update:03d}",
                                      SEED_START[cli.task], cli.eval_episodes, False, executor)
                record["evaluation"] = evaluation
                record["development_gain_pp"] = 100 * (evaluation["success_rate"] - baseline["success_rate"])
            history.append(record)
            write_json(output / "history.json", history)
            print(json.dumps({"update_complete": update, "metrics": record}), flush=True)
            from .plot_rl_training import plot_run
            print(json.dumps({"training_curve": plot_run(output, output / "plots")}), flush=True)
        if cli.confirmation_episodes == 0:
            print(json.dumps({"task_complete": cli.task,
                              "development_gain_pp": history[-1]["development_gain_pp"],
                              "confirmation": None}), flush=True)
            return
        confirmation = {}
        for label, model in (("initial", initial), ("final", checkpoint)):
            confirmation[label], _ = batch(
                cli, spec, model, output / f"confirmation_{label}",
                SEED_START[cli.task] + 2_000_000, cli.confirmation_episodes, False, executor,
            )
        confirmation["gain_pp"] = 100 * (confirmation["final"]["success_rate"] - confirmation["initial"]["success_rate"])
        write_json(output / "confirmation.json", confirmation)
        print(json.dumps({"task_complete": cli.task, "confirmation": confirmation}), flush=True)


if __name__ == "__main__":
    main()
