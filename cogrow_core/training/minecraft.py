"""Schedule Minecraft PPO visits to the phases selected for one or more tasks."""
import json
import subprocess
import sys

from Minecraft.rl_bottleneck import INITIAL, REPO, suite_entries, task_output, train_task_pools
from Minecraft.rl_finetune import write_json


def train_suite(cli):
    entries = suite_entries()
    if cli.suite_task:
        entries = [entry for entry in entries if entry["task"] == cli.suite_task]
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
    # Child processes must see the same devices, seed and assets as the coordinator.
    shared = ["--output", str(cli.output), "--config", cli.config]
    for name in ("workers", "actor_count", "actor_device", "train_device", "reference_device",
                 "port_base", "jar", "steve", "seed"):
        shared.extend(["--" + name.replace("_", "-"), str(getattr(cli, name))])

    def launch(task, bottleneck_round):
        directory = task_output(cli.output, task, bottleneck_round).parent
        directory.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"starting_task": task, "target_update": 10,
                          "bottleneck_round": bottleneck_round}), flush=True)
        with (directory / f"{task}_to_u010.log").open("a") as log:
            result = subprocess.run([sys.executable, "-u", "-m", "Minecraft.rl_bottleneck",
                "--task", task, "--updates", "10", "--bottleneck-round", str(bottleneck_round),
                *shared],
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
                *shared],
                stdout=log, stderr=subprocess.STDOUT, cwd=REPO, check=True)

    train_task_pools(cli.output, entries, launch, evaluate, cli.task_updates)
