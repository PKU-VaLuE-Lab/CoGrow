"""Evaluate weak-start online BEAT and fixed baselines on fresh Craftax worlds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.holdout import WORLD_SEEDS, validate_result, validate_world_seeds

BASELINES = ROOT / "runs/full_craftax_all_methods_2seed_20261016"
ONLINE = ROOT / "runs/beat_online_weak_prior_20261019"
ENGINEERED = ROOT / "runs/beat_improvement_20261018/confirmation"
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
NATIVE = {"ppo", "pqn", "sac", "grpo", "weak_prior"}


def build_jobs(root, online_root=ONLINE, world_seeds=WORLD_SEEDS, previous_online_root=None):
    world_seeds = validate_world_seeds(world_seeds)
    if previous_online_root is not None:
        previous_online_root = Path(previous_online_root).resolve()
        if previous_online_root == Path(online_root).resolve():
            raise ValueError("Previous online reference must be a distinct study")
    jobs = []

    def add(method, task, seed, world_index, selection, output):
        jobs.append(([
            sys.executable, "-u",
            str(ROOT / "scripts/evaluate_craftax_frozen.py"), "--method", method,
            "--task", task, *map(str, selection), "--world-seed", str(world_seeds[world_index]),
            "--holdout-index", str(world_index), "--episodes", "1024", "--output", str(output),
        ], output))

    with (BASELINES / "per_seed_results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            method, task, seed = row["method"], row["task"], int(row["seed"])
            run = BASELINES / method / "shared" / f"s{seed}" if method in NATIVE else BASELINES / method / task / f"s{seed}"
            if method in NATIVE:
                best = json.loads((run / task / "best.json").read_text())
                config = run / ("config.json" if method == "pqn" else "run_manifest.json")
                selection = ["--checkpoint", best["checkpoint"], "--config", config]
            else:
                selection = ["--best-manifest", run / "best_manifest.json"]
                if method == "arm_fm":
                    selection += ["--machine", run / "inputs/reward_machine.json"]
            add(method, task, seed, seed, selection,
                root / "baselines" / method / task / f"s{seed}.json")

    for arm in ("online", "fixed"):
        for task in TASKS:
            for seed in (0, 1):
                run = online_root / arm / task / f"s{seed}"
                manifest = json.loads((run / "manifest.json").read_text())
                if manifest["status"] != "total_budget_exhausted" or manifest["total_frames"] != 799_997_952:
                    raise ValueError(f"Training is incomplete: {run}")
                add("beat", task, seed, seed, ["--best-manifest", run / "best_manifest.json"],
                    root / arm / task / f"s{seed}.json")

    recipes = json.loads((ENGINEERED / "selected_recipes.json").read_text())
    for task in TASKS:
        run_variant = recipes[task]
        for holdout_index, train_seed in enumerate((2, 3)):
            run = ENGINEERED / run_variant / task / f"s{train_seed}"
            add("beat", task, train_seed, holdout_index,
                ["--best-manifest", run / "best_manifest.json"],
                root / "beat_prior_engineered" / task / f"h{holdout_index}.json")
    if previous_online_root is not None:
        for task in TASKS:
            for seed in (0, 1):
                run = previous_online_root / "online" / task / f"s{seed}"
                manifest = json.loads((run / "manifest.json").read_text())
                if (manifest["status"] != "total_budget_exhausted"
                        or manifest["total_frames"] != 799_997_952
                        or not manifest.get("continuation_is_exact", False)):
                    raise ValueError(f"Previous online training is incomplete: {run}")
                add("beat", task, seed, seed, ["--best-manifest", run / "best_manifest.json"],
                    root / "previous_online" / task / f"s{seed}.json")
    return jobs


def validate_cached_result(output, command, world_seeds=WORLD_SEEDS):
    result = json.loads(output.read_text())
    validate_result(result, world_seeds)
    expected = {
        "method": command[command.index("--method")+1],
        "task": command[command.index("--task")+1],
        "holdout_index": int(command[command.index("--holdout-index")+1]),
        "world_seed": int(command[command.index("--world-seed")+1]),
        "episodes": int(command[command.index("--episodes")+1]),
    }
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError(f"cached evaluation does not match its job: {output}")
    for flag, key in (("--best-manifest", "best_manifest"), ("--checkpoint", "checkpoint"),
                      ("--config", "config")):
        if flag in command:
            declared = result.get(key)
            selected = Path(command[command.index(flag)+1]).resolve()
            if not isinstance(declared, str) or not declared or Path(declared).resolve() != selected:
                raise ValueError(f"cached evaluation does not match selected policy source: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ONLINE / "final_tests")
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--online-root", type=Path, default=ONLINE)
    parser.add_argument("--previous-online-root", type=Path,
                        help="Also evaluate a completed earlier online study on these same fresh cohorts.")
    parser.add_argument("--world-seeds", nargs=2, type=int, default=WORLD_SEEDS)
    args = parser.parse_args()
    world_seeds = validate_world_seeds(args.world_seeds)
    root = args.output.resolve()
    jobs = build_jobs(root, args.online_root.resolve(), world_seeds, args.previous_online_root)
    queue = Queue()
    for command, output in jobs:
        if output.exists():
            validate_cached_result(output, command, world_seeds)
        else:
            queue.put((command, output))
    failed = []
    print(json.dumps(dict(event="evaluation_queue", total=len(jobs), pending=queue.qsize(),
                          worlds=world_seeds, episodes=1024)), flush=True)

    def worker(gpu):
        while True:
            try:
                command, output = queue.get_nowait()
            except Empty:
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            print(json.dumps(dict(event="eval_start", gpu=gpu, output=str(output))), flush=True)
            with output.with_suffix(".log").open("w") as log:
                code = subprocess.run(["taskset", "-c", f"{gpu*16}-{gpu*16+15}", *command],
                                      cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            print(json.dumps(dict(event="eval_end", gpu=gpu, output=str(output), returncode=code)), flush=True)
            if code:
                failed.append(str(output))
                return

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))
    if failed:
        raise SystemExit(f"{len(failed)} final evaluations failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
