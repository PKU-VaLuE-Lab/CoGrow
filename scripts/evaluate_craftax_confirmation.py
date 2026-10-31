"""Evaluate frozen Craftax selections after both confirmation seeds complete.

--list-only prints commands without importing JAX, loading checkpoints or
creating worlds. Baseline seeds 0/1 pair with improved seeds 2/3 on the two
fixed holdouts; every policy receives 1024 worlds. Existing results are skipped.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "runs/full_craftax_all_methods_2seed_20261016"
CONFIRMATION = ROOT / "runs/beat_improvement_20261018/confirmation"
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
NATIVE = {"ppo", "pqn", "sac", "grpo", "weak_prior"}
WORLD_SEEDS = (90_000_000, 90_010_000)
COMPLETE_FRAMES = 799_997_952


def build_jobs(tasks, baselines, confirmation, tests):
    recipes = json.loads((confirmation / "selected_recipes.json").read_text())
    jobs, pending = [], []

    def add(method, task, seed, holdout_index, selected):
        output = tests / method / task / f"s{seed}.json"
        command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_craftax_frozen.py"),
                   "--method", "beat" if method == "beat_improved" else method,
                   "--task", task, *map(str, selected), "--world-seed", str(WORLD_SEEDS[holdout_index]),
                   "--holdout-index", str(holdout_index), "--episodes", "1024", "--output", str(output)]
        jobs.append((command, output))

    with (baselines / "per_seed_results.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            method, task, seed = row["method"], row["task"], int(row["seed"])
            if task not in tasks:
                continue
            if method in NATIVE:
                run = baselines / method / "shared" / f"s{seed}"
                best = json.loads((run / task / "best.json").read_text())
                selected_frames = best["frames"]
                config = run / ("config.json" if method == "pqn" else "run_manifest.json")
                selected = ["--checkpoint", best["checkpoint"], "--config", config]
            else:
                run = baselines / method / task / f"s{seed}"
                manifest = run / "best_manifest.json"
                best = json.loads(manifest.read_text())
                selected_frames = best["total_frames"]
                selected = ["--best-manifest", manifest]
                if method == "arm_fm":
                    selected += ["--machine", run / "inputs/reward_machine.json"]
            if selected_frames != int(row["selected_frames"]):
                raise ValueError(f"Frozen checkpoint selection changed: {method}/{task}/s{seed}")
            add(method, task, seed, seed, selected)

    for task in tasks:
        if task not in recipes:
            pending.append(f"{task}: recipe not selected")
            continue
        for holdout_index, seed in enumerate((2, 3)):
            run = confirmation / recipes[task] / task / f"s{seed}"
            path = run / "manifest.json"
            manifest = json.loads(path.read_text()) if path.exists() else {}
            if (manifest.get("status") != "total_budget_exhausted"
                    or manifest.get("total_frames", 0) < COMPLETE_FRAMES):
                pending.append(f"{task}/s{seed}: {manifest.get('status', 'not started')}, "
                               f"frames={manifest.get('total_frames', 0)}")
            add("beat_improved", task, seed, holdout_index,
                ["--best-manifest", run / "best_manifest.json"])
    return jobs, pending


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    parser.add_argument("--confirmation", type=Path, default=CONFIRMATION)
    parser.add_argument("--tests", type=Path,
                        help="Defaults to <confirmation>/final_tests.")
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args(argv)
    confirmation = args.confirmation.resolve()
    tests = args.tests.resolve() if args.tests else confirmation / "final_tests"
    jobs, pending = build_jobs(args.tasks, args.baselines.resolve(), confirmation, tests)
    if args.list_only:
        for command, output in jobs:
            print(f"# {'EXISTS (skip)' if output.exists() else 'PLANNED'} {output}")
            print(shlex.join(command))
        print(f"# {len(jobs)} commands; GPUs {args.gpus}; one evaluation per GPU at a time.")
        for reason in pending:
            print(f"# BLOCKED: {reason}")
        return 0
    if pending:
        raise SystemExit("No evaluations started; both confirmation seeds must finish:\n"
                         + "\n".join(pending))

    queue = Queue()
    for command, output in jobs:
        if output.exists():
            print(f"SKIP existing {output}", flush=True)
        else:
            queue.put((command, output))

    def worker(gpu):
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1")
        while True:
            try:
                command, output = queue.get_nowait()
            except Empty:
                return
            output.parent.mkdir(parents=True, exist_ok=True)
            print(f"START gpu={gpu} {shlex.join(command)}", flush=True)
            with output.with_suffix(".log").open("w") as log:
                subprocess.run(["taskset", "-c", f"{gpu * 16}-{gpu * 16 + 15}", *command],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"FINISH gpu={gpu} {output}", flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        list(executor.map(worker, args.gpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
