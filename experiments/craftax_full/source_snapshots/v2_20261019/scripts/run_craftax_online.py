"""Run the weak-start online BEAT and its matched frozen-controller control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.parameters import PPO

TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
# Strongest prior reference rates from the previous benchmark table.
REFERENCE_TARGETS = {
    "collect_diamond": 0.275390625,
    "enter_dungeon": 0.79296875,
    "unlock_gnomish_ladder": 0.0586,
    "enter_gnomish_mines": 0.0117,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/beat_online_weak_prior_20261019")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--arms", nargs="+", choices=["online", "fixed"], default=["online", "fixed"])
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--total-frames", type=int, default=800_000_000)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--allow-architecture-change", action="store_true")
    parser.add_argument("--include-reference-targets", action="store_true")
    parser.add_argument("--fixed-review-schedule", action="store_true")
    parser.add_argument("--review-policy", choices=("legacy", "adaptive"), default="legacy")
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--first-review", type=int, default=50_000_000)
    parser.add_argument("--review-interval", type=int, default=250_000_000)
    parser.add_argument("--minimum-post-review", type=int, default=100_000_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-policy-resume", action="store_true")
    parser.add_argument("--python", type=Path,
        default=Path("/home/hekaichen/anaconda3/envs/heuristic-agent-diamond/bin/python"))
    args = parser.parse_args()
    jobs = Queue()
    failures = []
    for seed in args.seeds:
        for arm in args.arms:
            for task in args.tasks:
                jobs.put((seed, arm, task))

    def worker(gpu):
        while True:
            try:
                seed, arm, task = jobs.get_nowait()
            except Empty:
                return
            directory = args.output.resolve() / arm / task / f"s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            manifest_path = directory / "manifest.json"
            existing = manifest_path.exists() or (directory / "recovery.msgpack").exists()
            if existing:
                if not args.resume:
                    raise FileExistsError(f"Existing run: {directory}; pass --resume")
                if manifest_path.exists() and json.loads(manifest_path.read_text())["status"] == "total_budget_exhausted":
                    print(json.dumps(dict(event="already_complete", directory=str(directory))), flush=True)
                    continue
            config = dict(PPO, seed=seed, evaluation_seed=70_000_000+10_000*seed,
                total_frames=args.total_frames, add_native_reward=task != "collect_diamond",
                reward_clip=None, kill_progress_scale=1.0, goal_completion_bonus=0.0,
                replay_internal_skill_entries=False, collect_online_diagnostics=True)
            config_path = directory / "config.json"
            if not existing:
                config_path.write_text(json.dumps(config, indent=2)+"\n")
            command = ["taskset", "-c", f"{gpu*16}-{gpu*16+15}", str(args.python), "-u", "-m", "beat.craftax.online",
                "--config", str(config_path),
                "--skills", str(ROOT / "assets/craftax/initial" / f"{task}.json"),
                "--prior", str(ROOT / "assets/craftax/priors" / f"{task}.md"),
                "--output-dir", str(directory), "--model", args.model if arm == "online" else "",
                "--reasoning-effort", args.reasoning_effort,
                "--max-calls", str(args.max_calls), "--review-interval", str(args.review_interval),
                "--first-review", str(args.first_review), "--minimum-post-review", str(args.minimum_post_review),
                "--review-policy", args.review_policy]
            if args.resume and existing:
                command.append("--resume")
                if args.allow_policy_resume:
                    command.append("--allow-policy-resume")
            if args.allow_architecture_change:
                command.append("--allow-architecture-change")
            if args.fixed_review_schedule and arm == "online":
                command.append("--fixed-review-schedule")
            if args.include_reference_targets and arm == "online":
                command.extend(["--performance-target", str(REFERENCE_TARGETS[task])])
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
                XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
            if not (directory / "provenance.json").exists():
                sources = [*sorted((ROOT / "beat/craftax").glob("*.py")), ROOT / "beat/planner.py",
                           ROOT / "assets/craftax/online_interface.txt",
                           ROOT / "assets/craftax/observation_contract.txt",
                           ROOT / "assets/craftax/initial" / f"{task}.json",
                           ROOT / "assets/craftax/priors" / f"{task}.md"]
                provenance = dict(command=command, model=args.model if arm == "online" else None,
                                  reasoning_effort=args.reasoning_effort if arm == "online" else None,
                                  sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                          for p in sources})
                (directory / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
            print(json.dumps(dict(event="launch", gpu=gpu, task=task, seed=seed, arm=arm)), flush=True)
            with (directory / "train.log").open("a" if existing else "w") as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(json.dumps(dict(event="finished", gpu=gpu, task=task, seed=seed,
                arm=arm, returncode=result.returncode)), flush=True)
            if result.returncode:
                failures.append(str(directory))
                return

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))
    if failures:
        raise SystemExit(f"Failed runs: {failures}")


if __name__ == "__main__":
    main()
