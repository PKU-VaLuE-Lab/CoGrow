"""Run the preregistered weak-start Sol study through held-out evaluation."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.holdout import WORLD_SEEDS, validate_world_seeds

PYTHON = sys.executable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--world-seeds", nargs=2, type=int, default=WORLD_SEEDS)
    parser.add_argument("--previous-online-root", type=Path)
    args = parser.parse_args()
    world_seeds = validate_world_seeds(args.world_seeds)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "study.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_args = ["--gpus", *map(str, args.gpus)]
    previous_args = (["--previous-online-root", str(args.previous_online_root.resolve())]
                     if args.previous_online_root is not None else [])
    commands = [
        ("training", [PYTHON, "-u", str(ROOT / "scripts/run_craftax_online.py"),
                      "--output", str(root), "--seeds", "0", "1", *gpu_args,
                      "--model", args.model, "--reasoning-effort", args.reasoning_effort,
                      "--review-policy", "adaptive", "--max-calls", "12",
                      "--review-interval", "50000000", "--allow-architecture-change",
                      *(["--resume"] if args.resume else [])]),
        ("final_evaluation", [PYTHON, "-u", str(ROOT / "scripts/run_craftax_online_final_eval.py"),
                              "--online-root", str(root), "--output", str(root / "final_tests"),
                              "--world-seeds", *map(str, world_seeds),
                              *previous_args,
                              *gpu_args]),
        ("report", [PYTHON, "-u", str(ROOT / "scripts/report_craftax_online.py"),
                    "--training-root", str(root), "--evaluations", str(root / "final_tests"),
                    "--world-seeds", *map(str, world_seeds),
                    *previous_args,
                    "--output", str(root / "report")]),
    ]
    for stage, command in commands:
        state = dict(stage=stage, status="running", command=command, started=time.time())
        (root / "study_status.json").write_text(json.dumps(state, indent=2)+"\n")
        print(json.dumps(state), flush=True)
        with (root / f"{stage}.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            state["pid"] = process.pid
            (root / "study_status.json").write_text(json.dumps(state, indent=2)+"\n")
            code = process.wait()
        state.update(status="failed" if code else "complete", returncode=code, ended=time.time())
        (root / "study_status.json").write_text(json.dumps(state, indent=2)+"\n")
        print(json.dumps(state), flush=True)
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
