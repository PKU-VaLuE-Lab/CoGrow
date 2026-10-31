"""Reuse a held-out result when continuation selects the identical checkpoint."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        return
    best = json.loads((args.run / "best_manifest.json").read_text())
    if args.reuse and args.reuse.exists():
        previous = json.loads(args.reuse.read_text())
        if (previous["checkpoint"] == best["latest_checkpoint"]
                and previous["episodes"] == 1024
                and previous["world_seed"] == 110_000_000 + args.seed * 10_000):
            args.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.reuse, args.output)
            print(json.dumps(dict(event="heldout_reused", task=args.task, seed=args.seed)), flush=True)
            return
    source = (ROOT / "runs/beat_online_weak_prior_sol_v2_candidate_20261019/source"
              if args.method == "v2" else ROOT)
    command = [sys.executable, "-u", str(source / "scripts/evaluate_craftax_frozen.py"),
               "--method", "beat" if args.method == "v2" else args.method,
               "--task", args.task, "--best-manifest", str(args.run / "best_manifest.json"),
               "--world-seed", str(110_000_000 + args.seed * 10_000),
               "--holdout-index", str(args.seed), "--episodes", "1024",
               "--output", str(args.output)]
    if args.method == "arm_fm":
        # ARM's training adapter annotates the final manifest; a newly selected
        # best manifest may not include the frozen reward-machine path itself.
        manifest = json.loads((args.run / "manifest.json").read_text())
        machine = Path(best.get("reward_machine") or manifest["reward_machine"])
        if not machine.is_file():
            raise FileNotFoundError(f"ARM-FM's frozen reward machine is missing: {machine}")
        command.extend(["--machine", str(machine.resolve())])
    subprocess.run(command, cwd=source, check=True)


if __name__ == "__main__":
    main()
