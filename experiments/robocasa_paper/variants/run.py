"""Run the paper's matched-sampler microwave and reachable-knob stove experiments."""

import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paper_runtime import activate

VARIANTS = {
    ("OpenMicrowave", "cogrow"): ("microwave", 800_000),
    ("TurnOffStove", "cogrow"): ("stove", 1_000_000),
    ("TurnOffStove", "ppo-prior"): ("stove_prior", 1_000_000),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("OpenMicrowave", "TurnOffStove"), required=True)
    parser.add_argument("--method", choices=("cogrow", "ppo-prior"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument(
        "--steps", type=int, help="stop after this many interactions, rounded up to a rollout"
    )
    parser.add_argument("--model", default="gpt-6-astra", help="planner model for CoGrow")
    parser.add_argument(
        "--recovery-dir",
        type=Path,
        help="OpenMicrowave archive containing the interrupted model, settings and parent manifest",
    )
    parser.add_argument(
        "--history",
        type=Path,
        help="associated OpenMicrowave run directory with episode, PPO and planner evidence logs",
    )
    args = parser.parse_args()
    selected = VARIANTS.get((args.task, args.method))
    if selected is None:
        parser.error("OpenMicrowave PPO prior uses the initial trainer followed by extend.py")
    name, paper_budget = selected
    folder = HERE / name
    protocol = json.loads((folder / "protocol.json").read_text())
    stop_at = paper_budget if args.steps is None else args.steps
    if not 0 < stop_at <= protocol["total_steps"]:
        parser.error("--steps must be positive and within the protocol horizon")
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.recovery_dir or args.history:
        if name != "microwave" or not (args.recovery_dir and args.history):
            parser.error("--recovery-dir and --history belong together on the OpenMicrowave CoGrow run")
        if stop_at <= 631808:
            parser.error("the recovery stop point must exceed 631,808 interactions")
    activate(args.task)
    sys.path.insert(0, str(folder))
    launch = importlib.import_module("train").main
    if args.recovery_dir:
        from recovery import Recovery

        launch(args.output, stop_at, args.model, recovery=Recovery(args.recovery_dir, args.history))
    else:
        launch(args.output, stop_at, args.model)


if __name__ == "__main__":
    main()
