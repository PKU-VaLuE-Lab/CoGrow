"""Route each kitchen task to the stages used for the nine-task comparison."""
import sys
from pathlib import Path

from cogrow_core.routing import ROOT
from experiments.robocasa_paper.paper_runtime import FRESH, TASKS as KITCHEN_TASKS, TWO_STAGE

TASKS = ("CloseMicrowave", *(task for task in KITCHEN_TASKS if task != "CloseMicrowave"))
METHODS = ("cogrow", "ppo-prior", "pqn-ac", "ppo")
PAPER = Path("experiments/robocasa_paper")


def build(args):
    flags = ["--task", args.task, "--method", args.method]
    if args.action == "evaluate":
        return [(ROOT, [sys.executable, "-m", "cogrow_core.evaluation.robocasa", *flags,
                        "--checkpoint", str(args.checkpoint), "--output", str(args.output),
                        "--seed", str(args.seed), "--episodes", str(args.episodes or 64)])]
    if args.seed != 0:
        raise ValueError("The published RoboCasa training protocols use learner seed 0.")
    if (args.task, args.method) in FRESH:
        return [(ROOT, [sys.executable, str(PAPER / "variants/run.py"), *flags,
                        "--output", str(args.output / "final")])]
    initial = args.output / "initial"
    stages = [(ROOT, [sys.executable, str(PAPER / "train.py"), *flags, "--output", str(initial)])]
    extend = [sys.executable, str(PAPER / "variants/extend.py"), *flags, "--parent", str(initial)]
    if args.task in TWO_STAGE and args.method == "cogrow":
        intermediate = str(args.output / "intermediate")
        stages.append((ROOT, [*extend, "--output", intermediate]))
        extend += ["--previous", intermediate]
    stages.append((ROOT, [*extend, "--output", str(args.output / "final")]))
    return stages
