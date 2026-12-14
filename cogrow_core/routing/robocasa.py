"""Map kitchen tasks to the training stages used in the nine-task study."""
from pathlib import Path

from experiments.robocasa_paper.paper_runtime import FRESH, TASKS as KITCHEN_TASKS, TWO_STAGE

from . import ROOT, Command, evaluate_policy as evaluate

TASKS = ("CloseMicrowave", *(task for task in KITCHEN_TASKS if task != "CloseMicrowave"))
METHODS = ("cogrow", "ppo-prior", "pqn-ac", "ppo")
EPISODES = 64
# Training uses one fixed learner seed. Evaluation selects an independent seed block.
TRAINING_SEED = 0
PAPER = Path("experiments/robocasa_paper")


def train(job):
    if job.seed != TRAINING_SEED:
        raise ValueError("The published RoboCasa training protocols use learner seed 0.")
    flags = ["--task", job.task, "--method", job.method]
    final = job.train_dir / "final"
    if (job.task, job.method) in FRESH:
        return [Command(ROOT, [PAPER / "variants/run.py", *flags, "--output", final])]
    initial = job.train_dir / "initial"
    stages = [Command(ROOT, [PAPER / "train.py", *flags, "--output", initial])]
    extend = [PAPER / "variants/extend.py", *flags, "--parent", initial]
    if job.task in TWO_STAGE and job.method == "cogrow":
        intermediate = job.train_dir / "intermediate"
        stages.append(Command(ROOT, [*extend, "--output", intermediate]))
        extend += ["--previous", intermediate]
    stages.append(Command(ROOT, [*extend, "--output", final]))
    return stages
