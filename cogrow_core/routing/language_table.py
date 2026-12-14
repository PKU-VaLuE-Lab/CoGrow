"""Language Table trains a single policy and saves its matching curriculum."""
from . import ROOT, Command, evaluate_policy as evaluate

TASKS = ("block_to_absolute", "block_to_block", "block_to_reloc", "separate_blocks")
METHODS = ("cogrow", "ppo", "sac")
EPISODES = 64


def train(job):
    return [Command(ROOT / "language_table", [
        "-m", "cogrow.language_table.train", "--task", job.task, "--method", job.method,
        "--seed", job.seed, "--output-dir", job.train_dir,
    ])]
