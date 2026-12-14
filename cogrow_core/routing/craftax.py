"""Craftax plans either a per-goal skill tree or a native all-goal policy."""
from . import ROOT, Command

DOMAIN = ROOT / "craftax"
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
ARMS = {"cogrow": "online", "fixed": "fixed"}
SHARED_TRAINING = ("ppo", "pqn", "ppo_rnn", "weak_prior")
METHODS = (*ARMS, *SHARED_TRAINING)
EPISODES = 1024


def train(job):
    if job.method in ARMS:
        argv = ["-m", "cogrow_core.training.craftax", "--tasks", job.task, "--arms", ARMS[job.method],
                "--seeds", job.seed, "--gpus", 0, "--review-policy", "adaptive",
                "--max-calls", 12, "--review-interval", 50_000_000, "--minimum-post-review",
                100_000_000, "--allow-architecture-change"]
    else:
        argv = ["-m", "cogrow.craftax.selected_native", "--method", job.method,
                "--seed", job.seed, "--total-frames", 800_000_000]
    cwd = ROOT if job.method in ARMS else DOMAIN
    return [Command(cwd, [*argv, "--output", job.train_dir])]


def evaluate(job):
    selected = job.train_dir
    if job.method in ARMS:
        if selected.suffix != ".json":
            if not (selected / "best_manifest.json").is_file():
                selected = selected / ARMS[job.method] / job.task / f"s{job.seed}"
            selected = selected / "best_manifest.json"
        source = ["--best-manifest", selected]
    else:
        source = ["--native-run", selected]
    return [Command(ROOT, [
        "-m", "cogrow_core.evaluation.craftax", "--method", job.method, "--task", job.task, *source,
        "--world-seed", 110_000_000 + 10_000 * job.seed, "--episodes", job.episodes,
        "--output", job.eval_dir / "evaluation.json",
    ])]
