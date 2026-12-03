"""Print the archived nine-task results or score the episode logs for one new run."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = ("cogrow", "ppo_prior", "pqn_ac", "ppo")


def print_table():
    with (HERE / "training_success.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    print(f"{'Task':<20} {'Steps':>9} {'CoGrow':>9} {'PPO prior':>10} {'PQN-AC':>9} {'PPO':>9}")
    def print_row(task, budget, values):
        print(f"{task:<20} {budget:>9}" + "".join(f"{v * 100:>9.2f}%" for v in values))
    for row in rows:
        print_row(row["task"], row["budget"], (float(row[m]) for m in METHODS))
    print_row("Nine-task average", "", (mean(float(row[m]) for row in rows) for m in METHODS))


def score(directories, budget):
    episodes = {}
    for directory in directories:
        files = sorted(directory.glob("episodes_*.csv"))
        initial = directory / "native_episodes.csv"
        if initial.is_file():
            files.append(initial)
        if not files:
            raise ValueError(f"No training episode CSV files in {directory}")
        for path in files:
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    step = int(row["steps"])
                    if step > budget:
                        continue
                    worker = int(row["worker"] if path == initial else path.stem.split("_")[-1])
                    success = float(row["native"] if path == initial else row["success"])
                    if (step, worker) in episodes or success not in (0, 1):
                        raise ValueError(f"Duplicate episode or invalid success at {path}, step {step}, worker {worker}")
                    episodes[step, worker] = success
    if not episodes:
        raise ValueError("No completed episodes at or before the budget")
    bins = defaultdict(list)
    for (step, _), success in episodes.items():
        bins[(step - 1) // 8192].append((step, success))
    last, smoothed = None, None
    for _, group in sorted(bins.items()):
        step = max(step for step, _ in group)
        rate = mean(success for _, success in group)
        decay = 0 if last is None else 2 ** (-(step - last) / 32768)
        smoothed = rate if last is None else decay * smoothed + (1 - decay) * rate
        last = step
    print(f"Last completed episode at step {last:,}, smoothed native success {smoothed:.6%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, nargs="+", metavar="RUN_DIR",
                        help="all consecutive run directories for one task and method")
    parser.add_argument("--budget", type=int, choices=(800000, 1000000), help="task reporting budget")
    args = parser.parse_args()
    if bool(args.episodes) != bool(args.budget):
        parser.error("Supply --episodes and --budget together to score a new run")
    if args.episodes:
        score(args.episodes, args.budget)
    else:
        print_table()
