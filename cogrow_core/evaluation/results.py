"""Compute archived CoGrow rates from the paper records without a simulator."""
import csv
from collections import defaultdict
from statistics import mean

from cogrow_core.routing import ROOT, route

# Source labels in the original experiment records predate the public CLI.
RECORDS = {
    "minecraft": ("minecraft/results/minecraft_all_results.csv", "cogrow_with_rl"),
    "craftax": ("craftax/results/final_test_per_seed_800M.csv", "v2"),
    "robocasa": ("experiments/robocasa_paper/training_success.csv", None),
    "language_table": ("language_table/evidence/table8_records.csv", "adaptive"),
}


def task_rates(env):
    path, label = RECORDS[env]
    rates = defaultdict(list)
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if label is None:
                # RoboCasa reports final training success, already aggregated per task.
                rates[row["task"]].append(float(row["cogrow"]))
            elif row["method"] == label:
                rates[row["task"]].append(int(row["successes"]) / int(row["episodes"]))
    if set(rates) != set(route(env).TASKS):
        raise ValueError(f"Task coverage mismatch in {path}")
    return {task: mean(values) for task, values in rates.items()}


def print_results(names):
    print("Archived CoGrow results (mean across tasks)")
    for env in names:
        rates = task_rates(env)
        metric = "final training success" if env == "robocasa" else "evaluation success"
        precision = 1 if env == "minecraft" else 2
        print(f"{env:<16} {len(rates):2} tasks   {mean(rates.values()):.{precision}%}  {metric}")
        if len(names) == 1:
            for task, rate in rates.items():
                print(f"  {task:<32} {rate:7.2%}")
