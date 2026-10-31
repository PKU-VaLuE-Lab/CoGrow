#!/usr/bin/env python3
"""Report native robosuite results, without interpolating missing seed data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("Lift", "Door")
ROBOCASA_TASKS = ("CloseDrawer", "OpenDrawer")
METHODS = ("beat", "fixed", "ppo", "sac")
SEEDS = (0, 1, 2)
LABELS = {"beat": "BEAT online", "fixed": "BEAT fixed (native dense)",
          "ppo": "PPO (native sparse)", "sac": "SAC (native dense)"}
ROBOCASA_LABELS = {"beat": "BEAT online", "fixed": "PPO + fixed prior",
                   "ppo": "PPO (native sparse)", "sac": "SAC + fixed prior"}
COLORS = {"beat": "#ca3b35", "fixed": "#d49b24", "ppo": "#4676b8", "sac": "#388a68"}


def load_events(path):
    if not path.exists():
        return []
    source = path.read_text()
    lines = source.splitlines()
    events = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            # A running trainer may not have finished its final write yet.
            if index != len(lines) - 1 or source.endswith("\n"):
                raise
    return events


def rate(record):
    episodes, successes = int(record["episodes"]), int(record["successes"])
    if episodes <= 0 or not 0 <= successes <= episodes:
        raise ValueError(f"invalid success counts: {record}")
    measured = successes / episodes
    if abs(float(record["success_rate"]) - measured) > 1e-9:
        raise ValueError("success_rate differs from successes / episodes")
    return measured * 100.0


def collect(study, tasks=TASKS):
    curves, final_rows, summary_rows = [], [], []
    for task in tasks:
        for method in METHODS:
            by_seed, finals = {}, []
            for seed in SEEDS:
                directory = study / method / task / f"s{seed}"
                events = load_events(directory / "events.jsonl")
                points = {}
                for event in events:
                    if event.get("event") == "development_evaluation":
                        frame = int(event["frames"])
                        value = rate(event)
                        if frame in points and points[frame] != value:
                            raise ValueError(f"conflicting evaluation at {directory}, frame {frame}")
                        points[frame] = value
                by_seed[seed] = points
                path = directory / "final_test.json"
                if path.exists():
                    final = json.loads(path.read_text())
                    value = rate(final)
                    finals.append(value)
                    final_rows.append(dict(task=task, method=method, seed=seed,
                        episodes=int(final["episodes"]), successes=int(final["successes"]),
                        success_pct=value, selected_frame=final["selected_frame"],
                        selected_development_success_pct=100 * final["selected_development_success"]))
            # Use exactly matched measured frames from all three seeds. Never
            # interpolate, carry a seed forward, or fill an absent seed with zero.
            common = set.intersection(*(set(by_seed[s]) for s in SEEDS))
            for frame in sorted(common):
                values = [by_seed[seed][frame] for seed in SEEDS]
                curves.append(dict(task=task, method=method, frames=frame, n_seeds=3,
                                   mean_success_pct=mean(values), sample_sd_pct=stdev(values)))
            complete = len(finals) == len(SEEDS)
            summary_rows.append(dict(task=task, method=method, n_seeds=len(finals),
                mean_success_pct=mean(finals) if complete else "",
                sample_sd_pct=stdev(finals) if complete else ""))
    return curves, final_rows, summary_rows


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(study, benchmark="robosuite"):
    study = Path(study).resolve()
    study.mkdir(parents=True, exist_ok=True)
    tasks = ROBOCASA_TASKS if benchmark == "robocasa" else TASKS
    labels = ROBOCASA_LABELS if benchmark == "robocasa" else LABELS
    curves, final_rows, summary = collect(study, tasks)
    write_csv(study / "development_curves.csv", curves,
              ["task", "method", "frames", "n_seeds", "mean_success_pct", "sample_sd_pct"])
    write_csv(study / "final_success_by_seed.csv", final_rows,
              ["task", "method", "seed", "episodes", "successes", "success_pct", "selected_frame",
               "selected_development_success_pct"])
    write_csv(study / "final_success_rates.csv", summary,
              ["task", "method", "n_seeds", "mean_success_pct", "sample_sd_pct"])
    lookup = {(row["method"], row["task"]): row for row in summary}
    tex = [r"\begin{tabular}{lcc}", r"\toprule",
           "Method & " + " & ".join(task + r" (\%)" for task in tasks) + r" \\", r"\midrule"]
    for method in METHODS:
        cells = []
        for task in tasks:
            row = lookup[method, task]
            cells.append(f"${row['mean_success_pct']:.2f} \\pm {row['sample_sd_pct']:.2f}$"
                         if row["n_seeds"] == 3 else "--")
        tex.append(labels[method] + " & " + " & ".join(cells) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}",
                "% Mean +/- sample SD across seeds 0, 1, 2; incomplete groups are omitted."])
    (study / "final_success_rates.tex").write_text("\n".join(tex) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    for axis, task in zip(axes, tasks):
        shown = False
        for method in METHODS:
            rows = [row for row in curves if row["task"] == task and row["method"] == method]
            if not rows:
                continue
            shown = True
            xs = [row["frames"] for row in rows]
            ys = [row["mean_success_pct"] for row in rows]
            sd = [row["sample_sd_pct"] for row in rows]
            axis.plot(xs, ys, color=COLORS[method], lw=2, marker="o", markersize=2.5)
            # Keep the actual SD band; the visible probability axis is 0--100%.
            axis.fill_between(xs, [y - s for y, s in zip(ys, sd)],
                              [y + s for y, s in zip(ys, sd)], color=COLORS[method], alpha=.16)
        if not shown:
            axis.text(.5, .5, "Awaiting matched evaluations\nfrom all 3 seeds",
                      ha="center", va="center", transform=axis.transAxes, color="#666666")
        axis.set_title(task)
        axis.set_xlabel("Training environment steps")
        axis.set_ylim(0, 100)
        axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Native success rate (%)")
    fig.legend([Line2D([0], [0], color=COLORS[m], lw=2) for m in METHODS],
               [labels[m] for m in METHODS], loc="lower center", ncol=2, frameon=False)
    title = "RoboCasa drawer tasks" if benchmark == "robocasa" else "robosuite native tasks"
    fig.suptitle(title + ": development success (3-seed mean ± sample SD)")
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(study / "learning_curves.png", dpi=180)
    fig.savefig(study / "learning_curves.pdf")
    plt.close(fig)
    status = dict(completed_seed_runs=len(final_rows), expected_seed_runs=24,
                  complete_method_task_groups=sum(row["n_seeds"] == 3 for row in summary),
                  expected_method_task_groups=8, matched_development_points=len(curves))
    (study / "report_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("robosuite", "robocasa"), default="robosuite")
    parser.add_argument("--study", "--output", dest="study", type=Path,
                        default=None)
    args = parser.parse_args()
    args.study = args.study or ROOT / "runs" / ("robocasa_light_20261031"
                    if args.benchmark == "robocasa" else "robotics_light_20261031")
    print(json.dumps(report(args.study, args.benchmark), indent=2))


if __name__ == "__main__":
    main()
