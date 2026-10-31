"""Plot BEAT development candidates alongside the frozen Full Craftax methods."""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_craftax import TASKS, TITLES, smooth, write_csv
from report_craftax_all import LABELS, METHODS


REPO = Path(__file__).resolve().parents[1]
STYLES = {
    "coarse_reward": ("#111111", "-", "o"),
    "chest_route": ("#d81b60", "--", "s"),
    "damage_reward": ("#008577", "-.", "^"),
    "long_horizon": ("#8436b8", ":", "D"),
    "native_navigation": ("#d77a00", "-", "v"),
    "survival_navigation": ("#8c510a", ":", "<"),
    "survival_long_horizon": ("#bf812d", "-.", "D"),
    "survival_memory_navigation": ("#762a83", "-.", "P"),
    "survival_memory_long_horizon": ("#c51b7d", "-", "h"),
    "survival_first_visit": ("#e7298a", "--", "X"),
    "survival_navigation_split": ("#a6611a", "--", "<"),
    "cnn_navigation": ("#6a3d9a", "-", ">"),
    "cnn_survival_navigation": ("#984ea3", "--", "p"),
    "chest_xor": ("#ad1457", "-", "P"),
    "joint_frontier": ("#0056a6", "-", "X"),
    "internal_frontier_mines": ("#00a6a6", "-.", "X"),
    "combat_finish": ("#6b4f00", "--", "*"),
    "hydrated_navigation": ("#b44e00", "--", "d"),
    "combat_inherit": ("#3c6e24", "-.", "h"),
    "navigation_split": ("#d79b00", "-.", ">"),
    "dexterity_combat": ("#33a02c", "-", "8"),
    "dexterity_mines": ("#1b7837", "--", "8"),
    "dexterity_internal_mines": ("#66a61e", ":", "8"),
    "dexterity_survival_mines": ("#a6761d", "-.", "8"),
    "dexterity_memory_mines": ("#807dba", "-", "P"),
    "dexterity_energy_mines": ("#e6ab02", "--", "P"),
    "dexterity_damage": ("#006d2c", "-.", "p"),
    "dexterity_memory_combat": ("#54278f", "--", "P"),
    "dexterity_finish": ("#00441b", ":", "*"),
    "iron_strength_combat": ("#4d4d4d", "--", "H"),
    "iron_no_native_combat": ("#a65628", ":", "H"),
    "iron_survival_combat": ("#e6550d", "-.", "H"),
    "iron_strength_mines": ("#737373", "-.", "H"),
    "iron_no_native_mines": ("#8c2d04", "--", "H"),
}


def draw_curves(ax, curves, *, color, linewidth, alpha, linestyle, marker=None):
    start = max(x[0] for x, _ in curves)
    end = min(x[-1] for x, _ in curves)
    grid = np.unique(np.concatenate([
        x[(x >= start) & (x <= end)] for x, _ in curves
    ]))
    if not len(grid):
        return None
    values = np.stack([np.interp(grid, x, y) for x, y in curves])
    mean = values.mean(axis=0)
    line, = ax.plot(grid / 1e6, mean, color=color, lw=linewidth,
                    alpha=alpha, ls=linestyle)
    if len(curves) > 1:
        sd = values.std(axis=0, ddof=1)
        ax.fill_between(grid / 1e6, np.maximum(0, mean - sd),
                        np.minimum(100, mean + sd), color=color,
                        alpha=.12 if marker else .045)
    if marker:
        ax.plot(grid[-1] / 1e6, mean[-1], marker=marker, color=color,
                ms=5, clip_on=False)
    return line


def report(output, baselines):
    baseline_rows = defaultdict(list)
    with (baselines / "learning_curves.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            baseline_rows[(row["method"], row["task"], int(row["seed"]))].append(row)
    baseline_curves = defaultdict(list)
    for (method, task, _seed), rows in baseline_rows.items():
        rows.sort(key=lambda row: int(row["frames"]))
        baseline_curves[(method, task)].append((
            np.asarray([int(row["frames"]) for row in rows]),
            np.asarray([float(row["ewma_percent"]) for row in rows]),
        ))

    candidate_curves = defaultdict(list)
    summary = []
    for path in sorted(output.glob("*/*/s*/manifest.json")):
        variant, task, seed_directory = path.parts[-4:-1]
        if task not in TASKS:
            continue
        try:
            manifest = json.loads(path.read_text())
        except json.JSONDecodeError:
            # A live trainer can be rewriting this file during a plot refresh.
            time.sleep(0.2)
            manifest = json.loads(path.read_text())
        history = manifest.get("root_goal_history", [])
        history = sorted(history, key=lambda row: row["total_frames"])
        summary.append(dict(
            variant=variant, task=task, seed=int(seed_directory[1:]),
            frames=manifest["total_frames"],
            latest_dev_percent=history[-1]["success_rate"] * 100 if history else "",
            best_dev_percent=max(row["success_rate"] for row in history) * 100 if history else "",
            status=manifest["status"],
        ))
        if history:
            frames = np.asarray([row["total_frames"] for row in history])
            rates = np.asarray([row["success_rate"] * 100 for row in history])
            candidate_curves[(variant, task)].append((frames, smooth(frames, rates)))
    write_csv(output / "development_summary.csv", summary,
              ["variant", "task", "seed", "frames", "latest_dev_percent",
               "best_dev_percent", "status"])

    variants = sorted({variant for variant, _task in candidate_curves},
                      key=lambda variant: (variant != "coarse_reward", variant))
    extra_legend_rows = max(0, (len(variants) + 3) // 4 - 3)
    fig, axes = plt.subplots(1, 4, figsize=(20, 6.5 + .35 * extra_legend_rows))
    colors = plt.get_cmap("tab10").colors
    baseline_handles, candidate_handles = {}, {}
    for task, title, ax in zip(TASKS, TITLES, axes):
        for method, color in zip(METHODS, colors):
            curves = baseline_curves.get((method, task))
            if not curves:
                continue
            handle = draw_curves(ax, curves, color=color,
                linewidth=1.7 if method == "beat" else 1.2,
                alpha=.75 if method == "beat" else .48,
                linestyle="--" if "prior" in method else "-")
            if handle is not None:
                baseline_handles[method] = handle
        for index, variant in enumerate(variants):
            curves = candidate_curves.get((variant, task))
            if not curves:
                continue
            color, linestyle, marker = STYLES.get(
                variant, (colors[index % len(colors)], "-", "o"))
            handle = draw_curves(ax, curves, color=color, linewidth=2.7,
                                 alpha=1, linestyle=linestyle, marker=marker)
            if handle is not None:
                candidate_handles[variant] = handle
        ax.set(title=title, xlabel="Training transitions (millions)",
               xlim=(0, 800), ylim=(0, None))
        ax.set_ylim(0, min(100, max(1.0, ax.get_ylim()[1])))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Fresh-root development success (%)")

    baseline_names = [method for method in METHODS if method in baseline_handles]
    labels = dict(zip(METHODS, LABELS))
    labels["beat"] = "BEAT (original)"
    fig.legend([baseline_handles[method] for method in baseline_names],
               [labels[method] for method in baseline_names],
               loc="lower center", bbox_to_anchor=(.5, .16 + .035 * extra_legend_rows), ncol=5,
               frameon=False, fontsize=9, title="Frozen methods: two-seed mean and sample SD",
               title_fontsize=9)
    candidate_labels = []
    for variant in candidate_handles:
        counts = [len(curves) for (name, _task), curves in candidate_curves.items()
                  if name == variant]
        count = str(counts[0]) if min(counts) == max(counts) else f"{min(counts)}-{max(counts)}"
        seed_label = "seed" if count == "1" else "seeds"
        candidate_labels.append(f"BEAT / {variant.replace('_', ' ')} ({count} {seed_label})")
    if candidate_handles:
        fig.legend(list(candidate_handles.values()), candidate_labels,
                   loc="lower center", bbox_to_anchor=(.5, .005), ncol=4,
                   frameon=False, fontsize=10, title="Search candidates: development only; no final-test results",
                   title_fontsize=9)
    fig.suptitle("Full Craftax: BEAT development search against frozen methods\n"
                 "20M-transition causal EWMA; observed seeds only; shaded bands are sample SD", fontsize=13)
    fig.tight_layout(rect=(0, .30 + .035 * extra_legend_rows, 1, .90))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"learning_curves.{extension}", dpi=180)
    plt.close(fig)
    print(f"Saved combined development curves and {len(summary)} candidate rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=REPO / "runs/beat_improvement_20261018")
    parser.add_argument("--baselines", type=Path,
                        default=REPO / "runs/full_craftax_all_methods_2seed_20261016")
    args = parser.parse_args()
    report(args.output.resolve(), args.baselines.resolve())
