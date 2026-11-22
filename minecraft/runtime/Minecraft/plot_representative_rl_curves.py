"""Make simple per-task reward and success plots for the six paper tasks."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from .paths import RL_ROOT, EXPERIMENT_ROOT


TASKS = {
    "bucket": "Bucket",
    "iron_nugget": "Iron Nugget",
    "shield_tree_routes8": "Shield",
    "tripwire_hook_tree8": "Tripwire Hook",
    "jukebox_tree_routes8": "Jukebox",
    "crossbow_combat16": "Crossbow",
}
DEFAULT_RUN = RL_ROOT
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "curves"


def task_rows(run_root, task):
    train_rows, eval_rows, stages = [], [], []
    stage_dirs = [run_root / task,
                  run_root / "bottleneck_rounds/round_001" / task,
                  run_root / "bottleneck_rounds/round_002" / task]
    for stage_index, directory in enumerate(stage_dirs):
        history_path = directory / "history.json"
        if not history_path.is_file():
            raise RuntimeError(f"Missing training history: {history_path}")
        history = json.loads(history_path.read_text())
        offset = stage_index * 10
        phase = history[0].get("phase", f"stage {stage_index + 1}")
        stages.append({"index": stage_index, "phase": phase, "offset": offset})
        for record in history:
            train_rows.append({
                "update": offset + int(record["update"]),
                "reward": float(record["collection"]["ppo_episode_score_mean"]),
                "episodes": sum(row["episodes"] for row in record.get("rollouts", [])),
                "stage": stage_index,
            })
        # Keep the original u000 and each stage's later five-update evaluations;
        # stage-start evaluations duplicate the preceding stage endpoint.
        for evaluation_update in (0, 5, 10):
            if stage_index and evaluation_update == 0:
                continue
            summary_path = directory / f"eval_u{evaluation_update:03d}" / "summary.json"
            if not summary_path.is_file():
                continue
            summary = json.loads(summary_path.read_text())
            eval_rows.append({
                "update": offset + evaluation_update,
                "success": summary["successes"] / summary["episodes"],
                "episodes": summary["episodes"],
            })
    return train_rows, eval_rows, stages


def plot_task(task, label, run_root, output):
    train, evaluation, stages = task_rows(run_root, task)
    if not train or not evaluation:
        raise RuntimeError(f"Missing training or evaluation records for {task}")

    output.mkdir(parents=True, exist_ok=True)
    latest = max(row["update"] for row in train)
    with (output / f"{task}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["series", "update", "value", "episodes"])
        writer.writeheader()
        for row in train:
            writer.writerow({"series": "train_reward", "update": row["update"],
                             "value": row["reward"], "episodes": row["episodes"]})
        for row in evaluation:
            writer.writerow({"series": "dev_success", "update": row["update"],
                             "value": row["success"], "episodes": row["episodes"]})

    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.2]})
    reward_colors = sns.color_palette("deep", 3)
    eval_color = "#D27A35"
    for stage in stages:
        rows = [row for row in train if row["stage"] == stage["index"]]
        sns.lineplot(x=[r["update"] for r in rows], y=[r["reward"] for r in rows],
                     marker="o", linewidth=1.8, color=reward_colors[stage["index"]],
                     label=stage["phase"], ax=axes[0], errorbar=None)
    for boundary in (10.5, 20.5):
        axes[0].axvline(boundary, color="#999999", linestyle=":", linewidth=1)
    axes[0].set(title="Training reward", ylabel="Mean phase reward", xlabel=None)
    axes[0].set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, loc="best")

    sns.lineplot(x=[r["update"] for r in evaluation],
                 y=[100 * r["success"] for r in evaluation],
                 marker="o", linestyle="--", linewidth=2, color=eval_color,
                 label="Fixed dev set", ax=axes[1], errorbar=None)
    axes[1].set(title="Evaluation success rate", ylabel="Success (%)", xlabel="Update")
    axes[1].set_ylim(-3, 103)
    axes[1].set_xticks([0, 5, 10, 15, 20, 25, 30])

    for ax in axes:
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)
    fig.suptitle(f"{label} · through u{latest}", x=0.08, y=0.99, ha="left",
                 fontsize=15, fontweight="semibold")
    fig.text(0.08, 0.005,
             "Reward is the mean return over collected RL phase sequences. "
             "Evaluation uses the same fixed 32 development cases; vertical marks split bottleneck stages.",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.96), h_pad=1.3)
    path = output / f"{task}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for task, label in TASKS.items():
        print(plot_task(task, label, args.run_root, args.output))


if __name__ == "__main__":
    main()
