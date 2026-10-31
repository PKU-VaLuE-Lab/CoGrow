"""Plot fresh-root development curves and tabulate independent final evaluations."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
TITLES = ("CollectDiamond", "EnterDungeon", "UnlockGnomishLadder", "EnterGnomishMines")
PAPER = (24.22, 64.45, 5.86, 1.17)


def smooth(frames, rates):
    values = [rates[0]]
    for dx, rate in zip(np.diff(frames), rates[1:]):
        alpha = 1 - 2 ** (-float(dx) / 20_000_000)
        values.append(values[-1] + alpha * (rate - values[-1]))
    return np.asarray(values)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(output, label="Single-leaf BEAT"):
    selected = [(task, title, reference) for task, title, reference in zip(TASKS, TITLES, PAPER)
                if (output / task).is_dir()]
    tasks, titles, references = zip(*selected)
    config = json.loads((output / tasks[0] / "s0/config.json").read_text())
    budget = config["total_frames"]
    batch = config["num_envs"] * config["rollout_steps"]
    curves, results = [], []
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.25 * len(tasks), 4.3))
    for task, title, reference, ax in zip(tasks, titles, references, axes):
        seed_curves = []
        for seed in (0, 1):
            directory = output / task / f"s{seed}"
            manifest_path = directory / "manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            history = manifest.get("root_goal_history", [])
            decisions = manifest.get("codex_events", [])
            row = dict(task=task, seed=seed, status=manifest.get("status", "starting"),
                       training_frames=manifest.get("total_frames", 0), selected_frames="",
                       development_success_percent="", test_seed="", successes="", episodes="",
                       final_success_percent="", paper_success_percent=reference,
                       planner_calls=sum(item.get("event") == "codex_started" for item in decisions),
                       planner_errors=sum(item.get("outcome") == "kept_training_after_error" for item in decisions),
                       accepted_splits=sum(item.get("outcome") == "split_applied" for item in decisions),
                       final_skills=len(manifest.get("curriculum", {}).get("skills", [])))
            if history:
                x = np.asarray([item["total_frames"] for item in history])
                y = np.asarray([item["success_rate"] * 100 for item in history])
                smoothed = smooth(x, y)
                seed_curves.append((x, smoothed))
                ax.plot(x / 1e6, smoothed, lw=1.2, alpha=0.7, label=f"seed {seed}")
                ax.scatter(x / 1e6, y, s=7, alpha=0.2)
                for item, value in zip(history, smoothed):
                    curves.append(dict(task=task, seed=seed, frames=item["total_frames"],
                        successes=item["successes"], episodes=item["episodes"],
                        success_percent=item["success_rate"] * 100, ewma_percent=float(value)))
            best_path = directory / "best_manifest.json"
            if best_path.exists():
                best = json.loads(best_path.read_text())
                row.update(selected_frames=best["total_frames"],
                           development_success_percent=best["selection_success_rate"] * 100)
            test_path = directory / "test.json"
            if test_path.exists():
                test = json.loads(test_path.read_text())
                row.update(test_seed=test["seed"], successes=test["successes"],
                           episodes=test["episodes"], final_success_percent=test["success_rate"] * 100)
            results.append(row)
        if len(seed_curves) == 2:
            end = min(x[-1] for x, _ in seed_curves)
            grid = np.unique(np.concatenate([x[x <= end] for x, _ in seed_curves]))
            rates = np.stack([np.interp(grid, x, y) for x, y in seed_curves])
            mean, std = rates.mean(axis=0), rates.std(axis=0, ddof=1)
            ax.plot(grid / 1e6, mean, color="black", lw=2, label="two-seed mean")
            ax.fill_between(grid / 1e6, np.maximum(0, mean - std), np.minimum(100, mean + std),
                            color="gray", alpha=0.18)
        ax.set(title=title, xlabel="Training transitions (millions)", xlim=(0, budget / 1e6))
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Fresh-root development success (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    state = "complete" if all(row["episodes"] != "" for row in results) else "in progress"
    fig.suptitle(f"{label} ({state})\nSeeds 0 and 1 | 20M-step EWMA; shading = sample SD")
    fig.tight_layout(rect=(0, 0.08, 1, 0.88))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"learning_curves.{extension}", dpi=180)
    plt.close(fig)
    write_csv(output / "learning_curves.csv", curves,
              ["task", "seed", "frames", "successes", "episodes", "success_percent", "ewma_percent"])
    write_csv(output / "final_success_rates.csv", results, list(results[0]))
    summary = []
    for task, reference in zip(tasks, references):
        rows = [row for row in results if row["task"] == task and row["episodes"] != ""]
        values = [row["final_success_percent"] for row in rows]
        summary.append(dict(task=task, completed_seeds=len(rows),
            mean_success_percent=float(np.mean(values)) if values else None,
            sample_std_percent=float(np.std(values, ddof=1)) if len(values) == 2 else None,
            successes=sum(row["successes"] for row in rows),
            episodes=sum(row["episodes"] for row in rows), paper_success_percent=reference))
    complete = all(row["completed_seeds"] == 2 for row in summary)
    payload = dict(complete=complete, tasks=summary,
                   macro_average_percent=float(np.mean([row["mean_success_percent"] for row in summary]))
                   if complete else None, paper_macro_average_percent=round(float(np.mean(references)), 2),
                   label=label, training_budget_frames=budget)
    if complete:
        macro_seeds = [float(np.mean([row["final_success_percent"] for row in results
                                     if row["seed"] == seed])) for seed in (0, 1)]
        payload.update(macro_average_by_seed=macro_seeds,
                       macro_sample_std_percent=float(np.std(macro_seeds, ddof=1)))
    (output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    if complete:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        positions = np.arange(len(tasks))
        means = [row["mean_success_percent"] for row in summary]
        stds = [row["sample_std_percent"] for row in summary]
        ax.bar(positions - 0.18, means, 0.36, yerr=stds, capsize=4,
               label="New runs: mean ± sample SD (2 seeds)")
        ax.bar(positions + 0.18, references, 0.36, color="gray", alpha=0.5,
               label="Paper reference (800M budget)")
        for seed, marker in ((0, "o"), (1, "x")):
            values = [row["final_success_percent"] for row in results if row["seed"] == seed]
            ax.scatter(positions - 0.18, values, color="black", marker=marker,
                       s=25, zorder=3, label=f"seed {seed}")
        ax.set(xticks=positions, xticklabels=titles, ylabel="Final test success (%)",
               title=f"{label}: {budget / 1e6:g}M steps, 256 fresh test worlds per seed")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(output / f"final_success_rates.{extension}", dpi=180)
        plt.close(fig)
    lines = [label + ": " + ("COMPLETE" if complete else "IN PROGRESS"),
             f"Budget: {budget / 1e6:g}M transitions/run ({budget // batch * batch:,} in complete PPO batches).",
             "Seeds: 0, 1. Random policy initialization; initial task inputs are recorded in manifests.",
             "Planner: gpt-5.6-sol, xhigh; scheduled every 50M transitions.",
             "Planner replies are stochastic; across-seed variation also includes planner variation.",
             "Development: 256 fresh roots, seed 70000000, sampled policy actions.",
             "Selection: maximum unsmoothed development success; matching policy and tree.",
             "Final test: 256 fresh worlds/seed, world seeds 80000000 and 80010000.",
             "Curves: development success only; EWMA half-life 20M transitions.",
             "Final rates are independent tests, not smoothed/development maxima.",
             "Runtime: historical JAX 0.6.1 / Flax 0.10.6 / Optax 0.2.5 environment.",
             "Craftax matches the release revision. Release requirements list newer JAX/Flax/Optax.",
             "Compute optimization: batched skill-head multiplication preserves the specified network/objective.",
             "Fixes: explicit planner HTTPS proxy; omitted reward lists mean empty lists.",
             "Paper scores are reference values, not rerun baseline measurements.", ""]
    for row in results:
        value = row["final_success_percent"]
        test = "pending" if value == "" else f'{row["successes"]}/{row["episodes"]} = {value:.2f}%'
        lines.append(f'{row["task"]} seed {row["seed"]}: {row["training_frames"]:,} frames; '
                     f'{row["status"]}; final test {test}; splits={row["accepted_splits"]}, '
                     f'planner errors={row["planner_errors"]}/{row["planner_calls"]}')
    if complete:
        for row in summary:
            lines.append(f'{row["task"]}: {row["mean_success_percent"]:.2f}% '
                         f'± {row["sample_std_percent"]:.2f}% (sample SD); '
                         f'paper {row["paper_success_percent"]:.2f}%.')
        lines.append(f'{len(tasks)}-task macro-average: {payload["macro_average_percent"]:.2f}% '
                     f'± {payload["macro_sample_std_percent"]:.2f}% '
                     f'(paper: {payload["paper_macro_average_percent"]:.2f}%).')
    (output / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="Single-leaf BEAT")
    args = parser.parse_args()
    report(args.output.resolve(), args.label)
