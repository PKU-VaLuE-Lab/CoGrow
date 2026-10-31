"""Compare every released Full Craftax method using independent two-seed tests."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_craftax import TASKS, TITLES, smooth, write_csv

METHODS = ("beat", "ppo", "pqn", "sac", "grpo", "arm_fm", "skillrl", "voyager", "weak_prior", "strong_prior")
LABELS = ("BEAT", "PPO", "PQN", "SAC", "GRPO", "ARM-FM", "SkillRL", "Voyager", "Weak-prior (release)", "Strong-prior")
NATIVE = {"ppo", "pqn", "sac", "grpo", "weak_prior"}
PAPER = {"beat": (24.22, 64.45, 5.86, 1.17), "ppo": (5.86, 42.97, 1.56, 0),
         "pqn": (8.20, 58.59, 0.78, 0), "sac": (0, 0, 0, 0), "grpo": (0, 0.39, 0, 0),
         "arm_fm": (13.67, 62.50, 4.69, 0.78), "skillrl": (8.59, 64.84, 1.56, 0),
         "voyager": (3.91, 62.89, 2.34, 0.39)}


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def report(output):
    results, curves = [], []
    for method in METHODS:
        for task_index, task in enumerate(TASKS):
            for seed in (0, 1):
                run = output / method / ("shared" if method in NATIVE else task) / f"s{seed}"
                directory = run / task if method in NATIVE else run
                if method in NATIVE:
                    complete = read(run / "completed.json")
                    files = sorted((run / "checkpoints").glob("*.msgpack"))
                    frames = complete.get("env_steps", int(files[-1].stem) if files else 0)
                    manifest = dict(total_frames=frames, status="trained" if complete else "training" if files else "pending")
                    history_file = run / "evaluation_history.jsonl"
                    history = [dict(row, total_frames=row["frames"]) for row in
                               (json.loads(line) for line in history_file.read_text().splitlines())
                               if row["task"] == task] if history_file.exists() else []
                    best = read(directory / "best.json")
                    selected = best.get("frames", "")
                    development = best.get("success_rate")
                else:
                    manifest = read(run / "manifest.json")
                    history = manifest.get("root_goal_history", [])
                    best = read(run / "best_manifest.json")
                    selected = best.get("total_frames", "")
                    development = best.get("selection_success_rate")
                test = read(directory / "test.json")
                if test and "successes" not in test:
                    test["successes"] = test["action_required_successes"] + test["entry_satisfied"]
                    test["success_rate"] = test["successes"] / test["episodes"]
                events = manifest.get("codex_events", [])
                results.append(dict(method=method, task=task, seed=seed,
                    status="tested" if test else manifest.get("status", "pending"),
                    training_frames=manifest.get("total_frames", 0), selected_frames=selected,
                    development_success_percent=development * 100 if development is not None else "",
                    test_seed=test.get("seed", ""), successes=test.get("successes", ""),
                    episodes=test.get("episodes", ""), final_success_percent=test["success_rate"] * 100 if test else "",
                    paper_success_percent=PAPER[method][task_index] if method in PAPER else "",
                    planner_errors=sum(e.get("outcome") == "kept_training_after_error" for e in events)))
                if history:
                    x = np.asarray([r["total_frames"] for r in history])
                    y = np.asarray([r["success_rate"] * 100 for r in history])
                    for row, value in zip(history, smooth(x, y)):
                        curves.append(dict(method=method, task=task, seed=seed, frames=row["total_frames"],
                            successes=row["successes"], episodes=row["episodes"],
                            success_percent=row["success_rate"] * 100, ewma_percent=float(value)))
    write_csv(output / "per_seed_results.csv", results, list(results[0]))
    write_csv(output / "learning_curves.csv", curves,
              ["method", "task", "seed", "frames", "successes", "episodes", "success_percent", "ewma_percent"])
    summary = []
    for method in METHODS:
        for index, task in enumerate(TASKS):
            rows = [r for r in results if r["method"] == method and r["task"] == task and r["episodes"] != ""]
            values = [r["final_success_percent"] for r in rows]
            summary.append(dict(method=method, task=task, completed_seeds=len(rows),
                seed_0_percent=next((r["final_success_percent"] for r in rows if r["seed"] == 0), ""),
                seed_1_percent=next((r["final_success_percent"] for r in rows if r["seed"] == 1), ""),
                mean_success_percent=float(np.mean(values)) if len(values) == 2 else "",
                sample_std_percent=float(np.std(values, ddof=1)) if len(values) == 2 else "",
                successes=sum(r["successes"] for r in rows), episodes=sum(r["episodes"] for r in rows),
                paper_success_percent=PAPER[method][index] if method in PAPER else ""))
    write_csv(output / "final_success_rates.csv", summary, list(summary[0]))
    method_rows = []
    for method in METHODS:
        rows = [r for r in summary if r["method"] == method]
        complete = all(r["completed_seeds"] == 2 for r in rows)
        macro_seeds = [np.mean([r[f"seed_{seed}_percent"] for r in rows]) for seed in (0, 1)] if complete else []
        row = dict(method=method, completed_tests=sum(r["completed_seeds"] for r in rows))
        for r in rows:
            row[r["task"] + "_mean_percent"] = r["mean_success_percent"]
            row[r["task"] + "_sample_sd_percent"] = r["sample_std_percent"]
        row.update(macro_mean_percent=float(np.mean(macro_seeds)) if complete else "",
                   macro_sample_sd_percent=float(np.std(macro_seeds, ddof=1)) if complete else "",
                   paper_macro_percent=float(np.mean(PAPER[method])) if method in PAPER else "")
        method_rows.append(row)
    write_csv(output / "method_summary.csv", method_rows, list(method_rows[0]))
    completed = sum(r["episodes"] != "" for r in results)
    state = "complete" if completed == 80 else f"in progress: {completed}/80 independent tests"
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    colors = plt.get_cmap("tab10").colors
    for task, title, ax in zip(TASKS, TITLES, axes):
        for method, label, color in zip(METHODS, LABELS, colors):
            seeds = []
            for seed in (0, 1):
                rows = [r for r in curves if r["method"] == method and r["task"] == task and r["seed"] == seed]
                if rows:
                    seeds.append((np.array([r["frames"] for r in rows]), np.array([r["ewma_percent"] for r in rows])))
            if not seeds:
                continue
            end = min(x[-1] for x, _ in seeds)
            start = max(x[0] for x, _ in seeds)
            grid = np.unique(np.concatenate([x[(x >= start) & (x <= end)] for x, _ in seeds]))
            if len(grid) == 0:
                continue
            values = np.stack([np.interp(grid, x, y) for x, y in seeds])
            mean = values.mean(axis=0)
            ax.plot(grid / 1e6, mean, color=color, lw=2.4 if method == "beat" else 1.4,
                    ls="--" if "prior" in method else "-", label=label + (" (1 seed)" if len(seeds) == 1 else ""))
            if len(seeds) == 2:
                sd = values.std(axis=0, ddof=1)
                ax.fill_between(grid / 1e6, np.maximum(0, mean - sd), np.minimum(100, mean + sd), color=color, alpha=.09)
        ax.set(title=title, xlabel="Training transitions (millions)", xlim=(0, 800), ylim=(0, None))
        ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Fresh-root development success (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle(f"Full Craftax: all methods ({state})\n20M-step causal EWMA; two-seed mean and sample SD")
    fig.tight_layout(rect=(0, .14, 1, .88))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)
    values = np.array([[next(r["mean_success_percent"] for r in summary if r["method"] == method and r["task"] == task)
                        for task in TASKS] for method in METHODS], dtype=object)
    matrix = np.array([[np.nan if value == "" else value for value in row] for row in values], dtype=float)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, method in enumerate(METHODS):
        for j, task in enumerate(TASKS):
            row = next(r for r in summary if r["method"] == method and r["task"] == task)
            text = "pending" if row["mean_success_percent"] == "" else f'{row["mean_success_percent"]:.2f} ± {row["sample_std_percent"]:.2f}'
            ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if matrix[i, j] > 55 else "black")
    ax.set(xticks=range(4), xticklabels=TITLES, yticks=range(10), yticklabels=LABELS,
           title=f"Independent test success (%) — {state}\nMean ± sample SD; 256 fresh worlds per seed")
    fig.colorbar(im, ax=ax, label="Success (%)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"final_success_rates.{ext}", dpi=180)
    plt.close(fig)
    payload = dict(complete=completed == 80, completed_tests=completed, total_tests=80,
                   tasks=summary, methods=method_rows)
    (output / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = [f"Full Craftax all methods: {state}",
        "Seeds 0 and 1; 800M transitions per training trajectory; 256 independent test worlds per task/seed.",
        "Native-reward policies are shared across tasks, with a separately selected checkpoint for each task.",
        "Development seed 70000000; independent test seeds 80000000 and 80010000.",
        "PPO/SAC/GRPO use categorical policy sampling; PQN uses greedy Q actions and saved BatchRenorm state.",
        "Native learning curves use fresh-world checkpoint evaluations, excluding native optimistic-reset training metrics.",
        "Weak-prior release implementation supplies achievement bonuses; it differs from the manuscript's staged description.",
        "Paper references are published values, not new measurements; fixed-prior reference numbers are not tabulated in Table 2.",
        "The separate 300M two-stage BEAT pilot is excluded from this 800M comparison.", ""]
    for method, label in zip(METHODS, LABELS):
        rows = [r for r in summary if r["method"] == method]
        if all(r["completed_seeds"] == 2 for r in rows):
            macro = np.mean([r["mean_success_percent"] for r in rows])
            lines.append(f"{label}: four-task macro-average {macro:.2f}%.")
        else:
            lines.append(f'{label}: {sum(r["completed_seeds"] for r in rows)}/8 independent tests complete.')
    (output / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output.resolve())
