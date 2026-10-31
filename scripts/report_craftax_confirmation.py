"""Report selected confirmation recipes without evaluating any policies.

Improved training seeds 2/3 and baseline seeds 0/1 use holdout world seeds
90000000/90010000 respectively. Original 256-world test rates are never included.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from report_craftax import TASKS, TITLES, smooth, write_csv
from report_craftax_all import LABELS, METHODS, read
from report_craftax_improvement import draw_curves

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "runs/full_craftax_all_methods_2seed_20261016"
ALL_METHODS = (*METHODS, "beat_improved")
WORLD_SEEDS = (90000000, 90010000)
COMPLETE_FRAMES = 799_997_952  # 800M rounded down to complete 1024 x 64 batches.


def test_status(test, *, method, task, seed, world_seed, selected_frames,
                recipe_selected, training_complete):
    if not recipe_selected:
        return "pending recipe"
    if not training_complete:
        return "pending training"
    if not test:
        return "pending test"
    expected_method = "beat" if method == "beat_improved" else method
    expected = dict(method=expected_method, task=task, training_seed=seed,
                    world_seed=world_seed, episodes=1024,
                    checkpoint_frames=selected_frames)
    return "complete" if all(test.get(k) == v for k, v in expected.items()) else "pending test metadata"


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        groups[(row["method"], row["task"])].append(row)
    summary = []
    for (method, task), rows in groups.items():
        rows.sort(key=lambda row: row["training_seed"])
        complete = len(rows) == 2 and all(row["status"] == "complete" for row in rows)
        rates = [row["final_success_percent"] for row in rows if row["status"] == "complete"]
        summary.append(dict(
            method=method, task=task, variant=rows[0]["variant"],
            training_seeds=",".join(str(row["training_seed"]) for row in rows),
            status="complete" if complete else "pending",
            completed_seeds=len(rates),
            seed_a_percent=rows[0]["final_success_percent"],
            seed_b_percent=rows[1]["final_success_percent"] if len(rows) == 2 else "",
            mean_success_percent=float(np.mean(rates)) if complete else "",
            sample_std_percent=float(np.std(rates, ddof=1)) if complete else "",
            successes=sum(row["successes"] for row in rows) if complete else "",
            episodes=sum(row["episodes"] for row in rows) if complete else "",
        ))
    return summary


def summarize_methods(summary):
    methods = []
    for method in ALL_METHODS:
        rows = {row["task"]: row for row in summary if row["method"] == method}
        complete = all(task in rows and rows[task]["status"] == "complete" for task in TASKS)
        macro_seeds = [float(np.mean([rows[task][f"seed_{seed}_percent"] for task in TASKS]))
                       for seed in ("a", "b")] if complete else ["", ""]
        row = dict(method=method, training_seeds="2,3" if method == "beat_improved" else "0,1",
                   status="complete" if complete else "pending",
                   completed_tests=sum(task["completed_seeds"] for task in rows.values()))
        for task in TASKS:
            row[task + "_mean_percent"] = rows.get(task, {}).get("mean_success_percent", "")
            row[task + "_sample_sd_percent"] = rows.get(task, {}).get("sample_std_percent", "")
        row.update(seed_a_macro_percent=macro_seeds[0], seed_b_macro_percent=macro_seeds[1],
                   macro_mean_percent=float(np.mean(macro_seeds)) if complete else "",
                   macro_sample_sd_percent=float(np.std(macro_seeds, ddof=1)) if complete else "")
        methods.append(row)
    return methods


def paired_comparisons(results):
    """Compare the fixed policies on matched worlds, separately from seed spread."""
    groups = defaultdict(list)
    for row in results:
        groups[(row["method"], row["task"])].append(row)
    comparisons = []
    for task in TASKS:
        improved = sorted(groups[("beat_improved", task)], key=lambda row: row["holdout_index"])
        for method in METHODS:
            baseline = sorted(groups[(method, task)], key=lambda row: row["holdout_index"])
            complete = all(row["status"] == "complete" for row in improved + baseline)
            row = dict(task=task, baseline=method, status="complete" if complete else "pending",
                       paired_worlds="", both_success="", improved_only="", baseline_only="",
                       both_failure="", seed_a_difference_pp="", seed_b_difference_pp="",
                       mean_difference_pp="", exact_mcnemar_p="", holm_40_p="")
            if complete:
                outcomes, differences = [], []
                for ours, theirs in zip(improved, baseline, strict=True):
                    ours_test, theirs_test = read(Path(ours["test_file"])), read(Path(theirs["test_file"]))
                    pairs = [(a["success"], b["success"]) for a, b in zip(
                        ours_test["worlds"], theirs_test["worlds"], strict=True)]
                    outcomes.extend(pairs)
                    differences.append(100 * np.mean([int(a) - int(b) for a, b in pairs]))
                both = sum(a and b for a, b in outcomes)
                wins = sum(a and not b for a, b in outcomes)
                losses = sum(b and not a for a, b in outcomes)
                p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
                row.update(paired_worlds=len(outcomes), both_success=both, improved_only=wins,
                           baseline_only=losses, both_failure=len(outcomes) - both - wins - losses,
                           seed_a_difference_pp=differences[0], seed_b_difference_pp=differences[1],
                           mean_difference_pp=float(np.mean(differences)), exact_mcnemar_p=float(p))
            comparisons.append(row)
    if all(row["status"] == "complete" for row in comparisons):
        adjusted = 0.0
        for rank, row in enumerate(sorted(comparisons, key=lambda row: row["exact_mcnemar_p"])):
            adjusted = max(adjusted, min(1.0, (len(comparisons) - rank) * row["exact_mcnemar_p"]))
            row["holm_40_p"] = adjusted
    return comparisons


def draw_final_rates(summary, output, labels, colors, count, total):
    fig, axes = plt.subplots(1, 4, figsize=(17, 6), sharey=True)
    order = ("beat_improved", *METHODS)
    for task, title, ax in zip(TASKS, TITLES, axes):
        for index, method in enumerate(order):
            row = next(row for row in summary if row["method"] == method and row["task"] == task)
            if row["status"] != "complete":
                ax.text(.02, index, "pending", transform=ax.get_yaxis_transform(), va="center",
                        color="0.55", fontsize=8)
                continue
            mean, sd = row["mean_success_percent"], row["sample_std_percent"]
            ax.barh(index, mean, xerr=sd, color=colors[method], alpha=.75, capsize=2)
            ax.scatter([row["seed_a_percent"], row["seed_b_percent"]], [index, index],
                       s=18, color="black", zorder=3)
            ax.annotate(f"{mean:.2f}%", (mean + sd, index), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.set(title=title, xlabel="Final success (%)", yticks=range(len(order)),
               yticklabels=[labels[method] for method in order], ylim=(len(order) - .5, -.5))
        ax.set_xlim(0, min(105, max(1, ax.get_xlim()[1] * 1.2)))
        ax.grid(axis="x", alpha=.18)
    fig.suptitle(f"Independent Full Craftax final tests: {count}/{total} complete\n"
                 "Two training seeds; 1024 held-out worlds per seed; bars: mean, whiskers: sample SD, dots: seeds")
    fig.tight_layout(rect=(0, 0, 1, .9))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"final_success_rates.{ext}", dpi=180)
    plt.close(fig)


def report(recipes, confirmation, tests, baselines=BASELINES):
    output = confirmation / "final_report"
    output.mkdir(parents=True, exist_ok=True)
    with (baselines / "per_seed_results.csv").open(newline="") as file:
        baseline_runs = {(r["method"], r["task"], int(r["seed"])): r
                         for r in csv.DictReader(file)}
    curves = []
    with (baselines / "learning_curves.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            curves.append(dict(method=row["method"], task=row["task"], variant="",
                training_seed=int(row["seed"]), frames=int(row["frames"]),
                successes=int(row["successes"]), episodes=int(row["episodes"]),
                success_percent=float(row["success_percent"]),
                ewma_percent=float(row["ewma_percent"])))

    results = []
    for method in ALL_METHODS:
        for task in TASKS:
            improved = method == "beat_improved"
            variant = recipes.get(task, "") if improved else ""
            for holdout_index, seed in enumerate((2, 3) if improved else (0, 1)):
                if improved:
                    run = confirmation / variant / task / f"s{seed}"
                    manifest = read(run / "manifest.json") if variant else {}
                    best = read(run / "best_manifest.json") if variant else {}
                    frames = manifest.get("total_frames", 0)
                    training_status = manifest.get("status", "pending")
                    selected_frames = best.get("total_frames", "")
                    training_complete = (training_status == "total_budget_exhausted"
                                         and frames >= COMPLETE_FRAMES)
                    history = sorted(manifest.get("root_goal_history", []),
                                     key=lambda row: row["total_frames"])
                    if history:
                        xs = np.asarray([row["total_frames"] for row in history])
                        ys = np.asarray([row["success_rate"] * 100 for row in history])
                        for row, value in zip(history, smooth(xs, ys)):
                            curves.append(dict(method=method, task=task, variant=variant,
                                training_seed=seed, frames=row["total_frames"],
                                successes=row["successes"], episodes=row["episodes"],
                                success_percent=row["success_rate"] * 100,
                                ewma_percent=float(value)))
                else:
                    original = baseline_runs[(method, task, seed)]
                    frames = int(original["training_frames"])
                    training_status = original["status"]
                    selected_frames = int(original["selected_frames"])
                    training_complete = True  # The ten baseline runs are already frozen and audited.
                path = tests / method / task / f"s{seed}.json"
                test = read(path)
                status = test_status(test, method=method, task=task, seed=seed,
                    world_seed=WORLD_SEEDS[holdout_index], selected_frames=selected_frames,
                    recipe_selected=bool(variant) if improved else True,
                    training_complete=training_complete)
                complete = status == "complete"
                results.append(dict(method=method, task=task, variant=variant,
                    training_seed=seed, holdout_index=holdout_index,
                    expected_world_seed=WORLD_SEEDS[holdout_index],
                    training_frames=frames, training_status=training_status,
                    selected_frames=selected_frames, status=status,
                    successes=test["successes"] if complete else "",
                    episodes=test["episodes"] if complete else "",
                    final_success_percent=100 * test["successes"] / test["episodes"] if complete else "",
                    test_file=str(path)))

    summary = summarize(results)
    method_summary = summarize_methods(summary)
    comparisons = paired_comparisons(results)
    write_csv(output / "per_seed_results.csv", results, list(results[0]))
    write_csv(output / "final_success_rates.csv", summary, list(summary[0]))
    write_csv(output / "method_summary.csv", method_summary, list(method_summary[0]))
    write_csv(output / "paired_comparisons.csv", comparisons, list(comparisons[0]))
    write_csv(output / "learning_curves.csv", curves,
              ["method", "task", "variant", "training_seed", "frames", "successes",
               "episodes", "success_percent", "ewma_percent"])

    grouped = defaultdict(list)
    for row in curves:
        grouped[(row["method"], row["task"], row["training_seed"])].append(row)
    labels = dict(zip(METHODS, LABELS))
    labels.update(beat="BEAT (original)", beat_improved="BEAT improved")
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    colors["beat_improved"] = "#111111"
    handles = {}
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.5))
    for task, title, ax in zip(TASKS, TITLES, axes):
        for method in ALL_METHODS:
            trajectories = []
            for seed in ((2, 3) if method == "beat_improved" else (0, 1)):
                rows = sorted(grouped.get((method, task, seed), []), key=lambda row: row["frames"])
                if rows:
                    trajectories.append((np.asarray([row["frames"] for row in rows]),
                                         np.asarray([row["ewma_percent"] for row in rows])))
            if not trajectories:
                continue
            improved = method == "beat_improved"
            handle = draw_curves(ax, trajectories, color=colors[method],
                linewidth=2.8 if improved else 1.3, alpha=1 if improved else .65,
                linestyle="--" if "prior" in method else "-", marker="o" if improved else None)
            if handle is not None:
                handles[method] = handle
        chosen = recipes.get(task)
        task_rows = [r for r in results if r["method"] == "beat_improved" and r["task"] == task]
        observed = sum(bool(grouped.get(("beat_improved", task, seed))) for seed in (2, 3))
        finished = sum(r["training_status"] == "total_budget_exhausted"
                       and r["training_frames"] >= COMPLETE_FRAMES for r in task_rows)
        note = (f"{chosen}\n{observed}/2 trajectories; {finished}/2 training complete"
                if chosen else "BEAT improved recipe pending")
        ax.text(.02, .98, note, transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
        ax.set(title=title, xlabel="Training transitions (millions)", xlim=(0, 800))
        ax.set_ylim(0, min(100, max(1, ax.get_ylim()[1])))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Fresh-root development success (%)")
    names = [method for method in ALL_METHODS if method in handles]
    fig.legend([handles[name] for name in names], [labels[name] for name in names],
               loc="lower center", ncol=6, frameon=False, fontsize=9)
    count = sum(row["status"] == "complete" for row in results)
    final_state = "complete" if count == len(results) else "pending"
    fig.suptitle(f"Full Craftax confirmation: development curves; final tests {final_state} ({count}/{len(results)})\n"
                 "20M-transition EWMA; available-trajectory mean and sample SD; "
                 "baseline seeds 0/1, improved seeds 2/3", fontsize=12)
    fig.tight_layout(rect=(0, .13, 1, .88))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)
    draw_final_rates(summary, output, labels, colors, count, len(results))
    (output / "paired_comparisons.txt").write_text(
        "Paired comparisons condition on the two trained policy pairs, using matching world sets.\n"
        "Exact two-sided McNemar p-values use discordant worlds. Holm adjustment across all 40 "
        "task-by-baseline comparisons is reported only after all final tests complete.\n"
        "These world-level tests do not quantify uncertainty across a population of training seeds. "
        "Per-seed differences and the seed sample SD are reported separately.\n")
    print(f"Saved confirmation report to {output}; independent 1024-episode tests: {count}/{len(results)} complete.")
    return results, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, default=BASELINES)
    args = parser.parse_args()
    report(json.loads(args.recipes.read_text()), args.confirmation.resolve(),
           args.tests.resolve(), args.baselines.resolve())
