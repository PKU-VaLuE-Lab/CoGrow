"""Render the selected methods from measured evaluations, without extrapolation."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("v2", "pqn", "ppo", "arm_fm", "voyager", "scalar", "ppo_rnn", "weak_prior")
LABELS = ("BEAT v2", "PQN", "PPO", "ARM-FM", "Voyager", "SCALAR", "PPO-RNN", "Weak-prior (release)")
COLORS = ("#c7136b", "#2ca02c", "#ff7f0e", "#8c564b", "#7f7f7f", "#111111", "#9467bd", "#bcbd22")
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
TITLES = ("Collect diamond", "Enter dungeon", "Unlock gnomish ladder", "Enter gnomish mines")


def seed_segments(membership):
    """Never connect averages computed from different sets of training seeds."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(membership)) + 1, len(membership)]
    return [slice(int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:]) if b > a]


def read_json(path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return default  # Some legacy learners write their live manifest in place.


def run_rows(directory, task):
    history = directory / "evaluation_history.jsonl"
    if history.exists():
        rows = []
        for line in history.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # A live writer may have an unfinished last line.
                continue
            if row.get("task") == task:
                rows.append(row)
        return rows
    manifest = read_json(directory / "manifest.json", {})
    return manifest.get("root_goal_history", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    # The supervisor and a manual refresh may request a report at the same time.
    report_lock = (study / ".report.lock").open("a")
    try:
        fcntl.flock(report_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps(dict(status="already_running", study=str(study))))
        return
    index = read_json(study / "run_index.json")
    protocol = read_json(study / "protocol.json")
    target = protocol["total_frames_per_trajectory"]
    budget_label = "1B" if target == 1_000_000_000 else f"{target / 1e6:g}M"
    prefix_view = protocol.get("reporting_mode") == "retained_prefix"
    historical = defaultdict(list)
    old_csv = ROOT / "runs/full_craftax_all_methods_2seed_20261016/learning_curves.csv"
    with old_csv.open() as f:
        for row in csv.DictReader(f):
            if row["method"] in METHODS:
                historical[row["method"], row["task"], int(row["seed"])].append(
                    dict(frames=int(row["frames"]), successes=int(row["successes"]),
                         episodes=int(row["episodes"])))
    curves = {}
    export, progress, final_results = [], [], []
    for entry in index:
        key = entry["method"], entry["task"], entry["seed"]
        rows = list(historical.get(key, [])) if entry["reused"] else []
        paths = list(dict.fromkeys([entry.get("original_run", entry["run"]), entry["run"],
                                   *entry.get("extension_runs", [])]))
        for name in paths:
            rows.extend(run_rows(Path(name), entry["task"]))
        points = {}
        for row in rows:
            frame = int(row.get("frames", row.get("total_frames", 0)))
            if frame > target:
                continue
            # Keep the original prefix value if a continuation re-evaluates its boundary.
            points.setdefault(frame, (int(row["successes"]), int(row["episodes"])))
        points = sorted(points.items())
        frames = np.array([x[0] for x in points], dtype=np.int64)
        rates = np.array([100 * x[1][0] / x[1][1] for x in points])
        smoothed = rates.copy()
        for i in range(1, len(points)):
            alpha = 1 - 2 ** (-(int(frames[i]) - int(frames[i-1])) / 20_000_000)
            smoothed[i] = smoothed[i-1] + alpha * (rates[i] - smoothed[i-1])
        if len(points):
            curves[key] = frames, smoothed
        for i, (frame, (hits, episodes)) in enumerate(points):
            export.append(dict(method=key[0], task=key[1], seed=key[2], frames=frame,
                               successes=hits, episodes=episodes, success_percent=rates[i],
                               ewma_percent=smoothed[i]))
        last_frame = int(frames[-1]) if len(frames) else 0
        trained_frame = last_frame
        for name in paths:
            directory = Path(name)
            for filename in ("manifest.json", "completed.json"):
                doc = read_json(directory / filename, {})
                trained_frame = max(trained_frame, int(doc.get("total_frames", doc.get("env_steps", 0))))
            files = list((directory / "checkpoints").glob("[0-9]*.msgpack"))
            trained_frame = max([trained_frame, *[int(f.stem) for f in files if f.stem.isdigit()]])
        progress.append(dict(method=key[0], task=key[1], seed=key[2],
                             training_frames=min(trained_frame, target) if prefix_view else trained_frame,
                             source_training_frames=trained_frame, evaluated_frames=last_frame,
                             complete=(trained_frame if prefix_view else last_frame) >= target - 65_535,
                             target_frames=target))
        result = read_json(Path(entry["final_test"]))
        if result:
            if int(result["checkpoint_frames"]) > target:
                raise ValueError(f"Final-test checkpoint exceeds reporting budget: {entry['final_test']}")
            final_results.append({k: v for k, v in result.items() if k != "worlds"})
    fields = ("method", "task", "seed", "frames", "successes", "episodes", "success_percent", "ewma_percent")
    temp = study / "learning_curves.csv.tmp"
    with temp.open("w") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(export)
    temp.replace(study / "learning_curves.csv")
    averages = []
    aggregate = {}
    for method in METHODS:
        for task in TASKS:
            series = [(seed, *curves[method, task, seed]) for seed in range(3)
                      if (method, task, seed) in curves]
            if not series:
                continue
            grid = np.unique(np.concatenate([x for seed, x, y in series]))
            values = np.full((3, len(grid)), np.nan)
            for seed, x, y in series:
                mask = (grid >= x[0]) & (grid <= x[-1])
                values[seed, mask] = np.interp(grid[mask], x, y)
            present = np.isfinite(values)
            n = present.sum(axis=0)
            membership = (present * (1 << np.arange(3))[:, None]).sum(axis=0)
            mean = np.nanmean(values, axis=0)
            sd = np.sqrt(np.nansum((values - mean)**2, axis=0) / np.maximum(n-1, 1))
            aggregate[method, task] = grid, mean, sd, n, membership
            averages.extend(dict(method=method, task=task, frames=int(x), n_seeds=int(k),
                                 seed_ids=";".join(str(seed) for seed in range(3) if bits & (1 << seed)),
                                 mean_percent=float(y), sample_sd_percent=float(s))
                            for x, y, s, k, bits in zip(grid, mean, sd, n, membership))
    with (study / "curve_seed_counts.csv").open("w") as f:
        writer = csv.DictWriter(f, ("method", "task", "frames", "n_seeds", "seed_ids",
                                  "mean_percent", "sample_sd_percent"))
        writer.writeheader()
        writer.writerows(averages)
    available = {m: sum((m, t, s) in curves for t in TASKS for s in range(3)) for m in METHODS}
    finished = sum(row["complete"] for row in progress)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    for layout, size in (((1, 4), (21, 6.5)), ((2, 2), (14, 11))):
        fig, axes = plt.subplots(*layout, figsize=size, sharex=True, sharey=True)
        for ax, task, title in zip(np.asarray(axes).flat, TASKS, TITLES):
            for method, color in zip(METHODS, COLORS):
                if (method, task) not in aggregate:
                    continue
                grid, mean, sd, counts, membership = aggregate[method, task]
                for segment in seed_segments(membership):
                    n = int(counts[segment.start])
                    x, y, spread = grid[segment] / 1e6, mean[segment], sd[segment]
                    ax.plot(x, y, color=color, lw=2.7 if method == "v2" else 1.8,
                            ls={3: "-", 2: "--", 1: ":"}[n],
                            marker="o" if len(x) == 1 else None, markersize=3)
                    if n >= 2:
                        ax.fill_between(x, np.clip(y-spread, 0, 100),
                                        np.clip(y+spread, 0, 100), color=color, alpha=.12)
            ax.set(title=title, xlim=(0, target / 1e6), ylim=(-1, 101),
                   xlabel="Environment steps (M)")
            ax.set_xticks(np.arange(0, target / 1e6 + 1, 200))
            ax.grid(alpha=.2)
            if target > 800_000_000:
                ax.axvline(800, color="#aaaaaa", lw=.8, ls=":", zorder=0)
        for ax in np.asarray(axes).reshape(layout)[:, 0]:
            ax.set_ylabel("Fresh-root success (%)")
        handles = [Line2D([0], [0], color=c, lw=2.5,
                          label=label + (" [pending]" if not available[m] else ""))
                   for m, label, c in zip(METHODS, LABELS, COLORS)]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .94))
        fig.suptitle(f"Full Craftax · selected methods · 3 seeds · {budget_label} "
                     + ("cap" if prefix_view else "target")
                     + ("" if finished == 96 else f"  [in progress: {finished}/96 at target]"), y=.995, fontsize=16)
        budget_note = protocol.get("figure_budget_note",
            "800M → 1B extensions: v2 restores full state but extends the LR schedule; "
            "legacy baseline extensions reset optimizer/env/RNG.")
        caption = ("20M EWMA per seed; mean ± sample SD. Solid: 3 seeds; dashed: 2; dotted: 1. "
                   "Lines break when the seed set changes; no extrapolation.\n"
                   + budget_note + "\n"
                   "Reused ARM-FM/Voyager seeds 0/1: gpt-5.6-sol / xhigh; new Codex calls: gpt-6.1-sol / xhigh. "
                   "\n"
                   + protocol.get("figure_scalar_note",
                       "SCALAR: released skill modules; Full Diamond via author KB/resolver; no online LLM refinement.") + "\n"
                   f"Updated {now}. Training at target: {finished}/96; held-out tests: {len(final_results)}/96.")
        fig.text(.5, .018, caption, ha="center", va="bottom", fontsize=9, linespacing=1.6)
        fig.subplots_adjust(top=.80 if layout == (1, 4) else .86,
                            bottom=(.34 if prefix_view else .30) if layout == (1, 4)
                                   else (.22 if prefix_view else .19),
                            hspace=.24, wspace=.12)
        stem = f"learning_curves_selected_{budget_label}" + ("_2x2" if layout == (2, 2) else "")
        for suffix in ("png", "pdf"):
            temp = study / f".{stem}.{suffix}"
            fig.savefig(temp, dpi=180, format=suffix, bbox_inches="tight")
            temp.replace(study / f"{stem}.{suffix}")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    seed_colors = ("#0072B2", "#D55E00", "#009E73")
    for ax, task, title in zip(axes.flat, TASKS, TITLES):
        for seed, color in enumerate(seed_colors):
            if ("v2", task, seed) in curves:
                x, y = curves["v2", task, seed]
                ax.plot(x / 1e6, y, color=color, lw=2, label=f"Seed {seed}")
        ax.set(title=title, xlim=(0, target / 1e6), ylim=(-1, 101), xlabel="Environment steps (M)")
        ax.set_xticks(np.arange(0, target / 1e6 + 1, 200))
        if target > 800_000_000:
            ax.axvline(800, color="#777777", lw=1, ls=":")
        ax.grid(alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fresh-root success (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(.5, .96))
    fig.suptitle(f"BEAT v2 · individual training seeds · {budget_label} "
                 + ("cap" if prefix_view else "target"), y=.995, fontsize=16)
    v2_note = ("Only the original 800M prefixes are included; extension data are excluded."
               if prefix_view else
               "Dotted vertical line: 800M budget boundary. Full state restored; LR schedule extended to 1B.")
    fig.text(.5, .02, "20M EWMA for each individual seed; no averaging or extrapolation.\n"
             + v2_note + "\n"
             f"Updated {now}.", ha="center", va="bottom", fontsize=9, linespacing=1.6)
    fig.subplots_adjust(top=.88, bottom=.16, hspace=.26, wspace=.12)
    per_seed_png = study / f"learning_curves_v2_per_seed_{budget_label}.png"
    temp = per_seed_png.with_name("." + per_seed_png.name)
    fig.savefig(temp, dpi=180, format="png", bbox_inches="tight")
    temp.replace(per_seed_png)
    plt.close(fig)
    summary = dict(updated_at=now, target_frames=target, complete_task_seeds=finished,
                   total_task_seeds=96, progress=progress, final_results=final_results,
                   complete_final_tests=len(final_results), total_final_tests=96,
                   png=str(study / f"learning_curves_selected_{budget_label}.png"),
                   v2_per_seed_png=str(per_seed_png),
                   aggregation="20M EWMA per seed; no connections across changes in seed membership; "
                               "solid=3, dashed=2, dotted=1; sample SD where n>=2")
    temp = study / "figure_status.json.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(study / "figure_status.json")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("progress", "final_results")}))


if __name__ == "__main__":
    main()
