"""Render the retained three-seed Craftax curves in BEAT.pdf Fig. 3/4 style."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
TITLES = ("CollectDiamond", "EnterDungeon", "UnlockGnomishLadder", "EnterGnomishMines")
# Preserve the paper's panel-specific axes, expanding only the two deeper
# objectives to contain the new three-seed measurements and uncertainty bands.
YLIMITS = (30, 100, 50, 25)
YTICKS = ((0, 10, 20, 30), (0, 25, 50, 75, 100),
          (0, 10, 20, 30, 40, 50), (0, 5, 10, 15, 20, 25))
COLORS = {"v2": "#0072B2", "arm_fm": "#009E73", "voyager": "#D55E00",
          "ppo": "#7030A0", "pqn": "#56B4E9", "ppo_rnn": "#CC79A7",
          "scalar": "#E69F00", "weak_prior": "#008000"}
GROUPS = {
    "fig3_baselines": (("v2", "BEAT"), ("arm_fm", "ARM-FM"),
                       ("voyager", "Voyager"), ("ppo", "PPO"), ("pqn", "PQN"),
                       ("ppo_rnn", "PPO-RNN"), ("scalar", "scalar")),
    "fig4_prior_ablation": (("ppo", "PPO"), ("weak_prior", "Weak-prior PPO"),
                            ("scalar", "strong-prior"), ("v2", "BEAT")),
}


def export(study: Path, output: Path):
    source = study / "curve_seed_counts.csv"
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = defaultdict(list)
    for row in rows:
        assert 0 <= int(row["frames"]) <= 800_000_000
        grouped[row["method"], row["task"]].append(row)
    for key in grouped:
        grouped[key].sort(key=lambda row: int(row["frames"]))
    summary = json.loads((study / "final_test_summary_800M.json").read_text())
    assert summary["heldout_tests_complete"] == summary["heldout_tests_expected"] == 96
    assert not summary["missing_tests"]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#777777", "axes.linewidth": .7,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    exports = {}
    for stem, methods in GROUPS.items():
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.1), sharex=True)
        plotted, omitted = [], []
        for ax, task, title, maximum, ticks in zip(axes, TASKS, TITLES, YLIMITS, YTICKS):
            for method, label in methods:
                points = grouped[method, task]
                indices = np.array([i for i, row in enumerate(points) if int(row["n_seeds"]) == 3])
                assert len(indices) >= 2, (method, task)
                selected = [points[int(i)] for i in indices]
                assert all(row["seed_ids"] == "0;1;2" for row in selected)
                plotted.extend(dict(row, label=label) for row in selected)
                omitted.extend(row for row in points if int(row["n_seeds"]) != 3)
                # Keep gaps if seed coverage changes; never extend a series past
                # its three-seed common range or add a synthetic point at zero.
                segments = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
                for segment in segments:
                    data = [points[int(i)] for i in segment]
                    x = np.array([int(row["frames"]) / 1e6 for row in data])
                    y = np.array([float(row["mean_percent"]) for row in data])
                    sd = np.array([float(row["sample_sd_percent"]) for row in data])
                    assert np.all(np.isfinite(y)) and np.all(np.isfinite(sd)) and np.all(sd >= 0)
                    assert np.max(np.clip(y + sd, 0, 100)) <= maximum
                    ax.fill_between(x, np.clip(y - sd, 0, 100), np.clip(y + sd, 0, 100),
                                    color=COLORS[method], alpha=.12, linewidth=0, zorder=1)
                    ax.plot(x, y, color=COLORS[method], lw=2.2 if method == "v2" else 1.6,
                            zorder=4 if method == "v2" else 2)
            ax.set_title(title, pad=8)
            ax.set(xlim=(0, 800), ylim=(0, maximum), xticks=(0, 200, 400, 600, 800), yticks=ticks)
            ax.tick_params(axis="both", length=0, pad=6)
        axes[0].set_ylabel("Success rate (%)", labelpad=8)
        fig.subplots_adjust(left=.058, right=.985, bottom=.30, top=.90, wspace=.30)
        fig.supxlabel("Environment steps (M)", x=.527, y=.18, fontsize=11)
        handles = [Line2D([], [], color=COLORS[method], lw=2.2 if method == "v2" else 1.6,
                          label=label) for method, label in methods]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.527, .035),
                   ncol=len(methods), frameon=False, fontsize=9.5, handlelength=1.8,
                   handletextpad=.4, columnspacing=1.2)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{stem}.{extension}", dpi=300)
        plt.close(fig)
        with (output / f"{stem}_plotted_statistics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, [*rows[0], "label"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(plotted)
        exports[stem] = dict(methods=dict(methods), plotted_points=len(plotted),
                             omitted_partial_seed_points=omitted,
                             png=f"{stem}.png", pdf=f"{stem}.pdf")
    metadata = dict(
        generated_at=datetime.now(timezone.utc).isoformat(),
        reference_paper="BEAT.pdf", reference_pages=[8, 9],
        source_statistics=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        source_statistics_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seeds=[0, 1, 2], reporting_cap_frames=800_000_000,
        budget_note="Retained <=800M prefixes; some methods retain original 1B learning-rate schedules.",
        statistic="Development success; 20M-frame causal EWMA per seed, then linear alignment "
                  "within shared observed ranges, unweighted mean and sample SD (ddof=1). "
                  "Reuses validated stored statistics without resmoothing or extrapolation.",
        bands="mean +/- sample SD, clipped only at the probability bounds 0 and 100 percent",
        layout=[1, 4], canvas_inches=[13.6, 4.1], y_limits={t: [0, m] for t, m in zip(TASKS, YLIMITS)},
        method_notes={
            "v2": "BEAT labels the final v2 trajectories (previous figure label: CoGrow (v2)).",
            "scalar": "Same corrected SCALAR fixed-module adaptation in both figures; "
                      "labels are scalar and strong-prior, respectively.",
            "weak_prior": "Release achievement-bonus prior, not the manuscript's manually staged variant.",
        },
        omitted_paper_baselines="SAC, GRPO and SkillRL have only older two-seed measurements; "
                                "they are not included in the retained three-seed study.",
        figures=exports,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({name: {k: value[k] for k in ("png", "pdf", "plotted_points")}
                      for name, value in exports.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "experiments/craftax_full/results")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/craftax_full/figures/paper_style_3seed")
    args = parser.parse_args()
    export(args.study.resolve(), args.output.resolve())
