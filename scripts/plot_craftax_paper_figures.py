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
          "scalar": "#E69F00", "weak_prior": "#008000", "legacy_strong_prior": "#555555"}
GROUPS = {
    "fig3_baselines": (("v2", "BEAT"), ("arm_fm", "ARM-FM"),
                       ("voyager", "Voyager"), ("ppo", "PPO"), ("pqn", "PQN"),
                       ("ppo_rnn", "PPO-RNN"), ("scalar", "scalar")),
    "fig4_prior_ablation": (("ppo", "PPO"), ("weak_prior", "Weak-prior PPO"),
                            ("scalar", "strong-prior"), ("v2", "BEAT")),
}


def legacy_statistics(path):
    """Align the separately identified historical two-seed fixed-tree reference."""
    with path.open(newline="") as stream:
        raw = list(csv.DictReader(stream))
    assert {r["method"] for r in raw} == {"strong_prior"}
    assert {(r["task"], int(r["seed"])) for r in raw} == {(t, s) for t in TASKS for s in (0, 1)}
    rows = []
    for task in TASKS:
        series = []
        for seed in (0, 1):
            points = sorted((r for r in raw if r["task"] == task and int(r["seed"]) == seed),
                            key=lambda r: int(r["frames"]))
            x = np.array([int(r["frames"]) for r in points])
            assert np.all(np.diff(x) > 0) and x[-1] <= 800_000_000
            y = np.array([float(r["ewma_percent"]) for r in points])
            for i, row in enumerate(points):
                rate = 100 * int(row["successes"]) / int(row["episodes"])
                assert np.isclose(rate, float(row["success_percent"]), rtol=0, atol=1e-12)
                expected = rate if i == 0 else y[i-1] + (1 - 2 ** (-(x[i]-x[i-1])/20_000_000)) * (rate-y[i-1])
                assert np.isclose(expected, y[i], rtol=0, atol=1e-12)
            series.append((x, y))
        start, end = max(x[0] for x, _ in series), min(x[-1] for x, _ in series)
        grid = np.unique(np.concatenate([x[(x >= start) & (x <= end)] for x, _ in series]))
        values = np.array([np.interp(grid, x, y) for x, y in series])
        rows.extend(dict(method="legacy_strong_prior", task=task, frames=str(int(frame)),
                         n_seeds="2", seed_ids="0;1", mean_percent=str(float(mean)),
                         sample_sd_percent=str(float(sd)))
                    for frame, mean, sd in zip(grid, values.mean(axis=0), values.std(axis=0, ddof=1)))
    return rows


def export(study: Path, output: Path, legacy_curves: Path | None = None,
           task_specific_prior: bool = False, clean_pair: bool = False):
    task_specific_prior = task_specific_prior or clean_pair
    if task_specific_prior and legacy_curves is None:
        raise ValueError("task-specific prior requires the historical measured curves")
    source = study / "curve_seed_counts.csv"
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = GROUPS
    if legacy_curves is not None:
        rows.extend(legacy_statistics(legacy_curves))
        extra = (*GROUPS["fig4_prior_ablation"][:-1], ("ppo_rnn", "PPO-RNN"), ("v2", "BEAT"))
        groups = {
            "fig4_prior_with_ppo_rnn": extra,
            "fig4_prior_legacy_reference": (*extra[:-1],
                ("legacy_strong_prior", "strong-prior (legacy, 2 seeds)"), ("v2", "BEAT")),
        }
        if task_specific_prior:
            groups = {"fig4_prior_task_specific": extra}
        if clean_pair:
            groups = {
                "fig3_baselines": tuple(item for item in GROUPS["fig3_baselines"] if item[0] not in ("ppo_rnn", "ppo")),
                "fig4_prior_ablation": tuple(item for item in GROUPS["fig4_prior_ablation"] if item[0] != "ppo"),
            }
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
    for stem, methods in groups.items():
        uses_task_specific_prior = task_specific_prior and stem != "fig3_baselines"
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.1), sharex=True)
        plotted, omitted = [], []
        for ax, task, title, maximum, ticks in zip(axes, TASKS, TITLES, YLIMITS, YTICKS):
            for method, label in methods:
                source_method = ("legacy_strong_prior" if uses_task_specific_prior
                                 and method == "scalar" and task == "enter_dungeon" else method)
                points = grouped[source_method, task]
                expected_seeds = 2 if source_method == "legacy_strong_prior" else 3
                seed_ids = "0;1" if expected_seeds == 2 else "0;1;2"
                indices = np.array([i for i, row in enumerate(points) if int(row["n_seeds"]) == expected_seeds])
                assert len(indices) >= 2, (method, task)
                selected = [points[int(i)] for i in indices]
                assert all(row["seed_ids"] == seed_ids for row in selected)
                plotted.extend(dict(row, label=label) for row in selected)
                omitted.extend(row for row in points if int(row["n_seeds"]) != expected_seeds)
                # Keep gaps if seed coverage changes; never extend a series past
                # its declared-seed common range or add a synthetic point at zero.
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
                            ls="--" if method == "legacy_strong_prior" else "-",
                            zorder=4 if method == "v2" else 2)
            ax.set_title(title, pad=8)
            ax.set(xlim=(0, 800), ylim=(0, maximum), xticks=(0, 200, 400, 600, 800), yticks=ticks)
            ax.tick_params(axis="both", length=0, pad=6)
        axes[0].set_ylabel("Success rate (%)", labelpad=8)
        fig.subplots_adjust(left=.058, right=.985, bottom=.30, top=.90, wspace=.30)
        fig.supxlabel("Environment steps (M)", x=.527, y=.18, fontsize=11)
        handles = [Line2D([], [], color=COLORS[method], lw=2.2 if method == "v2" else 1.6,
                          ls="--" if method == "legacy_strong_prior" else "-",
                          label=label) for method, label in methods]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.527, .035),
                   ncol=len(methods), frameon=False, fontsize=9.5, handlelength=1.8,
                   handletextpad=.4, columnspacing=1.2)
        if uses_task_specific_prior and not clean_pair:
            fig.text(.527, .008,
                     "strong-prior: EnterDungeon uses legacy fixed-tree (2 seeds); other tasks use SCALAR (3 seeds).",
                     ha="center", va="bottom", fontsize=7.2, color="#555555")
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{stem}.{extension}", dpi=300)
        plt.close(fig)
        with (output / f"{stem}_plotted_statistics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, [*rows[0], "label"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(plotted)
        exports[stem] = dict(methods=dict(methods), plotted_points=len(plotted),
                             in_figure_provenance_note=uses_task_specific_prior and not clean_pair,
                             seeds_by_method={m: [0, 1] if m == "legacy_strong_prior" else [0, 1, 2]
                                              for m, _ in methods},
                             omitted_partial_seed_points=omitted,
                             png=f"{stem}.png", pdf=f"{stem}.pdf")
        if uses_task_specific_prior:
            del exports[stem]["seeds_by_method"]
            exports[stem]["series_by_task"] = {
                task: {label: dict(
                    source_method="legacy_strong_prior" if method == "scalar" and task == "enter_dungeon" else method,
                    seeds=[0, 1] if method == "scalar" and task == "enter_dungeon" else [0, 1, 2],
                    color=COLORS[method], linestyle="solid")
                    for method, label in methods} for task in TASKS}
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
    if legacy_curves is not None:
        metadata["primary_comparison_seeds"] = metadata.pop("seeds")
        metadata["legacy_reference"] = dict(
            source=str(legacy_curves.relative_to(ROOT)) if legacy_curves.is_relative_to(ROOT) else str(legacy_curves),
            sha256=hashlib.sha256(legacy_curves.read_bytes()).hexdigest(), seeds=[0, 1],
            label="strong-prior (legacy, 2 seeds)", linestyle="dashed",
            implementation="Historical BEAT fixed-tree strong_prior adapter, not the published SCALAR runtime.",
            aggregation="20M causal EWMA per seed, then linear alignment over their common range, mean +/- sample SD.")
        metadata["method_notes"]["ppo_rnn"] = "Additional three-seed recurrent PPO comparator; architecture control, not a new prior treatment."
        metadata["method_notes"]["scalar"] = "Retained published SCALAR fixed-module adaptation, unchanged and labelled strong-prior in both prior figures."
    if task_specific_prior:
        metadata["legacy_reference"].update(label="strong-prior", linestyle="solid", color=COLORS["scalar"],
                                             tasks=["enter_dungeon"])
        metadata["method_notes"]["scalar"] = (
            "Shared strong-prior legend label: historical fixed-tree adapter (2 seeds) for EnterDungeon; "
            "retained SCALAR fixed modules (3 seeds) for the other three tasks. Different implementations.")
        metadata["presentation_scope"] = (
            "User-requested task-specific historical comparison, selected after observing results. "
            "Not a uniform implementation or an all-three-seed ablation; original comparisons and main table unchanged.")
    if clean_pair:
        metadata["method_notes"].pop("ppo_rnn", None)
        metadata["display_changes"] = "PPO-RNN and native PPO omitted from both figures; in-figure footnote omitted at user request."
        metadata["method_notes"]["scalar"] = (
            "Baseline figure: retained SCALAR in all four tasks, 3 seeds. Prior figure: shared strong-prior label; "
            "historical fixed-tree adapter for EnterDungeon (2 seeds), retained SCALAR for the other tasks (3 seeds).")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({name: {k: value[k] for k in ("png", "pdf", "plotted_points")}
                      for name, value in exports.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "experiments/craftax_full/results")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/craftax_full/figures/paper_style_3seed")
    parser.add_argument("--legacy-curves", type=Path,
                        help="Export prior follow-up variants with PPO-RNN and a separately labelled two-seed historical reference")
    parser.add_argument("--task-specific-prior", action="store_true",
                        help="Use the legacy prior only for EnterDungeon under a shared strong-prior label, with a visible provenance note")
    parser.add_argument("--clean-pair", action="store_true",
                        help="Export baseline and task-specific prior figures without PPO-RNN, native PPO or the in-figure footnote; retain provenance in metadata")
    args = parser.parse_args()
    if (args.task_specific_prior or args.clean_pair) and args.legacy_curves is None:
        parser.error("--task-specific-prior / --clean-pair requires --legacy-curves")
    export(args.study.resolve(), args.output.resolve(),
           args.legacy_curves.resolve() if args.legacy_curves is not None else None,
           args.task_specific_prior, args.clean_pair)
