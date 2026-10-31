"""Export the completed 800M comparison with the same validated curve statistics."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

METHODS = ('v2', 'pqn', 'ppo', 'arm_fm', 'voyager', 'scalar', 'ppo_rnn', 'weak_prior')
LABELS = ('CoGrow (v2)', 'PQN', 'PPO', 'ARM-FM', 'Voyager', 'SCALAR', 'PPO-RNN', 'Weak-prior')
COLORS = ('#c7136b', '#2ca02c', '#ff7f0e', '#8c564b', '#7f7f7f', '#111111', '#9467bd', '#bcbd22')
TASKS = ('collect_diamond', 'enter_dungeon', 'unlock_gnomish_ladder', 'enter_gnomish_mines')
TITLES = ('Collect Diamond', 'Enter Dungeon', 'Unlock Gnomish Ladder', 'Enter Gnomish Mines')


def export(study, output):
    summary = json.loads((study / 'final_test_summary_800M.json').read_text())
    assert summary['heldout_tests_complete'] == summary['heldout_tests_expected'] == 96
    assert not summary['missing_tests']
    assert all(r['n_seeds'] == 3 for r in summary['summaries'])
    with (study / 'curve_seed_counts.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert all(0 <= int(r['frames']) <= 800_000_000 for r in rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['method'], row['task']].append(row)
    assert set(groups) == {(m, t) for m in METHODS for t in TASKS}
    plotted, omitted = [], []
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 12.5, 'axes.labelsize': 11.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white',
    })
    fig, axes = plt.subplots(1, 4, figsize=(18.8, 4.8), sharex=True, sharey=True)
    for ax, task, title in zip(axes, TASKS, TITLES):
        for method, color in zip(METHODS, COLORS):
            points = sorted(groups[method, task], key=lambda r: int(r['frames']))
            indices = np.array([i for i, r in enumerate(points) if int(r['n_seeds']) == 3])
            assert len(indices) >= 2
            omitted.extend(r for r in points if int(r['n_seeds']) != 3)
            selected = [points[int(i)] for i in indices]
            assert all(r['seed_ids'] == '0;1;2' for r in selected)
            plotted.extend(selected)
            # Do not join intervals separated by a change in available seeds.
            for segment in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
                data = [points[int(i)] for i in segment]
                x = np.array([int(r['frames']) / 1e6 for r in data])
                mean = np.array([float(r['mean_percent']) for r in data])
                sd = np.array([float(r['sample_sd_percent']) for r in data])
                ax.fill_between(x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100),
                                color=color, alpha=.13, linewidth=0, zorder=1)
                ax.plot(x, mean, color=color, lw=2.8 if method == 'v2' else 1.8,
                        zorder=4 if method == 'v2' else 2,
                        marker='o' if len(x) == 1 else None, markersize=3)
        ax.set(title=title, xlim=(0, 800), ylim=(-1, 101), xlabel='Environment steps (M)')
        ax.set_xticks([0, 200, 400, 600, 800])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.grid(color='#e7e7e7', linewidth=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=3.5, width=.8, colors='#333333')
        ax.set_title(title, pad=12)
    axes[0].set_ylabel('Fresh-start task success (%)')
    handles = [Line2D([], [], color=c, lw=2.8 if m == 'v2' else 2, label=label)
               for m, label, c in zip(METHODS, LABELS, COLORS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51, 1.005),
               ncol=8, frameon=False, columnspacing=1.8, handlelength=2.1,
               handletextpad=.55, fontsize=11)
    fig.subplots_adjust(left=.05, right=.995, bottom=.19, top=.83, wspace=.13)
    fig.text(.52, .025,
             'Development evaluations · 3-seed mean ± sample SD · 20M EWMA · Common evaluation range; no extrapolation',
             ha='center', va='bottom', fontsize=9.3, color='#444444')
    stem = 'craftax_800M_3seeds'
    for suffix in ('png', 'pdf'):
        path = output / f'{stem}.{suffix}'
        temporary = path.with_name('.' + path.name)
        fig.savefig(temporary, dpi=300, format=suffix, bbox_inches='tight', pad_inches=.10)
        temporary.replace(path)
    plt.close(fig)
    with (output / f'{stem}_plotted_statistics.csv').open('w') as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(plotted)
    for name in ('table_craftax_800M.tex', 'final_test_summary_800M.csv',
                 'final_test_per_seed_800M.csv', 'final_test_summary_800M.json', 'protocol.json'):
        shutil.copy2(study / name, output / name)
    protocol = json.loads((study / 'protocol.json').read_text())
    metadata = dict(
        generated_at=datetime.now(timezone.utc).isoformat(), source_report=str(study),
        source_statistics=str(study / 'curve_seed_counts.csv'),
        source_statistics_sha256=hashlib.sha256((study / 'curve_seed_counts.csv').read_bytes()).hexdigest(),
        png=str(output / f'{stem}.png'), pdf=str(output / f'{stem}.pdf'),
        layout=[1, 4], x_axis_max_frames=800_000_000, all_panels_y_limits=[-1, 101],
        completed_heldout_tests=96, expected_heldout_tests=96,
        methods=dict(zip(METHODS, LABELS)), smoothing_half_life_frames=20_000_000,
        statistics='Unchanged validated 20M per-seed EWMA, then unweighted mean and sample SD; three seeds at every plotted point.',
        omitted_partial_seed_points=omitted,
        omission_reason='Only the evaluation range shared by all three seeds is shown; partial-seed tail points remain in the full audit figure.',
        original_lr_schedules_retained=True,
        historical_planner_model_exception=protocol['historical_planner_model_exception'],
        method_notes=protocol.get('table_method_notes', ''),
        audit_figure=str(study / 'learning_curves_selected_800M.png'),
    )
    (output / f'{stem}_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({k: metadata[k] for k in ('png', 'pdf', 'completed_heldout_tests')}, indent=2))
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.study.resolve(), args.output.resolve())
