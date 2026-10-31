"""Write a complete, three-seed Craftax table; refuse partial held-out results."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path

METHODS = ['ppo', 'pqn', 'ppo_rnn', 'voyager', 'arm_fm', 'weak_prior', 'scalar', 'v2']
TASKS = ['collect_diamond', 'enter_dungeon', 'unlock_gnomish_ladder', 'enter_gnomish_mines']
LABELS = [r'PPO~\citep{ppo}', r'PQN~\citep{pqn}', 'PPO-RNN',
          r'Voyager~\citep{voyager}', r'ARM-FM~\citep{armfm}',
          'Human-designed Prior', r'Strong Prior~\citep{scalar}', r'\textbf{CoGrow}']


def write_table(study):
    summary = json.loads((study / 'final_test_summary_800M.json').read_text())
    assert summary['heldout_tests_complete'] == summary['heldout_tests_expected'] == 96
    assert not summary['missing_tests']
    with (study / 'final_test_per_seed_800M.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 96
    by_key = {(r['method'], r['task'], int(r['seed'])): r for r in rows}
    assert set(by_key) == {(m, t, s) for m in METHODS for t in TASKS for s in range(3)}
    values = {}
    for method in METHODS:
        rates = []
        for task in TASKS:
            seeds = [by_key[method, task, seed] for seed in range(3)]
            assert all(int(r['episodes']) == 1024 and int(r['checkpoint_frames']) <= 800_000_000 for r in seeds)
            rates.append(sum(Fraction(100 * int(r['successes']), 1024) for r in seeds) / 3)
        values[method] = [*rates, sum(rates) / 4]
    ranks = [sorted({values[m][col] for m in METHODS}, reverse=True) for col in range(5)]
    text = r'''% Source: validated final_test_per_seed_800M.csv; CoGrow = BEAT v2.
% Human-designed Prior = weak_prior; Strong Prior = released SCALAR.
% Means and rankings use exact success counts before rounding.
% Method variants, original LR schedules and historical planner models: protocol.json.
% Requires booktabs, graphicx, xcolor with table option, and the paper's citation macros.
\begin{table*}[t]
\centering
\caption{\textbf{Craftax results (\%)} using checkpoints selected within
800M environment steps. For each training seed, the checkpoint with the
highest success rate on 256 development episodes is selected and evaluated
on 1,024 independent held-out fresh-start episodes. Entries report means
over three training seeds. Avg. is the unweighted mean of the four
unrounded task means. Bold and underlined values denote the best and
second-best results, respectively.}
\label{tab:craftax-full}

\vspace{0.06in}
\resizebox{\textwidth}{!}{%
\renewcommand{\arraystretch}{1.30}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Method} & \textbf{Collect Diamond} & \textbf{Enter Dungeon}
& \textbf{Unlock Gnomish} & \textbf{Enter Mines} & \textbf{Avg.} \\
\midrule
'''
    sections = {0: ('F3F5F7', 'General RL Baselines'),
                3: ('EAF1FB', 'Structured / Skill-Based Baselines'),
                5: ('EEF5EC', 'Prior Ablation'), 7: ('FCEFEA', 'Ours')}
    for i, (method, label) in enumerate(zip(METHODS, LABELS)):
        if i in sections:
            color, title = sections[i]
            if i:
                text += '\n\\addlinespace[2pt]\n'
            text += '\\rowcolor[HTML]{' + color + '}\n'
            text += '\\multicolumn{6}{@{}l}{\\textbf{' + title + '}} \\\\\n\n'
        cells = []
        for col, value in enumerate(values[method]):
            cell = f'{float(value):.2f}'
            if value == ranks[col][0]:
                cell = '\\textbf{' + cell + '}'
            elif len(ranks[col]) > 1 and value == ranks[col][1]:
                cell = '\\underline{' + cell + '}'
            cells.append(cell)
        text += label + '\n  & ' + ' & '.join(cells) + ' \\\\\n'
    text += r'''
\bottomrule
\end{tabular}%
}
\vspace{-0.08in}
\end{table*}
'''
    assert '\\dagger' not in text and '\\footnotesize' not in text
    path = study / 'table_craftax_800M.tex'
    path.write_text(text)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    print(write_table(parser.parse_args().study.resolve()))
