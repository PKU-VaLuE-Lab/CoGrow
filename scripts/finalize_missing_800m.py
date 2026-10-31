"""Publish repaired curves and a footnote-free table only after all 96 tests validate."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from write_craftax_table_800m import write_table

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def key(row):
    return row['method'], row['task'], int(row['seed'])


def main(repair):
    protocol = read(repair / 'protocol.json')
    study = Path(protocol['source_study'])
    view = study / 'retained_800M'
    lock = (view / '.repair.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read(repair / 'job_status.json')
    assert len(state) == 5 and all(r['status'] == 'complete' for r in state.values())
    reruns = read(repair / 'run_index.json')
    assert len(reruns) == len({key(r) for r in reruns}) == 5
    index = read(view / 'run_index.json')
    selections = read(view / 'selection.json')
    index_map = {key(r): r for r in index}
    selection_map = {key(r): r for r in selections}
    replacements = []
    for rerun in reruns:
        run = Path(rerun['run'])
        selected = read(run / 'selection_record.json')
        frozen = read(run / 'selected_manifest_800M.json')
        result = read(rerun['final_test'])
        assert result['method'] == rerun['method'] and result['task'] == rerun['task']
        assert result['checkpoint'] == frozen['latest_checkpoint']
        assert result['checkpoint_frames'] == selected['frames'] <= 800_000_000
        assert result['world_seed'] == 110020000 and result['training_seed'] == 2
        assert result['episodes'] == 1024 and len(result['worlds']) == 1024
        assert sum(w['success'] for w in result['worlds']) == result['successes']
        assert hashlib.sha256(Path(result['checkpoint']).read_bytes()).hexdigest() == selected['checkpoint_sha256']
        old = selection_map[key(rerun)]
        assert old['status'] in ('unavailable_checkpoint', 'rerun_evaluated')
        replacements.append(dict(method=rerun['method'], task=rerun['task'], seed=2,
                                 run=str(run), superseded_run=rerun['superseded_run'],
                                 provenance=str(run / 'rerun_provenance.json'),
                                 reason='Missing historical weights; fresh seed-2 rerun replaces both curve and held-out result.'))
        index_map[key(rerun)] = rerun
        selection_map[key(rerun)] = dict(selected, status='rerun_evaluated')
    stage = repair / 'completed_report'
    stage.mkdir(exist_ok=True)
    write(stage / 'run_index.json', [index_map[key(e)] for e in index])
    write(stage / 'selection.json', [selection_map[key(e)] for e in selections])
    protocol = read(view / 'protocol.json')
    protocol.update(missing_final_tests=[], rerun_replacements=replacements,
                    repair_directory=str(repair),
                    repair_completed_at=datetime.now(timezone.utc).isoformat(),
                    table_method_notes=(
                        'SCALAR uses released skill modules (Full Diamond: author KB/resolver), without online LLM refinement. '
                        'Original LR schedules are retained, including original 1B schedules stopped at 800M. '
                        'Reused ARM-FM/Voyager seeds 0/1 use gpt-5.6-sol/xhigh; new calls use gpt-6.1-sol/xhigh.'),
                    figure_budget_note=(
                        'Only evaluations and selected checkpoints at ≤800M are included; original LR schedules retained.\n'
                        'Five missing ARM-FM/Voyager seed-2 trajectories rerun from scratch, replacing both curves and held-out tests.'))
    write(stage / 'protocol.json', protocol)
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    for script in ('report_selected_craftax.py', 'summarize_retained_800m.py'):
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--study', str(stage)],
                       env=env, cwd=ROOT, check=True)
    summary = read(stage / 'final_test_summary_800M.json')
    assert summary['heldout_tests_complete'] == 96 and not summary['missing_tests']
    assert all(r['n_seeds'] == 3 for r in summary['summaries'])
    replaced = {key(r) for r in replacements}
    with (repair / 'original_report/final_test_per_seed_800M.csv').open() as file:
        original = {key(r): r for r in csv.DictReader(file)}
    with (stage / 'final_test_per_seed_800M.csv').open() as file:
        updated = {key(r): r for r in csv.DictReader(file)}
    assert len(original) == 91
    assert all(updated[k] == r for k, r in original.items() if k not in replaced)
    table = write_table(stage)
    # Compile the table syntax; citation keys are placeholders in this private check.
    preview = repair / 'table_syntax_check'
    preview.mkdir(exist_ok=True)
    tex = (r'\documentclass[twocolumn]{article}' + '\n' +
           r'\usepackage{booktabs,graphicx}' + '\n' + r'\usepackage[table]{xcolor}' + '\n' +
           r'\newcommand{\citep}[1]{[#1]}' + '\n' + r'\begin{document}' + '\n' +
           table.read_text() + '\n' + r'\end{document}' + '\n')
    (preview / 'preview.tex').write_text(tex)
    with (preview / 'compile.log').open('w') as log:
        subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'preview.tex'],
                       cwd=preview, stdout=log, stderr=subprocess.STDOUT, check=True)
    figure = read(stage / 'figure_status.json')
    assert figure['complete_final_tests'] == 96
    figure['png'] = str(view / 'learning_curves_selected_800M.png')
    figure['v2_per_seed_png'] = str(view / 'learning_curves_v2_per_seed_800M.png')
    write(stage / 'figure_status.json', figure)
    # Nothing is published until tests, unchanged results, plot data and LaTeX pass.
    with (view / '.report.lock').open('a') as report_lock:
        fcntl.flock(report_lock, fcntl.LOCK_EX)
        for path in stage.iterdir():
            if path.suffix not in ('.json', '.csv', '.png', '.pdf', '.tex'):
                continue
            target = view / path.name
            temp = target.with_name('.repair_' + target.name)
            shutil.copy2(path, temp)
            temp.replace(target)
        primary = read(study / 'primary_result.json')
        primary.update(status='complete', heldout_tests_complete=96, heldout_tests_expected=96,
                       pending_rerun_trajectories=0, completed_rerun_trajectories=5,
                       selection_counts=dict(Counter(r['status'] for r in selection_map.values())),
                       repair_directory=str(repair), table=str(view / table.name),
                       updated_at=datetime.now(timezone.utc).isoformat())
        write(study / 'primary_result.json', primary)
    result = dict(status='complete', heldout_tests=96, reused_heldout_tests=91,
                  rerun_trajectories=5, table=str(view / table.name),
                  png=str(study / 'learning_curves_selected_800M.png'),
                  completed_at=datetime.now(timezone.utc).isoformat())
    write(repair / 'publication.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repair', type=Path, required=True)
    main(parser.parse_args().repair.resolve())
