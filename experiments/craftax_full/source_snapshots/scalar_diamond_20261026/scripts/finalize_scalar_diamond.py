"""Run the registered Diamond correction and publish all three seeds together."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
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


def publish(repair):
    from flax import serialization
    protocol = read(repair / 'protocol.json')
    study = Path(protocol['source_study'])
    view = study / 'retained_800M'
    state = read(repair / 'job_status.json')
    assert len(state) == 3 and all(r['status'] == 'complete' for r in state.values())
    reruns = read(repair / 'replacement_runs.json')
    assert {key(r) for r in reruns} == {('scalar', 'collect_diamond', s) for s in range(3)}
    index = read(view / 'run_index.json')
    selections = read(view / 'selection.json')
    indices, selected = {key(r): r for r in index}, {key(r): r for r in selections}
    for rerun in reruns:
        run = Path(rerun['run'])
        config, manifest, best = [read(run / f'{name}.json') for name in ('config', 'manifest', 'best_manifest')]
        result = read(rerun['final_test'])
        assert config['TOTAL_TIMESTEPS'] == 1_000_000_000 and config['STOP_AFTER_FRAMES'] == 800_000_000
        assert manifest['status'] == 'complete' and manifest['total_frames'] == 799_997_952
        history = manifest['root_goal_history']
        assert all(r['episodes'] == 256 and r['total_frames'] <= 800_000_000 for r in history)
        chosen = min(history, key=lambda r: (-r['successes'], r['total_frames']))
        assert best['total_frames'] == chosen['total_frames'] == result['checkpoint_frames']
        assert best['selection_success_rate'] == chosen['successes'] / 256
        assert result['checkpoint'] == best['latest_checkpoint']
        payload = serialization.msgpack_restore(Path(result['checkpoint']).read_bytes())
        assert payload['steps'] == result['checkpoint_frames']
        del payload
        seed = rerun['seed']
        assert result['method'] == 'scalar' and result['task'] == 'collect_diamond'
        assert result['training_seed'] == config['SEED'] == seed
        assert result['world_seed'] == 110_000_000 + seed * 10_000
        assert result['episodes'] == len(result['worlds']) == 1024
        assert sum(w['success'] for w in result['worlds']) == result['successes']
        indices[key(rerun)] = rerun
        selected[key(rerun)] = dict(
            method='scalar', task='collect_diamond', seed=seed, run=str(run),
            frames=chosen['total_frames'], development_successes=chosen['successes'],
            development_episodes=256, final_test=rerun['final_test'], status='rerun_evaluated',
            source_training_budget=1_000_000_000, superseded_run=rerun['superseded_run'],
            correction='Published Diamond prior adapted to Full Craftax; all three seeds rerun from scratch.')
    candidate = repair / 'completed_report'
    candidate.mkdir(exist_ok=True)
    write(candidate / 'run_index.json', [indices[key(r)] for r in index])
    write(candidate / 'selection.json', [selected[key(r)] for r in selections])
    protocol = read(view / 'protocol.json')
    replacement_map = {key(r): r for r in protocol.get('rerun_replacements', [])}
    for rerun in reruns:
        replacement_map[key(rerun)] = dict(
            method='scalar', task='collect_diamond', seed=rerun['seed'], run=rerun['run'],
            superseded_run=rerun['superseded_run'], provenance=str(repair / 'inputs/reward_module.json'),
            reason='Correct unrefined Full Craftax Diamond prior; replace both training curve and held-out result.')
    protocol.update(rerun_replacements=list(replacement_map.values()),
                    scalar_diamond_rerun=str(repair), missing_final_tests=[],
                    scalar_status='Published fixed skill modules. Full Diamond uses the published Diamond chain with Full Craftax interface adaptation; no online LLM refinement.',
                    figure_scalar_note='SCALAR: published fixed modules; Diamond uses the published chain adapted to Full Craftax; no online LLM refinement.',
                    table_method_notes='Strong Prior uses published SCALAR fixed modules; Diamond is adapted to Full Craftax. Original LR schedules retained. ARM-FM/Voyager seeds 0/1 retain gpt-5.6-sol/xhigh; new planner calls use gpt-6.1-sol/xhigh.',
                    figure_budget_note='Only evaluations/checkpoints at ≤800M are shown; original LR schedules retained.\nFive missing ARM/Voyager seeds and three corrected SCALAR Diamond seeds rerun, replacing curves and held-out tests together.')
    write(candidate / 'protocol.json', protocol)
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    for script in ('report_selected_craftax.py', 'summarize_retained_800m.py'):
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--study', str(candidate)],
                       check=True, env=env, cwd=ROOT)
    summary = read(candidate / 'final_test_summary_800M.json')
    assert summary['heldout_tests_complete'] == 96 and not summary['missing_tests']
    assert all(r['n_seeds'] == 3 for r in summary['summaries'])
    with (repair / 'original_report/final_test_per_seed_800M.csv').open() as file:
        original = {key(r): r for r in csv.DictReader(file)}
    with (candidate / 'final_test_per_seed_800M.csv').open() as file:
        current = {key(r): r for r in csv.DictReader(file)}
    replaced = {key(r) for r in reruns}
    assert sum(k not in replaced for k in original) == 93
    assert all(current[k] == r for k, r in original.items() if k not in replaced)
    write_table(candidate)
    figure = read(candidate / 'figure_status.json')
    figure['png'] = str(view / 'learning_curves_selected_800M.png')
    figure['v2_per_seed_png'] = str(view / 'learning_curves_v2_per_seed_800M.png')
    write(candidate / 'figure_status.json', figure)
    with (view / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for p in candidate.iterdir():
            if p.suffix not in ('.json', '.csv', '.tex', '.png', '.pdf'):
                continue
            temp = view / ('.scalar_correction_' + p.name)
            shutil.copy2(p, temp)
            temp.replace(view / p.name)
    presentation = study / 'figures_800M_complete_20261026'
    subprocess.run([sys.executable, str(ROOT / 'scripts/plot_craftax_800m_complete.py'),
                    '--study', str(view), '--output', str(presentation)], check=True, env=env, cwd=ROOT)
    primary = read(study / 'primary_result.json')
    primary.update(status='complete', heldout_tests_complete=96, pending_scalar_diamond_reruns=0,
                   completed_scalar_diamond_reruns=3, scalar_diamond_rerun=str(repair),
                   selection_counts=dict(Counter(r['status'] for r in selected.values())),
                   presentation_directory=str(presentation),
                   presentation_png=str(presentation / 'craftax_800M_3seeds.png'),
                   presentation_pdf=str(presentation / 'craftax_800M_3seeds.pdf'),
                   updated_at=datetime.now(timezone.utc).isoformat())
    write(study / 'primary_result.json', primary)
    result = dict(status='complete', unchanged_heldout_results=93, replaced_diamond_seeds=3,
                  total_heldout_tests=96, table=str(view / 'table_craftax_800M.tex'),
                  png=primary['presentation_png'], completed_at=datetime.now(timezone.utc).isoformat())
    write(repair / 'publication.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--run-supervisor', action='store_true')
    parser.add_argument('--gpus', nargs='+', type=int, default=[1, 3, 4])
    args = parser.parse_args()
    study = args.study.resolve()
    try:
        if args.run_supervisor:
            write(study / 'completion_status.json', dict(status='training_and_evaluation', pid=os.getpid()))
            subprocess.run([sys.executable, str(ROOT / 'scripts/run_selected_craftax.py'),
                            '--study', str(study), '--gpus', *map(str, args.gpus),
                            '--report-interval', '1800'], check=True, cwd=ROOT)
        publish(study)
    except BaseException as error:
        write(study / 'completion_status.json', dict(status='failed', error=repr(error)))
        raise
    else:
        write(study / 'completion_status.json', dict(status='complete', updated_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
