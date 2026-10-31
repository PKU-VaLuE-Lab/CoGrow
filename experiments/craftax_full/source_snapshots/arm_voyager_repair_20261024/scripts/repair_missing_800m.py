"""Recover the five missing 800M held-out results without rerunning other seeds."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path('/home/hekaichen/anaconda3/envs/heuristic-agent-diamond/bin/python')
CAP = 800_000_000
SCHEDULE = 1_000_000_000
PAIRS = [('arm_fm', 'enter_dungeon'), ('voyager', 'enter_dungeon'),
         ('arm_fm', 'unlock_gnomish_ladder'), ('voyager', 'unlock_gnomish_ladder'),
         ('voyager', 'enter_gnomish_mines')]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(study, repair):
    view = study / 'retained_800M'
    missing = read(view / 'final_test_summary_800M.json')['missing_tests']
    assert {(r['method'], r['task'], r['seed']) for r in missing} == {
        (m, t, 2) for m, t in PAIRS}
    repair.mkdir(parents=True, exist_ok=False)
    snapshot = repair / 'original_report'
    snapshot.mkdir()
    for p in view.iterdir():
        if p.is_file() and p.suffix in ('.json', '.csv', '.tex', '.png', '.pdf'):
            shutil.copy2(p, snapshot / p.name)
    source = repair / 'source'
    for name in ('beat', 'assets'):
        shutil.copytree(ROOT / name, source / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (source / 'scripts').mkdir()
    for name in ('repair_missing_800m.py', 'evaluate_craftax_frozen.py'):
        shutil.copy2(ROOT / 'scripts' / name, source / 'scripts' / name)
    write(repair / 'source_hashes.json', {
        str(p.relative_to(source)): digest(p) for p in sorted(source.rglob('*')) if p.is_file()})
    jobs, index = [], []
    for method, task in PAIRS:
        old = study / method / task / 's2'
        run = repair / method / task / 's2'
        inputs = run / 'inputs'
        inputs.mkdir(parents=True)
        old_manifest = read(old / 'manifest.json')
        config = read(old_manifest['config'])
        assert config['total_frames'] == SCHEDULE and config['seed'] == 2
        assert not config['initial_checkpoint'] and not old_manifest.get('resume_manifest')
        config['stop_after_frames'] = CAP
        write(run / 'config.json', config)
        copied = []
        if method == 'arm_fm':
            original = Path(old_manifest['reward_machine'])
            assert read(original) == read(old / 'inputs/reward_machine.json')
            shutil.copy2(original, inputs / 'machine.json')
            copied.append((original, inputs / 'machine.json'))
        else:
            for name in ('initial_skills.json', 'planner_prior.md'):
                shutil.copy2(old / 'inputs' / name, inputs / name)
                copied.append((old / 'inputs' / name, inputs / name))
            # Retain only the immutable frame-zero prefix, never post-training skills.
            library = read(old / 'skill_library.json')
            count = len(library['initial_skill_ids'])
            library['records'] = library['records'][:count]
            assert [r['id'] for r in library['records']] == library['initial_skill_ids']
            assert all(r['created_at_frames'] == 0 for r in library['records'])
            library['events'] = [e for e in library['events']
                                 if e.get('event') == 'initialized' and e.get('actual_frames') == 0]
            assert len(library['events']) == 1
            write(run / 'skill_library.json', library)
            write(inputs / 'initial_library.json', library)
        result = repair / 'final_tests' / method / task / 's2.json'
        record = dict(method=method, task=task, seed=2, run=str(run), reused=False,
                      original_run=str(run), superseded_run=str(old), extension_runs=[],
                      final_test=str(result), source_training_budget=SCHEDULE,
                      target_frames=CAP, planner_model='gpt-6.1-sol', reasoning_effort='xhigh')
        write(run / 'rerun_provenance.json', dict(
            **record, original_config=old_manifest['config'],
            original_config_sha256=digest(old_manifest['config']),
            config_changes={'stop_after_frames': CAP},
            reason='Selected <=800M policy overwritten by later 1B training; no full recovery state available.',
            initialization='Fresh seed 2; original frozen inputs; original 1B LR schedule; stop at <=800M.',
            source_snapshot=str(source),
            copied_inputs=[dict(original=str(a), copy=str(b), sha256=digest(b)) for a, b in copied]))
        driver = source / 'scripts/repair_missing_800m.py'
        commands = [[str(PYTHON), '-u', str(driver), mode, '--run', str(run)]
                    for mode in ('train', 'select')]
        evaluation = [str(PYTHON), '-u', str(source / 'scripts/evaluate_craftax_frozen.py'),
                      '--method', method, '--task', task,
                      '--best-manifest', str(run / 'selected_manifest_800M.json'),
                      '--world-seed', '110020000', '--holdout-index', '2',
                      '--episodes', '1024', '--output', str(result)]
        if method == 'arm_fm':
            evaluation += ['--machine', str(inputs / 'machine.json')]
        commands.append(evaluation)
        jobs.append(dict(id=f'{method}_{task}_s2', method=method, task=task, seed=2,
                         directory=str(run), cwd=str(source), ready=True, commands=commands))
        index.append(record)
    protocol = read(view / 'protocol.json')
    protocol.update(source_study=str(study), repair_directory=str(repair),
                    repair_started_at=datetime.now(timezone.utc).isoformat(),
                    repair_trajectories=index, learning_rate_schedule_frames=SCHEDULE,
                    total_frames_per_trajectory=CAP,
                    figure_budget_note='Repair of five missing seed-2 checkpoints: fresh runs, original 1B LR schedules, execution capped at 800M.')
    write(repair / 'protocol.json', protocol)
    write(repair / 'run_index.json', index)
    write(repair / 'jobs.json', jobs)
    print(json.dumps(dict(repair=str(repair), jobs=len(jobs), reused_heldout_tests=91)))


def train(run):
    sys.path.insert(0, str(ROOT))
    provenance = read(run / 'rerun_provenance.json')
    if (run / 'manifest.json').exists():
        raise FileExistsError('Refusing to restart over an existing trajectory; inspect it first.')
    method, task = provenance['method'], provenance['task']
    module = importlib.import_module(f'beat.craftax.baselines.{method}.train')
    argv = ['--task', task, '--config', str(run / 'config.json'), '--output-dir', str(run)]
    if method == 'arm_fm':
        argv += ['--machine', str(run / 'inputs/machine.json')]
    else:
        argv += ['--skills', str(run / 'inputs/initial_skills.json'),
                 '--library', str(run / 'skill_library.json'),
                 '--planner-prior', str(run / 'inputs/planner_prior.md'),
                 '--codex-model', 'gpt-6.1-sol', '--codex-reasoning-effort', 'xhigh',
                 '--codex-proxy', os.environ.get('HTTPS_PROXY', '')]
    code = module.main(argv)
    if code:
        raise SystemExit(code)


def select(run):
    sys.path.insert(0, str(ROOT))
    from flax import serialization
    provenance = read(run / 'rerun_provenance.json')
    config = read(run / 'config.json')
    original = read(provenance['original_config'])
    assert digest(provenance['original_config']) == provenance['original_config_sha256']
    assert config == dict(original, stop_after_frames=CAP)
    manifest = read(run / 'manifest.json')
    best = read(run / 'best_manifest.json')
    batch = config['num_envs'] * config['rollout_steps']
    assert manifest['total_frames'] <= CAP
    assert manifest['total_frames'] >= CAP - batch + 1 or manifest['status'] == 'goal_reached'
    rows = manifest['root_goal_history']
    assert rows and all(r['total_frames'] <= CAP and r['episodes'] == 256 for r in rows)
    chosen = min(rows, key=lambda r: (-r['successes'] / r['episodes'], r['total_frames']))
    assert best['total_frames'] == chosen['total_frames']
    assert best['selection_success_rate'] == chosen['successes'] / chosen['episodes']
    checkpoint = Path(best['latest_checkpoint'])
    payload = serialization.msgpack_restore(checkpoint.read_bytes())
    assert payload['metadata']['total_frames'] == chosen['total_frames']
    fixed = run / 'checkpoints/selected_800M.msgpack'
    if fixed.exists():
        assert digest(fixed) == digest(checkpoint)
    else:
        shutil.copy2(checkpoint, fixed)
    best['latest_checkpoint'] = str(fixed)
    write(run / 'selected_manifest_800M.json', best)
    record = dict(method=provenance['method'], task=provenance['task'], seed=2,
                  run=str(run), frames=chosen['total_frames'],
                  development_successes=chosen['successes'], development_episodes=chosen['episodes'],
                  final_test=provenance['final_test'], status='rerun_selected',
                  source_training_budget=SCHEDULE, checkpoint_sha256=digest(fixed),
                  superseded_run=provenance['superseded_run'],
                  selection_rule='Max raw development success <=800M; earliest tie; no held-out results used.')
    write(run / 'selection_record.json', record)
    print(json.dumps(record))


def supervise(repair, gpus):
    env = os.environ.copy()
    env.pop('LD_LIBRARY_PATH', None)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MPLBACKEND='Agg')
    manager = ROOT / 'scripts/run_selected_craftax.py'
    command = [str(PYTHON), '-u', str(manager), '--study', str(repair),
               '--gpus', *map(str, gpus), '--report-interval', '1800']
    write(repair / 'completion_status.json', dict(status='training_and_evaluation', pid=os.getpid()))
    code = subprocess.call(command, env=env, cwd=ROOT)
    if code:
        write(repair / 'completion_status.json', dict(status='jobs_failed', returncode=code))
        raise SystemExit(code)
    command = [str(PYTHON), '-u', str(ROOT / 'scripts/finalize_missing_800m.py'),
               '--repair', str(repair)]
    code = subprocess.call(command, env=env, cwd=ROOT)
    write(repair / 'completion_status.json', dict(
        status='complete' if code == 0 else 'finalization_failed', returncode=code,
        updated_at=datetime.now(timezone.utc).isoformat()))
    raise SystemExit(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'train', 'select', 'supervise'))
    parser.add_argument('--study', type=Path)
    parser.add_argument('--repair', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--gpus', nargs='+', type=int, default=[0, 1, 3, 7])
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare(args.study.resolve(), args.repair.resolve())
    elif args.mode == 'supervise':
        supervise(args.repair.resolve(), args.gpus)
    else:
        globals()[args.mode](args.run.resolve())


if __name__ == '__main__':
    main()
