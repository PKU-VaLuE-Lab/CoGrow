"""Exercise the optional retained-policy comparison with synthetic data only."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_craftax_online as report
from scripts import run_craftax_online_final_eval as evaluation
from scripts import run_craftax_online_study as study


class PreviousOnlineReferenceTest(unittest.TestCase):
    seeds = (110000000, 110010000)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.current = self.root / 'current'
        self.previous = self.root / 'previous'
        self.baselines = self.root / 'baselines'
        self.engineered = self.root / 'engineered'
        self.evaluations = self.root / 'evaluations'
        self.output = self.root / 'report'
        self.baselines.mkdir()
        self.engineered.mkdir()
        self.manifest = dict(status='total_budget_exhausted', total_frames=799997952,
                             continuation_is_exact=True,
                             root_goal_history=[dict(total_frames=799997952, success_rate=.5)])
        for root, arms in [(self.current, ('online', 'fixed')), (self.previous, ('online',))]:
            for arm in arms:
                for task in evaluation.TASKS:
                    for seed in (0, 1):
                        self.write(root / arm / task / f's{seed}/manifest.json', self.manifest)
        with (self.baselines / 'per_seed_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('method', 'task', 'seed'))
            writer.writeheader()
            for method in report.BASELINES:
                for task in evaluation.TASKS:
                    for seed in (0, 1):
                        writer.writerow(dict(method=method, task=task, seed=seed))
                        if method in evaluation.NATIVE:
                            self.write(self.baselines / method / 'shared' / f's{seed}' / task / 'best.json',
                                       dict(checkpoint=str(self.root / f'{method}_{task}_{seed}.npz')))
        self.write(self.engineered / 'selected_recipes.json', {task: 'selected' for task in evaluation.TASKS})
        for name, value in [('BASELINES', self.baselines), ('ENGINEERED', self.engineered)]:
            context = patch.object(evaluation, name, value)
            context.start()
            self.addCleanup(context.stop)

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def jobs(self, previous=None):
        return evaluation.build_jobs(self.evaluations, self.current, self.seeds, previous)

    def add_results(self, methods):
        for method in methods:
            count = 768 if method == 'previous_online' else 512 if method == 'online' else 256
            for task in evaluation.TASKS:
                for index in (0, 1):
                    container = (self.evaluations / 'baselines' / method
                                 if method in report.BASELINES else self.evaluations / method)
                    native_method = method if method in report.BASELINES else 'beat'
                    result = dict(
                        method=native_method, task=task, holdout_index=index,
                        training_seed=index + (2 if method == 'beat_prior_engineered' else 0),
                        world_seed=self.seeds[index], episodes=1024, max_steps=100000,
                        successes=count, success_rate=count / 1024,
                        synthetic=True,
                        worlds=[dict(episode_index=i, success=i < count) for i in range(1024)])
                    if method == 'previous_online':
                        result['best_manifest'] = str(self.previous / 'online' / task / f's{index}/best_manifest.json')
                    self.write(container / task / f's{index}.json', result)

    def run_report(self, include_previous):
        args = ['report', '--evaluations', str(self.evaluations), '--training-root', str(self.current),
                '--output', str(self.output), '--world-seeds', *map(str, self.seeds)]
        if include_previous:
            args += ['--previous-online-root', str(self.previous)]
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
            report.main()
        return json.loads((self.output / 'report.json').read_text())

    def test_default_jobs_and_same_cohort_previous_jobs(self):
        original = self.jobs()
        extended = self.jobs(self.previous)
        self.assertEqual(len(original), 104)
        self.assertEqual(len(extended), 112)
        self.assertEqual(extended[:104], original)
        for (command, output), (task, seed) in zip(
                extended[104:], [(task, seed) for task in evaluation.TASKS for seed in (0, 1)]):
            self.assertEqual(command[command.index('--method') + 1], 'beat')
            self.assertEqual(command[command.index('--task') + 1], task)
            self.assertEqual(command[command.index('--holdout-index') + 1], str(seed))
            self.assertEqual(command[command.index('--world-seed') + 1], str(self.seeds[seed]))
            self.assertEqual(command[command.index('--episodes') + 1], '1024')
            self.assertEqual(command[command.index('--best-manifest') + 1],
                             str(self.previous / 'online' / task / f's{seed}/best_manifest.json'))
            self.assertEqual(output, self.evaluations / 'previous_online' / task / f's{seed}.json')

    def test_previous_training_must_be_complete_exact_and_distinct(self):
        with self.assertRaisesRegex(ValueError, 'distinct study'):
            self.jobs(self.current)
        path = self.previous / 'online' / evaluation.TASKS[0] / 's0/manifest.json'
        for change in [dict(status='running'), dict(total_frames=700000000), dict(continuation_is_exact=False)]:
            with self.subTest(change=change):
                self.write(path, dict(self.manifest, **change))
                with self.assertRaisesRegex(ValueError, 'Previous online training is incomplete'):
                    self.jobs(self.previous)
        self.write(path, self.manifest)

    def test_supervisor_forwards_reference_only_to_evaluation_and_report(self):
        commands = []

        class CompletedProcess:
            pid = 12345

            def __init__(self, command, **kwargs):
                commands.append(command)

            def wait(self):
                return 0

        args = ['study', '--output', str(self.current), '--gpus', '0',
                '--world-seeds', *map(str, self.seeds)]
        original_open = Path.open
        locks = []

        def tracked_open(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            if path.name == 'study.lock':
                locks.append(stream)
            return stream

        for extra in [[], ['--previous-online-root', str(self.previous)]]:
            try:
                with patch.object(sys, 'argv', args + extra), patch.object(study.subprocess, 'Popen', CompletedProcess), patch.object(Path, 'open', tracked_open), redirect_stdout(io.StringIO()):
                    study.main()
            finally:
                for stream in locks:
                    stream.close()
                locks.clear()
        self.assertEqual(len(commands), 6)
        self.assertEqual(commands[0], commands[3])
        self.assertNotIn('--previous-online-root', commands[3])
        for old, new in zip(commands[1:3], commands[4:6]):
            self.assertNotIn('--previous-online-root', old)
            offset = new.index('--previous-online-root')
            self.assertEqual(new[offset + 1], str(self.previous))
            self.assertEqual(new[:offset] + new[offset + 2:], old)

    def test_stronger_previous_policy_changes_the_superiority_conclusion(self):
        self.add_results([*report.BASELINES, 'beat_prior_engineered', 'fixed', 'online'])
        legacy = self.run_report(False)
        self.assertTrue(legacy['complete'])
        self.assertEqual(legacy['expected_evaluations'], 104)
        self.assertEqual(legacy['comparisons'], 48)
        self.assertTrue(all(legacy['online_beats_every_comparator_by_task'].values()))
        self.add_results(['previous_online'])
        extended = self.run_report(True)
        self.assertTrue(extended['complete'])
        self.assertEqual(extended['evaluations'], 112)
        self.assertEqual(extended['expected_evaluations'], 112)
        self.assertEqual(extended['comparisons'], 52)
        self.assertIn('previous_online', extended['comparison_methods'])
        self.assertFalse(any(extended['online_beats_every_comparator_by_task'].values()))
        self.assertEqual(extended['online_beats_every_comparator_by_task'],
                         extended['online_beats_every_fixed_method_by_task'])
        with (self.output / 'paired_comparisons.csv').open(newline='') as stream:
            comparisons = list(csv.DictReader(stream))
        previous_rows = [r for r in comparisons if r['online_vs'] == 'previous_online']
        self.assertEqual(len(previous_rows), 4)
        self.assertTrue(all(int(r['online_world_wins']) == 0 and int(r['online_world_losses']) == 512
                            and float(r['holm_adjusted_p']) < .05 for r in previous_rows))
        results = report.read_results(self.evaluations, self.seeds)
        self.assertIn(('beat', evaluation.TASKS[0], 0), results)
        self.assertIn(('previous_online', evaluation.TASKS[0], 0), results)

    def test_missing_previous_evaluations_cannot_complete_report(self):
        self.add_results([*report.BASELINES, 'beat_prior_engineered', 'fixed', 'online'])
        result = self.run_report(True)
        self.assertFalse(result['complete'])
        self.assertEqual(result['expected_evaluations'], 112)
        self.assertEqual(result['evaluations'], 104)
        self.assertFalse(any(result['online_beats_every_comparator_by_task'].values()))

    def test_existing_previous_results_cannot_be_silently_excluded(self):
        self.add_results(['previous_online'])
        with self.assertRaisesRegex(ValueError, 'cannot be silently excluded'):
            self.run_report(False)

    def test_previous_result_source_must_match_in_cache_and_report(self):
        self.add_results(['previous_online'])
        command, output = self.jobs(self.previous)[104]
        evaluation.validate_cached_result(output, command, self.seeds)
        original = json.loads(output.read_text())
        for declared in (None, str(self.current / 'online/collect_diamond/s0/best_manifest.json')):
            with self.subTest(declared=declared):
                self.write(output, dict(original, best_manifest=declared))
                with self.assertRaisesRegex(ValueError, 'selected policy source'):
                    evaluation.validate_cached_result(output, command, self.seeds)
                with self.assertRaisesRegex(ValueError, 'declared selected policy'):
                    self.run_report(True)

    def test_previous_weight_only_training_cannot_complete_report(self):
        self.add_results([*report.BASELINES, 'beat_prior_engineered', 'fixed', 'online', 'previous_online'])
        path = self.previous / 'online' / evaluation.TASKS[0] / 's0/manifest.json'
        self.write(path, dict(self.manifest, continuation_is_exact=False))
        result = self.run_report(True)
        self.assertEqual(result['evaluations'], 112)
        self.assertFalse(result['training_complete_without_weight_only_restarts'])
        self.assertFalse(result['complete'])


if __name__ == '__main__':
    unittest.main()
