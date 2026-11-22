"""Retest the seven frozen main-table baselines on the saved RL evaluation cases."""

import argparse
from concurrent.futures import as_completed
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import re
import statistics
import time
import traceback

from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor

from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode
from .paths import RL_ROOT, RUNS_ROOT, EXPERIMENT_ROOT


REPO = Path(__file__).resolve().parents[1]
OUTPUT = RUNS_ROOT / 'minecraft_baselines_rl_seeds_20261019'
TABLE = EXPERIMENT_ROOT / 'paper/table/minecraft_main_table_u00_u25.tex'
OFFLINE = RUNS_ROOT / 'minecraft_offline_four_20260926'
# Descending historical Overall score; finish one method before starting the next.
METHODS = (
    'xenon_star_frozen', 'plan4mc_frozen', 'jarvis1_frozen', 'reflexion_frozen',
    'deps_frozen', 'optimus1_frozen', 'gpt56_goal_only_frozen',
)
TABLE_METHODS = (
    'gpt56_goal_only_frozen', 'reflexion_frozen', 'plan4mc_frozen', 'deps_frozen',
    'optimus1_frozen', 'jarvis1_frozen', 'xenon_star_frozen',
)
REPRESENTATIVES = (
    ('Simple', ('bucket', 'iron_nugget')),
    ('Medium', ('shield_tree_routes8', 'tripwire_hook_tree8')),
    ('Hard', ('jukebox_tree_routes8', 'crossbow_combat16')),
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def run_baseline_episode(payload):
    for attempt in range(1, 4):
        try:
            return run_episode(payload)
        except (ConnectionError, TimeoutError, RuntimeError) as error:
            if (isinstance(error, RuntimeError)
                    and str(error) != 'Attempted to step an environment server with done=True'):
                raise
            print(json.dumps({'episode_connection_error': str(error), 'attempt': attempt,
                              'method': payload['method'], 'task': payload['task'],
                              'episode_index': payload['episode_index'],
                              'case': payload['case']}), flush=True)
            if attempt == 3:
                if isinstance(error, RuntimeError):
                    raise ConnectionError(str(error)) from error
                raise


def collect_episodes(executor, futures):
    # Finish and report the other episodes before retrying transient failures.
    # An exception must not leave the parent silently waiting in pool shutdown.
    for batch in range(2):
        retry_payloads, errors = [], []
        for future in as_completed(futures):
            payload = futures[future]
            try:
                row = future.result()
            except Exception as error:
                print(json.dumps({'episode_error': str(error), 'batch': batch,
                                  'method': payload['method'], 'task': payload['task'],
                                  'episode_index': payload['episode_index'],
                                  'traceback': traceback.format_exc()}), flush=True)
                if batch == 0 and isinstance(error, (ConnectionError, TimeoutError)):
                    retry_payloads.append(payload)
                else:
                    errors.append(error)
            else:
                yield payload['task'], row
        if errors:
            raise RuntimeError(f'{len(errors)} episodes failed; see episode_error in the log') from errors[0]
        if not retry_payloads:
            return
        print(json.dumps({'retrying_connection_episodes': len(retry_payloads)}), flush=True)
        futures = {executor.submit(run_baseline_episode, payload): payload
                   for payload in retry_payloads}


def task_summary(rows):
    assert len(rows) == 32
    assert all(r['codex_calls'] == 0 for r in rows)
    successes = sum(r['success'] for r in rows)
    return {'episodes': 32, 'successes': successes, 'success_rate': successes / 32,
            'environment_steps': sum(r['steps'] for r in rows), 'codex_calls': 0}


def artifact_paths(entries):
    with (REPO / 'Minecraft/paper/minecraft_task_results.csv').open() as handle:
        sources = {(r['method'], r['task']): Path(r['source']) for r in csv.DictReader(handle)}
    return {
        (method, entry['task']): (
            OFFLINE / entry['task'] / method / 'frozen.json'
            if method in ('plan4mc_frozen', 'reflexion_frozen')
            else sources[method, entry['task']] / 'frozen_plan.json'
        )
        for method in METHODS for entry in entries
    }


def saved_cases(root, task):
    directory = root / task / 'eval_u000'
    summary = json.loads((directory / 'summary.json').read_text())
    by_key = {}
    for path in directory.glob('*/result.json'):
        case = json.loads(path.read_text())['case']
        by_key[case['start_variant'], case['config_seed']] = case
    assert len(by_key) == summary['episodes'] == 32, task
    variants = summary['variants']
    return [by_key[variants[i % len(variants)], summary['seed_start'] + i // len(variants)]
            for i in range(32)]


def fmt(value):
    return str(Decimal(str(value)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))


def table_values(entries, summaries):
    def average(tier=None):
        tasks = [e['task'] for e in entries if tier is None or e['tier'] == tier]
        if any(t not in summaries for t in tasks):
            return None, None
        rates = [100 * summaries[t]['successes'] / summaries[t]['episodes'] for t in tasks]
        return fmt(statistics.mean(rates)), fmt(statistics.pstdev(rates))

    values = []
    for tier, tasks in REPRESENTATIVES:
        values.extend((fmt(100 * summaries[t]['successes'] / summaries[t]['episodes']), None)
                      if t in summaries else (None, None) for t in tasks)
        values.append(average(tier))
    values.append(average())
    return values


def update_table(path, entries, completed):
    text = path.read_text()
    start, end = text.index('\nGPT-5.6~') + 1, text.index('\\bottomrule')
    rows = []
    for block in text[start:end].strip().split('\n\n'):
        if block.lstrip().startswith(r'\multicolumn'):
            continue
        parts = block.split('&')
        if len(parts) != 11:
            continue
        values = []
        for cell in parts[1:]:
            numbers = re.findall(r'\d+\.\d+', cell)
            values.append((numbers[0], numbers[1] if len(numbers) > 1 else None)
                          if numbers else (None, None))
        rows.append((parts[0].strip(), values))
    assert len(rows) >= len(TABLE_METHODS)
    for index, method in enumerate(TABLE_METHODS):
        summaries = {task: summary for (m, task), summary in completed.items() if m == method}
        rows[index] = rows[index][0], table_values(entries, summaries)
    ranks = [sorted({Decimal(values[i][0]) for _, values in rows if values[i][0] is not None},
                    reverse=True)[:2] for i in range(10)]

    def cell(value, index):
        mean, sd = value
        if mean is None:
            return '--'
        if Decimal(mean) == ranks[index][0]:
            mean = ('\\mathbf{' if sd else '\\textbf{') + mean + '}'
        elif len(ranks[index]) > 1 and Decimal(mean) == ranks[index][1]:
            mean = '\\underline{' + mean + '}'
        return '$' + mean + '^{\\pm ' + sd + '}$' if sd else mean

    body, ours = [], False
    for index, (label, values) in enumerate(rows):
        if label.startswith('ECHO') and not ours:
            body.append(r'\multicolumn{11}{l}{\cellcolor[HTML]{FEF1F1}\textbf{\textit{Ours}}} \\' + '\n')
            ours = True
        body.append(label + '\n' + '\n'.join('    & ' + cell(v, i) for i, v in enumerate(values))
                    + r' \\' + '\n')
    path.write_text(text[:start] + '\n\n'.join(body) + '\n' + text[end:])


def report(args, entries, completed):
    rows = []
    for method in METHODS:
        for entry in entries:
            summary = completed.get((method, entry['task']))
            if summary:
                rows.append({'method': method, 'task': entry['task'], 'tier': entry['tier'],
                             'successes': summary['successes'], 'episodes': summary['episodes'],
                             'success_rate_percent': 100 * summary['successes'] / summary['episodes']})
    with (args.output / 'task_results.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=('method', 'task', 'tier', 'successes',
                                                    'episodes', 'success_rate_percent'))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / 'summary.json', {
        'finished_task_method_pairs': len(completed), 'total_task_method_pairs': 210,
        'episodes_in_finished_tasks': 32 * len(completed), 'total_episodes': 6720,
        'methods': {m: {
            'finished_tasks': sum(method == m for method, _ in completed),
            'table_values': table_values(entries, {task: s for (method, task), s in completed.items()
                                                 if method == m}),
        } for m in METHODS},
    })
    update_table(args.table, entries, completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rl-root', type=Path, default=RL_ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--table', type=Path, default=TABLE)
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--actor-count', type=int, default=2)
    parser.add_argument('--actor-device', default='cuda:0,cuda:1')
    parser.add_argument('--steve', default=DEFAULT_STEVE)
    parser.add_argument('--jar', default=DEFAULT_JAR)
    parser.add_argument('--port-base', type=int, default=61000)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    entries = json.loads((args.rl_root / 'suite.json').read_text())['tasks']
    assert len(entries) == 30
    args.output.mkdir(parents=True, exist_ok=True)
    completed = {}
    for method in METHODS:
        for entry in entries:
            path = args.output / method / entry['task'] / 'summary.json'
            if not path.is_file():
                rows = [json.loads(p.read_text()) for p in path.parent.glob('*/result.json')]
                if len(rows) == 32:
                    write_json(path, task_summary(rows))
            if path.is_file():
                summary = json.loads(path.read_text())
                assert summary['episodes'] == 32
                completed[method, entry['task']] = summary
    if args.report_only:
        report(args, entries, completed)
        return
    cases = {e['task']: saved_cases(args.rl_root, e['task']) for e in entries}
    paths = artifact_paths(entries)
    artifacts = {key: json.loads(path.read_text()) for key, path in paths.items()}
    write_json(args.output / 'setting.json', {
        'rl_root': str(args.rl_root), 'method_order': METHODS, 'episodes_per_task': 32,
        'case_source': '<rl_root>/<task>/eval_u000/*/result.json:case',
        'workers': args.workers,
        'simultaneous_resets': int(os.environ['MINESTUDIO_MAX_RESETTING_ENV_COUNT']),
        'actor_count': args.actor_count,
        'actor_device': args.actor_device, 'steve': args.steve, 'jar': args.jar,
        'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'render_threads': int(os.environ['LP_NUM_THREADS']),
        'port_base': args.port_base,
        'actor_batch_size': 16, 'actor_max_wait_seconds': 0.01,
        'frozen_artifacts': {m: {e['task']: str(paths[m, e['task']]) for e in entries} for m in METHODS},
        'online_llm_calls': 0, 'training': False, 'table': str(args.table),
    })
    report(args, entries, completed)
    runtime = actor_args(args)
    runtime.rollout_vpt_actor_batch_size = 16
    runtime.rollout_vpt_actor_max_wait_seconds = 0.01
    started = time.monotonic()
    with rollout_executor(runtime, args.workers) as executor:
        for method_index, method in enumerate(METHODS):
            results = {e['task']: [] for e in entries}
            futures = {}
            print(json.dumps({'method_started': method, 'completed_methods': method_index}), flush=True)
            for task_index, entry in enumerate(entries):
                task = entry['task']
                if (method, task) in completed:
                    continue
                for index, case in enumerate(cases[task]):
                    directory = args.output / method / task / f"{case['start_variant']}_{case['config_seed']}"
                    result = directory / 'result.json'
                    if result.is_file():
                        results[task].append(json.loads(result.read_text()))
                        continue
                    payload = {
                        'method': method, 'task': task, 'case': case,
                        'artifact': artifacts[method, task], 'frozen_plan': artifacts[method, task],
                        'episode_index': method_index * 960 + task_index * 32 + index,
                        'output': str(directory), 'jar': args.jar, 'proxy': '',
                        'workers': args.workers, 'port_base': args.port_base,
                        'port_pool_size': args.workers * 3, 'development': False,
                        'structured_only': True, 'save_feedback_frame': False,
                    }
                    futures[executor.submit(run_baseline_episode, payload)] = payload

            def finish_task(task):
                rows = results[task]
                summary = task_summary(rows)
                completed[method, task] = summary
                write_json(args.output / method / task / 'summary.json', summary)
                report(args, entries, completed)
                print(json.dumps({'task_complete': task, 'method': method, **summary}), flush=True)

            for task, rows in results.items():
                if len(rows) == 32:
                    finish_task(task)
            for task, row in collect_episodes(executor, futures):
                results[task].append(row)
                print(json.dumps({'episode_complete': method, 'task': task,
                                  'finished_in_task': len(results[task]), 'success': row['success'],
                                  'steps': row['steps'], 'seconds': row['wall_seconds']}), flush=True)
                if len(results[task]) == 32:
                    finish_task(task)
            print(json.dumps({'method_complete': method, 'elapsed_seconds': time.monotonic() - started}), flush=True)
    print(json.dumps({'all_complete': True, 'episodes': 6720, 'table': str(args.table)}), flush=True)


if __name__ == '__main__':
    main()
