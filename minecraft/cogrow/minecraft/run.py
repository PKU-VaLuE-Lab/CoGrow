"""Evaluate the 30 paper tasks with frozen CoGrow trees or the Point ablation."""
from __future__ import annotations

import argparse
from concurrent.futures import as_completed
import json
import os
from pathlib import Path

from cogrow import ASSETS
from cogrow_core.evaluation import save_result
from .extra_baselines import ALL_TASKS, SEED_START, case_for, horizon, target, variants
from .agent import single_leaf
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode
from .backend.rollout.episode_runtime import rollout_executor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=ALL_TASKS, default=ALL_TASKS)
    parser.add_argument('--method', choices=('cogrow', 'point'), default='cogrow')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec-dir', type=Path, default=ASSETS / 'minecraft/specs')
    parser.add_argument('--seed-offset', type=int, default=1_000_000,
                        help='Added to task development seeds for independent evaluation.')
    parser.add_argument('--actor-count', type=int, default=2)
    parser.add_argument('--actor-device', default='cuda:0')
    parser.add_argument('--jar', default=DEFAULT_JAR)
    parser.add_argument('--steve', default=DEFAULT_STEVE)
    parser.add_argument('--port-base', type=int, default=32000)
    parser.add_argument('--episodes', type=int, default=32)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    args.workers = 32
    os.environ['MINESTUDIO_MAX_RESETTING_ENV_COUNT'] = '8'
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with rollout_executor(actor_args(args), args.workers) as executor:
        for task in args.tasks:
            spec = (json.loads((args.spec_dir / f'{task}.json').read_text())
                    if args.method == 'cogrow' else single_leaf(target(task), horizon(task)))
            names = variants(task)
            futures = []
            for index in range(args.episodes):
                variant = names[index % len(names)]
                seed = SEED_START[task] + args.seed_offset + index // len(names)
                payload = dict(method='cogrow', task=task, case=case_for(task, seed, variant),
                    cogrow_spec=spec, episode_index=index,
                    output=str(args.output / task / f'{variant}_{seed}'),
                    jar=args.jar, proxy='', workers=32, port_base=args.port_base,
                    port_pool_size=96, structured_only=True, development=False,
                    save_feedback_frame=False)
                futures.append(executor.submit(run_episode, payload))
            rows = [future.result() for future in as_completed(futures)]
            summaries[task] = dict(episodes=len(rows), successes=sum(r['success'] for r in rows),
                                  success_rate=sum(r['success'] for r in rows) / len(rows))
            print(json.dumps({task: summaries[task]}), flush=True)
            (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    if len(args.tasks) == 1:
        task = args.tasks[0]
        save_result(args.output / "evaluation.json", env="minecraft", task=task,
                    method="frozen" if args.method == "cogrow" else "point",
                    seed=args.seed_offset - 1_000_000, checkpoint=None, **summaries[task])


if __name__ == '__main__':
    main()
