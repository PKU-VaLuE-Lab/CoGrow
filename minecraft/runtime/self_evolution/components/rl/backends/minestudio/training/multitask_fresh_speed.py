"""Batching and PPO bookkeeping for JARVIS-1 multitask speed mode."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from ..benchmarks.jarvis1 import load_table2_manifest
from ..benchmarks.jarvis1.plans import build_task_spec


def load_multitask_manifest(path: str | Path) -> tuple[Dict[str, Any], ...]:
    return load_table2_manifest(path)


def scheduled_task_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    episode_offset: int,
    count: int,
    seed: int = 0,
) -> list[Dict[str, Any]]:
    """Cycle one fixed-seed permutation; the offset counts consumed root episodes."""

    order = list(range(len(rows)))
    random.Random(int(seed)).shuffle(order)
    return [
        dict(rows[order[(int(episode_offset) + lane) % len(order)]])
        for lane in range(int(count))
    ]


def flatten_phase_trajectories(
    results: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    """Turn all reached RL phase segments into PPO sequence records."""

    flattened: list[Dict[str, Any]] = []
    for result in results:
        trajectories = list(result.get("trajectories") or [])
        if not trajectories and result.get("trajectory") is not None:
            trajectories = [
                {
                    "phase": str(result.get("target_phase") or ""),
                    "trajectory": result["trajectory"],
                }
            ]
        for segment in trajectories:
            trajectory = dict(segment["trajectory"])
            flattened.append(
                {
                    **dict(result),
                    "phase": str(segment["phase"]),
                    "task_index": int(result.get("task_index", trajectory.get("task_index", 0))),
                    "head_index": int(trajectory.get("head_index", 0)),
                    "task_id": str(result.get("task_id") or ""),
                    "episode_score": float(
                        sum(float(value) for value in trajectory["reward"])
                    ),
                    "trajectory": trajectory,
                    "trajectories": [],
                }
            )
    return flattened


def multitask_metrics(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    task_attempts: Counter[str] = Counter()
    task_successes: Counter[str] = Counter()
    group_attempts: Counter[str] = Counter()
    group_successes: Counter[str] = Counter()
    phase_attempts: Counter[str] = Counter()
    phase_successes: Counter[str] = Counter()
    head_attempts: Counter[str] = Counter()
    head_successes: Counter[str] = Counter()
    head_transitions: Counter[str] = Counter()
    head_segments: Counter[str] = Counter()
    task_groups: dict[str, str] = {}
    for result in results:
        case = dict(result.get("benchmark_case") or {})
        task_id = str(case.get("task_id") or result.get("task_id") or "")
        group = str(case.get("group") or "unknown")
        task_groups[task_id] = group
        task_attempts[task_id] += 1
        task_successes[task_id] += int(bool(result.get("success")))
        group_attempts[group] += 1
        group_successes[group] += int(bool(result.get("success")))
        for phase, attempts in dict(result.get("phase_attempts") or {}).items():
            key = f"{task_id}::{phase}"
            phase_attempts[key] += int(attempts)
            phase_successes[key] += int(
                dict(result.get("phase_attempt_successes") or {}).get(phase, 0)
            )
        trajectories = list(result.get("trajectories") or [])
        if not trajectories and result.get("trajectory") is not None:
            trajectories = [{"trajectory": result["trajectory"]}]
        touched_heads = set()
        for segment in trajectories:
            trajectory = segment["trajectory"]
            head = str(int(trajectory["head_index"]))
            touched_heads.add(head)
            head_transitions[head] += len(trajectory["reward"])
            head_segments[head] += 1
        for head in touched_heads:
            head_attempts[head] += 1
            head_successes[head] += int(bool(result.get("success")))

    def rates(attempts: Mapping[str, int], successes: Mapping[str, int]) -> Dict[str, Any]:
        return {
            key: {
                "episodes": int(count),
                "successes": int(successes.get(key, 0)),
                "success_rate": int(successes.get(key, 0)) / max(1, int(count)),
            }
            for key, count in sorted(attempts.items())
        }

    output = {
        "by_task": rates(task_attempts, task_successes),
        "by_group": rates(group_attempts, group_successes),
        "by_phase": rates(phase_attempts, phase_successes),
        "by_head": {
            head: {
                **metrics,
                "transitions": int(head_transitions[head]),
                "phase_segments": int(head_segments[head]),
            }
            for head, metrics in rates(head_attempts, head_successes).items()
        },
    }
    _add_macro_metrics(output, task_groups)
    return output


def _add_macro_metrics(output: Dict[str, Any], task_groups: Mapping[str, str]) -> None:
    by_task = output["by_task"]
    output["task_groups"] = dict(task_groups)
    output["task_count"] = len(by_task)
    output["task_macro_success_rate"] = (
        sum(float(row["success_rate"]) for row in by_task.values()) / len(by_task)
        if by_task else None
    )
    group_rates: dict[str, list[float]] = {}
    for task, metrics in by_task.items():
        if task in task_groups:
            metrics["group"] = task_groups[task]
            group_rates.setdefault(task_groups[task], []).append(float(metrics["success_rate"]))
    for group, rates in group_rates.items():
        output["by_group"].setdefault(group, {}).update(
            task_count=len(rates), task_macro_success_rate=sum(rates) / len(rates)
        )
    output["group_macro_success_rate"] = (
        sum(sum(rates) / len(rates) for rates in group_rates.values()) / len(group_rates)
        if group_rates else None
    )


def aggregate_multitask_updates(
    updates: Sequence[Mapping[str, Any]],
    task_rows: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    task_groups = {str(row["task_id"]): str(row["group"]) for row in task_rows}
    for update in updates:
        metrics = dict(update.get("multitask") or {})
        task_groups.update(dict(metrics.get("task_groups") or {}))
        task_groups.update({
            str(task): str(row["group"])
            for task, row in dict(metrics.get("by_task") or {}).items()
            if "group" in row
        })
    for dimension in ("by_task", "by_group", "by_phase", "by_head"):
        attempts: Counter[str] = Counter()
        successes: Counter[str] = Counter()
        transitions: Counter[str] = Counter()
        segments: Counter[str] = Counter()
        for update in updates:
            for key, metrics in dict(
                dict(update.get("multitask") or {}).get(dimension) or {}
            ).items():
                attempts[str(key)] += int(metrics["episodes"])
                successes[str(key)] += int(metrics["successes"])
                if dimension == "by_head":
                    transitions[str(key)] += int(metrics["transitions"])
                    segments[str(key)] += int(metrics["phase_segments"])
        output[dimension] = {
            key: {
                "episodes": int(count),
                "successes": int(successes[key]),
                "success_rate": int(successes[key]) / max(1, int(count)),
            }
            for key, count in sorted(attempts.items())
        }
        if dimension == "by_head":
            for head, metrics in output[dimension].items():
                metrics.update(transitions=int(transitions[head]), phase_segments=int(segments[head]))
    _add_macro_metrics(output, task_groups)
    return output
