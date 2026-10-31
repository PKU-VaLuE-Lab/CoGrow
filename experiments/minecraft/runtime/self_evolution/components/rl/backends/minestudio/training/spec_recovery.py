"""One model/spec recovery point and the mixed-task revision acceptance gate."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

from .multitask_fresh_speed import aggregate_multitask_updates


def _recovery_windows(spec: Mapping[str, Any]) -> tuple[int, int]:
    config = spec.get("benchmark", {}).get("spec_recovery", {})
    return int(config.get("adaptation_updates", 4)), int(config.get("comparison_updates", 16))


def save_recovery_point(
    output_dir: str | Path,
    *,
    spec: Mapping[str, Any],
    parameter_bindings: Mapping[str, Any],
    head_config: Mapping[str, Any],
    model_checkpoint: str | Path,
    optimizer_checkpoint: str | Path,
    training_state: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    global_epoch: int,
) -> dict[str, Any]:
    """Replace the single recovery record, referring to immutable model archives.

    The caller saves model and optimizer archives before invoking this function.
    In particular, their paths must not be the overwritten ``latest.pt`` files.
    Only model/training state belongs here; Minecraft worlds are never captured.
    """

    _adaptation_updates, comparison_updates = _recovery_windows(spec)
    point = deepcopy(
        {
            "global_epoch": int(global_epoch),
            "spec": dict(spec),
            "parameter_bindings": dict(parameter_bindings),
            "head_config": dict(head_config),
            "model_checkpoint": str(model_checkpoint),
            "optimizer_checkpoint": str(optimizer_checkpoint),
            "training_state": dict(training_state),
            "baseline_updates": [
                {
                    "global_epoch": int(row["global_epoch"]),
                    "multitask": {"by_task": row["multitask"]["by_task"]},
                }
                for row in history[-comparison_updates:]
            ],
        }
    )
    path = Path(output_dir) / "spec_recovery.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(point, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return point


def load_recovery_point(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def restore_training_state(
    point: Mapping[str, Any], *, consumed_counters: Mapping[str, Any]
) -> dict[str, Any]:
    """Restore optimizer-related state without refunding any consumed budgets.

    The caller supplies its current update, environment-step and Codex counters.
    It separately reloads the two checkpoint paths and clears actor RNN states.
    """

    return {**deepcopy(point["training_state"]), **dict(consumed_counters)}


def _comparison(
    task_ids: Sequence[str],
    baseline: Mapping[str, Mapping[str, Any]],
    candidate: Mapping[str, Mapping[str, Any]],
    *,
    minimum_drop: float,
    standard_errors: float,
) -> dict[str, Any]:
    before = [float(baseline[task]["success_rate"]) for task in task_ids]
    after = [float(candidate[task]["success_rate"]) for task in task_ids]
    differences = [new - old for old, new in zip(before, after)]
    count = len(differences)
    change = sum(differences) / count
    # Across-task SE is an engineering alarm, not a formal evaluation p-value.
    error = (
        math.sqrt(sum((value - change) ** 2 for value in differences) / (count * (count - 1)))
        if count > 1
        else None
    )
    return {
        "task_count": count,
        "baseline_success_rate": sum(before) / count,
        "candidate_success_rate": sum(after) / count,
        "change": change,
        "standard_error": error,
        "rollback": bool(
            error is not None
            and -change >= minimum_drop
            and -change > standard_errors * error
        ),
    }


def evaluate_spec_candidate(
    point: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    task_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare task-equal root success after adaptation and observation windows.

    Coverage requires at least two completed root episodes per task in *both*
    windows. The default 4/16 windows can be shortened by the baseline spec's
    benchmark.spec_recovery settings without relaxing this coverage requirement.
    Insufficient evidence neither causes a rollback nor establishes improvement.
    """

    adaptation_updates, comparison_updates = _recovery_windows(point.get("spec", {}))
    required_updates = adaptation_updates + comparison_updates
    candidate_updates = [
        row for row in history if int(row["global_epoch"]) > int(point["global_epoch"])
    ][:required_updates]
    result: dict[str, Any] = {
        "updates_observed": len(candidate_updates),
        "rollback": False,
    }
    if len(candidate_updates) < required_updates:
        return {**result, "status": "observing", "required_updates": required_updates}

    baseline_updates = point["baseline_updates"]
    if len(baseline_updates) < comparison_updates:
        return {
            **result,
            "status": "insufficient",
            "reason": "baseline_window",
            "baseline_updates": len(baseline_updates),
            "required_baseline_updates": comparison_updates,
        }
    baseline = aggregate_multitask_updates(baseline_updates)["by_task"]
    candidate = aggregate_multitask_updates(candidate_updates[adaptation_updates:required_updates])["by_task"]
    task_ids = [str(row["task_id"]) for row in task_rows]
    missing_baseline = [
        task for task in task_ids if int(baseline.get(task, {}).get("episodes", 0)) < 2
    ]
    missing_candidate = [
        task for task in task_ids if int(candidate.get(task, {}).get("episodes", 0)) < 2
    ]
    if missing_baseline or missing_candidate:
        return {
            **result,
            "status": "insufficient",
            "reason": "task_coverage",
            "minimum_episodes_per_task": 2,
            "missing_baseline_tasks": missing_baseline,
            "missing_candidate_tasks": missing_candidate,
        }

    overall = _comparison(
        task_ids, baseline, candidate, minimum_drop=0.05, standard_errors=2.0
    )
    groups: dict[str, list[str]] = {}
    for row in task_rows:
        groups.setdefault(str(row["group"]), []).append(str(row["task_id"]))
    by_group = {
        group: _comparison(ids, baseline, candidate, minimum_drop=0.15, standard_errors=3.0)
        for group, ids in groups.items()
    }
    rollback_groups = [group for group, metrics in by_group.items() if metrics["rollback"]]
    rollback = bool(overall["rollback"] or rollback_groups)
    return {
        **result,
        "status": "rollback" if rollback else "keep",
        "rollback": rollback,
        "overall": overall,
        "by_group": by_group,
        "rollback_groups": rollback_groups,
    }
