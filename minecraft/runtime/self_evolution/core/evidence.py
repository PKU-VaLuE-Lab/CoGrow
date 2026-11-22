"""Read training and validation evidence used by the controller."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from ..components.spec_modes import resolve_spec_mode
from ..components.spec_modes.tree.model import build_tree_index
from ..components.spec_modes.tree.routing import (
    MIN_PHASE_ENTRY_SAMPLES,
    MIN_XOR_ROUTE_SAMPLES,
)

FRESH_EVALUATION_WINDOW_EPOCHS = 3
MIN_FRESH_EVALUATION_EPISODES = 256
FRESH_UPSTREAM_REGRESSION_TOLERANCE = 0.05


def _minestudio_manifest(manifest: Mapping[str, Any]) -> bool:
    return str(manifest.get("backend") or "") == "minestudio"


def phase_entry_sample_minimum(spec: Mapping[str, Any]) -> int:
    benchmark = dict(spec.get("benchmark") or {})
    if benchmark.get("fresh_stream_speed_mode"):
        return int(benchmark.get("minimum_phase_attempts", 32))
    return (
        8
        if str((spec.get("adapter") or {}).get("name") or "")
        == "dynamic_phase_v2"
        else MIN_PHASE_ENTRY_SAMPLES
    )


def xor_route_sample_minimum(spec: Mapping[str, Any]) -> int:
    return (
        4
        if str((spec.get("adapter") or {}).get("name") or "")
        == "dynamic_phase_v2"
        else MIN_XOR_ROUTE_SAMPLES
    )


def read_json(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fresh_evaluation_window(
    manifest: Mapping[str, Any],
    *,
    window_epochs: int = FRESH_EVALUATION_WINDOW_EPOCHS,
    minimum_episodes: int | None = None,
    required_phases: Sequence[str] = (),
    minimum_phase_attempts: int | None = None,
) -> Dict[str, Any]:
    """Aggregate the newest fresh-start epochs needed for comparison."""

    curriculum_id = str(manifest.get("curriculum_id") or "")
    speed_mode = bool(manifest.get("fresh_stream_speed_mode"))
    minimum_episodes = (
        32
        if speed_mode
        else 20
        if _minestudio_manifest(manifest)
        else MIN_FRESH_EVALUATION_EPISODES
    ) if minimum_episodes is None else int(minimum_episodes)
    minimum_phase_attempts = (
        32
        if speed_mode
        else 8
        if _minestudio_manifest(manifest)
        else MIN_PHASE_ENTRY_SAMPLES
    ) if minimum_phase_attempts is None else int(minimum_phase_attempts)
    all_rows = [
        row
        for row in manifest.get("history", ())
        if isinstance(row.get("fresh_root_evaluation"), Mapping)
        and str(row.get("curriculum_id") or "") == curriculum_id
    ]
    start = max(0, len(all_rows) - int(window_epochs))
    required_phases = tuple(str(phase) for phase in required_phases)
    while start > 0 and required_phases:
        phase_attempts = {
            phase: sum(
                int(
                    row["fresh_root_evaluation"]
                    .get("phase_attempts", {})
                    .get(phase, 0)
                )
                for row in all_rows[start:]
            )
            for phase in required_phases
        }
        if all(
            attempts >= int(minimum_phase_attempts)
            for attempts in phase_attempts.values()
        ):
            break
        start -= 1
    rows = all_rows[start:]
    attempts = 0
    successes = 0
    phase_attempts: Dict[str, int] = defaultdict(int)
    phase_successes: Dict[str, int] = defaultdict(int)
    for row in rows:
        evaluation = row["fresh_root_evaluation"]
        attempts += int(evaluation.get("episode_attempts", 0))
        successes += int(evaluation.get("episode_successes", 0))
        for phase, count in dict(evaluation.get("phase_attempts") or {}).items():
            phase_attempts[str(phase)] += int(count)
        for phase, count in dict(evaluation.get("phase_successes") or {}).items():
            phase_successes[str(phase)] += int(count)
    phase_names = sorted(set(phase_attempts) | set(phase_successes))
    sufficient = attempts >= int(minimum_episodes)
    phase_evidence_sufficient = all(
        phase_attempts[phase] >= int(minimum_phase_attempts)
        for phase in required_phases
    )
    return {
        "source": "fresh_start_training_stream",
        "curriculum_id": curriculum_id,
        "window_epoch_limit": int(window_epochs),
        "minimum_episode_count": int(minimum_episodes),
        "minimum_phase_attempt_count": int(minimum_phase_attempts),
        "required_phases": list(required_phases),
        "epoch_count": len(rows),
        "global_epochs": [int(row["global_epoch"]) for row in rows],
        "episode_attempts": attempts,
        "episode_successes": successes,
        "root_success_rate": successes / max(1, attempts),
        "phase_attempts": dict(phase_attempts),
        "phase_successes": dict(phase_successes),
        "phase_success_rates": {
            phase: (
                phase_successes[phase] / phase_attempts[phase]
                if phase_attempts[phase]
                else None
            )
            for phase in phase_names
        },
        "sufficient": sufficient,
        "phase_evidence_sufficient": phase_evidence_sufficient,
        "all_episodes_succeeded": bool(
            sufficient and successes == attempts
        ),
    }

def fresh_phase_evidence_ready(
    evaluation: Mapping[str, Any],
    phases: Sequence[str],
    *,
    minimum_attempts: int = MIN_PHASE_ENTRY_SAMPLES,
) -> bool:
    attempts = dict(evaluation.get("phase_attempts") or {})
    return all(
        int(attempts.get(str(phase), 0)) >= int(minimum_attempts)
        for phase in phases
    )


def _fresh_phase_group_rate(
    evaluation: Mapping[str, Any],
    phases: Sequence[str],
    composition: str,
) -> float:
    attempts = dict(evaluation.get("phase_attempts") or {})
    successes = dict(evaluation.get("phase_successes") or {})
    phases = tuple(str(phase) for phase in phases)
    if composition == "xor":
        total_attempts = sum(int(attempts.get(phase, 0)) for phase in phases)
        return sum(
            int(successes.get(phase, 0)) for phase in phases
        ) / max(1, total_attempts)
    rate = 1.0
    for phase in phases:
        rate *= int(successes.get(phase, 0)) / max(
            1, int(attempts.get(phase, 0))
        )
    return rate


def compare_fresh_candidate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_phases: Sequence[str],
    candidate_phases: Sequence[str],
    candidate_composition: str,
    upstream_phases: Sequence[str],
    upstream_regression_tolerance: float = (
        FRESH_UPSTREAM_REGRESSION_TOLERANCE
    ),
    accept_root_ties: bool = False,
    minimum_phase_attempts: int = MIN_PHASE_ENTRY_SAMPLES,
) -> Dict[str, Any]:
    """Compare one revision using root evidence or its revised subtree."""

    baseline_root_rate = float(baseline["root_success_rate"])
    candidate_root_rate = float(candidate["root_success_rate"])
    root_advantage = candidate_root_rate - baseline_root_rate
    root_informative = (
        int(baseline.get("episode_successes", 0)) > 0
        or int(candidate.get("episode_successes", 0)) > 0
    )
    baseline_target_rate = _fresh_phase_group_rate(
        baseline,
        baseline_phases,
        "phase",
    )
    candidate_target_rate = _fresh_phase_group_rate(
        candidate,
        candidate_phases,
        candidate_composition,
    )
    target_advantage = candidate_target_rate - baseline_target_rate
    upstream_regressions = []
    baseline_attempts = dict(baseline.get("phase_attempts") or {})
    candidate_attempts = dict(candidate.get("phase_attempts") or {})
    baseline_rates = dict(baseline.get("phase_success_rates") or {})
    candidate_rates = dict(candidate.get("phase_success_rates") or {})
    for phase in (str(phase) for phase in upstream_phases):
        if (
            int(baseline_attempts.get(phase, 0))
            < int(minimum_phase_attempts)
            or int(candidate_attempts.get(phase, 0))
            < int(minimum_phase_attempts)
            or baseline_rates.get(phase) is None
            or candidate_rates.get(phase) is None
        ):
            continue
        baseline_rate = float(baseline_rates[phase])
        candidate_rate = float(candidate_rates[phase])
        if (
            candidate_rate + float(upstream_regression_tolerance)
            < baseline_rate
        ):
            upstream_regressions.append(
                {
                    "phase": phase,
                    "baseline_success_rate": baseline_rate,
                    "candidate_success_rate": candidate_rate,
                    "regression": candidate_rate - baseline_rate,
                }
            )
    if root_informative or accept_root_ties:
        comparison_metric = "root_success_rate"
        accepted = root_advantage >= 0.0 if accept_root_ties else root_advantage > 0.0
    else:
        comparison_metric = "revised_subtree_success_rate"
        accepted = target_advantage > 0.0 and not upstream_regressions
    return {
        "comparison_metric": comparison_metric,
        "baseline_root_success_rate": baseline_root_rate,
        "candidate_root_success_rate": candidate_root_rate,
        "candidate_root_advantage": root_advantage,
        "baseline_target_success_rate": baseline_target_rate,
        "candidate_target_success_rate": candidate_target_rate,
        "candidate_target_advantage": target_advantage,
        "upstream_regression_tolerance": float(
            upstream_regression_tolerance
        ),
        "upstream_regressions": upstream_regressions,
        "accepted": accepted,
    }


def find_bottleneck(
    spec: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    results = manifest["phase_results"]
    if resolve_spec_mode(spec) != "tree":
        for phase in spec["phases"]:
            name = str(phase["name"])
            result = results.get(name)
            if result is None or not result["has_evidence"]:
                return {
                    "phase": name,
                    "actual_success_rate": None,
                    "reason": (
                        "missing_phase_result"
                        if result is None
                        else "phase_has_no_entry_evidence"
                    ),
                    "selected_block": None,
                }
        return None

    entry_pools = manifest.get("phase_entry_pools", {})
    action_required_counts = manifest.get(
        "phase_action_required_sample_counts", {}
    )
    minimum_samples = phase_entry_sample_minimum(spec)
    tree = build_tree_index(spec)
    candidates = []
    for phase in spec["phases"]:
        name = str(phase["name"])
        if tree.node(tree.leaf_node_by_phase[name])["executor"].get("type") == "script":
            continue
        result = results.get(name)
        observed_rate = (
            float(
                result.get(
                    "credited_success_rate",
                    result.get("mean_success_rate", 0.0),
                )
            )
            if result is not None and result["has_evidence"]
            else None
        )
        routed_entry_support = int(
            (entry_pools.get(name) or {}).get("count", 0)
        )
        action_required_support = int(
            action_required_counts.get(name, 0)
        )
        entry_support = max(
            routed_entry_support,
            action_required_support,
        )
        eligible = entry_support >= minimum_samples
        candidates.append(
            {
                "phase": name,
                "observed_success_rate": observed_rate,
                "effective_success_rate": (
                    observed_rate
                    if eligible and observed_rate is not None
                    else 0.0
                ),
                "entry_support": entry_support,
                "entry_support_source": (
                    "phase_action_required_samples"
                    if action_required_support >= routed_entry_support
                    else "phase_entry_pool"
                ),
                "eligible": eligible,
            }
        )

    eligible_candidates = [
        candidate for candidate in candidates if candidate["eligible"]
    ]
    if not eligible_candidates:
        return None
    trigger = min(
        eligible_candidates,
        key=lambda candidate: candidate["effective_success_rate"],
    )
    return {
        "phase": trigger["phase"],
        "actual_success_rate": trigger["observed_success_rate"],
        "reason": "global_phase_selection_required",
        "phase_candidates": candidates,
        "fresh_evaluation": fresh_evaluation_window(manifest),
    }


def summarize_training_evidence(
    spec: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    focus_phase: str | None = None,
) -> Dict[str, Any]:
    results = manifest["phase_results"]
    rows = {}
    for item in spec["phases"]:
        phase = str(item["name"])
        result = results.get(phase)
        if result is None:
            rows[phase] = None
            continue
        row = {
            "best_success_rate": float(result["best_success_rate"]),
            "complete_block_count": int(result["complete_block_count"]),
            "stop_reason": str(result["stop_reason"]),
        }
        if result.get("all_success_rates"):
            row["deployed_success_rate"] = float(
                result["all_success_rates"][-1]
            )
        if result.get("phase_validation"):
            row["validation_success_rate"] = float(
                result["phase_validation"]["success_rate"]
            )
        rows[phase] = row
    evidence = {"phase_rates": rows}
    if focus_phase is not None:
        trajectory = []
        attempt = 0
        for row in manifest["history"]:
            if (
                row.get("phase") != focus_phase
                or "target_phase_success_rate" not in row
            ):
                continue
            epoch = int(row["epoch"])
            if not trajectory or epoch <= trajectory[-1]["epoch"]:
                attempt += 1
                trajectory = []
            trajectory.append(
                {
                    "epoch": epoch,
                    "global_epoch": int(row["global_epoch"]),
                    "success_rate": float(
                        row["target_phase_success_rate"]
                    ),
                    "episode_successes": int(
                        row["target_phase_episode_successes"]
                    ),
                    "episode_attempts": int(
                        row["target_phase_episode_attempts"]
                    ),
                }
            )
        focus_trajectory = {
            "phase": focus_phase,
            "training_attempt": attempt,
            "epochs": trajectory,
        }
        focus_result = results.get(focus_phase)
        if focus_result is not None:
            focus_trajectory.update(
                {
                    "block_epochs": int(focus_result["block_epochs"]),
                    "complete_block_means": dict(
                        focus_result["complete_block_means"]
                    ),
                    "credited_success_rate": float(
                        focus_result["credited_success_rate"]
                    ),
                    "stop_reason": str(focus_result["stop_reason"]),
                }
            )
        evidence["focus_phase_success_trajectory"] = focus_trajectory
    return evidence


def summarize_validation(summary_path: str | Path) -> Dict[str, Any]:
    summary = read_json(summary_path)
    rows = [dict(row) for row in summary["results"]]
    failure_counts = Counter(
        str(row.get("failure_reason") or "none")
        for row in rows
        if not row["success"]
    )
    attempts: Dict[str, int] = defaultdict(int)
    successes: Dict[str, int] = defaultdict(int)
    failures: Dict[str, int] = defaultdict(int)
    phase_step_totals: Dict[str, int] = defaultdict(int)
    for row in rows:
        for phase, count in row["phase_attempts"].items():
            attempts[phase] += int(count)
        for phase, count in row["phase_attempt_successes"].items():
            successes[phase] += int(count)
        for phase, count in row["phase_attempt_failures"].items():
            failures[phase] += int(count)
        for phase, count in row["phase_steps"].items():
            phase_step_totals[phase] += int(count)
    repeat_iteration_groups: Dict[tuple[str, int], list[Dict[str, Any]]] = (
        defaultdict(list)
    )
    for row in rows:
        repeat_node_id = str(row.get("start_repeat_node_id") or "")
        repeat_iteration = row.get("start_repeat_iteration")
        if repeat_node_id and repeat_iteration is not None:
            repeat_iteration_groups[
                (repeat_node_id, int(repeat_iteration))
            ].append(row)
    return {
        "summary_path": str(summary_path),
        "task_name": summary["task_name"],
        "policy_label": summary["policy_label"],
        "rollout_kind": summary["rollout_kind"],
        "base_vpt_only": summary["base_vpt_only"],
        "diagnostic_phase": summary["diagnostic_phase"],
        "seeds": list(summary["seeds"]),
        "overall": dict(summary["summary"]),
        "failure_counts": dict(failure_counts),
        "phase_attempts": dict(sorted(attempts.items())),
        "phase_attempt_successes": dict(sorted(successes.items())),
        "phase_attempt_failures": dict(sorted(failures.items())),
        "timestep_cost": {
            "total_environment_steps": sum(phase_step_totals.values()),
            "mean_environment_steps_per_episode": (
                sum(phase_step_totals.values()) / max(1, len(rows))
            ),
            "phase_total_steps": dict(sorted(phase_step_totals.items())),
            "phase_mean_steps_per_attempt": {
                phase: phase_step_totals[phase] / max(1, count)
                for phase, count in sorted(attempts.items())
            },
        },
        "phase_success_rates": {
            phase: successes[phase] / max(1, count)
            for phase, count in sorted(attempts.items())
        },
        "phase_summary": {
            str(phase): dict(values)
            for phase, values in summary["phase_summary"].items()
        },
        "xor_route_summary": dict(
            summary.get("xor_route_summary") or {}
        ),
        "repeat_summary": dict(summary.get("repeat_summary") or {}),
        "start_repeat_iteration_summary": {
            repeat_node_id: {
                str(iteration): {
                    "attempts": len(group),
                    "successes": sum(bool(row["success"]) for row in group),
                    "success_rate": sum(
                        bool(row["success"]) for row in group
                    )
                    / len(group),
                }
                for (node_id, iteration), group in sorted(
                    repeat_iteration_groups.items()
                )
                if node_id == repeat_node_id
            }
            for repeat_node_id in sorted(
                {
                    node_id
                    for node_id, _iteration in repeat_iteration_groups
                }
            )
        },
        "video_episodes": [
            {
                "path": str(row["video"]),
                "episode_index": int(row["episode_index"]),
                "seed": int(row["seed"]),
                "success": bool(row["success"]),
                "outcome": (
                    "success" if row["success"] else "failure"
                ),
                "failure_reason": row.get("failure_reason"),
                "phase_steps": dict(row["phase_steps"]),
                "start_repeat_node_id": row.get(
                    "start_repeat_node_id"
                ),
                "start_repeat_iteration": row.get(
                    "start_repeat_iteration"
                ),
            }
            for row in rows
            if row.get("video")
        ],
        "artifact_dirs": [
            str(row["artifact_dir"])
            for row in rows
            if row.get("artifact_dir")
        ],
        "videos": [
            str(row["video"])
            for row in rows
            if row.get("video")
        ],
    }
