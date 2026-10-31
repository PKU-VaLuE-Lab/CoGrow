"""Small fixed-case model comparisons under the same current shared tree."""

from __future__ import annotations

import copy
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..benchmarks.jarvis1 import load_table2_manifest
from ..evaluation.evaluate import _run_task
from ..tasks.dynamic_phase import curriculum_runtime_config, dynamic_task_plan
from .multitask_fresh_speed import multitask_metrics


def fixed_diagnostic_cases(
    rows: Sequence[Mapping[str, Any]], episodes_per_task: int = 2,
) -> list[dict[str, Any]]:
    """Cover every supplied task with seeds outside the training sampling range.

    The seed depends on task identity, so Wood cases stay identical when the
    same tasks appear in the all-group screen. Public world seeds can overlap.
    """
    cases = []
    for repeat in range(int(episodes_per_task)):
        for task in sorted(rows, key=lambda row: row["task_id"]):
            rng = random.Random(f"jarvis-study:271828:{task['task_id']}:{repeat}")
            cases.append({"task": dict(task), "seed": rng.randint(2_000_000_001, 2**31 - 1)})
    return cases


def _metrics(
    results: Sequence[Mapping[str, Any]], elapsed_seconds: float,
    rows: Sequence[Mapping[str, Any]], episodes_per_task: int,
) -> dict[str, Any]:
    detail = multitask_metrics(results)
    rewards: Counter[str] = Counter()
    phase_steps: Counter[str] = Counter()
    phase_rewards: Counter[str] = Counter()
    for result in results:
        task_id = str(result["benchmark_case"]["task_id"])
        rewards[task_id] += float(result.get("episode_score", 0.0))
        phase_steps.update(dict(result.get("phase_steps") or {}))
        phase_rewards.update(dict(result.get("phase_reward_sum") or {}))
    for task_id, metrics in detail["by_task"].items():
        metrics["mean_episode_return"] = rewards[task_id] / metrics["episodes"]
    for group, metrics in detail["by_group"].items():
        task_metrics = [value for value in detail["by_task"].values() if value["group"] == group]
        metrics["task_macro_episode_return"] = sum(value["mean_episode_return"] for value in task_metrics) / len(task_metrics)
    wrong_counts = [
        str(row["task_id"]) for row in rows
        if detail["by_task"].get(str(row["task_id"]), {}).get("episodes", 0) != int(episodes_per_task)
    ]
    return {
        "episodes": len(results),
        "successes": sum(bool(row["success"]) for row in results),
        "expected_tasks": len(rows),
        "expected_episodes": len(rows) * int(episodes_per_task),
        "episodes_per_task": int(episodes_per_task),
        "complete": not wrong_counts,
        "tasks_with_wrong_episode_count": wrong_counts,
        "task_macro_episode_return": sum(value["mean_episode_return"] for value in detail["by_task"].values()) / len(detail["by_task"]),
        "episode_return_definition": "existing episode_score (sum of phase rewards), separate from external task success",
        "phase_steps": dict(phase_steps),
        "phase_reward_sum": dict(phase_rewards),
        "environment_steps": sum(int(row["steps"]) for row in results),
        "elapsed_seconds": elapsed_seconds,
        "close_ended_episodes": sum(bool(dict(row.get("benchmark_case") or {}).get("close_ended")) for row in results),
        **detail,
    }


def _wood_count_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups = defaultdict(list)
    for row in results:
        item = str(row["task_id"]).rsplit("/", 1)[-1]
        species = "oak" if item.startswith("oak_") else "birch" if item.startswith("birch_") else "other"
        groups[(species, int(row["collection_target_count"]))].append(row)
    summary: dict[str, Any] = {}
    for (species, count), rows in sorted(groups.items()):
        final = sum(bool(row["success"]) for row in rows)
        acquired = sum(int(row["phase_attempt_successes"].get("wood_acquisition", 0)) > 0 for row in rows)
        summary.setdefault(species, {})[str(count)] = {
            "episodes": len(rows), "final_successes": final, "final_success_rate": final / len(rows),
            "acquisition_successes": acquired, "acquisition_success_rate": acquired / len(rows),
        }
    return summary


def run_shared_diagnostic(
    args: Any, plan: Any, executor: Any, shared_runtime: Any,
    output_dir: str | Path, global_epoch: int, baseline_checkpoint: str | Path,
    *, episodes_per_task: int = 2, original_only: bool = False, trained_only: bool = False,
) -> dict[str, Any]:
    """Cover every task, reusing at most 32 existing environments in waves.

    Original-only screening explicitly loads the supplied pretrained checkpoint,
    never the current training model. No policy or residual modules are created
    here. Trained-only mode lets a fixed-plan study reuse its update-zero result.
    Frozen evaluation retries unsuccessful RL/script subgoals until the task
    horizon, matching the explicit evaluation config; training is unchanged.
    """
    if original_only and trained_only:
        raise ValueError("choose original_only or trained_only, not both")
    diagnostic_root = Path(output_dir) / "diagnostics"
    run_dir = diagnostic_root / f"update_{int(global_epoch):06d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cases = fixed_diagnostic_cases(args.multitask_rows, episodes_per_task)
    case_records = [{"task_id": case["task"]["task_id"], "seed": case["seed"]} for case in cases]
    cases_path = diagnostic_root / "cases.json"
    if not cases_path.exists():
        cases_path.write_text(json.dumps(case_records, indent=2) + "\n", encoding="utf-8")
    (run_dir / "spec.json").write_text(json.dumps(args.curriculum_spec_data, indent=2) + "\n", encoding="utf-8")

    diagnostic_args = copy.copy(args)
    diagnostic_args.collect_trajectory_phase = ""
    diagnostic_args.policy_train_scope = ""
    diagnostic_args.save_phase_checkpoints = False
    diagnostic_args.save_episode_artifacts = False
    diagnostic_args.save_video = False
    diagnostic_args.base_vpt_only = False
    diagnostic_args.diagnostic_phase = ""
    diagnostic_args.start_checkpoint_pool = ""
    diagnostic_args.fresh_speed_phase_timeout_cap = 0
    diagnostic_args.retry_rl_phase_until_episode_end = True
    diagnostic_args.retry_script_phase_until_episode_end = True
    paired = bool(args.curriculum_spec_data["benchmark"].get("diagnostic_paired_evaluation", False))
    if paired:
        diagnostic_args.paired_evaluation = True
    diagnostic_args.num_workers = min(32, int(args.num_workers))
    diagnostic_args.output_dir = str(run_dir)
    trained_map = json.loads(Path(args.checkpoint_map).read_text(encoding="utf-8"))
    baseline_map = copy.deepcopy(trained_map)
    baseline_map["checkpoints"] = {phase: str(baseline_checkpoint) for phase in trained_map["checkpoints"]}
    baseline_map_path = run_dir / "original_policy_map.json"
    baseline_map_path.write_text(json.dumps(baseline_map, indent=2) + "\n", encoding="utf-8")
    metrics: dict[str, Any] = {}
    policies = (
        (("original", baseline_map_path),) if original_only
        else (("trained", args.checkpoint_map),) if trained_only
        else (("trained", args.checkpoint_map), ("original", baseline_map_path))
    )
    for label, checkpoint_map in policies:
        diagnostic_args.checkpoint_map = str(checkpoint_map)
        diagnostic_args.policy_label = f"shared_diagnostic_{label}"
        start = time.monotonic()
        results = []
        for start_index in range(0, len(cases), diagnostic_args.num_workers):
            wave = cases[start_index : start_index + diagnostic_args.num_workers]
            indices = range(start_index, start_index + len(wave))
            diagnostic_args.multitask_rows_by_episode = {
                index: case["task"] for index, case in zip(indices, wave)
            }
            results.extend(_run_task(
                diagnostic_args, plan, [case["seed"] for case in wave],
                run_dir / f"{label}_{start_index:06d}.json", shared_runtime,
                episode_indices=indices, executor=executor,
            ))
        metrics[label] = _metrics(results, time.monotonic() - start, args.multitask_rows, episodes_per_task)
        if paired:
            metrics[label]["by_wood_subtype_and_target_count"] = _wood_count_metrics(results)
            metrics[label]["subtype_rule"] = "Task item prefix oak_ / birch_ / other; count is the bound acquisition target."
            arm_dir = run_dir / label
            arm_dir.mkdir(exist_ok=True)
            summary_path = arm_dir / "summary.json"
            summary_path.write_text(json.dumps({
                "global_epoch": int(global_epoch), "completed": True,
                "paired_evaluation": True, "results": results, "summary": metrics[label],
            }, indent=2) + "\n", encoding="utf-8")
            metrics[label]["summary_path"] = str(summary_path)
            if label == "trained" and int(global_epoch) > 0:
                from self_evolution.scripts.evaluate_jarvis_wood_paired import paired_comparison

                baseline_path = diagnostic_root / "update_000000" / "trained" / "summary.json"
                baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
                metrics["paired_vs_update_zero"] = paired_comparison(baseline["results"], results)
                metrics["paired_baseline_summary"] = str(baseline_path)
    metrics.update({
        "global_epoch": int(global_epoch), "curriculum_id": args.curriculum_spec_data["curriculum_id"],
        "cases": case_records, "diagnostic_only": True,
        "trained_only": bool(trained_only), "original_only": bool(original_only),
        "execution_protocol": {
            "retry_rl_phase_until_episode_end": True,
            "retry_script_phase_until_episode_end": True,
            "rl_subgoal_retry_steps": int(args.rl_subgoal_retry_steps),
            "task_horizon": "unchanged per-task benchmark max_steps",
        },
        "limitations": "Small initial/learning screen, not a precise per-task rate or final main-table evaluation. Config seeds are held out from training draws; finite public spawn worlds can overlap training. Open-ended fallback worlds are not paired by config seed.",
    })
    benchmark = args.curriculum_spec_data["benchmark"]
    if paired:
        metrics["execution_protocol"].update(
            paired_evaluation=True,
            sampling_seed="case_seed * 1000000 + local_steps",
            condition_sampling_seed="case_seed * 1000000 + 500000 + phase_index * 1000 + phase_attempt",
            baseline_evaluation="Reuse this run's saved update-zero fixed-case results; do not rerun baseline.",
        )
    if "task_horizon_override" in benchmark:
        metrics["execution_protocol"].update(
            task_horizon="explicit short-control task horizon",
            task_horizon_override=int(benchmark["task_horizon_override"]),
        )
    if "trained" in metrics and "original" in metrics:
        metrics["same_spec_model_delta"] = metrics["trained"]["task_macro_success_rate"] - metrics["original"]["task_macro_success_rate"]
        metrics["by_group_model_delta"] = {
            group: value["task_macro_success_rate"] - metrics["original"]["by_group"][group]["task_macro_success_rate"]
            for group, value in metrics["trained"]["by_group"].items()
        }
    (run_dir / "comparison.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def initial_screen_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Use the same public script-plan compiler with one shared policy for all tasks."""
    screen = copy.deepcopy(dict(spec))
    screen["curriculum_id"] = f"{spec['curriculum_id']}_initial_all_groups"
    screen["benchmark"].update(shared_task_spec=False, common_policy_head=0, initial_group_screen=True)
    screen["benchmark"].pop("fixed_public_plan", None)
    screen["benchmark"].pop("task_groups", None)
    screen["benchmark"].pop("training_groups", None)
    return screen


def run_initial_group_screen(
    args: Any, executor: Any, shared_runtime: Any,
    output_dir: str | Path, baseline_checkpoint: str | Path,
) -> dict[str, Any]:
    """Evaluate original STEVE on all groups without changing the Wood training args."""
    screen_args = copy.copy(args)
    screen_args.multitask_rows = load_table2_manifest(args.multitask_manifest)
    screen_args.multitask_templates = {}
    screen_args.curriculum_spec_data = initial_screen_spec(args.curriculum_spec_data)
    screen_args.phase_runtime_config = curriculum_runtime_config(screen_args.curriculum_spec_data)
    plan = dynamic_task_plan(screen_args.curriculum_spec_data)
    screen_args.task_name = plan.task_name
    screen_args.task_phases = list(plan.phases)
    screen_args.task_plan = plan.to_dict()
    screen_root = Path(output_dir) / "initial_group_screen"
    screen_root.mkdir(parents=True, exist_ok=True)
    checkpoint_map = json.loads(Path(args.checkpoint_map).read_text(encoding="utf-8"))
    checkpoint_map["checkpoints"] = {phase: str(baseline_checkpoint) for phase in checkpoint_map["checkpoints"]}
    screen_args.checkpoint_map = str(screen_root / "original_policy_map.json")
    Path(screen_args.checkpoint_map).write_text(json.dumps(checkpoint_map, indent=2) + "\n", encoding="utf-8")
    result = run_shared_diagnostic(
        screen_args, plan, executor, shared_runtime, screen_root, 0, baseline_checkpoint,
        episodes_per_task=2, original_only=True,
    )
    (screen_root / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
