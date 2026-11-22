"""Compare saved Wood policies on one fixed set of tasks and official spawns."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import json
from math import comb
from pathlib import Path
import shutil
import time

from self_evolution.components import build_components
from self_evolution.components.rl.base import RootEvaluationRequest, TrackingRun
from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1 import load_table2_manifest, select_case
from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1.shared_spec import compile_task_spec
from self_evolution.components.rl.backends.minestudio.evaluation.evaluate import main as evaluate_main
from self_evolution.components.rl.backends.minestudio.rollout.persistent_runtime import PersistentRolloutRuntime
from self_evolution.components.rl.backends.minestudio.training.multitask_fresh_speed import scheduled_task_rows
from self_evolution.components.rl.backends.minestudio.training.shared_diagnostics import fixed_diagnostic_cases
from self_evolution.components.spec_modes.tree.model import build_tree_index
from self_evolution.config.loader import load_pipeline_config
from self_evolution.core.compiler import compile_spec


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _acquired(row: dict) -> bool:
    return int(row["phase_attempt_successes"].get("wood_acquisition", 0)) > 0


def evaluation_spec(source: dict, max_steps: int) -> dict:
    spec = deepcopy(source)
    spec["benchmark"].update(task_horizon_override=max_steps, validation_max_steps=max_steps)
    tree = build_tree_index(spec)
    for phase in spec["phases"]:
        if tree.node(tree.leaf_node_by_phase[phase["name"]])["executor"]["type"] == "rl":
            phase["timeout_steps"] = max_steps
    return spec


def release_control_spec(source: dict) -> dict:
    """Adapt the public fixed chop prompt and post-sample mask, not its agent."""
    spec = deepcopy(source)
    tree = build_tree_index(spec)
    for phase in spec["phases"]:
        if tree.node(tree.leaf_node_by_phase[phase["name"]])["executor"]["type"] == "rl":
            phase["policy_condition"]["text"] = "{collection_text}"
            phase["action_profile"] = "jarvis_release_post_sample"
    return spec


def budget_success_summary(results: list[dict], max_steps: int) -> dict:
    """Threshold one early-stopping rollout per case, not separate horizon runs."""
    budgets = sorted({budget for budget in (3000, 6000, 12000, max_steps) if budget <= max_steps})

    def summarize(rows: list[dict]) -> dict:
        return {
            "episodes": len(rows),
            "by_budget": {
                str(budget): {
                    "root_successes": sum(bool(row["success"]) and int(row["steps"]) <= budget for row in rows),
                    "root_success_rate": sum(bool(row["success"]) and int(row["steps"]) <= budget for row in rows) / len(rows),
                }
                for budget in budgets
            },
        }

    tasks, subtypes = defaultdict(list), defaultdict(list)
    for row in results:
        task = str(row["task_id"])
        item = task.rsplit("/", 1)[-1]
        subtype = "oak" if item.startswith("oak_") else "birch" if item.startswith("birch_") else "other"
        tasks[task].append(row)
        subtypes[subtype].append(row)
    return {
        **summarize(results),
        "by_task": {task: summarize(rows) for task, rows in sorted(tasks.items())},
        "by_wood_subtype": {subtype: summarize(rows) for subtype, rows in sorted(subtypes.items())},
        "subtype_rule": "Task item prefix oak_ / birch_ / other; not inferred from collected inventory.",
    }


def _paired_summary(reference: list[dict], candidate: list[dict]) -> dict:
    key = lambda row: (row["task_id"], int(row["seed"]))
    before = {key(row): row for row in reference}
    after = {key(row): row for row in candidate}
    assert len(before) == len(reference) == len(candidate) and before.keys() == after.keys()
    state_fields = ("world_seed", "spawn_position", "inventory", "position", "view")
    mismatches = [list(case) for case in before if any(
        before[case]["paired_initial_state"].get(field) != after[case]["paired_initial_state"].get(field)
        for field in state_fields)]
    result = {"paired_cases": len(before), "initial_state_mismatch_cases": mismatches}
    for name, success in (("final", lambda row: bool(row["success"])), ("acquisition", _acquired)):
        gains = [list(case) for case in before if not success(before[case]) and success(after[case])]
        losses = [list(case) for case in before if success(before[case]) and not success(after[case])]
        n = len(gains) + len(losses)
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(len(gains), len(losses)) + 1)) / 2**n)
        result[name] = {
            "reference_successes": sum(success(row) for row in reference),
            "candidate_successes": sum(success(row) for row in candidate),
            "delta": (len(gains) - len(losses)) / len(before),
            "gains": len(gains), "losses": len(losses),
            "gain_cases": gains, "loss_cases": losses,
            "mcnemar_exact_two_sided_p": p,
        }
    return result


def paired_comparison(reference: list[dict], candidate: list[dict]) -> dict:
    before, after = defaultdict(list), defaultdict(list)
    for row in reference:
        before[row["task_id"]].append(row)
    for row in candidate:
        after[row["task_id"]].append(row)
    return {
        **_paired_summary(reference, candidate),
        "by_task": {task: _paired_summary(rows, after[task]) for task, rows in sorted(before.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--training-manifest", required=True)
    parser.add_argument("--checkpoint", action="append", required=True, help="label=checkpoint; first label is the reference")
    parser.add_argument("--episodes-per-task", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--retry-rl-phase-until-episode-end", action="store_true")
    parser.add_argument("--retry-script-phase-until-episode-end", action="store_true")
    parser.add_argument("--release-control-reference", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_pipeline_config(args.config)
    components = build_components(config)
    manifest_path = Path(args.training_manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    spec = evaluation_spec(manifest["curriculum_spec"], args.max_steps)
    spec_path = output / "spec.json"
    _write(spec_path, spec)
    compiled = compile_spec(spec, task_adapter=components.task)
    selected_ids = set(manifest["multitask"]["task_ids"])
    rows = [row for row in load_table2_manifest(spec["benchmark"]["manifest_file"])
            if row["task_id"] in selected_ids]
    per_task_seeds = defaultdict(list)
    for case in fixed_diagnostic_cases(rows, args.episodes_per_task):
        per_task_seeds[case["task"]["task_id"]].append(case["seed"])
    visits = Counter()
    seeds, records = [], []
    for index, task in enumerate(scheduled_task_rows(rows, episode_offset=0, count=len(rows) * args.episodes_per_task)):
        task_id = task["task_id"]
        seed = per_task_seeds[task_id][visits[task_id]]
        visits[task_id] += 1
        selected = select_case({**spec["benchmark"], "task_id": task_id}, episode_index=index, episode_seed=seed)
        assert selected["close_ended"] and selected["world_seed"] is not None and selected["spawn_position"]
        task_spec = compile_task_spec({**task, **selected}, spec)
        condition = next(phase["policy_condition"] for phase in task_spec["phases"] if phase["name"] == "wood_acquisition")
        seeds.append(seed)
        records.append({"episode_index": index, "task_id": task_id, "seed": seed,
                        "world_seed": selected["world_seed"], "spawn_position": selected["spawn_position"],
                        "biome": selected["biome"], "policy_condition": condition})
    _write(output / "cases.json", records)
    seed_path = output / "requested_seeds.json"
    _write(seed_path, {"kind": "wood_paired_saved_models", "seeds": seeds})
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    checkpoints = {}
    for entry in args.checkpoint:
        label, source = entry.split("=", 1)
        destination = model_dir / f"{label}.pt"
        shutil.copyfile(Path(source).resolve(), destination)
        checkpoints[label] = str(destination)
    arm_protocols = {
        label: {"spec_path": str(spec_path), "controller": "unchanged_saved_spec",
                "rl_prompt_templates": {phase["name"]: phase["policy_condition"]["text"] for phase in spec["phases"]
                                        if phase["name"] in compiled.rl_phases},
                "rl_action_profiles": {phase["name"]: phase["action_profile"] for phase in spec["phases"]
                                       if phase["name"] in compiled.rl_phases}}
        for label in checkpoints
    }
    release_label = "jarvis_release_control"
    if args.release_control_reference:
        release_spec = release_control_spec(spec)
        release_spec_path = output / "release_control_spec.json"
        _write(release_spec_path, release_spec)
        release_compiled = compile_spec(release_spec, task_adapter=components.task)
        checkpoints[release_label] = checkpoints[next(iter(checkpoints))]
        arm_protocols[release_label] = {
            "spec_path": str(release_spec_path), "controller": "public_release_fixed_chop_adaptation",
            "same_checkpoint_as": next(iter(checkpoints)),
            "rl_prompt_templates": {phase: "{collection_text}" for phase in release_compiled.rl_phases},
            "rl_action_profiles": {phase: "jarvis_release_post_sample" for phase in release_compiled.rl_phases},
            "same_task_equipment_craft_quantity_encoding_cfg_and_retry": True,
            "limitations": "Uses the existing _prompt-selected longest public chop skill text and post-sample action mask. No official GPT get_skill selection, no native JARVIS engine, and not the paper agent; quantity encoding and our GUI scripts remain unchanged.",
        }
    report = {
        "status": "running", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_manifest": str(manifest_path), "checkpoints": checkpoints,
        "episodes_per_model": len(seeds), "episodes_per_task": args.episodes_per_task,
        "task_count": len(rows), "max_concurrent_environments": 32,
        "reference_label": next(iter(checkpoints)), "results": {}, "comparisons": {},
        "arm_protocols": arm_protocols,
        "protocol": {"horizon": args.max_steps, "rl_retry_steps": 600,
                     "retry_rl": args.retry_rl_phase_until_episode_end, "retry_script": args.retry_script_phase_until_episode_end,
                     "stochastic_actions": True, "sampling_seed": "case_seed * 1000000 + local_steps",
                     "condition_sampling_seed": "case_seed * 1000000 + 500000 + phase_index * 1000 + phase_attempt",
                     "budget_thresholds": sorted({budget for budget in (3000, 6000, 12000, args.max_steps) if budget <= args.max_steps}),
                     "budget_semantics": "One rollout per case stops at first root success or horizon; cumulative success is thresholded by episode steps, not independent horizon trials.",
                     "world_checkpoints": False, "same_spec": not args.release_control_reference, "same_persistent_pool": True},
        "limitations": "Fixed official world seeds/spawns and recorded initial pose/inventory; Minecraft dynamics/rendering are not promised bitwise identical. Saved-policy diagnostic evaluation, not a reproduction of the full JARVIS main table system.",
    }
    _write(output / "comparison.json", report)
    tracking = TrackingRun(False, "", "", "", "", "", "disabled", "", "")
    all_results = {}
    with PersistentRolloutRuntime(min_worker_capacity=32) as runtime:
        for label, checkpoint in checkpoints.items():
            arm_spec_path = release_spec_path if args.release_control_reference and label == release_label else spec_path
            arm_compiled = release_compiled if args.release_control_reference and label == release_label else compiled
            arm = output / label
            arm.mkdir(exist_ok=True)
            policy_map = arm / "policy_map.json"
            _write(policy_map, {"mode": "phase_policy_bundle", "source_manifest": str(manifest_path),
                                "task_name": arm_compiled.train_task_name, "phase_order": list(arm_compiled.rl_phases),
                                "checkpoints": {phase: checkpoint for phase in arm_compiled.rl_phases}})
            plan = components.rl.rollout_worker.build_root_evaluation(arm_compiled, RootEvaluationRequest(
                repo_root=Path(__file__).resolve().parents[2], output_dir=arm,
                policy_label=f"paired_{label}", curriculum_spec_path=arm_spec_path, policy=config.policy,
                num_episodes=len(seeds), self_evolution_round=0, tracking=tracking,
                checkpoint_map_path=str(policy_map), seed_list_path=str(seed_path),
            ))
            evaluation_args = [*plan.argv[4:], "--paired-evaluation", "--resume-existing", "false",
                               "--num-workers", "32", "--max-steps", str(args.max_steps), "--deterministic", "false",
                               "--retry-rl-phase-until-episode-end", str(args.retry_rl_phase_until_episode_end).lower(),
                               "--retry-script-phase-until-episode-end", str(args.retry_script_phase_until_episode_end).lower()]
            _write(arm / "arguments.json", evaluation_args)
            report["active_model"] = label
            _write(output / "comparison.json", report)
            print(json.dumps({"paired_evaluation_start": label, "episodes": len(seeds)}), flush=True)
            started = time.monotonic()
            with (arm / "evaluation.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
                code = evaluate_main(evaluation_args, shared_rollout_runtime=runtime)
            if code:
                return code
            results = json.loads((arm / "summary.json").read_text())["results"]
            assert len(results) == len(records)
            for record, row in zip(records, sorted(results, key=lambda row: row["episode_index"])):
                actual = row["benchmark_case"]
                assert (row["task_id"], row["seed"], actual["world_seed"], actual["spawn_position"]) == (
                    record["task_id"], record["seed"], record["world_seed"], record["spawn_position"])
            all_results[label] = results
            report["results"][label] = {"episodes": len(results), "final_successes": sum(row["success"] for row in results),
                                         "acquisition_successes": sum(_acquired(row) for row in results),
                                         "environment_steps": sum(row["steps"] for row in results),
                                         "budget_success": budget_success_summary(results, args.max_steps),
                                         "elapsed_seconds": time.monotonic() - started}
            reference = report["reference_label"]
            if label != reference:
                report["comparisons"][f"{label}_minus_{reference}"] = paired_comparison(all_results[reference], results)
            _write(output / "comparison.json", report)
            print(json.dumps({"paired_evaluation_complete": label, **report["results"][label]}), flush=True)
    report.update(status="complete", active_model=None, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    _write(output / "comparison.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
