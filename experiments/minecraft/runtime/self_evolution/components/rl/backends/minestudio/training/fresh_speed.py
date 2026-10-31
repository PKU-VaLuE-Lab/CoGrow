"""Fresh-root speed-mode PPO for a shared MineStudio STEVE-1 policy."""

from __future__ import annotations

import json
import time
import copy
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from self_evolution.components.rl.artifacts import read_policy_init_checkpoint_map
from self_evolution.components.spec_modes.tree.model import build_tree_index

from ..benchmarks import summarize_benchmark_results
from ..evaluation.evaluate import _run_task, SpecExecutionError
from ..rollout.episode_runtime import random_seed_list, rollout_executor
from ..tasks.dynamic_phase import curriculum_runtime_config, dynamic_task_plan, task_contract
from .ppo import concat_ppo_trajectories, train_ppo_policy
from .multitask_fresh_speed import (
    aggregate_multitask_updates,
    flatten_phase_trajectories,
    load_multitask_manifest,
    multitask_metrics,
    scheduled_task_rows,
)


def _phase_counts(results: Sequence[Mapping[str, Any]], field: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for result in results:
        counts.update(
            {
                str(phase): int(value)
                for phase, value in dict(result.get(field) or {}).items()
            }
        )
    return counts


def _phase_results(
    curriculum: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    curriculum_id = str(curriculum["curriculum_id"])
    rows = [row for row in history if str(row.get("curriculum_id") or "") == curriculum_id]
    output: Dict[str, Dict[str, Any]] = {}
    for phase in (str(item["name"]) for item in curriculum["phases"]):
        attempts = sum(
            int(dict(row.get("fresh_root_evaluation") or {}).get("phase_attempts", {}).get(phase, 0))
            for row in rows
        )
        successes = sum(
            int(dict(row.get("fresh_root_evaluation") or {}).get("phase_successes", {}).get(phase, 0))
            for row in rows
        )
        rates = [
            float(row["phase_success_rates"][phase])
            for row in rows
            if dict(row.get("phase_attempts") or {}).get(phase, 0)
        ]
        rate = successes / max(1, attempts)
        output[phase] = {
            "has_evidence": bool(attempts),
            "mean_success_rate": float(rate),
            "best_success_rate": max(rates, default=0.0),
            "minimum_supported_iteration_success_rate": float(rate),
            "repeat_iteration_success_rates": {},
            "all_success_rates": rates,
            "complete_block_count": attempts // 32,
            "stop_reason": "fresh_root_speed_block_complete",
            "selected_block": None,
        }
    return output


def _write_manifest(
    args: Any,
    curriculum: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    latest_checkpoint: Path,
    optimizer_checkpoint: Path,
    *,
    base_checkpoint: str,
    budget_exhausted: bool,
    training_complete: bool,
) -> None:
    from .vpt_actor_rl import _write_json

    plan = dynamic_task_plan(curriculum)
    multitask_rows = tuple(getattr(args, "multitask_rows", ()) or ())
    results = _phase_results(curriculum, history)
    if multitask_rows:
        attempts = sum(int(row.get("num_episodes", 0)) for row in history)
        successes = sum(int(row.get("full_success_count", 0)) for row in history)
        rates = [float(row.get("full_success_rate", 0.0)) for row in history]
        rate = successes / max(1, attempts)
        results = {
            plan.phases[0]: {
                "has_evidence": bool(attempts),
                "mean_success_rate": float(rate),
                "best_success_rate": max(rates, default=0.0),
                "minimum_supported_iteration_success_rate": float(rate),
                "repeat_iteration_success_rates": {},
                "all_success_rates": rates,
                "complete_block_count": attempts // 32,
                "stop_reason": "fresh_root_speed_block_complete",
                "selected_block": None,
            }
        }
    attempt_steps = sum(
        int(row.get("environment_steps", 0))
        for row in history
        if int(row.get("self_evolution_round", -1)) == int(args.self_evolution_round)
    )
    attempt_steps += int(getattr(args, "failed_rollout_steps", 0))
    phase_policy_checkpoints = {
        phase: {
            "latest_checkpoint": str(latest_checkpoint),
            "optimizer_checkpoint": str(optimizer_checkpoint),
            "final_checkpoint": str(latest_checkpoint),
            "resume_checkpoint": str(latest_checkpoint),
        }
        for phase in plan.phases
    }
    phase_attempt_counts = {
        phase: (
            sum(int(row.get("num_episodes", 0)) for row in history)
            if multitask_rows
            else sum(
                int(dict(row.get("fresh_root_evaluation") or {}).get("phase_attempts", {}).get(phase, 0))
                for row in history
                if str(row.get("curriculum_id") or "") == str(curriculum["curriculum_id"])
            )
        )
        for phase in plan.phases
    }
    empty_pools = {
        phase: {"count": 0, "entries": {}}
        for phase in plan.phases
    }
    manifest = {
        "backend": "minestudio",
        "fresh_stream_speed_mode": True,
        "curriculum_id": str(curriculum["curriculum_id"]),
        "training_complete": bool(training_complete),
        "active_phase": (
            ""
            if training_complete
            else str(plan.phases[0] if multitask_rows else history[-1]["phase"] if history else "initializing")
        ),
        "budget_exhausted": bool(budget_exhausted),
        "base_checkpoint": str(base_checkpoint),
        "latest_checkpoint": str(latest_checkpoint),
        "latest_optimizer_checkpoint": str(optimizer_checkpoint),
        "task_name": str(args.task_name),
        "task_plan": plan.to_dict(),
        "selected_task": plan.to_dict(),
        "tasks": task_contract(),
        "policy_backend": str(args.policy_backend),
        "steve1_model_path": str(args.steve1_model_path or ""),
        "vpt_model_path": str(args.vpt_model_path or ""),
        "vpt_weights_path": str(args.vpt_weights_path or ""),
        "policy_train_scope": str(args.policy_train_scope),
        "independent_phase_heads": False,
        "algorithm": str(args.rl_algorithm),
        "value_head_trained": True,
        "phase_order": list(plan.phases),
        "train_heads": list(plan.phases),
        "curriculum_spec": dict(curriculum),
        "phase_runtime_config": curriculum_runtime_config(curriculum),
        "phase_policy_initializations": {},
        "phase_policy_checkpoints": phase_policy_checkpoints,
        "phase_results": results,
        "phase_resume_bundles": {},
        "phase_entry_pools": empty_pools,
        "phase_entry_sample_counts": {phase: 0 for phase in plan.phases},
        "phase_action_required_sample_counts": phase_attempt_counts,
        "start_state_pools": empty_pools,
        "seed_pool": [],
        "best_checkpoints": {},
        "resume_pool": {},
        "resume_phase_heads": {},
        "resume_best_checkpoints": {},
        "resume_progress": {},
        "num_seed_groups_per_epoch": int(args.num_seeds),
        "group_size": int(args.group_size),
        "num_episodes_per_epoch": int(args.num_seeds) * int(args.group_size),
        "minimum_episodes_per_update": int(args.minimum_episodes_per_update),
        "fresh_speed_phase_timeout_cap": int(args.fresh_speed_phase_timeout_cap),
        "num_workers": int(args.num_workers),
        "ppo_mini_batch_size": int(args.ppo_mini_batch_size),
        "ppo_micro_batch_size": int(args.ppo_micro_batch_size),
        "ppo_gradient_accumulation_steps": int(getattr(args, "ppo_gradient_accumulation_steps", 1)),
        "ppo_target_chunk_size": int(args.ppo_target_chunk_size),
        "ppo_gamma": float(args.ppo_gamma),
        "ppo_gae_lambda": float(args.ppo_gae_lambda),
        "ppo_advantage_norm": not bool(args.no_ppo_advantage_norm),
        "pretrained_kl_direction": str(getattr(args, "pretrained_kl_direction", "current_reference")),
        "task_head_target_count_dim": int(getattr(args, "task_head_target_count_dim", 0)),
        "value_loss_coef": float(args.value_loss_coef),
        "value_clip_ratio": float(args.value_clip_ratio),
        "tbptt_t": int(args.tbptt_t),
        "tbptt_b": int(args.tbptt_b),
        "tbptt_optimizer_b": int(args.tbptt_optimizer_b),
        "tbptt_loss_normalization": str(args.tbptt_loss_normalization),
        "rollout_vpt_actor_count": int(args.rollout_vpt_actor_count),
        "rollout_vpt_actor_devices": str(args.rollout_vpt_actor_devices),
        "rollout_vpt_actor_batch_size": int(args.rollout_vpt_actor_batch_size),
        "phase_signal_request_interval": int(args.phase_signal_request_interval),
        "sample_budget": {
            "attempt_environment_steps": int(attempt_steps),
            "training_environment_steps_before": int(args.training_environment_steps_before),
            "max_training_environment_steps": int(args.max_training_environment_steps),
        },
        "stop_config": {
            "block_epochs": int(args.phase_switch_block_size),
            "max_blocks": 1,
            "plateau_patience": args.plateau_patience,
            "block_aggregation": "mean",
        },
        "history": list(history),
    }
    if getattr(args, "study_initialization", None):
        manifest["study_initialization"] = dict(args.study_initialization)
    if multitask_rows:
        manifest["multitask"] = {
            "manifest": str(args.multitask_manifest),
            "task_count": len(multitask_rows),
            "task_ids": [str(row["task_id"]) for row in multitask_rows],
            "latest_metrics": dict(history[-1].get("multitask") or {}) if history else {},
            "template_revision_hook": "revise_multitask_templates",
            "templates": dict(getattr(args, "multitask_templates", {}) or {}),
            "codex_call_count": int(getattr(args, "multitask_codex_call_count", 0)),
            "codex_history": list(getattr(args, "multitask_codex_history", []) or []),
            "shared_spec_candidate": bool(getattr(args, "shared_spec_candidate", False)),
            "spec_recovery": getattr(args, "spec_recovery", None),
            "recovery_history": list(getattr(args, "recovery_history", [])),
            "baseline_after_update": int(getattr(args, "baseline_after_update", 0)),
            "head_count": int(args.task_head_count),
            "failed_rollout_steps": int(getattr(args, "failed_rollout_steps", 0)),
            "consumed_root_episodes": int(getattr(args, "consumed_root_episodes", 0)),
            "diagnostics": list(getattr(args, "shared_diagnostics", [])),
        }
    _write_json(Path(args.output), manifest)


def train_fresh_speed(
    args: Any,
    rollout_stack: Any,
    shared_rollout_runtime: Optional[Any] = None,
) -> int:
    from . import tracking

    from .vpt_actor_rl import (
        _build_policy_optimizers,
        _epoch_training_args,
        _init_pretrained_kl_policy,
        _init_train_vpt_policy,
        _prepare_optimizer_hparams_after_resume,
        _read_json,
        _reserve_cuda_memory,
        _resolve_resume_args,
        _save_train_checkpoint,
        _train_device,
        _write_json,
        load_optimizer_checkpoint,
        save_optimizer_checkpoint,
    )

    curriculum = dict(json.loads(Path(args.curriculum_spec).read_text(encoding="utf-8")))
    if not dict(curriculum.get("benchmark") or {}).get("fresh_stream_speed_mode"):
        raise ValueError("fresh-stream trainer requires benchmark.fresh_stream_speed_mode=true")
    read_policy_init_checkpoint_map(args.policy_init_checkpoint_map, curriculum)
    _resolve_resume_args(args)
    resume_manifest = (
        _read_json(Path(args.resume_manifest_path))
        if str(args.resume_manifest_path)
        else {}
    )
    shared_spec = bool(dict(curriculum.get("benchmark") or {}).get("shared_task_spec"))
    if shared_spec and resume_manifest:
        curriculum = dict(resume_manifest["curriculum_spec"])
    benchmark = dict(curriculum.get("benchmark") or {})
    adaptive_sheep = bool(benchmark.get("adaptive_codex_evidence"))
    wood_study = benchmark.get("study_name") == "wood_binary_ppo"
    diagnostic_updates = set(benchmark.get("diagnostic_updates", [5, 10, 20]))
    comparison_steps: list[int] = []
    if benchmark.get("comparison_manifest"):
        fixed_manifest = _read_json(Path(benchmark["comparison_manifest"]))
        comparison_steps = sorted({
            int(item["training_environment_steps"])
            for item in fixed_manifest["multitask"]["diagnostics"]
            if int(item["global_epoch"]) in diagnostic_updates
        })
    multitask_rows = (
        load_multitask_manifest(args.multitask_manifest)
        if str(args.multitask_manifest)
        else ()
    )
    if benchmark.get("training_groups"):
        multitask_rows = tuple(row for row in multitask_rows if row["group"] in benchmark["training_groups"])
    if benchmark.get("training_tasks"):
        multitask_rows = tuple(row for row in multitask_rows if row["task_id"] in benchmark["training_tasks"])
    args.multitask_rows = multitask_rows
    args.task_head_count = (
        int(curriculum["head_count"])
        if shared_spec or adaptive_sheep else len(multitask_rows)
    )
    plan = dynamic_task_plan(curriculum)
    args.task_name = plan.task_name
    args.task_phases = list(plan.phases)
    args.task_plan = plan.to_dict()
    args.curriculum_spec_data = curriculum
    args.phase_runtime_config = curriculum_runtime_config(curriculum)
    args.independent_phase_heads = False

    tree = build_tree_index(curriculum)
    rl_phases = [
        phase
        for phase in plan.phases
        if tree.node(tree.leaf_node_by_phase[phase])["executor"].get("type") == "rl"
    ]
    requested_phase = str(args.resume_phase or args.start_phase or "")
    target_phase = "multitask" if multitask_rows else (requested_phase or rl_phases[0])
    if not multitask_rows:
        if target_phase not in rl_phases:
            raise ValueError(f"fresh-stream PPO target must be an RL leaf: {target_phase!r}")
        training_timeout = min(
            int(args.phase_runtime_config[target_phase]["timeout_steps"]),
            int(args.fresh_speed_phase_timeout_cap),
        )
        args.phase_runtime_config[target_phase]["timeout_steps"] = training_timeout

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_checkpoint = output_dir / "latest.pt"
    optimizer_checkpoint = output_dir / "optimizer_latest.pt"
    device = _train_device(args)
    logger = tracking.init(args, {**vars(args), "curriculum_spec": curriculum})
    rollout_stack.callback(logger.finish)
    if wood_study:
        import numpy as np
        import torch

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
    policy = _init_train_vpt_policy(args, device)
    visual_checkpoint_frames = int(getattr(args, "ppo_visual_checkpoint_frames", 0))
    if visual_checkpoint_frames:
        from ..model.policy_backend import checkpoint_steve_visual_encoder

        checkpoint_steve_visual_encoder(policy, visual_checkpoint_frames)
        print(json.dumps({"visual_checkpoint_frames": visual_checkpoint_frames,
                          "recurrent_backward_steps": int(args.tbptt_t)}), flush=True)
    if adaptive_sheep:
        from ..model.task_heads import task_head_bank

        bank = task_head_bank(policy)
        for _ in range(len(bank.heads), args.task_head_count):
            bank.clone_head(0)
    reference = (
        None
        if str(args.policy_train_scope) == "task_heads"
        else _init_pretrained_kl_policy(args, device)
    )
    if reference is not None and visual_checkpoint_frames:
        checkpoint_steve_visual_encoder(reference, visual_checkpoint_frames)
    optimizers = _build_policy_optimizers(policy, args)
    if bool(args.resume_checkpoint_from_dir):
        optimizer_resume = load_optimizer_checkpoint(args.checkpoint, optimizers, device=device)
    else:
        optimizer_resume = {
            "optimizer_resumed": False,
            "optimizer_resume_reason": "fresh_base_or_weights_only_initialization",
        }
    optimizer_resume.update(
        _prepare_optimizer_hparams_after_resume(optimizers, args, optimizer_resume)
    )

    resume_manifest = (
        _read_json(Path(args.resume_manifest_path))
        if str(args.resume_manifest_path)
        else {}
    )
    history: List[Dict[str, Any]] = list(resume_manifest.get("history") or [])
    resume_multitask = dict(resume_manifest.get("multitask") or {})
    if multitask_rows:
        from ..benchmarks.jarvis1.plans import initial_skill_templates

        templates: Dict[str, Any] = {}
        if not shared_spec:
            from ..benchmarks.jarvis1.plans import public_plan
            for task in multitask_rows:
                templates.update(initial_skill_templates(list(task.get("plan_template") or public_plan(str(task["target_item"])))))
        templates.update(dict(resume_multitask.get("templates") or {}))
        args.multitask_templates = templates
        args.multitask_codex_call_count = int(
            resume_multitask.get("codex_call_count", 0)
        )
        args.multitask_codex_history = list(
            resume_multitask.get("codex_history") or []
        )
        args.shared_spec_candidate = bool(resume_multitask.get("shared_spec_candidate", False))
        args.spec_recovery = resume_multitask.get("spec_recovery")
        args.recovery_history = list(resume_multitask.get("recovery_history") or [])
        args.baseline_after_update = int(resume_multitask.get("baseline_after_update", 0))
        args.failed_rollout_steps = int(resume_multitask.get("failed_rollout_steps", 0))
        args.consumed_root_episodes = int(resume_multitask.get("consumed_root_episodes", sum(int(row["num_episodes"]) for row in history)))
        args.shared_diagnostics = list(resume_multitask.get("diagnostics") or [])
    global_epoch = max((int(row.get("global_epoch", 0)) for row in history), default=0)
    phase_epoch = sum(1 for row in history if str(row.get("phase") or "") == target_phase)
    base_checkpoint = str(resume_manifest.get("base_checkpoint") or latest_checkpoint)

    _save_train_checkpoint(
        latest_checkpoint,
        args,
        {
            "stage": "fresh_speed_start",
            "source_checkpoint": str(args.checkpoint or ""),
            "target_phase": target_phase,
            "optimizer_resume": optimizer_resume,
            "timestamp": time.time(),
        },
        policy,
    )
    save_optimizer_checkpoint(
        optimizer_checkpoint,
        optimizers,
        {"stage": "fresh_speed_start", "model_checkpoint": str(latest_checkpoint), "timestamp": time.time()},
    )
    original_checkpoint = output_dir / "model_checkpoints" / "update_000000.pt"
    if wood_study:
        args.study_initialization = dict(resume_manifest.get("study_initialization") or {
            "initial_policy_checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint and not args.resume_checkpoint_from_dir else str(original_checkpoint.resolve()),
            "initial_spec_path": str(Path(args.curriculum_spec).resolve()),
        })
    if wood_study and not history:
        _save_train_checkpoint(original_checkpoint, args, {"stage": "study_initial_policy", "global_epoch": 0}, policy)
        save_optimizer_checkpoint(original_checkpoint.with_name("optimizer_update_000000.pt"), optimizers, {"global_epoch": 0})

    checkpoint_map = output_dir / "shared_policy_map.json"
    _write_json(
        checkpoint_map,
        {
            "mode": "phase_policy_bundle",
            "task_name": str(args.task_name),
            "phase_order": list(rl_phases),
            "checkpoints": {phase: str(latest_checkpoint) for phase in rl_phases},
        },
    )
    args.checkpoint_map = str(checkpoint_map)

    def activate_spec(updated: Mapping[str, Any]) -> None:
        nonlocal curriculum, plan, rl_phases
        curriculum = copy.deepcopy(dict(updated))
        plan = dynamic_task_plan(curriculum)
        index = build_tree_index(curriculum)
        rl_phases = [name for name in plan.phases if index.node(index.leaf_node_by_phase[name])["executor"]["type"] == "rl"]
        args.task_phases = list(plan.phases)
        args.task_plan = plan.to_dict()
        args.curriculum_spec_data = curriculum
        args.phase_runtime_config = curriculum_runtime_config(curriculum)
        args.task_head_count = int(curriculum["head_count"])
        _write_json(output_dir / "current_spec.json", curriculum)
        _write_json(checkpoint_map, {
            "mode": "phase_policy_bundle", "task_name": args.task_name,
            "phase_order": rl_phases,
            "checkpoints": {phase: str(latest_checkpoint) for phase in rl_phases},
        })

    def save_current(stage: str) -> None:
        metadata = {"stage": stage, "global_epoch": global_epoch, "timestamp": time.time()}
        _save_train_checkpoint(latest_checkpoint, args, metadata, policy)
        save_optimizer_checkpoint(optimizer_checkpoint, optimizers, metadata)

    def restore_spec(reason: Mapping[str, Any]) -> None:
        nonlocal optimizers, phase_epoch
        import torch
        from ..model.vpt_actor import load_vpt_state_from_checkpoint, set_vpt_train_scope

        point = args.spec_recovery
        activate_spec(point["spec"])
        # Rebuild only optimizer parameter references after the head bank changes.
        optimizers.clear()
        load_vpt_state_from_checkpoint(policy, point["model_checkpoint"], device=device)
        set_vpt_train_scope(policy, args.policy_train_scope, include_value_head=True)
        optimizers.update(_build_policy_optimizers(policy, args))
        saved = torch.load(point["optimizer_checkpoint"], map_location="cpu")
        for key, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizer_state_dicts"][key])
        phase_epoch = int(point["training_state"]["phase_epoch"])
        args.shared_spec_candidate = False
        args.baseline_after_update = global_epoch
        args.recovery_history.append({"global_epoch": global_epoch, "restored_update": point["global_epoch"], **dict(reason)})
        save_current("spec_rollback")
        # Actors detect the new latest.pt and clear all memory; next collection
        # always starts fresh root episodes. Consumed counters stay untouched.

    def revise_shared_spec() -> None:
        from .multitask_codex import revise_shared_spec_once
        from .spec_recovery import save_recovery_point
        from .vpt_actor_rl import clone_policy_head

        archive = output_dir / "model_checkpoints" / f"update_{global_epoch:06d}.pt"
        archive_optimizer = archive.with_name(f"optimizer_update_{global_epoch:06d}.pt")
        if not archive.is_file():
            _save_train_checkpoint(archive, args, {"stage": "before_spec_revision", "global_epoch": global_epoch}, policy)
            save_optimizer_checkpoint(archive_optimizer, optimizers, {"global_epoch": global_epoch})
        args.spec_recovery = save_recovery_point(
            output_dir, spec=curriculum,
            parameter_bindings=curriculum.get("parameter_bindings", {}),
            head_config={"count": args.task_head_count, "rank": args.task_head_rank},
            model_checkpoint=archive, optimizer_checkpoint=archive_optimizer,
            training_state={"phase_epoch": phase_epoch},
            history=[row for row in history if int(row["global_epoch"]) > args.baseline_after_update],
            global_epoch=global_epoch,
        )
        args.multitask_codex_call_count += 1
        event = {"call": args.multitask_codex_call_count, "global_epoch": global_epoch, "decision": {"action": "running"}}
        args.multitask_codex_history.append(event)
        _write_json(output_dir / "codex" / f"call_{args.multitask_codex_call_count:02d}.json", event)
        _write_manifest(args, curriculum, history, latest_checkpoint, optimizer_checkpoint,
            base_checkpoint=base_checkpoint, budget_exhausted=False, training_complete=False)
        mutated = False
        try:
            revised, decision = revise_shared_spec_once(
                curriculum, aggregate_multitask_updates(history[-20:]),
                repo_root=args.repo_root, output_dir=output_dir / "codex",
                model=args.multitask_codex_model,
                reasoning_effort=args.multitask_codex_reasoning_effort,
                proxy=args.multitask_codex_proxy,
                timeout_seconds=int(args.multitask_codex_timeout_seconds),
                session_dir=output_dir / "codex_session",
            )
            if revised != curriculum:
                mutated = True
                for head in decision.get("new_heads", []):
                    new_index = clone_policy_head(policy, optimizers["policy"], int(head["parent_head_id"]))
                    if new_index != int(head["head_id"]):
                        raise ValueError("new head index does not match the revised spec")
                activate_spec(revised)
                args.shared_spec_candidate = True
                save_current("spec_revision")
        except Exception as error:
            decision = {"action": "error", "error": f"{type(error).__name__}: {error}"}
            # Invalid proposals never change the running spec/model.
            if mutated:
                restore_spec(decision)
        event["decision"] = decision
        _write_json(output_dir / "codex" / f"call_{args.multitask_codex_call_count:02d}.json", event)
        print(json.dumps({"shared_spec_revision": event}, sort_keys=True), flush=True)

    if shared_spec:
        activate_spec(curriculum)
        if not wood_study and not history and args.multitask_codex_call_count == 0 and args.multitask_codex_enabled:
            revise_shared_spec()
    args.rollout_vpt_actor_checkpoints = []
    args.rollout_vpt_actor_checkpoint_map = {}
    args.request_voxels = not bool(args.no_request_voxels)
    args.deterministic = bool(args.deterministic_rollout)
    args.phase_switch_source = "environment"
    args.phase_value_threshold = 0.75
    args.phase_value_consecutive_steps = 3
    args.phase_value_min_steps = 3
    args.diagnostic_phase = ""
    args.start_checkpoint_pool = ""
    args.base_vpt_only = False
    args.policy_label = "steve1_shared_fresh_speed_ppo"
    args.save_episode_artifacts = False
    args.save_phase_checkpoints = False
    args.save_video = False
    args.video_frame_interval = int(args.demo_video_frame_interval)
    args.video_fps = float(args.demo_video_fps)
    args.video_max_frames = 0
    args.collect_trajectory_phase = "*" if multitask_rows or adaptive_sheep else target_phase

    _write_manifest(
        args,
        curriculum,
        history,
        latest_checkpoint,
        optimizer_checkpoint,
        base_checkpoint=base_checkpoint,
        budget_exhausted=False,
        training_complete=False,
    )

    cuda_memory_reservation = _reserve_cuda_memory(args)
    if shared_rollout_runtime is not None:
        shared_rollout_runtime.prepare_args(args)
        executor = shared_rollout_runtime.get_executor(args, int(args.num_workers))
    else:
        executor = rollout_stack.enter_context(rollout_executor(args, int(args.num_workers)))

    minimum_episodes = max(32, int(args.minimum_episodes_per_update))
    completed_round_updates = sum(
        1
        for row in history
        if int(row.get("self_evolution_round", -1))
        == int(args.self_evolution_round)
    )
    updates = max(
        0,
        int(args.phase_switch_block_size) - completed_round_updates,
    )
    budget_exhausted = False
    attempt_steps = sum(
        int(row.get("environment_steps", 0))
        for row in history
        if int(row.get("self_evolution_round", -1)) == int(args.self_evolution_round)
    )
    attempt_steps += int(getattr(args, "failed_rollout_steps", 0))
    episodes_per_wave = int(args.num_seeds) * int(args.group_size)
    if multitask_rows and (episodes_per_wave != 32 or int(args.num_workers) != 32):
        raise ValueError("JARVIS-1 multitask speed mode runs exactly 32 persistent environments")
    if not multitask_rows and (episodes_per_wave < 16 or int(args.num_workers) < 16):
        raise ValueError("MineStudio speed mode requires at least 16 parallel fresh-root environments")

    def study_diagnostic(update: int, *, comparison_budget_steps: int | None = None, trained_steps: int | None = None) -> None:
        from .shared_diagnostics import run_shared_diagnostic

        diagnostic_output = output_dir if comparison_budget_steps is None else output_dir / "matched_step_evaluation" / f"budget_{comparison_budget_steps:09d}"
        diagnostic_args = args
        if comparison_budget_steps is not None:
            diagnostic_args = copy.copy(args)
            matched_checkpoint = diagnostic_output / "policy_at_budget.pt"
            _save_train_checkpoint(matched_checkpoint, args, {"stage": "matched_step_policy", "global_epoch": update, "comparison_budget_steps": comparison_budget_steps}, policy)
            matched_map = diagnostic_output / "policy_map.json"
            _write_json(matched_map, {"mode": "phase_policy_bundle", "task_name": args.task_name,
                                     "phase_order": rl_phases, "checkpoints": {phase: str(matched_checkpoint) for phase in rl_phases}})
            diagnostic_args.checkpoint_map = str(matched_map)
        diagnostic = run_shared_diagnostic(
            diagnostic_args, plan, executor, shared_rollout_runtime, diagnostic_output,
            update, original_checkpoint, trained_only=True,
            episodes_per_task=int(benchmark.get("diagnostic_episodes_per_task", 2)),
        )
        diagnostic["training_environment_steps"] = int(args.training_environment_steps_before) + attempt_steps if trained_steps is None else int(trained_steps)
        if comparison_steps and update == 0 and comparison_budget_steps is None:
            diagnostic["comparison_budget_steps"] = 0
            diagnostic["model_checkpoint"] = str(original_checkpoint)
        if comparison_budget_steps is not None:
            diagnostic["comparison_budget_steps"] = int(comparison_budget_steps)
            diagnostic["model_checkpoint"] = str(matched_checkpoint)
            diagnostic["budget_semantics"] = "Last available policy at the requested environment-step budget; complete-episode batch boundary, no interpolation."
        diagnostic["observed_environment_steps"] = int(args.training_environment_steps_before) + attempt_steps
        args.shared_diagnostics.append(diagnostic)
        print(json.dumps({"shared_model_diagnostic": diagnostic}, sort_keys=True), flush=True)
        _write_manifest(args, curriculum, history, latest_checkpoint, optimizer_checkpoint,
            base_checkpoint=base_checkpoint, budget_exhausted=False, training_complete=False)

    if wood_study and not history and not args.shared_diagnostics and int(benchmark.get("diagnostic_episodes_per_task", 2)) > 0:
        study_diagnostic(0)

    for _ in range(updates):
        batch_results: List[Dict[str, Any]] = []
        wave = 0
        while len(batch_results) < minimum_episodes:
            remaining = int(args.max_training_environment_steps) - int(args.training_environment_steps_before) - attempt_steps
            if remaining <= 0:
                budget_exhausted = True
                break
            seeds = (
                [random.Random(314159 + args.consumed_root_episodes + lane).randint(1, 2_000_000_000)
                 for lane in range(episodes_per_wave)]
                if wood_study else random_seed_list(episodes_per_wave)
            )
            episode_offset = (global_epoch * 1000 + wave) * episodes_per_wave
            if multitask_rows:
                selected_rows = scheduled_task_rows(
                    multitask_rows,
                    episode_offset=args.consumed_root_episodes,
                    count=episodes_per_wave,
                )
                args.multitask_rows_by_episode = {
                    episode_offset + lane: row
                    for lane, row in enumerate(selected_rows)
                }
                args.consumed_root_episodes += episodes_per_wave
            try:
                results = _run_task(
                    args, plan, seeds,
                    output_dir / f"wave_{global_epoch + 1:04d}_{wave:02d}.json",
                    shared_rollout_runtime,
                    episode_indices=range(episode_offset, episode_offset + episodes_per_wave),
                    executor=executor,
                )
            except (SpecExecutionError, KeyError, ValueError, TypeError) as error:
                consumed = int(getattr(error, "steps", 0))
                attempt_steps += consumed
                args.failed_rollout_steps = int(getattr(args, "failed_rollout_steps", 0)) + consumed
                if not shared_spec or not args.shared_spec_candidate:
                    raise
                restore_spec({"status": "runtime_error", "error": f"{type(error).__name__}: {error}"})
                _write_manifest(args, curriculum, history, latest_checkpoint, optimizer_checkpoint,
                    base_checkpoint=base_checkpoint, budget_exhausted=False, training_complete=False)
                batch_results.clear()
                wave += 1
                continue
            wave += 1
            attempt_steps += sum(int(result["steps"]) for result in results)
            batch_results.extend(results)
        if len(batch_results) < minimum_episodes:
            break

        for comparison_budget in comparison_steps:
            trained_steps = int(history[-1]["cumulative_environment_steps"]) if history else 0
            if trained_steps <= comparison_budget < attempt_steps and not any(
                int(item.get("comparison_budget_steps", -1)) == comparison_budget for item in args.shared_diagnostics
            ):
                # These trajectories have not updated the policy yet. Thus this
                # is the policy available at S, even when the full wave ends >S.
                study_diagnostic(global_epoch, comparison_budget_steps=comparison_budget, trained_steps=trained_steps)

        all_results = batch_results[:minimum_episodes]
        update_results = (
            flatten_phase_trajectories(all_results)
            if multitask_rows or adaptive_sheep
            else all_results
        )
        head_transition_counts: Counter[str] = Counter()
        if multitask_rows or adaptive_sheep:
            for segment in update_results:
                head_transition_counts[str(segment["head_index"])] += len(segment["trajectory"]["reward"])
        phase_attempts = _phase_counts(all_results, "phase_attempts")
        phase_successes = _phase_counts(all_results, "phase_attempt_successes")
        root_successes = sum(1 for result in all_results if result["success"])
        environment_steps = sum(int(result["steps"]) for result in all_results)
        data, data_metrics = concat_ppo_trajectories(update_results, args)
        if data is None:
            raise ValueError(f"no trainable trajectory for fresh-root phase {target_phase!r}")

        global_epoch += 1
        phase_epoch += 1
        logger.log({
            "policy_update": global_epoch - 1,
            "episodes": len(all_results),
            "success_rate": root_successes / len(all_results),
            "mean_reward": sum(float(result.get("episode_score", 0.0)) for result in all_results) / len(all_results),
            "mean_steps": environment_steps / len(all_results),
            "cumulative_environment_steps": int(args.training_environment_steps_before) + attempt_steps,
        }, prefix="rollout", step=global_epoch)
        train_args, schedule_metrics = _epoch_training_args(args, global_epoch)
        train_metrics = train_ppo_policy(
            policy,
            target_phase,
            data,
            train_args,
            device,
            optimizers["policy"],
            reference_policy=reference,
        )
        _save_train_checkpoint(
            latest_checkpoint,
            args,
            {
                "stage": "fresh_speed_update",
                "target_phase": target_phase,
                "epoch": phase_epoch,
                "global_epoch": global_epoch,
                "timestamp": time.time(),
            },
            policy,
        )
        save_optimizer_checkpoint(
            optimizer_checkpoint,
            optimizers,
            {
                "stage": "fresh_speed_update",
                "model_checkpoint": str(latest_checkpoint),
                "global_epoch": global_epoch,
                "timestamp": time.time(),
            },
        )
        checkpoint_interval = int(args.model_checkpoint_interval_updates)
        fixed_checkpoint = ""
        if global_epoch % checkpoint_interval == 0:
            checkpoint_dir = output_dir / "model_checkpoints"
            fixed_model = checkpoint_dir / f"update_{global_epoch:06d}.pt"
            fixed_optimizer = checkpoint_dir / f"optimizer_update_{global_epoch:06d}.pt"
            _save_train_checkpoint(
                fixed_model,
                args,
                {
                    "stage": "fresh_speed_fixed_checkpoint",
                    "target_phase": target_phase,
                    "global_epoch": global_epoch,
                    "timestamp": time.time(),
                },
                policy,
            )
            save_optimizer_checkpoint(
                fixed_optimizer,
                optimizers,
                {
                    "stage": "fresh_speed_fixed_checkpoint",
                    "model_checkpoint": str(fixed_model),
                    "global_epoch": global_epoch,
                    "timestamp": time.time(),
                },
            )
            fixed_checkpoint = str(fixed_model)
        target_attempts = int(phase_attempts.get(target_phase, 0))
        target_successes = int(phase_successes.get(target_phase, 0))
        row = {
            "phase": target_phase,
            "epoch": int(phase_epoch),
            "global_epoch": int(global_epoch),
            "curriculum_id": str(curriculum["curriculum_id"]),
            "self_evolution_round": int(args.self_evolution_round),
            "num_episodes": len(all_results),
            "target_phase_episode_attempts": target_attempts,
            "target_phase_episode_successes": target_successes,
            "target_phase_success_rate": target_successes / max(1, target_attempts),
            "target_phase_attempts": target_attempts,
            "target_phase_successes": target_successes,
            "target_phase_attempt_success_rate": target_successes / max(1, target_attempts),
            "full_success_count": int(root_successes),
            "full_success_rate": root_successes / max(1, len(all_results)),
            "mean_episode_score": sum(float(result.get("episode_score", 0.0)) for result in all_results) / len(all_results),
            "nonzero_reward_episodes": sum(float(result.get("episode_score", 0.0)) != 0.0 for result in all_results),
            "environment_steps": int(environment_steps),
            "cumulative_environment_steps": int(args.training_environment_steps_before) + int(attempt_steps),
            "phase_attempts": dict(phase_attempts),
            "phase_successes": dict(phase_successes),
            "head_transition_counts": dict(head_transition_counts),
            "phase_success_rates": {
                phase: int(phase_successes.get(phase, 0)) / max(1, int(attempts))
                for phase, attempts in phase_attempts.items()
            },
            "fresh_root_evaluation": {
                "episode_attempts": len(all_results),
                "episode_successes": int(root_successes),
                "success_rate": root_successes / max(1, len(all_results)),
                "phase_attempts": dict(phase_attempts),
                "phase_successes": dict(phase_successes),
            },
            "benchmark": summarize_benchmark_results(all_results),
            "multitask": multitask_metrics(all_results) if multitask_rows else {},
            "fixed_model_checkpoint": fixed_checkpoint or None,
            **data_metrics,
            **schedule_metrics,
            **train_metrics,
        }
        history.append(row)
        logger.log(row, prefix="train", step=global_epoch)
        print(json.dumps({"fresh_speed_update": row}, sort_keys=True), flush=True)
        # Diagnostics and Codex can take much longer than the update itself.
        # Persist the history paired with latest.pt before entering either.
        _write_manifest(args, curriculum, history, latest_checkpoint, optimizer_checkpoint,
            base_checkpoint=base_checkpoint, budget_exhausted=False, training_complete=False)
        if global_epoch in benchmark.get("fresh_evaluation_updates", []):
            evaluation_args = copy.copy(args)
            evaluation_args.collect_trajectory_phase = ""
            evaluation_args.policy_train_scope = ""
            evaluation_args.policy_label = f"sheep_u{global_epoch:03d}"
            evaluation_seeds = _read_json(Path(benchmark["fresh_evaluation_seed_list"]))["seeds"]
            evaluation_path = output_dir.parent / f"eval_u{global_epoch:03d}" / "summary.json"
            evaluation_rows = _run_task(
                evaluation_args, plan, evaluation_seeds, evaluation_path,
                shared_rollout_runtime, executor=executor,
            )
            evaluation_metrics = {
                "success_rate": sum(item["success"] for item in evaluation_rows) / len(evaluation_rows),
                "successes": sum(item["success"] for item in evaluation_rows),
                "episodes": len(evaluation_rows),
                "mean_steps": sum(item["steps"] for item in evaluation_rows) / len(evaluation_rows),
            }
            row["fixed_evaluation"] = evaluation_metrics
            logger.log(evaluation_metrics, prefix="eval", step=global_epoch)
            print(json.dumps({"evaluation_update": global_epoch, **evaluation_metrics}), flush=True)
            _write_manifest(args, curriculum, history, latest_checkpoint, optimizer_checkpoint,
                base_checkpoint=base_checkpoint, budget_exhausted=False, training_complete=False)
        if wood_study and attempt_steps in comparison_steps and not any(
            int(item.get("comparison_budget_steps", -1)) == attempt_steps for item in args.shared_diagnostics
        ):
            study_diagnostic(global_epoch, comparison_budget_steps=attempt_steps, trained_steps=attempt_steps)
        if wood_study and not comparison_steps and global_epoch in diagnostic_updates and not any(
            int(item["global_epoch"]) == global_epoch for item in args.shared_diagnostics
        ):
            study_diagnostic(global_epoch)
        if shared_spec and not wood_study and global_epoch in {20, 60} and not any(
            int(item["global_epoch"]) == global_epoch for item in args.shared_diagnostics
        ):
            from ..model.task_heads import attach_task_heads, task_head_bank
            from .shared_diagnostics import run_shared_diagnostic

            # The KL reference is the unchanged original STEVE policy. Give it
            # zero residual heads for every current route, never trained heads.
            original = reference
            if original is None:
                original = _init_train_vpt_policy(args, device, checkpoint_path=None)
            bank = task_head_bank(original)
            if bank is None or len(bank.heads) != args.task_head_count:
                attach_task_heads(original, num_tasks=args.task_head_count, rank=args.task_head_rank)
            original.requires_grad_(False)
            original.eval()
            baseline_model = output_dir / "diagnostics" / "original_policy.pt"
            _save_train_checkpoint(baseline_model, args, {"stage": "original_policy_diagnostic"}, original)
            diagnostic = run_shared_diagnostic(
                args, plan, executor, shared_rollout_runtime, output_dir,
                global_epoch, baseline_model,
            )
            args.shared_diagnostics.append(diagnostic)
            print(json.dumps({"shared_model_diagnostic": diagnostic}, sort_keys=True), flush=True)
        if shared_spec and args.shared_spec_candidate:
            from .spec_recovery import evaluate_spec_candidate

            decision = evaluate_spec_candidate(args.spec_recovery, history, multitask_rows)
            if decision["status"] != "observing":
                if decision["rollback"]:
                    restore_spec(decision)
                else:
                    args.shared_spec_candidate = False
                    args.recovery_history.append({"global_epoch": global_epoch, **decision})
                print(json.dumps({"spec_candidate_result": decision}, sort_keys=True), flush=True)
        if comparison_steps:
            revision_due = args.multitask_codex_call_count < len(comparison_steps) - 1 and attempt_steps >= comparison_steps[args.multitask_codex_call_count]
        elif wood_study:
            revision_due = global_epoch in benchmark.get("codex_revision_updates", [5, 10])
        else:
            revision_due = bool(fixed_checkpoint) and global_epoch - getattr(args, "baseline_after_update", 0) >= 16
        if (
            shared_spec and revision_due and args.multitask_codex_enabled
            and not args.shared_spec_candidate
            and args.multitask_codex_call_count < args.multitask_codex_max_calls
            and global_epoch not in {int(item["global_epoch"]) for item in args.multitask_codex_history}
        ):
            revise_shared_spec()
        if (
            multitask_rows
            and not shared_spec
            and fixed_checkpoint
            and bool(args.multitask_codex_enabled)
            and int(args.multitask_codex_call_count) < int(args.multitask_codex_max_calls)
            and int(global_epoch) not in {
                int(item["global_epoch"])
                for item in args.multitask_codex_history
            }
        ):
            from .multitask_codex import revise_templates_once

            args.multitask_codex_call_count += 1
            block_metrics = aggregate_multitask_updates(
                history[-int(args.model_checkpoint_interval_updates) :]
            )
            try:
                revised_templates, decision = revise_templates_once(
                    args.multitask_templates,
                    block_metrics,
                    repo_root=args.repo_root,
                    output_dir=output_dir / "codex",
                    model=args.multitask_codex_model,
                    reasoning_effort=args.multitask_codex_reasoning_effort,
                    proxy=args.multitask_codex_proxy,
                    timeout_seconds=int(args.multitask_codex_timeout_seconds),
                    session_dir=output_dir / "codex_session",
                )
                args.multitask_templates = revised_templates
            except Exception as error:
                decision = {
                    "action": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            args.multitask_codex_history.append(
                {
                    "call": int(args.multitask_codex_call_count),
                    "global_epoch": int(global_epoch),
                    "decision": decision,
                }
            )
            _write_json(
                output_dir
                / "codex"
                / f"call_{int(args.multitask_codex_call_count):02d}.json",
                args.multitask_codex_history[-1],
            )
        _write_manifest(
            args,
            curriculum,
            history,
            latest_checkpoint,
            optimizer_checkpoint,
            base_checkpoint=base_checkpoint,
            budget_exhausted=False,
            training_complete=False,
        )

    if wood_study and not args.multitask_codex_enabled and global_epoch >= 20 and benchmark.get("initial_group_screen", True):
        from .shared_diagnostics import run_initial_group_screen

        screen_path = output_dir / "initial_group_screen" / "summary.json"
        if not screen_path.is_file():
            screen = run_initial_group_screen(args, executor, shared_rollout_runtime, output_dir, original_checkpoint)
            print(json.dumps({"initial_group_screen": screen}, sort_keys=True), flush=True)

    _write_manifest(
        args,
        curriculum,
        history,
        latest_checkpoint,
        optimizer_checkpoint,
        base_checkpoint=base_checkpoint,
        budget_exhausted=budget_exhausted,
        training_complete=True,
    )
    return 0
