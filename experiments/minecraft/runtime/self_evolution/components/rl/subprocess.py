"""Subprocess trainer and rollout-worker implementations."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, TYPE_CHECKING

from ...config.models import AlgorithmConfig, PolicyConfig, RolloutWorkerConfig, TrainerConfig, ValidationConfig
from ..environments.base import EnvironmentAdapter
from .runtime.command import CommandPlan
from .base import (
    DiagnosticRequest,
    RootEvaluationRequest,
    TrackingRun,
    TrainingRequest,
)

if TYPE_CHECKING:
    from ...core.compiler import CompiledTask


def _require_file(path: str | Path) -> str:
    return str(Path(path).resolve())


def _policy_arguments(policy: PolicyConfig) -> List[str]:
    if policy.backend == "vpt":
        arguments = ["--policy-backend", "vpt"]
        if policy.vpt_model_path:
            arguments.extend(
                [
                    "--vpt-model-path",
                    _require_file(policy.vpt_model_path),
                    "--vpt-weights-path",
                    _require_file(policy.vpt_weights_path),
                ]
            )
        return arguments
    return [
        "--policy-backend",
        "steve1",
        "--steve1-model-path",
        policy.steve1_model_path,
    ]


def _tracking_arguments(tracking: TrackingRun) -> List[str]:
    return [
        "--swanlab",
        str(tracking.enabled).lower(),
        "--swanlab-project",
        tracking.project,
        "--swanlab-run-name",
        tracking.run_name,
        "--swanlab-run-id",
        tracking.run_id,
        "--swanlab-run-receipt",
        tracking.receipt_path,
        "--swanlab-log-dir",
        tracking.log_dir,
        "--swanlab-mode",
        tracking.mode,
        "--swanlab-namespace",
        tracking.namespace,
        "--swanlab-api-key-env",
        tracking.api_key_env,
    ]


class SubprocessTrainer:
    """Compose algorithm, rollout and environment components into training."""

    def __init__(
        self,
        config: TrainerConfig,
        algorithm: AlgorithmConfig,
        rollout_config: RolloutWorkerConfig,
        environment: EnvironmentAdapter,
    ) -> None:
        self.config = config
        self.algorithm = algorithm
        self.rollout_config = rollout_config
        self.environment = environment

    def build_command(
        self,
        compiled: "CompiledTask",
        request: TrainingRequest,
    ) -> CommandPlan:
        output_dir = request.output_dir
        argv = [
            "python",
            "-u",
            "-m",
            self.config.module,
            "--task-name",
            compiled.train_task_name,
            "--output-dir",
            str(output_dir),
            "--output",
            str(output_dir / "manifest.json"),
            *self.config.arguments.argv(),
            "--rl-algorithm",
            self.algorithm.name,
            *self.algorithm.arguments.argv(),
            *self.rollout_config.training_arguments.argv(),
            *self.environment.command_arguments(),
            "--phase-switch-block-size",
            str(request.phase_switch_block_size),
            "--plateau-patience",
            str(request.plateau_patience),
            "--self-evolution-round",
            str(request.self_evolution_round),
            "--require-round-planning",
            str(request.require_round_planning).lower(),
            "--training-environment-steps-before",
            str(request.training_environment_steps_before),
            "--max-training-environment-steps",
            str(request.max_training_environment_steps),
            "--demo-video-dir",
            str(output_dir / "demo_videos"),
            *_policy_arguments(request.policy),
            "--curriculum-spec",
            str(request.curriculum_spec_path),
        ]
        if request.resume_dir:
            argv.extend(["--resume-dir", request.resume_dir])
        if request.resume_phase:
            argv.extend(["--resume-phase", request.resume_phase])
        if request.start_phase:
            argv.extend(["--start-phase", request.start_phase])
        if request.checkpoint or request.resume_dir:
            argv.extend(["--checkpoint", request.checkpoint])
        if request.phase_entry_pool_map:
            argv.extend(
                [
                    "--phase-entry-pool-map",
                    _require_file(request.phase_entry_pool_map),
                ]
            )
        if request.policy_init_checkpoint_map:
            argv.extend(
                [
                    "--policy-init-checkpoint-map",
                    _require_file(request.policy_init_checkpoint_map),
                ]
            )
        argv.extend(_tracking_arguments(request.tracking))
        return CommandPlan(tuple(argv), str(request.repo_root))

    def build_generated_reward_validation(
        self,
        curriculum_spec_path: Path,
        error_output_path: Path,
        repo_root: Path,
    ) -> None:
        return None


class SubprocessRolloutWorker:
    """Build root and diagnostic evaluation processes."""

    def __init__(
        self,
        config: RolloutWorkerConfig,
        validation: ValidationConfig,
        environment: EnvironmentAdapter,
    ) -> None:
        self.config = config
        self.validation = validation
        self.environment = environment
        self.worker_capacity = config.worker_capacity

    def _shared_arguments(self, policy: PolicyConfig) -> Sequence[str]:
        return (
            *self.config.evaluation_arguments.argv(),
            *self.environment.command_arguments(),
            *_policy_arguments(policy),
        )

    def build_root_evaluation(
        self,
        compiled: "CompiledTask",
        request: RootEvaluationRequest,
    ) -> CommandPlan:
        spec_path = _require_file(request.curriculum_spec_path)
        argv = [
            "python",
            "-u",
            "-m",
            self.config.evaluation_module,
            "--task-name",
            compiled.train_task_name,
            "--policy-label",
            request.policy_label,
            "--output-dir",
            str(request.output_dir),
            "--output",
            str(request.output_dir / "summary.json"),
            "--num-workers",
            str(min(self.worker_capacity, request.num_episodes)),
            "--num-episodes",
            str(request.num_episodes),
            "--max-steps",
            str(compiled.max_episode_steps),
            "--self-evolution-round",
            str(request.self_evolution_round),
            *_tracking_arguments(request.tracking),
            *self._shared_arguments(request.policy),
            "--curriculum-spec",
            spec_path,
            "--resume-existing",
            str(self.validation.root_resume_existing).lower(),
            "--base-vpt-only",
            str(request.base_policy_only).lower(),
            "--save-phase-checkpoints",
            str(request.save_phase_checkpoints).lower(),
        ]
        if not request.base_policy_only:
            argv.extend(
                [
                    "--checkpoint-map",
                    _require_file(request.checkpoint_map_path),
                ]
            )
        argv.extend(
            [
                "--seed-list",
                _require_file(request.seed_list_path),
            ]
        )
        return CommandPlan(tuple(argv), str(request.repo_root))

    def build_diagnostic(
        self,
        compiled: "CompiledTask",
        request: DiagnosticRequest,
    ) -> CommandPlan:
        argv = [
            "python",
            "-u",
            "-m",
            self.config.evaluation_module,
            "--task-name",
            compiled.train_task_name,
            "--checkpoint-map",
            _require_file(request.checkpoint_map_path),
            "--policy-label",
            request.policy_label,
            "--output-dir",
            str(request.output_dir),
            "--output",
            str(request.output_dir / "summary.json"),
            "--num-workers",
            str(min(self.worker_capacity, request.num_episodes)),
            "--num-episodes",
            str(request.num_episodes),
            "--max-steps",
            str(compiled.max_episode_steps),
            *self._shared_arguments(request.policy),
            "--diagnostic-phase",
            request.diagnostic_phase,
            "--curriculum-spec",
            str(request.curriculum_spec_path),
            "--resume-existing",
            "true",
            "--base-vpt-only",
            "false",
            "--save-phase-checkpoints",
            "false",
            "--seed-list",
            _require_file(request.seed_list_path),
        ]
        if not request.diagnostic_starts_fresh:
            argv.extend(
                [
                    "--start-checkpoint-pool",
                    _require_file(request.start_checkpoint_pool_path),
                ]
            )
        return CommandPlan(tuple(argv), str(request.repo_root))
