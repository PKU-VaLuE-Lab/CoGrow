"""Contracts and request objects for RL algorithm, trainer and rollout workers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, TYPE_CHECKING

from .runtime.command import CommandPlan
from ...config.models import PolicyConfig

if TYPE_CHECKING:
    from ...core.compiler import CompiledTask


@dataclass(frozen=True)
class TrackingRun:
    enabled: bool
    project: str
    run_name: str
    run_id: str
    receipt_path: str
    log_dir: str
    mode: str
    namespace: str
    api_key_env: str


@dataclass(frozen=True)
class TrainingRequest:
    repo_root: Path
    output_dir: Path
    curriculum_spec_path: Path
    policy: PolicyConfig
    phase_switch_block_size: int
    plateau_patience: int | float
    phase_validation_episodes_per_stratum: int
    self_evolution_round: int
    tracking: TrackingRun
    resume_dir: str = ""
    resume_phase: str = ""
    start_phase: str = ""
    checkpoint: str = ""
    phase_entry_pool_map: str = ""
    policy_init_checkpoint_map: str = ""
    require_round_planning: bool = False
    training_environment_steps_before: int = 0
    max_training_environment_steps: int = 0


@dataclass(frozen=True)
class RootEvaluationRequest:
    repo_root: Path
    output_dir: Path
    policy_label: str
    curriculum_spec_path: Path
    policy: PolicyConfig
    num_episodes: int
    self_evolution_round: int
    tracking: TrackingRun
    checkpoint_map_path: str = ""
    seed_list_path: str = ""
    base_policy_only: bool = False
    save_phase_checkpoints: bool = False
    start_tree_node: str = ""
    start_checkpoint_pool_path: str = ""
    training_environment_steps: int = 0


@dataclass(frozen=True)
class DiagnosticRequest:
    repo_root: Path
    output_dir: Path
    checkpoint_map_path: Path
    policy_label: str
    curriculum_spec_path: Path
    diagnostic_phase: str
    diagnostic_starts_fresh: bool
    num_episodes: int
    policy: PolicyConfig
    seed_list_path: Path
    start_checkpoint_pool_path: Optional[Path] = None


class Trainer(Protocol):
    def build_command(
        self,
        compiled: "CompiledTask",
        request: TrainingRequest,
    ) -> CommandPlan:
        """Build one training invocation."""

    def build_generated_reward_validation(
        self,
        curriculum_spec_path: Path,
        error_output_path: Path,
        repo_root: Path,
    ) -> Optional[CommandPlan]:
        """Build backend validation when generated rewards are supported."""


class RolloutWorker(Protocol):
    worker_capacity: int

    def build_root_evaluation(
        self,
        compiled: "CompiledTask",
        request: RootEvaluationRequest,
    ) -> CommandPlan:
        """Build a fresh-start baseline or round-end root evaluation."""

    def build_diagnostic(
        self,
        compiled: "CompiledTask",
        request: DiagnosticRequest,
    ) -> CommandPlan:
        """Build a diagnostic rollout for one failed phase."""


@dataclass(frozen=True)
class RLComponents:
    trainer: Trainer
    rollout_worker: RolloutWorker
