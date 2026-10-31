"""Immutable configuration objects passed through the production pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Tuple


def freeze_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    """Copy a YAML mapping so downstream modules cannot mutate shared config."""

    return MappingProxyType(dict(values))


@dataclass(frozen=True)
class ArgumentGroup:
    """Command-line arguments from one YAML section."""

    values: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", freeze_mapping(self.values))

    def argv(self) -> Tuple[str, ...]:
        result: list[str] = []
        for option, value in self.values.items():
            result.append(option)
            if isinstance(value, (list, tuple)):
                result.extend(
                    str(item).lower() if isinstance(item, bool) else str(item)
                    for item in value
                )
            else:
                result.append(
                    str(value).lower() if isinstance(value, bool) else str(value)
                )
        return tuple(result)


@dataclass(frozen=True)
class AlgorithmConfig:
    name: str
    arguments: ArgumentGroup


@dataclass(frozen=True)
class TrainerConfig:
    name: str
    module: str
    arguments: ArgumentGroup


@dataclass(frozen=True)
class RolloutWorkerConfig:
    name: str
    evaluation_module: str
    worker_capacity: int
    training_arguments: ArgumentGroup
    evaluation_arguments: ArgumentGroup


@dataclass(frozen=True)
class RLConfig:
    algorithm: AlgorithmConfig
    trainer: TrainerConfig
    rollout_worker: RolloutWorkerConfig


@dataclass(frozen=True)
class EnvironmentConfig:
    name: str
    arguments: ArgumentGroup
    options: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", freeze_mapping(self.options))

    def command_arguments(self) -> Tuple[str, ...]:
        return self.arguments.argv()


@dataclass(frozen=True)
class RootEvaluationConfig:
    task_count: int
    min_task_success_rate: float


@dataclass(frozen=True)
class TaskConfig:
    name: str
    unbenchmarked_root_evaluation: RootEvaluationConfig
    benchmark_profiles: Mapping[str, RootEvaluationConfig]

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark_profiles", MappingProxyType(dict(self.benchmark_profiles)))


@dataclass(frozen=True)
class SpecModesConfig:
    implementations: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "implementations",
            MappingProxyType(dict(self.implementations)),
        )


@dataclass(frozen=True)
class ValidationConfig:
    phase_episodes_per_stratum: int
    diagnostic_episodes: int
    repeat_episodes: int
    root_episodes: int
    root_resume_existing: bool


@dataclass(frozen=True)
class SelfEvolutionConfig:
    max_rounds: int
    phase_switch_block_size: int
    plateau_patience: int | float = 2
    training_environment_step_budget: int = 0
    training_update_budget: int = 0


@dataclass(frozen=True)
class PolicyConfig:
    backend: str
    vpt_model_path: str = ""
    vpt_weights_path: str = ""
    steve1_model_path: str = ""

@dataclass(frozen=True)
class CodexConfig:
    model: str | None
    reasoning_effort: str
    foreign_proxy: str
    timeout_seconds: int
    allow_continue_training: bool
    allow_spec_revision: bool
    soft_training_step_budget: int

@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool
    project: str
    run_name: str
    run_id: str
    mode: str
    api_key_env: str

@dataclass(frozen=True)
class PipelineConfig:
    rl: RLConfig
    environment: EnvironmentConfig
    task: TaskConfig
    spec_modes: SpecModesConfig
    validation: ValidationConfig
    self_evolution: SelfEvolutionConfig
    policy: PolicyConfig
    codex: CodexConfig
    tracking: TrackingConfig


@dataclass(frozen=True)
class RunRequest:
    """Per-run paths and resume inputs; these are not reusable defaults."""

    repo_root: str
    state_dir: str
    spec_path: str
    initial_root_evaluation_dir: str = ""
    initial_training_resume_dir: str = ""
    initial_training_resume_phase: str = ""
    initial_planner_memory: str = ""
    initial_checkpoint: str = ""
    initial_policy_checkpoint_map: str = ""
    initial_training_environment_steps: int = 0
