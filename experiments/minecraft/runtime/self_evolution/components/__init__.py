"""Assemble the MineStudio components bundled with the October experiments."""

from __future__ import annotations

from dataclasses import dataclass

from ..config.models import PipelineConfig
from .environments.base import EnvironmentAdapter
from .rl.base import RLComponents
from .rl.subprocess import SubprocessRolloutWorker, SubprocessTrainer
from .spec_modes import configure_spec_modes
from .tasks.base import TaskAdapter
from .tasks.dynamic_phase import DynamicPhaseTask


@dataclass(frozen=True)
class PipelineComponents:
    rl: RLComponents
    environment: EnvironmentAdapter
    task: TaskAdapter


def build_components(config: PipelineConfig) -> PipelineComponents:
    """Assemble the configured backends after YAML loading."""

    configure_spec_modes(config.spec_modes)
    environment = config.environment
    trainer = SubprocessTrainer(
        config.rl.trainer,
        config.rl.algorithm,
        config.rl.rollout_worker,
        environment,
    )
    rollout_worker = SubprocessRolloutWorker(config.rl.rollout_worker, config.validation, environment)
    return PipelineComponents(
        rl=RLComponents(trainer, rollout_worker),
        environment=environment,
        task=DynamicPhaseTask(config.task),
    )
