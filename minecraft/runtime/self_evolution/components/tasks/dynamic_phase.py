"""Dynamic-phase task adapter used by the current Minecraft pipeline."""

from __future__ import annotations

from typing import Any, Mapping

from self_evolution.components.rl.backends.minestudio.tasks.dynamic_phase import DYNAMIC_PHASE_TASK

from ...config.models import RootEvaluationConfig, TaskConfig


class DynamicPhaseTask:
    name = "dynamic_phase"
    train_task_name = DYNAMIC_PHASE_TASK

    def __init__(self, config: TaskConfig) -> None:
        self.config = config

    def validate_spec(self, spec: Mapping[str, Any]) -> None:
        del spec

    def root_evaluation(self, spec: Mapping[str, Any]) -> RootEvaluationConfig:
        if "benchmark" not in spec:
            return self.config.unbenchmarked_root_evaluation
        return self.config.benchmark_profiles[str(spec["benchmark"]["suite"])]
