"""Task component contract."""

from __future__ import annotations

from typing import Any, Mapping, Protocol

from ...config.models import RootEvaluationConfig


class TaskAdapter(Protocol):
    name: str
    train_task_name: str

    def validate_spec(self, spec: Mapping[str, Any]) -> None:
        """Reject task-specific DSL that the runtime cannot execute."""

    def root_evaluation(self, spec: Mapping[str, Any]) -> RootEvaluationConfig:
        """Choose the fresh-root evaluation protocol for this task."""
