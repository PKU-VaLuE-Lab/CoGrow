"""Environment component contract."""

from __future__ import annotations

from typing import Protocol


class EnvironmentAdapter(Protocol):
    def command_arguments(self) -> tuple[str, ...]:
        """Return environment arguments for trainer and rollout processes."""
