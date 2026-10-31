"""Environment component contract."""

from typing import Protocol


class EnvironmentAdapter(Protocol):
    def command_arguments(self) -> tuple[str, ...]:
        """Return environment arguments for trainer and rollout processes."""
