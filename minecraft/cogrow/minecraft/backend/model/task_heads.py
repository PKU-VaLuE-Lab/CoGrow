"""Compatibility imports for the shared STEVE-1 task heads."""
from cogrow_core.algorithms.ppo.vpt_heads import (
    TaskHeadBank, TaskResidualHead, attach_task_heads, task_head_bank,
)

__all__ = ["TaskHeadBank", "TaskResidualHead", "attach_task_heads", "task_head_bank"]
