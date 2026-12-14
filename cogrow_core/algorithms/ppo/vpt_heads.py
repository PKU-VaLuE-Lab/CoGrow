"""Reusable residual actor/value heads on a shared STEVE-1 backbone."""

from __future__ import annotations

import math
import copy
from typing import Dict, Mapping, Sequence

import torch


class TaskResidualHead(torch.nn.Module):
    def __init__(self, hidden_size: int, rank: int, button_actions: int, camera_actions: int,
                 target_count_dim: int = 0) -> None:
        super().__init__()
        self.down = torch.nn.Linear(hidden_size + target_count_dim, rank, bias=False)
        self.buttons_up = torch.nn.Linear(rank, button_actions, bias=False)
        self.camera_up = torch.nn.Linear(rank, camera_actions, bias=False)
        self.value = torch.nn.Linear(hidden_size + target_count_dim, 1)
        torch.nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(hidden_size))
        with torch.no_grad():
            self.down.weight[:, hidden_size:].zero_()
            self.value.weight[:, hidden_size:].zero_()
        torch.nn.init.zeros_(self.buttons_up.weight)
        torch.nn.init.zeros_(self.camera_up.weight)

    def residuals(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.down(latent)
        return self.buttons_up(hidden), self.camera_up(hidden)


class TaskHeadBank(torch.nn.Module):
    """A bank of rank-limited heads; task identity is independent of routing."""

    def __init__(
        self,
        num_tasks: int,
        hidden_size: int,
        rank: int = 16,
        button_actions: int = 864,
        camera_actions: int = 121,
        target_count_dim: int = 0,
    ) -> None:
        super().__init__()
        self.num_tasks = int(num_tasks)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.button_actions = int(button_actions)
        self.camera_actions = int(camera_actions)
        self.target_count_dim = int(target_count_dim)
        self.heads = torch.nn.ModuleList(
            TaskResidualHead(hidden_size, rank, button_actions, camera_actions, target_count_dim)
            for _ in range(num_tasks)
        )

    def initialize_values_from(self, value_head: torch.nn.Module) -> None:
        linear = value_head.linear
        with torch.no_grad():
            for head in self.heads:
                head.value.weight[:, : self.hidden_size].copy_(linear.weight)
                head.value.weight[:, self.hidden_size:].zero_()
                head.value.bias.copy_(linear.bias)

    def clone_head(self, parent_index: int) -> int:
        """Append an independently trainable copy without replacing old heads."""
        self.heads.append(copy.deepcopy(self.heads[int(parent_index)]))
        self.num_tasks = len(self.heads)
        return self.num_tasks - 1

    def _flat_tasks(self, latent: torch.Tensor, task_indices: torch.Tensor | Sequence[int]) -> torch.Tensor:
        tasks = torch.as_tensor(task_indices, dtype=torch.long, device=latent.device)
        if tasks.ndim == 1 and latent.ndim > 2:
            tasks = tasks[:, None].expand(latent.shape[:-1])
        return tasks.reshape(-1)

    def _conditioned_latent(
        self, latent: torch.Tensor, target_counts: torch.Tensor | Sequence[int] | None,
    ) -> torch.Tensor:
        if self.target_count_dim == 0:
            return latent
        counts = torch.as_tensor(target_counts, dtype=torch.long, device=latent.device)
        if counts.ndim == 1 and latent.ndim > 2:
            counts = counts[:, None]
        counts = counts.expand(latent.shape[:-1])
        # A quantity-conditioned head requires an explicit Wood target 1..4;
        # missing/zero quantities must not silently become an unconditioned head.
        count_features = torch.nn.functional.one_hot(
            counts - 1, num_classes=self.target_count_dim,
        ).to(dtype=latent.dtype)
        return torch.cat((latent, count_features), dim=-1)

    def action_logits(
        self,
        latent: torch.Tensor,
        base_logits: Mapping[str, torch.Tensor],
        task_indices: torch.Tensor | Sequence[int],
        target_counts: torch.Tensor | Sequence[int] | None = None,
    ) -> Dict[str, torch.Tensor]:
        conditioned = self._conditioned_latent(latent, target_counts)
        flat_latent = conditioned.reshape(-1, conditioned.shape[-1])
        flat_tasks = self._flat_tasks(latent, task_indices)
        buttons = base_logits["buttons"].reshape(-1, base_logits["buttons"].shape[-1]).clone()
        camera = base_logits["camera"].reshape(-1, base_logits["camera"].shape[-1]).clone()
        for task_index in torch.unique(flat_tasks).tolist():
            rows = torch.nonzero(flat_tasks == task_index, as_tuple=False).reshape(-1)
            button_delta, camera_delta = self.heads[task_index].residuals(flat_latent.index_select(0, rows))
            task_buttons = buttons.index_select(0, rows)
            task_buttons[:, : self.button_actions] = (
                task_buttons[:, : self.button_actions] + button_delta
            )
            buttons = buttons.index_copy(0, rows, task_buttons)
            camera = camera.index_copy(
                0,
                rows,
                camera.index_select(0, rows) + camera_delta,
            )
        return {
            "buttons": torch.log_softmax(
                buttons.reshape(base_logits["buttons"].shape).float(), dim=-1
            ),
            "camera": torch.log_softmax(
                camera.reshape(base_logits["camera"].shape).float(), dim=-1
            ),
        }

    def value_norm(
        self,
        latent: torch.Tensor,
        task_indices: torch.Tensor | Sequence[int],
        target_counts: torch.Tensor | Sequence[int] | None = None,
    ) -> torch.Tensor:
        leading_shape = latent.shape[:-1]
        conditioned = self._conditioned_latent(latent, target_counts)
        flat_latent = conditioned.reshape(-1, conditioned.shape[-1])
        flat_tasks = self._flat_tasks(latent, task_indices)
        values = latent.new_zeros((flat_latent.shape[0], 1))
        for task_index in torch.unique(flat_tasks).tolist():
            rows = torch.nonzero(flat_tasks == task_index, as_tuple=False).reshape(-1)
            task_values = self.heads[task_index].value(flat_latent.index_select(0, rows))
            values = values.index_copy(0, rows, task_values)
        return values.reshape(*leading_shape, 1)

    def config(self) -> Dict[str, int]:
        return {
            "num_tasks": self.num_tasks,
            "hidden_size": self.hidden_size,
            "rank": self.rank,
            "button_actions": self.button_actions,
            "camera_actions": self.camera_actions,
            "target_count_dim": self.target_count_dim,
        }


def attach_task_heads(
    policy: torch.nn.Module,
    num_tasks: int,
    rank: int = 16,
    button_actions: int = 864,
    camera_actions: int = 121,
    target_count_dim: int = 0,
) -> TaskHeadBank:
    bank = TaskHeadBank(
        num_tasks=num_tasks,
        hidden_size=int(policy.net.output_latent_size()),
        rank=rank,
        button_actions=button_actions,
        camera_actions=camera_actions,
        target_count_dim=target_count_dim,
    ).to(policy.device)
    bank.initialize_values_from(policy.value_head)
    policy.task_heads = bank
    return bank


def task_head_bank(policy: torch.nn.Module) -> TaskHeadBank | None:
    bank = getattr(policy, "task_heads", None)
    return bank if isinstance(bank, TaskHeadBank) else None
