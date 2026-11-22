"""Backend-neutral block aggregation and phase-training results."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class BlockStopConfig:
    """Configure epoch aggregation and the maximum phase-training budget."""

    block_epochs: int = 3
    max_blocks: int = 20
    plateau_patience: int | float = 2


@dataclass
class BlockStopState:
    """Accumulate epoch success rates and stop only at block boundaries."""

    history: List[float] = field(default_factory=list)
    block_values: List[float] = field(default_factory=list)

    def update(
        self,
        success_rate: float,
        config: BlockStopConfig,
    ) -> Dict[str, Any]:
        rate = float(success_rate)
        self.history.append(rate)

        block_epochs = int(config.block_epochs)
        complete_blocks = len(self.history) // block_epochs
        at_boundary = len(self.history) % block_epochs == 0
        if at_boundary and len(self.block_values) < complete_blocks:
            block = self.history[-block_epochs:]
            self.block_values.append(sum(block) / block_epochs)

        best_epoch_rate = max(self.history)
        trained_blocks = len(self.block_values)
        patience_blocks = (
            int(config.plateau_patience)
            if isinstance(config.plateau_patience, int)
            else ceil(float(config.plateau_patience) * trained_blocks)
        )
        status: Dict[str, Any] = {
            "detector_version": "best_block_patience_v5",
            "epoch_count": len(self.history),
            "block_epochs": block_epochs,
            "block_aggregation": "mean",
            "block_index": trained_blocks,
            "block_means": list(self.block_values),
            "plateau_patience": config.plateau_patience,
            "patience_blocks": patience_blocks,
            "best_success_rate": best_epoch_rate,
            "best_success_epoch": self.history.index(best_epoch_rate) + 1,
            "should_stop": False,
            "reason": "collecting_complete_block",
        }
        if not at_boundary:
            return status

        best_block = max(
            range(len(self.block_values)),
            key=self.block_values.__getitem__,
        )
        stale_blocks = len(self.block_values) - best_block - 1
        status.update(
            {
                "best_block_index": best_block + 1,
                "best_block_mean": self.block_values[best_block],
                "blocks_without_improvement": stale_blocks,
                "epochs_without_improvement": stale_blocks * block_epochs,
                "improved": best_block == len(self.block_values) - 1,
                "reason": "waiting_for_block_patience",
            }
        )
        if stale_blocks >= patience_blocks:
            status.update(
                should_stop=True,
                reason="success_rate_plateau",
            )
        elif trained_blocks >= int(config.max_blocks):
            status.update(
                should_stop=True,
                reason="maximum_phase_blocks_reached",
            )
        return status


def build_phase_result(
    success_rates: Sequence[float],
    *,
    block_epochs: int,
    checkpoint_tiebreaker: Sequence[float] | None = None,
) -> Dict[str, Any]:
    """Select the strongest complete training block and its checkpoint."""

    rates = [float(value) for value in success_rates]
    block_size = int(block_epochs)
    if not rates:
        return {
            "has_evidence": False,
            "mean_success_rate": 0.0,
            "credited_success_rate": 0.0,
            "best_success_rate": 0.0,
            "selected_block": 0,
            "selection_reason": "no_routed_entry_state",
            "complete_block_means": {},
        }

    complete_count = len(rates) // block_size
    blocks = [
        rates[index * block_size : (index + 1) * block_size]
        for index in range(complete_count)
    ]
    block_means = [sum(block) / block_size for block in blocks]
    if blocks:
        selected_index = max(
            range(complete_count),
            key=lambda index: (block_means[index], index),
        )
        selected_rates = blocks[selected_index]
        selected_start = selected_index * block_size
        selection_reason = "highest_complete_block_mean"
    else:
        selected_index = 0
        selected_rates = rates
        selected_start = 0
        selection_reason = "only_incomplete_block"

    if checkpoint_tiebreaker is None:
        selected_best_offset = max(
            range(len(selected_rates)),
            key=selected_rates.__getitem__,
        )
    else:
        selected_best_offset = max(
            range(len(selected_rates)),
            key=lambda index: (
                selected_rates[index],
                float(checkpoint_tiebreaker[selected_start + index]),
                index,
            ),
        )
    selected_mean = sum(selected_rates) / len(selected_rates)
    return {
        "has_evidence": True,
        "mean_success_rate": float(selected_mean),
        "credited_success_rate": float(selected_mean),
        "best_success_rate": float(selected_rates[selected_best_offset]),
        "selected_block": selected_index + 1,
        "selection_reason": selection_reason,
        "complete_block_means": {
            str(index + 1): value
            for index, value in enumerate(block_means)
        },
        "block_epochs": block_size,
        "complete_block_count": complete_count,
        "best_epoch_index": selected_start + selected_best_offset,
    }


def build_preserved_validation_result(
    *,
    phase: str,
    success_rate: float,
    resume_checkpoint: str,
    resume_optimizer_checkpoint: str,
    terminal_state_count: int,
) -> Dict[str, Any]:
    """Represent an independently validated prefix without fake training."""

    rate = float(success_rate)
    return {
        "phase": str(phase),
        "has_evidence": True,
        "mean_success_rate": rate,
        "credited_success_rate": rate,
        "best_success_rate": rate,
        "selected_block": 0,
        "selection_reason": "initial_validation",
        "complete_block_means": {"initial_validation": rate},
        "block_epochs": 0,
        "complete_block_count": 0,
        "best_epoch": 0,
        "best_global_epoch": 0,
        "selected_terminal_state_count": int(terminal_state_count),
        "all_success_rates": [rate],
        "stop_reason": "initial_validation_complete",
        "resume_checkpoint": str(resume_checkpoint),
        "resume_optimizer_checkpoint": str(resume_optimizer_checkpoint),
    }
