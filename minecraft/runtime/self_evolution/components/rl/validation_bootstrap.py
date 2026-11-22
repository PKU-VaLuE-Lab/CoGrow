"""Shared bootstrap logic for training from a validation bottleneck."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from self_evolution.core.evidence import summarize_validation

from .phase_result import build_preserved_validation_result


def validation_phase_rates(
    phase_entry_pool_map_path: str | Path,
) -> Dict[str, float]:
    """Read per-phase success rates from the validation that made the pools."""

    pool_map_path = Path(phase_entry_pool_map_path).resolve()
    pool_map = json.loads(pool_map_path.read_text(encoding="utf-8"))
    rates = summarize_validation(
        pool_map["source_summary"]
    )["phase_success_rates"]
    return {
        str(phase): float(rate)
        for phase, rate in rates.items()
    }


def build_validation_prefix(
    *,
    phases: Sequence[str],
    start_phase: str,
    phase_entry_pools: Mapping[str, Any],
    phase_success_rates: Mapping[str, float],
    policy_checkpoint: str,
    optimizer_checkpoint: str,
) -> list[Dict[str, Any]]:
    """Plan the already-validated prefix before ``start_phase``.

    The returned rows are backend-neutral. A trainer only needs to persist its
    own policy/resume artifacts and deserialize the selected state pool.
    """

    phase_order = [str(phase) for phase in phases]
    start_index = phase_order.index(start_phase)
    rows: list[Dict[str, Any]] = []
    for phase_index in range(start_index):
        phase = phase_order[phase_index]
        target_phase = phase_order[phase_index + 1]
        end_pool = phase_entry_pools[target_phase]
        entry_pool = (
            None
            if phase_index == 0
            else phase_entry_pools[phase]
        )
        rate = phase_success_rates[phase]
        result = build_preserved_validation_result(
            phase=phase,
            success_rate=float(rate),
            resume_checkpoint=str(policy_checkpoint),
            resume_optimizer_checkpoint=str(optimizer_checkpoint),
            terminal_state_count=(
                int(end_pool["count"])
                if end_pool.get("format") == "craftax_state_pool"
                else len(end_pool)
            ),
        )
        rows.append(
            {
                "phase_index": phase_index,
                "phase": phase,
                "target_phase": target_phase,
                "entry_pool": entry_pool,
                "end_pool": end_pool,
                "result": result,
            }
        )
    return rows
