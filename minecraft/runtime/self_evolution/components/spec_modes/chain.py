"""Flat phase-chain baseline spec mode."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple


MODE = "chain"


def validate_structure(spec: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return the executable phase order for a flat chain."""

    return tuple(str(phase["name"]) for phase in spec["phases"])


def phase_paths(spec: Mapping[str, Any]) -> Dict[str, Tuple[str, ...]]:
    """Represent every chain phase as a one-element structural path."""

    return {phase: (phase,) for phase in validate_structure(spec)}
