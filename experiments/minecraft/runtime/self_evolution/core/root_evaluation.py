"""Seed and checkpoint-map helpers for evaluation."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Mapping

from .state import write_json
from .evidence import read_json


def evaluation_seeds(state: Mapping[str, Any]) -> set[int]:
    evaluations = [state.get("initial_root_evaluation")]
    evaluations += [item.get("root_evaluation") for item in state.get("rounds", ())]
    evaluations += [
        item.get("root_evaluation")
        for item in state.get("state_pool_rebuilds", ())
    ]
    return {
        int(seed)
        for evaluation in evaluations
        if evaluation
        for seed in evaluation["seeds"]
    }


def read_seed_list(path: str | Path, *, count: int) -> list[int]:
    return [int(seed) for seed in read_json(path)["seeds"][:count]]


def write_seed_list(
    path: Path,
    *,
    excluded: set[int],
    count: int,
    kind: str,
) -> Path:
    if path.is_file():
        return path
    rng = secrets.SystemRandom()
    used = set(excluded)
    seeds: list[int] = []
    while len(seeds) < count:
        seed = rng.randrange(2**31)
        if seed not in used:
            used.add(seed)
            seeds.append(seed)
    write_json(path, {
        "kind": kind,
        "num_seeds": count,
        "all_unique": True,
        "seeds": seeds,
    })
    return path


def write_initial_checkpoint_map(
    path: Path,
    *,
    checkpoints: Mapping[str, str | Path],
) -> Path:
    write_json(path, {
        "mode": "initial_policy_bundle",
        "phase_order": list(checkpoints),
        "checkpoints": {
            str(phase): str(Path(checkpoint).resolve())
            for phase, checkpoint in checkpoints.items()
        },
    })
    return path
