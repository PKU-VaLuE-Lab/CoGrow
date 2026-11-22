"""Dynamic seqand/xor tree spec mode."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from .model import (
    build_tree_index,
)


MODE = "tree"


def validate_structure(spec: Mapping[str, Any]) -> Tuple[str, ...]:
    return build_tree_index(spec).leaf_order


def phase_paths(spec: Mapping[str, Any]) -> Dict[str, Tuple[str, ...]]:
    index = build_tree_index(spec)
    return {phase: index.phase_path(phase) for phase in index.leaf_order}
