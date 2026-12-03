"""Tensor-tree operations for VPT recurrent state."""

from __future__ import annotations

from typing import Any

import torch


def map_vpt_state(state: Any, fn: Any) -> Any:
    if isinstance(state, torch.Tensor):
        return fn(state)
    if isinstance(state, list):
        return [map_vpt_state(item, fn) for item in state]
    if isinstance(state, tuple):
        return tuple(map_vpt_state(item, fn) for item in state)
    if isinstance(state, dict):
        return {key: map_vpt_state(value, fn) for key, value in state.items()}
    return state
