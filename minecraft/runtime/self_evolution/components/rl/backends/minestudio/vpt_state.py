"""Portable persistence helpers for VPT recurrent state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


VPT_RECURRENT_STATE_FORMAT_VERSION = 1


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


def save_vpt_recurrent_state(path: str | Path, state: Any) -> str:
    """Atomically save a recurrent state without retaining CUDA storage."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    payload = {
        "format": "vpt_recurrent_state",
        "format_version": VPT_RECURRENT_STATE_FORMAT_VERSION,
        "state": map_vpt_state(state, lambda tensor: tensor.detach().cpu().clone()),
    }
    torch.save(payload, temporary)
    os.replace(temporary, target)
    return str(target)


def load_vpt_recurrent_state(path: str | Path, device: str | torch.device = "cpu") -> Any:
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    return map_vpt_state(payload["state"], lambda tensor: tensor.to(device=device))
