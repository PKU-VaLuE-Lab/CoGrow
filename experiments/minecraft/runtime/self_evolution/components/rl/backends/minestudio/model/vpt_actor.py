"""VPT actor fine-tuning helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .task_heads import attach_task_heads, task_head_bank

VPT_TRAIN_SCOPES = ("task_heads", "vpt_pi_head", "vpt_last", "full_vpt")


def _is_trainable_actor_key(vpt_policy: torch.nn.Module, name: str) -> bool:
    if name.startswith("value_head."):
        return False
    backend = str(getattr(vpt_policy, "_heuristic_agent_policy_backend"))
    if backend == "steve1" and name.startswith(("mineclip.", "prior.")):
        return False
    return True


def _with_value_head(names: Tuple[str, ...], vpt_policy: torch.nn.Module, include_value_head: bool) -> Tuple[str, ...]:
    if not include_value_head:
        return names
    return tuple(dict.fromkeys([
        *names,
        *(
            name
            for name, _param in vpt_policy.named_parameters()
            if name.startswith("value_head.")
            and not name.startswith("value_head.normalizer.")
        ),
    ]))


def vpt_trainable_parameter_names(vpt_policy: torch.nn.Module, train_scope: str, include_value_head: bool = False) -> Tuple[str, ...]:
    scope = str(train_scope)
    if scope == "task_heads":
        return tuple(
            name
            for name, _param in vpt_policy.named_parameters()
            if name.startswith("task_heads.")
        )
    if scope == "vpt_pi_head":
        names = tuple(name for name, _param in vpt_policy.named_parameters() if name.startswith("pi_head."))
        return _with_value_head(names, vpt_policy, include_value_head)
    if scope == "full_vpt":
        names = tuple(name for name, _param in vpt_policy.named_parameters() if _is_trainable_actor_key(vpt_policy, name))
        return _with_value_head(names, vpt_policy, include_value_head)

    names = [name for name, _param in vpt_policy.named_parameters()]
    selected = [name for name in names if name.startswith("pi_head.") or name.startswith("net.lastlayer.") or name.startswith("net.final_ln.")]
    recurrent_names = [name for name in names if name.startswith("net.recurrent_layer.")]
    block_indices: List[int] = []
    for name in recurrent_names:
        for pattern in (r"\.blocks\.(\d+)\.", r"\.layers\.(\d+)\.", r"\.block\.(\d+)\."):
            match = re.search(pattern, name)
            if match:
                block_indices.append(int(match.group(1)))
    if block_indices:
        last_index = max(block_indices)
        markers = (f".blocks.{last_index}.", f".layers.{last_index}.", f".block.{last_index}.")
        selected.extend(name for name in recurrent_names if any(marker in name for marker in markers))
    names = tuple(
        dict.fromkeys(
            name for name in selected if not name.startswith("value_head.")
        )
    )
    return _with_value_head(names, vpt_policy, include_value_head)


def vpt_trainable_parameters(vpt_policy: torch.nn.Module, train_scope: str, include_value_head: bool = False) -> List[torch.nn.Parameter]:
    names = set(vpt_trainable_parameter_names(vpt_policy, train_scope, include_value_head=include_value_head))
    return [param for name, param in vpt_policy.named_parameters() if name in names]


def set_vpt_train_scope(vpt_policy: torch.nn.Module, train_scope: str, include_value_head: bool = False) -> Tuple[str, ...]:
    names = set(vpt_trainable_parameter_names(vpt_policy, train_scope, include_value_head=include_value_head))
    for name, param in vpt_policy.named_parameters():
        param.requires_grad_(name in names)
    return tuple(names)


def vpt_state_dict_for_scope(vpt_policy: torch.nn.Module, train_scope: str, include_value_head: bool = False) -> Dict[str, torch.Tensor]:
    scope = str(train_scope)
    if scope == "task_heads":
        return {
            key: value.detach().cpu()
            for key, value in vpt_policy.state_dict().items()
            if key.startswith(("task_heads.", "value_head.normalizer."))
        }
    if scope == "full_vpt":
        return {
            key: value.detach().cpu()
            for key, value in vpt_policy.state_dict().items()
            if _is_trainable_actor_key(vpt_policy, key) or (include_value_head and key.startswith("value_head."))
        }

    trainable = set(vpt_trainable_parameter_names(vpt_policy, scope, include_value_head=include_value_head))
    return {
        key: value.detach().cpu()
        for key, value in vpt_policy.state_dict().items()
        if key in trainable or (include_value_head and key.startswith("value_head."))
    }


def load_vpt_state_from_checkpoint(
    vpt_policy: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    device: Optional[str | torch.device] = None,
) -> Dict[str, Any]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu")
    train_scope = checkpoint["vpt_train_scope"]
    config = checkpoint.get("task_head_config")
    bank = task_head_bank(vpt_policy)
    if config is not None and (bank is None or bank.config() != config):
        attach_task_heads(
            vpt_policy,
            num_tasks=int(config["num_tasks"]),
            rank=int(config["rank"]),
            button_actions=int(config["button_actions"]),
            camera_actions=int(config["camera_actions"]),
            target_count_dim=int(config.get("target_count_dim", 0)),
        )
    filtered = dict(checkpoint["vpt_state_dict"])
    if device is not None:
        filtered = {key: value.to(device) for key, value in filtered.items()}
    vpt_policy.load_state_dict(filtered, strict=False)
    setattr(vpt_policy, "_heuristic_agent_native_value_head", bool(checkpoint.get("native_value_head", False)))
    return {
        "vpt_state_loaded": True,
        "vpt_state_key_count": len(filtered),
        "vpt_train_scope": str(train_scope),
    }


def save_checkpoint(
    path: str | Path,
    *,
    vpt_policy: torch.nn.Module,
    vpt_train_scope: str,
    metadata: Dict[str, Any],
    include_value_head: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scope = str(vpt_train_scope)
    payload = {
        "metadata": dict(metadata),
        "vpt_train_scope": scope,
        "vpt_value_head_included": bool(include_value_head),
        "native_value_head": bool(getattr(vpt_policy, "_heuristic_agent_native_value_head", False)),
        "vpt_trainable_parameter_names": list(
            vpt_trainable_parameter_names(
                vpt_policy,
                scope,
                include_value_head=include_value_head,
            )
        ),
        "vpt_state_dict": vpt_state_dict_for_scope(
            vpt_policy,
            scope,
            include_value_head=include_value_head,
        ),
    }
    bank = task_head_bank(vpt_policy)
    if bank is not None:
        payload["task_head_config"] = bank.config()
    torch.save(payload, path)
