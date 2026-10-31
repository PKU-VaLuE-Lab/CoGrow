"""Shared policy-update helpers for VPT online RL."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..model.policy_backend import (
    forward_policy,
    initial_policy_state,
    policy_input_from_images,
)
from ..model.task_heads import task_head_bank
from ..vpt_state import load_vpt_recurrent_state, map_vpt_state


def module_device(module: torch.nn.Module) -> str:
    return str(next(module.parameters()).device)


def action_for_logits(action: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    while action.dim() < logits.dim() - 1:
        action = action.unsqueeze(-1)
    return action


def detach_vpt_state(state: Any) -> Any:
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, list):
        return [detach_vpt_state(item) for item in state]
    if isinstance(state, tuple):
        return tuple(detach_vpt_state(item) for item in state)
    return state


def tbptt_state_for_batch(
    vpt_policy: torch.nn.Module,
    states: Sequence[Any],
    conditions: Optional[Sequence[Any]] = None,
) -> Any:
    condition_rows = list(conditions or [None] * len(states))
    prepared = [
        initial_policy_state(vpt_policy, 1, [condition_rows[index]]) if state is None else state
        for index, state in enumerate(states)
    ]
    if len(prepared) == 1:
        return prepared[0]
    return vpt_policy.merge_state(prepared)


def sequence_initial_vpt_state(
    sequence: Mapping[str, Any],
    vpt_policy: torch.nn.Module,
    device: Optional[str] = None,
) -> Any:
    """Load the recurrent boundary attached to a rollout sequence, if any."""

    if sequence.get("initial_vpt_state") is not None:
        return map_vpt_state(sequence["initial_vpt_state"], lambda tensor: tensor.to(device=device or module_device(vpt_policy)))
    path = str(sequence.get("initial_vpt_state_path") or "")
    if not path:
        return None
    return load_vpt_recurrent_state(path, device=device or module_device(vpt_policy))


def sequence_policy_condition(sequence: Mapping[str, Any], start: int = 0) -> Any:
    """Replay the sampled skill condition active at this sequence offset."""
    condition = sequence.get("policy_condition")
    for segment in sequence.get("policy_condition_segments", []):
        if int(segment["start"]) > int(start):
            break
        condition = segment["policy_condition"]
    return condition


def tbptt_reference_logits(
    reference_policy: torch.nn.Module,
    image_np: np.ndarray,
    states: Sequence[Any],
    conditions: Optional[Sequence[Any]] = None,
) -> Tuple[Dict[str, torch.Tensor], Any]:
    reference_device = module_device(reference_policy)
    image = torch.as_tensor(image_np, dtype=torch.uint8, device=reference_device)
    state_in = tbptt_state_for_batch(reference_policy, states, conditions)
    policy_input = policy_input_from_images(reference_policy, image, conditions)
    with torch.no_grad():
        output = forward_policy(reference_policy, policy_input, state_in)
    return dict(output.logits), output.state_out


def vpt_base_logits_from_batch(
    vpt_policy: torch.nn.Module,
    data: Mapping[str, np.ndarray],
    batch_idx: np.ndarray,
    args: Any,
    device: str,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if str(args.policy_train_scope) == "task_heads":
        latent = torch.as_tensor(
            data["latent"][batch_idx].astype(np.float32),
            dtype=torch.float32,
            device=device,
        )
        tasks = torch.as_tensor(
            data["head_index"][batch_idx],
            dtype=torch.long,
            device=device,
        )
        base_logits = {
            "buttons": torch.log_softmax(
                torch.as_tensor(
                    data["base_buttons"][batch_idx].astype(np.float32),
                    dtype=torch.float32,
                    device=device,
                ),
                dim=-1,
            ),
            "camera": torch.log_softmax(
                torch.as_tensor(
                    data["base_camera"][batch_idx].astype(np.float32),
                    dtype=torch.float32,
                    device=device,
                ),
                dim=-1,
            ),
        }
        return latent, task_head_bank(vpt_policy).action_logits(
            latent,
            base_logits,
            tasks,
            data["target_count"][batch_idx] if "target_count" in data else None,
        )
    if str(args.policy_train_scope) == "vpt_pi_head":
        latent = torch.as_tensor(data["latent"][batch_idx].astype(np.float32), dtype=torch.float32, device=device)
        pi_h = latent.unsqueeze(1)
        return latent, vpt_policy.pi_head(pi_h)

    image = torch.as_tensor(data["vpt_image"][batch_idx], dtype=torch.uint8, device=device).unsqueeze(1)
    batch = int(image.shape[0])
    first = torch.zeros((batch, 1), dtype=torch.bool, device=device)
    state = vpt_policy.initial_state(batch)
    (pi_h, _value_h), _state_out = vpt_policy.net({"image": image}, state, context={"first": first})
    return pi_h[:, 0, :], vpt_policy.pi_head(pi_h)


def policy_value_norm_from_latent(
    policy: torch.nn.Module,
    latent: torch.Tensor,
    head_indices: Optional[torch.Tensor] = None,
    target_counts: Optional[torch.Tensor | Sequence[int]] = None,
) -> torch.Tensor:
    bank = task_head_bank(policy)
    if bank is not None and not getattr(policy, "_heuristic_agent_native_value_head", False):
        return bank.value_norm(latent, head_indices, target_counts)
    return policy.value_head(latent)


def explained_variance(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float32).reshape(-1)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    if prediction.size == 0 or target.size == 0:
        return 0.0
    var_target = float(np.var(target))
    if var_target <= 1e-12:
        return 0.0
    return float(1.0 - np.var(target - prediction) / var_target)
