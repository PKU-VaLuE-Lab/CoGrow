"""One explicit policy interface for the VPT and STEVE-1 backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import torch

from .task_heads import task_head_bank


POLICY_BACKENDS = ("vpt", "steve1")
JARVIS_LOW_LEVEL_ACTION_PROFILE = "jarvis_low_level"
JARVIS_LOW_LEVEL_BUTTON_ACTIONS = 864
_BACKEND_ATTR = "_heuristic_agent_policy_backend"
_CONDITION_CACHE_ATTR = "_heuristic_agent_condition_cache"


@dataclass(frozen=True)
class PolicyForward:
    logits: Dict[str, torch.Tensor]
    base_logits: Dict[str, torch.Tensor]
    value_norm: torch.Tensor
    state_out: Any
    pi_latent: Optional[torch.Tensor] = None
    value_latent: Optional[torch.Tensor] = None


def is_steve1(policy: torch.nn.Module) -> bool:
    return str(getattr(policy, _BACKEND_ATTR)) == "steve1"


def load_policy(
    backend: str,
    *,
    device: str,
    vpt_model_path: Optional[str] = None,
    vpt_weights_path: Optional[str] = None,
    steve1_model_path: Optional[str] = None,
    frozen: bool = False,
) -> torch.nn.Module:
    """Load one MineStudio policy without leaking backend branches to callers."""

    if backend == "vpt":
        from minestudio.models import load_vpt_policy

        policy = load_vpt_policy(model_path=vpt_model_path, weights_path=vpt_weights_path)
    else:
        from minestudio.models import load_steve_one_policy

        policy = load_steve_one_policy(str(steve1_model_path))
    policy = policy.to(device)
    setattr(policy, _BACKEND_ATTR, str(backend))
    if frozen:
        policy.eval()
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
    return policy


def normalize_policy_condition(condition: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(condition, Mapping):
        return None
    text = condition.get("text")
    if isinstance(text, (list, tuple)):
        while len(text) == 1 and isinstance(text[0], (list, tuple)):
            text = text[0]
        text = text[0] if text else ""
    text = str(text or "").strip()
    if not text:
        return None
    scale = condition["cond_scale"]
    if isinstance(scale, torch.Tensor):
        scale = scale.detach().cpu().reshape(-1)[0].item()
    elif isinstance(scale, np.ndarray):
        scale = scale.reshape(-1)[0].item()
    result = {"text": text, "cond_scale": float(scale)}
    if "target_count" in condition:
        result["target_count"] = int(torch.as_tensor(condition["target_count"]).reshape(-1)[0].item())
    if "prior_deterministic" in condition:
        result["prior_deterministic"] = bool(condition["prior_deterministic"])
    if "mineclip_embeds" in condition:
        result["mineclip_embeds"] = torch.as_tensor(condition["mineclip_embeds"]).detach().cpu().numpy().astype(np.float32)
    return result


def observation_policy_condition(observation: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(observation, Mapping):
        return None
    return normalize_policy_condition(observation.get("condition"))


def observation_action_profile(observation: Any) -> str:
    if not isinstance(observation, Mapping):
        return ""
    return str(observation.get("action_profile") or "")


def apply_action_profiles(
    logits: Mapping[str, torch.Tensor],
    profiles: Sequence[str] | str,
) -> Dict[str, torch.Tensor]:
    """Remove JARVIS planner-owned inventory/hotbar actions from the policy."""

    rows = [str(profiles)] if isinstance(profiles, str) else [str(item) for item in profiles]
    result = dict(logits)
    if JARVIS_LOW_LEVEL_ACTION_PROFILE not in rows:
        return result
    buttons = result["buttons"].clone()
    if len(rows) == 1:
        if rows[0] == JARVIS_LOW_LEVEL_ACTION_PROFILE:
            buttons[..., JARVIS_LOW_LEVEL_BUTTON_ACTIONS:] = -1.0e4
    else:
        for index, profile in enumerate(rows):
            if profile == JARVIS_LOW_LEVEL_ACTION_PROFILE:
                buttons[index, ..., JARVIS_LOW_LEVEL_BUTTON_ACTIONS:] = -1.0e4
    result["buttons"] = torch.log_softmax(buttons.float(), dim=-1)
    return result


def compact_action_profile_logits(logits: torch.Tensor, profile: str) -> torch.Tensor:
    if str(profile) == JARVIS_LOW_LEVEL_ACTION_PROFILE:
        return logits[..., :JARVIS_LOW_LEVEL_BUTTON_ACTIONS]
    return logits


def expand_action_profile_logits(
    stored: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    if stored.shape[-1] == target.shape[-1]:
        return stored
    expanded = target.new_full((*stored.shape[:-1], target.shape[-1]), -1.0e4)
    expanded[..., : stored.shape[-1]] = stored
    return expanded


def sample_rollout_policy_condition(
    policy: torch.nn.Module,
    condition: Mapping[str, Any],
) -> Dict[str, Any]:
    """Draw the STEVE translator once at a low-level skill boundary."""
    result = normalize_policy_condition(condition)
    for module_name in ("mineclip", "prior"):
        module = getattr(policy, module_name, None)
        if isinstance(module, torch.nn.Module):
            module.eval()
    with torch.no_grad():
        prepared = policy.prepare_condition(
            {"text": [result["text"]], "cond_scale": result["cond_scale"]},
            deterministic=False,
        )
    result["mineclip_embeds"] = prepared["mineclip_embeds"][0].detach().cpu().numpy().astype(np.float32)
    return result


def _prepared_condition(
    policy: torch.nn.Module,
    conditions: Sequence[Optional[Mapping[str, Any]]],
) -> Optional[Dict[str, Any]]:
    if not is_steve1(policy):
        return None
    concrete = [normalize_policy_condition(item) for item in conditions]
    # Stochastic skill conditions are sampled only by rollout and replayed
    # verbatim here, including for the frozen pretrained reference policy.
    scale = float(concrete[0]["cond_scale"])
    cache = getattr(policy, _CONDITION_CACHE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(policy, _CONDITION_CACHE_ATTR, cache)
    embeddings = []
    for item in concrete:
        if not item.get("prior_deterministic", True) or "mineclip_embeds" in item:
            embeddings.append(torch.as_tensor(item["mineclip_embeds"], device=policy.device))
            continue
        key = (str(item["text"]), float(scale), str(policy.device))
        embedding = cache.get(key)
        if embedding is None:
            for module_name in ("mineclip", "prior"):
                module = getattr(policy, module_name, None)
                if isinstance(module, torch.nn.Module):
                    module.eval()
            with torch.no_grad():
                prepared = policy.prepare_condition(
                    {"text": [key[0]], "cond_scale": scale},
                    deterministic=True,
                )
            embedding = prepared["mineclip_embeds"][0].detach()
            cache[key] = embedding
        embeddings.append(embedding)
    bank = task_head_bank(policy)
    count_conditioned = bank is not None and bank.target_count_dim > 0
    if count_conditioned:
        for item in concrete:
            count = item.get("target_count")
            if not isinstance(count, int) or not 1 <= count <= bank.target_count_dim:
                raise ValueError(
                    f"target_count must be in 1..{bank.target_count_dim} for a quantity-conditioned "
                    f"task head; got {count!r}"
                )
    return {
        "mineclip_embeds": torch.stack(embeddings, dim=0),
        "cond_scale": float(scale),
        "target_count": torch.tensor(
            [item["target_count"] if count_conditioned else item.get("target_count", 0)
             for item in concrete],
            dtype=torch.long, device=policy.device,
        ),
    }


def batch_policy_observation(policy: torch.nn.Module, observation: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert one unbatched prepared observation to MineStudio's B,T input."""

    image = torch.as_tensor(observation["image"], device=policy.device)
    if image.ndim == 3:
        image = image.unsqueeze(0).unsqueeze(0)
    elif image.ndim == 4:
        image = image.unsqueeze(0)
    result: Dict[str, Any] = {"image": image}
    condition = _prepared_condition(policy, [observation_policy_condition(observation)])
    if condition is not None:
        result["condition"] = condition
    return result


def merge_policy_observations(
    policy: torch.nn.Module,
    observations: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    images = []
    conditions = []
    for observation in observations:
        image = torch.as_tensor(observation["image"], device=policy.device)
        if image.ndim == 3:
            image = image.unsqueeze(0)
        images.append(image)
        conditions.append(observation_policy_condition(observation))
    result: Dict[str, Any] = {"image": torch.stack(images, dim=0)}
    condition = _prepared_condition(policy, conditions)
    if condition is not None:
        result["condition"] = condition
    return result


def policy_input_from_images(
    policy: torch.nn.Module,
    images: torch.Tensor,
    conditions: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"image": images}
    condition = _prepared_condition(policy, conditions or [None] * int(images.shape[0]))
    if condition is not None:
        result["condition"] = condition
    return result


def initial_policy_state(
    policy: torch.nn.Module,
    batch_size: int,
    conditions: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
) -> Any:
    if not is_steve1(policy):
        return policy.initial_state(int(batch_size))
    condition = _prepared_condition(policy, conditions or [None] * int(batch_size))
    return policy.initial_state(batch_size=int(batch_size), condition=condition)


def forward_policy(
    policy: torch.nn.Module,
    policy_input: Mapping[str, Any],
    state_in: Any = None,
    head_indices: Optional[torch.Tensor | Sequence[int]] = None,
) -> PolicyForward:
    """Run a sequence and expose one common logits/value/state result."""

    if is_steve1(policy):
        pi_latent, value_latent, state_out = _forward_steve_latent(
            policy,
            policy_input,
            state_in,
        )
    else:
        image = policy_input["image"]
        batch, steps = image.shape[:2]
        state = policy.initial_state(batch) if state_in is None else state_in
        first = torch.zeros((batch, steps), dtype=torch.bool, device=policy.device)
        (pi_latent, value_latent), state_out = policy.net(
            {"image": image},
            state,
            context={"first": first},
        )

    base_logits = {
        key: torch.log_softmax(value.float(), dim=-1)
        for key, value in policy.pi_head(pi_latent).items()
    }
    bank = task_head_bank(policy)
    target_counts = policy_input.get("condition", {}).get("target_count")
    logits = (
        bank.action_logits(pi_latent, base_logits, head_indices, target_counts)
        if bank is not None
        else base_logits
    )
    value_norm = (
        bank.value_norm(value_latent, head_indices, target_counts)
        if bank is not None and not getattr(policy, "_heuristic_agent_native_value_head", False)
        else policy.value_head(value_latent)
    )
    return PolicyForward(
        logits=logits,
        base_logits=base_logits,
        value_norm=value_norm,
        state_out=state_out,
        pi_latent=pi_latent,
        value_latent=value_latent,
    )


def checkpoint_steve_visual_encoder(policy: torch.nn.Module, frames: int) -> None:
    """Recompute frame-independent CNN features without cutting recurrent gradients."""
    from torch.utils.checkpoint import checkpoint

    encoder = policy.net.img_process
    forward = encoder.forward

    def checkpointed_forward(image):
        return torch.cat([
            checkpoint(forward, chunk, use_reentrant=False)
            if torch.is_grad_enabled() else forward(chunk)
            for chunk in image.split(frames, dim=1)
        ], dim=1)

    encoder.forward = checkpointed_forward


def _forward_steve_latent(
    policy: torch.nn.Module,
    policy_input: Mapping[str, Any],
    state_in: Any,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Mirror STEVE-1 guidance while retaining its exact guided latent."""

    condition = dict(policy_input["condition"])
    image = policy_input["image"]
    batch, steps = image.shape[:2]
    scale = condition["cond_scale"]
    if isinstance(scale, torch.Tensor):
        scale = float(scale.reshape(-1)[0].item())
    else:
        scale = float(scale)
    state = (
        policy.initial_state(batch_size=batch, condition=condition)
        if state_in is None
        else list(state_in)
    )
    embeddings = condition["mineclip_embeds"]
    if embeddings.shape[0] == 1 and batch > 1:
        embeddings = embeddings.expand(batch, *embeddings.shape[1:])

    guided = scale != 0.0
    if guided:
        state = [item.movedim(-1, 1).reshape(batch * 2, *item.shape[1:-1]) for item in state]
        image = image[:, None].expand(batch, 2, *image.shape[1:]).reshape(
            batch * 2, *image.shape[1:]
        )
        embeddings = torch.stack([embeddings, torch.zeros_like(embeddings)], dim=1).reshape(
            batch * 2, *embeddings.shape[1:]
        )

    if image.shape[-1] != 3:
        image = image.movedim(2, -1)
    if image.dtype == torch.uint8:
        image = image.float()
    else:
        image = image * 255.0
    first = torch.zeros((image.shape[0], steps), dtype=torch.bool, device=policy.device)
    (pi_latent, value_latent), state_out = policy.net(
        {
            "img": image,
            "mineclip_embed": embeddings[:, None].expand(-1, steps, -1),
        },
        state,
        context={"first": first},
    )
    if not guided:
        return pi_latent, value_latent, state_out

    pi_branches = pi_latent.reshape(batch, 2, steps, pi_latent.shape[-1])
    value_branches = value_latent.reshape(batch, 2, steps, value_latent.shape[-1])
    guided_pi = (1.0 + scale) * pi_branches[:, 0] - scale * pi_branches[:, 1]
    guided_value = value_branches[:, 0]
    restored_state = [
        item.reshape(batch, 2, *item.shape[1:]).movedim(1, -1)
        for item in state_out
    ]
    return guided_pi, guided_value, restored_state
