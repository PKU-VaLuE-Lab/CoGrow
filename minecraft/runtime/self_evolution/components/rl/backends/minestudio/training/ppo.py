"""Minecraft runtime bindings for the shared VPT PPO learner."""
import json
from typing import Any, Dict

import torch

from cogrow_core.algorithms.ppo import minecraft as ppo
from .. import vpt_state
from ..model import policy_backend, vpt_actor
from . import algo_common
from ..utils.cuda_memory import prewarm_cuda_cache_leaving_headroom


def _rewarm_auto_cuda_cache_after_empty_cache(args: Any, device: str) -> Dict[str, Any]:
    """Restore the trainer cache claim after an intentional allocator flush."""

    reserve_raw = str(args.reserve_cuda_memory_gb_per_gpu).strip().lower()
    if reserve_raw != "auto" or not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {}
    summary = prewarm_cuda_cache_leaving_headroom(
        str(device),
        float(args.reserve_cuda_memory_train_gb),
    )
    print(
        json.dumps({"cuda_memory_rewarm_after_cache_clear": summary}, sort_keys=True),
        flush=True,
    )
    return summary


_backend = ppo.VPTBackend(vpt_actor, policy_backend, vpt_state, algo_common, _rewarm_auto_cuda_cache_after_empty_cache)


def concat_ppo_trajectories(results, args):
    return ppo.concat_ppo_trajectories(results, args, preserve_initial_state=True)


def train_ppo_policy(vpt_policy, head_name, data, args, device, optimizer, reference_policy=None):
    return ppo.train_ppo_policy(_backend, vpt_policy, head_name, data, args, device, optimizer, reference_policy)
