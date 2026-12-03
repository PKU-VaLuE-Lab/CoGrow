"""Minecraft runtime bindings for the shared VPT PPO learner."""
from cogrow_core.algorithms.ppo import minecraft as ppo
from .. import vpt_state
from ..model import policy_backend, vpt_actor
from . import algo_common


_backend = ppo.VPTBackend(vpt_actor, policy_backend, vpt_state, algo_common)
concat_ppo_trajectories = ppo.concat_ppo_trajectories


def train_ppo_policy(vpt_policy, head_name, data, args, device, optimizer, reference_policy=None):
    return ppo.train_ppo_policy(_backend, vpt_policy, head_name, data, args, device, optimizer, reference_policy)
