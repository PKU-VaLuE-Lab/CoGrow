"""State-only Gaussian PPO policy with a shared first layer and three heads."""

import math

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn import functional as F


class StateOnlyExtractor(BaseFeaturesExtractor):
    """Keep the phase selector out of the policy's geometric observations."""

    def __init__(self, observation_space):
        super().__init__(observation_space, observation_space["state"].shape[0])

    def forward(self, observations):
        return observations["state"].float()


class _HeadLinear(nn.Module):
    def __init__(self, input_dim, output_dim, gain):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(3, output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(3, output_dim))
        nn.init.orthogonal_(self.weight[0], gain=gain)
        with torch.no_grad():
            self.weight[1:].copy_(self.weight[0])

    def forward(self, values, phase):
        outputs = F.linear(values, self.weight.flatten(0, 1), self.bias.flatten())
        outputs = outputs.reshape(values.shape[0], 3, -1)
        return outputs[torch.arange(values.shape[0], device=values.device), phase]


class HeadActorCriticPolicy(ActorCriticPolicy):
    """Actor and critic each share one 128-unit layer, then route by phase.

    All three heads start as exact clones. Fixed capacity keeps the optimizer
    and its scalar step counters intact when an adaptive leaf is split.
    """

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs.setdefault("features_extractor_class", StateOnlyExtractor)
        kwargs.setdefault("net_arch", dict(pi=[128, 128, 128], vf=[128, 128, 128]))
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
        state_dim = self.observation_space["state"].shape[0]
        action_dim = self.action_space.shape[0]
        self.actor_shared = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh())
        self.critic_shared = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh())
        self.actor_shared.apply(lambda module: self.init_weights(module, gain=math.sqrt(2)))
        self.critic_shared.apply(lambda module: self.init_weights(module, gain=math.sqrt(2)))
        self.actor_heads = nn.ModuleList([
            _HeadLinear(128, 128, math.sqrt(2)),
            _HeadLinear(128, 128, math.sqrt(2)),
            _HeadLinear(128, action_dim, 0.01),
        ])
        self.critic_heads = nn.ModuleList([
            _HeadLinear(128, 128, math.sqrt(2)),
            _HeadLinear(128, 128, math.sqrt(2)),
            _HeadLinear(128, 1, 1.0),
        ])
        self.log_std = nn.Parameter(torch.full((3, action_dim), self.log_std_init))
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    @staticmethod
    def _head_forward(values, heads, phase):
        for layer in heads[:-1]:
            values = torch.tanh(layer(values, phase))
        return heads[-1](values, phase)

    def get_distribution(self, obs):
        phase = obs["phase_id"].long().reshape(-1)
        means = self._head_forward(self.actor_shared(obs["state"].float()), self.actor_heads, phase)
        return self.action_dist.proba_distribution(means, self.log_std[phase])

    def predict_values(self, obs):
        phase = obs["phase_id"].long().reshape(-1)
        return self._head_forward(self.critic_shared(obs["state"].float()), self.critic_heads, phase)

    def forward(self, obs, deterministic=False):
        distribution = self.get_distribution(obs)
        actions = distribution.get_actions(deterministic=deterministic)
        return (
            actions.reshape((-1, *self.action_space.shape)),
            self.predict_values(obs),
            distribution.log_prob(actions),
        )

    def evaluate_actions(self, obs, actions):
        distribution = self.get_distribution(obs)
        return self.predict_values(obs), distribution.log_prob(actions), distribution.entropy()

    @torch.no_grad()
    def remap_heads(self, source_indices: list[int]):
        """Clone/reorder active heads and their Adam moments in place."""
        indices = torch.tensor(
            source_indices + [source_indices[0]] * (3 - len(source_indices)),
            device=self.log_std.device,
        )
        head_parameters = [self.log_std, *self.actor_heads.parameters(), *self.critic_heads.parameters()]
        for parameter in head_parameters:
            parameter.copy_(parameter.index_select(0, indices))
            state = self.optimizer.state.get(parameter, {})
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state:
                    state[name].copy_(state[name].index_select(0, indices))
