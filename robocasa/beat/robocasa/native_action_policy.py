"""Marginalize irrelevant action magnitudes in native sign-only controls.

PandaGripper.format_action uses sign(a[6]); HybridMobileBase.set_goal uses
a[11] > 0. Their Gaussian magnitudes do not affect native dynamics. This policy
keeps the same Gaussian parameters and action draws, but represents these two
effects by their exact sign probabilities. It changes PPO likelihood/entropy,
not the initial distribution of native effects, observations or network size.
"""
import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution

from .informed_policy import InformedHeadPolicy


class NativeSignGaussian(DiagGaussianDistribution):
    SIGN_INDICES = (6, 11)

    def __init__(self, action_dim):
        if action_dim != 12:
            raise ValueError('Native sign semantics are audited only for PandaOmron 12-D actions')
        super().__init__(action_dim)

    def _project(self, actions):
        result = actions.clone()
        for index in self.SIGN_INDICES:
            result[..., index] = torch.where(actions[..., index] > 0, 1., -1.)
        return result

    def sample(self):
        # Preserve the Gaussian draw and its RNG consumption. The projected
        # values have exactly the same effect under native sign-only controllers.
        return self._project(super().sample())

    def mode(self):
        return self._project(super().mode())

    def log_prob(self, actions):
        logp = self.distribution.log_prob(actions)
        for index in self.SIGN_INDICES:
            sign = torch.where(actions[..., index] > 0, 1., -1.)
            ratio = self.distribution.mean[..., index] / self.distribution.stddev[..., index]
            # Stable even for an unlikely sign many standard deviations away.
            logp[..., index] = torch.special.log_ndtr(sign * ratio)
        return logp.sum(dim=-1)

    def entropy(self):
        entropy = self.distribution.entropy()
        for index in self.SIGN_INDICES:
            ratio = self.distribution.mean[..., index] / self.distribution.stddev[..., index]
            positive = torch.special.log_ndtr(ratio)
            negative = torch.special.log_ndtr(-ratio)
            entropy[..., index] = -(positive.exp()*positive + negative.exp()*negative)
        return entropy.sum(dim=-1)


class NativeActionHeadPolicy(InformedHeadPolicy):
    """Same 88 inputs, 12 outputs and three 128-wide heads; exact native effect likelihood."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_dist = NativeSignGaussian(self.action_space.shape[0])
