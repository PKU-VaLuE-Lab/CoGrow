"""Experimental likelihood for the native clipped and sign-only action effects.

This module is selected only by --native-clipped-action-likelihood together with
--native-action-likelihood in a new experiment, not by existing frozen studies.
It retains the Gaussian network, parameter initialization and random draws. The
ten continuous coordinates are censored at [-1, 1]; coordinates 6 and 11 retain
the existing native-sign model. A boundary action has Gaussian tail *mass*, not
the density of an arbitrary unexecuted overshoot.

The likelihood construction follows Clipped Action Policy Gradient (Fujita and
Maeda, ICML 2018): https://proceedings.mlr.press/v80/fujita18a.html . Its variance
result for policy gradients does not imply an identical clipped PPO surrogate,
nor does it establish a RoboCasa learning advantage. Entropy here uses Lebesgue
measure in the interior plus unit atoms at the boundaries (and binary signs).
"""
import math

import numpy as np
import torch

from .native_action_policy import NativeActionHeadPolicy, NativeSignGaussian


class NativeClippedGaussian(NativeSignGaussian):
    """Exact distribution of the executed normalized native action."""

    def _project(self, actions):
        return super()._project(actions).clamp(-1., 1.)

    def log_prob(self, actions):
        mean = self.distribution.mean
        std = self.distribution.stddev
        # Treat any outside representative as its executed boundary effect.
        executed = actions.clamp(-1., 1.)
        logp = self.distribution.log_prob(executed)
        lower_mass = torch.special.log_ndtr((-1.-mean)/std)
        upper_mass = torch.special.log_ndtr((mean-1.)/std)
        logp = torch.where(actions <= -1., lower_mass, logp)
        logp = torch.where(actions >= 1., upper_mass, logp)
        for index in self.SIGN_INDICES:
            sign = torch.where(actions[..., index] > 0, 1., -1.)
            logp[..., index] = torch.special.log_ndtr(sign*mean[..., index]/std[..., index])
        return logp.sum(dim=-1)

    def entropy(self):
        mean = self.distribution.mean
        std = self.distribution.stddev
        alpha, beta = (-1.-mean)/std, (1.-mean)/std
        log_lower = torch.special.log_ndtr(alpha)
        log_upper = torch.special.log_ndtr(-beta)
        # For a positive interval use upper tails to avoid subtracting CDFs
        # close to one. The intervals all have strictly positive width.
        interior = torch.where(alpha > 0,
            torch.special.ndtr(-alpha)-torch.special.ndtr(-beta),
            torch.special.ndtr(beta)-torch.special.ndtr(alpha)).clamp_min(0.)
        density_alpha = torch.exp(-.5*alpha.square())/math.sqrt(2.*math.pi)
        density_beta = torch.exp(-.5*beta.square())/math.sqrt(2.*math.pi)
        entropy = (-log_lower.exp()*log_lower-log_upper.exp()*log_upper
            + interior*(std.log()+.5*math.log(2.*math.pi)+.5)
            + .5*(alpha*density_alpha-beta*density_beta))
        for index in self.SIGN_INDICES:
            ratio = mean[..., index]/std[..., index]
            positive = torch.special.log_ndtr(ratio)
            negative = torch.special.log_ndtr(-ratio)
            entropy[..., index] = -(positive.exp()*positive+negative.exp()*negative)
        return entropy.sum(dim=-1)


class NativeClippedActionHeadPolicy(NativeActionHeadPolicy):
    """Unchanged policy capacity; experimental executed-action likelihood."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not np.all(self.action_space.low == -1.)
                or not np.all(self.action_space.high == 1.)):
            raise ValueError('Native clipped likelihood requires normalized [-1, 1] actions')
        self.action_dist = NativeClippedGaussian(self.action_space.shape[0])
