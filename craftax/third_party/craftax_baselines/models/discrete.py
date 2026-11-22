"""Feed-forward categorical policies and Q-functions for symbolic Craftax."""

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class PolicyNetwork(nn.Module):
    action_dim: Sequence[int]
    layer_width: int = 512

    @nn.compact
    def __call__(self, obs):
        x = obs
        for _ in range(3):
            x = nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.tanh(x)
        logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(x)
        return logits


def categorical_sample(logits, rng):
    return jax.random.categorical(rng, logits, axis=-1)


def categorical_log_prob(logits, action):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(log_probs, action[..., None], axis=-1).squeeze(-1)


def categorical_entropy(logits):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jax.nn.softmax(logits, axis=-1)
    return -(probs * log_probs).sum(axis=-1)


class QNetwork(nn.Module):
    action_dim: Sequence[int]
    layer_width: int = 512

    @nn.compact
    def __call__(self, obs):
        x = obs
        for _ in range(3):
            x = nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.tanh(x)
        return nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
        )(x)


class TwinQNetwork(nn.Module):
    action_dim: Sequence[int]
    layer_width: int = 512

    @nn.compact
    def __call__(self, obs):
        q1 = QNetwork(self.action_dim, self.layer_width, name="q1")(obs)
        q2 = QNetwork(self.action_dim, self.layer_width, name="q2")(obs)
        return q1, q2
