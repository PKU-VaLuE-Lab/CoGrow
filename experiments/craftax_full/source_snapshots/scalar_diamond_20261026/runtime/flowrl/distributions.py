import jax
import jax.numpy as jnp
from typing import NamedTuple

class Categorical(NamedTuple):
    """Minimal categorical distribution used by the PPO policies.

    Keeping these three operations local avoids the TensorFlow Probability
    dependency, whose installed version is incompatible with the JAX runtime
    used by the accelerated Craftax experiments.
    """

    logits: jax.Array

    def sample(self, seed):
        return jax.random.categorical(seed, self.logits, axis=-1)

    def log_prob(self, action):
        log_probs = jax.nn.log_softmax(self.logits, axis=-1)
        return jnp.take_along_axis(log_probs, action[..., None], axis=-1).squeeze(-1)

    def entropy(self):
        log_probs = jax.nn.log_softmax(self.logits, axis=-1)
        probabilities = jax.nn.softmax(self.logits, axis=-1)
        return -(probabilities * log_probs).sum(axis=-1)
