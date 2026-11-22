"""One shared PPO policy conditioned on fixed reward-machine text vectors."""

from __future__ import annotations

from typing import Any

from flax import linen as nn
from flax.linen.initializers import constant, orthogonal
import jax.numpy as jnp
import numpy as np


class ArmFmActorCritic(nn.Module):
    """A single actor/critic body; state language vectors are not parameters."""

    action_dim: int
    skill_count: int
    state_embeddings: tuple[tuple[float, ...], ...]
    layer_width: int = 512

    @nn.compact
    def __call__(self, observations: Any, state_ids: Any) -> tuple[Any, Any]:
        embeddings = jnp.asarray(self.state_embeddings, dtype=jnp.float32)
        if embeddings.shape[0] != self.skill_count:
            raise ValueError("state embedding count must equal reward-machine state count")
        context = embeddings[state_ids]
        conditioned = jnp.concatenate((observations, context), axis=-1)
        actor = nn.tanh(
            nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="actor_input",
            )(conditioned)
        )
        critic = nn.tanh(
            nn.Dense(
                self.layer_width,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
                name="critic_input",
            )(conditioned)
        )
        for depth in range(2):
            actor = nn.tanh(
                nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                    name=f"actor_hidden_{depth}",
                )(actor)
            )
            critic = nn.tanh(
                nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                    name=f"critic_hidden_{depth}",
                )(critic)
            )
        logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_output",
        )(actor)
        values = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="critic_output",
        )(critic)
        return logits, jnp.squeeze(values, axis=-1)


def initialize_arm_fm_params(
    network: ArmFmActorCritic,
    rng: Any,
    observation_size: int,
    base_params: Any = None,
) -> Any:
    """Initialize from the accepted base policy, with zero text-input weights."""

    initialized = network.init(
        rng,
        jnp.zeros((1, observation_size), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.int32),
    )
    if base_params is None:
        return initialized

    current = initialized["params"]
    previous = base_params["params"]
    source_by_target = {
        "actor_input": "Dense_0",
        "actor_hidden_0": "Dense_1",
        "actor_hidden_1": "Dense_2",
        "actor_output": "Dense_3",
        "critic_input": "Dense_4",
        "critic_hidden_0": "Dense_5",
        "critic_hidden_1": "Dense_6",
        "critic_output": "Dense_7",
    }
    for target, source in source_by_target.items():
        if source not in previous:
            raise ValueError(f"initial checkpoint lacks {source}")
        source_kernel = jnp.asarray(previous[source]["kernel"])
        target_kernel = current[target]["kernel"]
        if target in {"actor_input", "critic_input"}:
            target_kernel = jnp.zeros_like(target_kernel)
        rows = min(source_kernel.shape[0], target_kernel.shape[0])
        columns = min(source_kernel.shape[1], target_kernel.shape[1])
        # The remainder stays zero: state language conditioning is present from
        # frame zero but does not perturb the common base policy initially.
        current[target]["kernel"] = target_kernel.at[:rows, :columns].set(
            source_kernel[:rows, :columns]
        )
        current[target]["bias"] = jnp.asarray(previous[source]["bias"])
    return initialized
