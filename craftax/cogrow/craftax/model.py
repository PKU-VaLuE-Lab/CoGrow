"""Phase-conditioned actor-critic shared by CoGrow and fixed-prior ablations."""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal


class SkillDense(nn.Module):
    """Dense layer with one parameter set per skill."""

    skill_count: int
    features: int
    gain: float

    @nn.compact
    def __call__(self, inputs: Any, skill_ids: Any) -> Any:
        input_width = int(inputs.shape[-1])

        def initialize_kernel(
            key: Any,
            shape: tuple[int, ...],
            dtype: Any = jnp.float32,
        ) -> Any:
            keys = jax.random.split(key, shape[0])
            return jax.vmap(
                lambda item: orthogonal(self.gain)(
                    item,
                    shape[1:],
                    dtype,
                )
            )(keys)

        kernels = self.param(
            "kernel",
            initialize_kernel,
            (self.skill_count, input_width, self.features),
        )
        biases = self.param(
            "bias",
            constant(0.0),
            (self.skill_count, self.features),
        )
        # Multiply shared batches before routing, avoiding a full kernel copy
        # per sample (8 GiB for one 8192 x 512 x 512 minibatch).
        outputs = jnp.einsum("...i,kij->...kj", inputs, kernels)
        selected = jnp.take_along_axis(
            outputs, skill_ids[..., None, None], axis=-2
        )[..., 0, :]
        return selected + biases[skill_ids]


def initial_memory(network: Any, batch_size: int) -> Any:
    if getattr(network, "architecture", None) == "gru_memory":
        return tuple(jnp.zeros((batch_size, 128), dtype=jnp.float32) for _ in range(2))
    return ()


def apply_policy(network: Any, parameters: Any, observations: Any, skill_ids: Any,
                 memory: Any = (), episode_starts: Any = None) -> Any:
    if getattr(network, "architecture", None) == "gru_memory":
        return network.apply(parameters, observations, skill_ids, memory, episode_starts)
    logits, values = network.apply(parameters, observations, skill_ids)
    return logits, values, memory


class ResetGRU(nn.Module):
    @nn.compact
    def __call__(self, carry: Any, inputs: Any) -> Any:
        values, episode_starts = inputs
        carry = jnp.where(episode_starts[..., None], 0.0, carry)
        return nn.GRUCell(128)(carry, values)


class PhaseActorCritic(nn.Module):
    """Use shared MLP/CNN/memory encoders or independent phase experts."""

    action_dim: int
    skill_count: int
    layer_width: int = 512
    architecture: str = "first_layer_shared"

    @nn.compact
    def __call__(
        self,
        observations: Any,
        skill_ids: Any,
        memory: Any = None,
        episode_starts: Any = None,
    ) -> Any:
        if self.architecture in ("first_layer_shared", "gru_memory"):
            actor = nn.tanh(
                nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                    name="actor_shared",
                )(observations)
            )
            critic = nn.tanh(
                nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                    name="critic_shared",
                )(observations)
            )
            expert_depths = 2
        elif self.architecture == "scene_cnn":
            from craftax.craftax.envs.craftax_symbolic_env import get_map_obs_shape

            scene_shape = get_map_obs_shape()
            scene_size = int(np.prod(scene_shape))
            scene = observations[..., :scene_size].reshape(
                observations.shape[:-1] + scene_shape
            )
            tail = observations[..., scene_size:]
            encoded = []
            for branch in ("actor", "critic"):
                values = scene
                for depth in range(2):
                    values = nn.tanh(
                        nn.Conv(
                            32,
                            (3, 3),
                            padding="SAME",
                            kernel_init=orthogonal(np.sqrt(2)),
                            bias_init=constant(0.0),
                            name=f"{branch}_scene_{depth}",
                        )(values)
                    )
                values = values.reshape(observations.shape[:-1] + (-1,))
                values = jnp.concatenate((values, tail), axis=-1)
                encoded.append(nn.tanh(nn.Dense(
                    self.layer_width,
                    kernel_init=orthogonal(np.sqrt(2)),
                    bias_init=constant(0.0),
                    name=f"{branch}_shared",
                )(values)))
            actor, critic = encoded
            expert_depths = 2
        elif self.architecture == "zero_shared":
            actor = observations
            critic = observations
            expert_depths = 3
        else:
            raise ValueError(self.architecture)
        if self.architecture == "gru_memory":
            single_step = observations.ndim == 2
            if memory is None:
                memory = initial_memory(self, observations.shape[-2])
            scan_gru = nn.scan(ResetGRU, variable_broadcast="params",
                               split_rngs={"params": False}, in_axes=0, out_axes=0)
            encoded, next_memory = [], []
            for index, (name, values) in enumerate((("actor", actor), ("critic", critic))):
                sequence = values[None] if single_step else values
                starts = (jnp.zeros(sequence.shape[:-1], dtype=bool)
                          if episode_starts is None else
                          episode_starts[None] if single_step else episode_starts)
                carry, history = scan_gru(name=f"{name}_memory")(
                    memory[index], (sequence, starts))
                next_memory.append(carry)
                encoded.append(jnp.concatenate((values, history[0] if single_step else history), axis=-1))
            actor, critic = encoded
        for depth in range(expert_depths):
            actor = nn.tanh(
                SkillDense(
                    self.skill_count,
                    self.layer_width,
                    np.sqrt(2),
                    name=f"actor_expert_{depth}",
                )(actor, skill_ids)
            )
            critic = nn.tanh(
                SkillDense(
                    self.skill_count,
                    self.layer_width,
                    np.sqrt(2),
                    name=f"critic_expert_{depth}",
                )(critic, skill_ids)
            )
        logits = SkillDense(
            self.skill_count,
            self.action_dim,
            0.01,
            name="actor_output",
        )(actor, skill_ids)
        values = SkillDense(
            self.skill_count,
            1,
            1.0,
            name="critic_output",
        )(critic, skill_ids)
        values = jnp.squeeze(values, axis=-1)
        if self.architecture == "gru_memory":
            return logits, values, tuple(next_memory)
        return logits, values


def initialize_phase_params(
    network: PhaseActorCritic,
    rng: Any,
    observation_size: int,
    base_params: Any = None,
) -> Any:
    """Initialize phase heads, optionally cloning one three-layer policy."""

    initialized = network.init(
        rng,
        jnp.zeros((1, observation_size), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.int32),
    )
    if base_params is None:
        return initialized

    current = initialized["params"]
    previous = base_params["params"]

    def copy_shared(target: str, source: str) -> None:
        source_kernel = jnp.asarray(previous[source]["kernel"])
        kernel = jnp.zeros_like(current[target]["kernel"])
        current[target]["kernel"] = kernel.at[: source_kernel.shape[0]].set(
            source_kernel
        )
        current[target]["bias"] = jnp.asarray(previous[source]["bias"])

    def copy_expert(target: str, source: str) -> None:
        source_kernel = jnp.asarray(previous[source]["kernel"])
        kernel = jnp.zeros_like(current[target]["kernel"])
        kernel = kernel.at[:, : source_kernel.shape[0]].set(source_kernel)
        current[target]["kernel"] = kernel
        current[target]["bias"] = jnp.broadcast_to(
            jnp.asarray(previous[source]["bias"]),
            current[target]["bias"].shape,
        )

    if network.architecture == "first_layer_shared":
        copy_shared("actor_shared", "Dense_0")
        copy_shared("critic_shared", "Dense_4")
        actor_offset = 1
        critic_offset = 5
        expert_depths = 2
    elif network.architecture == "zero_shared":
        actor_offset = 0
        critic_offset = 4
        expert_depths = 3
    else:
        raise ValueError(network.architecture)
    for depth in range(expert_depths):
        copy_expert(f"actor_expert_{depth}", f"Dense_{depth + actor_offset}")
    copy_expert("actor_output", "Dense_3")
    for depth in range(expert_depths):
        copy_expert(f"critic_expert_{depth}", f"Dense_{depth + critic_offset}")
    copy_expert("critic_output", "Dense_7")
    return initialized
