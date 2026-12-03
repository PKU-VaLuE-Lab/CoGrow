"""JAX PPO minibatch updates and generalized advantages for Full Craftax."""
from __future__ import annotations

from typing import Any

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp


def categorical_log_prob(logits: Any, actions: Any) -> Any:
    return jnp.take_along_axis(
        jax.nn.log_softmax(logits),
        actions[..., None],
        axis=-1,
    )[..., 0]


def categorical_entropy(logits: Any) -> Any:
    log_probabilities = jax.nn.log_softmax(logits)
    probabilities = jax.nn.softmax(logits)
    return -(probabilities * log_probabilities).sum(axis=-1)


def sequence_minibatches(values: Any, permutation: Any, num_minibatches: int) -> Any:
    """Shuffle environments while retaining each complete time sequence."""
    return jax.tree.map(
        lambda value: value[:, permutation].reshape(
            (value.shape[0], num_minibatches, -1) + value.shape[2:]
        ).swapaxes(0, 1), values)


def generalized_advantages(trajectory, last_value, config):
    def gae_step(
        carry: tuple[Any, Any],
        transition: Any,
    ) -> tuple[tuple[Any, Any], Any]:
        gae, next_value = carry
        not_done = 1.0 - transition.done.astype(jnp.float32)
        delta = (
            transition.reward
            + float(config["gamma"]) * next_value * not_done
            - transition.value
        )
        gae = (
            delta
            + float(config["gamma"])
            * float(config["gae_lambda"])
            * not_done
            * gae
        )
        return (gae, transition.value), gae

    _, advantages = jax.lax.scan(
        gae_step,
        (jnp.zeros_like(last_value), last_value),
        trajectory,
        reverse=True,
    )
    return advantages


def make_ppo_update(network, config, apply_policy):
    """Build the update for the selected feedforward or recurrent controller."""
    num_envs = int(config["num_envs"])
    rollout_steps = int(config["rollout_steps"])
    batch_size = num_envs * rollout_steps
    num_minibatches = int(config["num_minibatches"])
    minibatch_size = batch_size // num_minibatches
    recurrent = getattr(network, "architecture", None) == "gru_memory"

    def update_ppo(
        train_state: TrainState,
        rng: Any,
        trajectory: Any,
        advantages: Any,
        targets: Any,
        rollout_memory: Any,
    ) -> tuple[TrainState, Any, tuple[Any, ...]]:
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std() + 1e-8)

        def update_epoch(
            state_and_rng: tuple[TrainState, Any],
            unused: Any,
        ) -> tuple[tuple[TrainState, Any], Any]:
            del unused
            state, key = state_and_rng
            key, permutation_key = jax.random.split(key)
            permutation = jax.random.permutation(
                permutation_key,
                num_envs if recurrent else batch_size,
            )
            if recurrent:
                shuffled = sequence_minibatches(
                    (trajectory, advantages, targets), permutation, num_minibatches)
                memories = jax.tree.map(
                    lambda value: jax.lax.stop_gradient(value)[permutation].reshape(
                        (num_minibatches, num_envs // num_minibatches) + value.shape[1:]),
                    rollout_memory)
            else:
                shuffled = jax.tree.map(
                    lambda value: value.reshape(
                        (batch_size,) + value.shape[2:]
                    )[permutation].reshape(
                        (num_minibatches, minibatch_size) + value.shape[2:]
                    ),
                    (trajectory, advantages, targets),
                )
                memories = ()

            def update_minibatch(
                current: TrainState,
                minibatch: tuple[Any, ...],
            ) -> tuple[TrainState, Any]:
                transitions, minibatch_advantages, minibatch_targets, memory = (
                    minibatch
                )

                def loss(parameters: Any) -> tuple[Any, tuple[Any, ...]]:
                    episode_starts = (jnp.concatenate((
                        jnp.zeros_like(transitions.done[:1]), transitions.done[:-1]), axis=0)
                        if recurrent else None)
                    logits, values, _ = apply_policy(
                        network, parameters,
                        transitions.observation,
                        transitions.skill_id,
                        memory, episode_starts,
                    )
                    log_prob = categorical_log_prob(
                        logits,
                        transitions.action,
                    )
                    value_clipped = transitions.value + jnp.clip(
                        values - transitions.value,
                        -float(config["clip_eps"]),
                        float(config["clip_eps"]),
                    )
                    value_loss = 0.5 * jnp.maximum(
                        jnp.square(values - minibatch_targets),
                        jnp.square(value_clipped - minibatch_targets),
                    ).mean()
                    ratio = jnp.exp(log_prob - transitions.log_prob)
                    actor_loss = -jnp.minimum(
                        ratio * minibatch_advantages,
                        jnp.clip(
                            ratio,
                            1.0 - float(config["clip_eps"]),
                            1.0 + float(config["clip_eps"]),
                        )
                        * minibatch_advantages,
                    ).mean()
                    entropy = categorical_entropy(logits).mean()
                    total = (
                        actor_loss
                        + float(config["value_coef"]) * value_loss
                        - float(config["entropy_coef"]) * entropy
                    )
                    return total, (actor_loss, value_loss, entropy)

                (total_loss, auxiliary), gradients = jax.value_and_grad(
                    loss,
                    has_aux=True,
                )(current.params)
                return current.apply_gradients(grads=gradients), (
                    total_loss,
                    *auxiliary,
                )

            state, losses = jax.lax.scan(
                update_minibatch,
                state,
                (*shuffled, memories),
            )
            return (state, key), losses

        (train_state, rng), losses = jax.lax.scan(
            update_epoch,
            (train_state, rng),
            None,
            length=int(config["update_epochs"]),
        )
        return train_state, rng, tuple(value.mean() for value in losses)

    return update_ppo
