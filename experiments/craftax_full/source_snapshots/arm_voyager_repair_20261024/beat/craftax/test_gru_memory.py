"""Targeted checks for recurrent PPO history, reset and head inheritance."""

import unittest

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.model import PhaseActorCritic, apply_policy, initial_memory
from beat.craftax.train import RunnerState, make_train_step, sequence_minibatches
from beat.craftax.tree import apply_split, make_initial_curriculum, remap_phase_heads


class GRUMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = PhaseActorCritic(7, 2, layer_width=16, architecture="gru_memory")
        cls.observations = jax.random.normal(jax.random.PRNGKey(1), (64, 4, 12))
        cls.ids = jnp.broadcast_to((jnp.arange(64) >= 20)[:, None], (64, 4)).astype(jnp.int32)
        cls.memory = initial_memory(cls.network, 4)
        cls.params = cls.network.init(jax.random.PRNGKey(2), cls.observations[0], cls.ids[0])

    def test_sequence_matches_steps_and_shuffled_minibatches(self):
        starts = jnp.zeros((64, 4), dtype=bool).at[31, 1].set(True).at[12, 3].set(True)
        initial = tuple(jax.random.normal(jax.random.PRNGKey(10 + index), (4, 128))
                        for index in range(2))
        sequence = apply_policy(self.network, self.params, self.observations,
                                self.ids, initial, starts)

        def step(memory, inputs):
            logits, values, memory = apply_policy(self.network, self.params, *inputs[:2],
                                                  memory, inputs[2])
            return memory, (logits, values)

        memory, (logits, values) = jax.lax.scan(
            step, initial, (self.observations, self.ids, starts))
        for actual, expected in zip(jax.tree.leaves(sequence), jax.tree.leaves((logits, values, memory))):
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)

        permutation = jnp.asarray([2, 0, 3, 1])
        batches = sequence_minibatches((self.observations, self.ids, starts), permutation, 2)
        expected = sequence_minibatches((sequence[0], sequence[1]), permutation, 2)
        memories = jax.tree.map(lambda value: value[permutation].reshape(2, 2, 128), initial)
        for index in range(2):
            actual = apply_policy(self.network, self.params, batches[0][index], batches[1][index],
                                  tuple(value[index] for value in memories), batches[2][index])
            for got, want in zip(actual[:2], (value[index] for value in expected)):
                np.testing.assert_allclose(got, want, atol=1e-6, rtol=1e-5)

    def test_history_gradient_and_reset_boundary(self):
        observations = self.observations[:4]
        starts = jnp.zeros((4, 4), dtype=bool)

        def final_value(inputs, episode_starts):
            return apply_policy(self.network, self.params, inputs, self.ids[:4],
                                self.memory, episode_starts)[1][-1].sum()

        gradient = jax.grad(final_value)(observations, starts)
        self.assertGreater(float(jnp.linalg.norm(gradient[0])), 1e-6)
        reset_gradient = jax.grad(final_value)(observations, starts.at[2].set(True))
        np.testing.assert_array_equal(reset_gradient[:2], 0)
        self.assertGreater(float(jnp.linalg.norm(reset_gradient[2])), 1e-6)

    def test_feedforward_helper_is_unchanged(self):
        network = PhaseActorCritic(7, 2, layer_width=16)
        params = network.init(jax.random.PRNGKey(2), self.observations[0], self.ids[0])
        expected = network.apply(params, self.observations[0], self.ids[0])
        actual = apply_policy(network, params, self.observations[0], self.ids[0])
        for got, want in zip(actual[:2], expected):
            np.testing.assert_array_equal(got, want)
        self.assertEqual(initial_memory(network, 4), ())
        self.assertEqual(actual[2], ())

    def test_split_copies_heads_and_preserves_memory_adam(self):
        skill = dict(name="navigate", success_condition=dict(type="player_level_at_least", level=1),
                     reward=dict(progress=dict(type="player_level", target=1)))
        _, sources = apply_split(make_initial_curriculum([skill]), dict(
            target_phase="navigate", composition="seqand",
            children=[{**skill, "name": "approach"}, {**skill, "name": "descend"}]))
        network = PhaseActorCritic(7, 1, layer_width=16, architecture="gru_memory")
        params = network.init(jax.random.PRNGKey(3), self.observations[0], self.ids[0])
        state = TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(1e-3))
        state = state.apply_gradients(grads=jax.tree.map(jnp.ones_like, state.params))
        remapped = remap_phase_heads((state.params, state.opt_state), 1, sources)
        for old, new in zip(jax.tree.leaves((state.params, state.opt_state)), jax.tree.leaves(remapped)):
            if old.shape == new.shape:
                np.testing.assert_array_equal(new, old)
            else:
                np.testing.assert_array_equal(new, jnp.repeat(old, 2, axis=0))
        outputs = [apply_policy(self.network, remapped[0], self.observations[0],
                                jnp.full(4, index), self.memory) for index in (0, 1)]
        for first, second in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1])):
            np.testing.assert_array_equal(first, second)

    def test_train_step_preserves_rollout_memory_without_double_bootstrap(self):
        class Environment:
            def reset(self, key, params):
                state = jnp.asarray(0.0)
                return state[None], state

            def step(self, key, state, action, params):
                state = state + 1
                return state[None], state, state, state >= 3, {}

        network = PhaseActorCritic(2, 1, layer_width=8, architecture="gru_memory")
        observe = lambda state: jnp.stack((state, state * state))
        states = jnp.asarray([0.0, 1.0, 2.0, 0.0])
        ids = jnp.zeros(4, dtype=jnp.int32)
        observations = jax.vmap(observe)(states)
        params = network.init(jax.random.PRNGKey(4), observations, ids)
        memory = initial_memory(network, 4)
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(1e-3))
        runner = RunnerState(states, observations, ids, states, jnp.zeros(4, dtype=bool),
                             jax.random.PRNGKey(5), memory)
        config = dict(num_envs=4, rollout_steps=4, num_minibatches=2, reset_ratio=1,
                      update_epochs=2, clip_eps=0.2, value_coef=0.5, entropy_coef=0.01,
                      frontier_reset_probability=0.0, gamma=0.99, gae_lambda=0.8,
                      add_native_reward=True)
        train_step = make_train_step(
            environment=Environment(), environment_params=None, network=network, observe=observe,
            advance_satisfied=lambda state, skill_ids, target: skill_ids,
            skill_reward=lambda before, after, skill_ids: jnp.zeros(skill_ids.shape),
            goal_complete=lambda state: jnp.zeros(state.shape, dtype=bool), config=config)
        updated, runner, metrics = train_step(train_state, runner, jnp.asarray(0))
        for _ in range(4):
            _, _, memory = apply_policy(network, params, jax.vmap(observe)(states), ids, memory)
            terminal = states + 1 >= 3
            states = jnp.where(terminal, 0.0, states + 1)
            memory = jax.tree.map(lambda value: jnp.where(terminal[:, None], 0.0, value), memory)
        for got, want in zip(runner.memory, memory):
            np.testing.assert_allclose(got, want, atol=1e-6)
        self.assertEqual(int(metrics["frames"]), 16)
        self.assertTrue(all(np.isfinite(value).all() for value in jax.tree.leaves(metrics)))
        self.assertTrue(any(not np.array_equal(before, after) for before, after in zip(
            jax.tree.leaves(params["params"]["actor_memory"]),
            jax.tree.leaves(updated.params["params"]["actor_memory"]))))


if __name__ == "__main__":
    unittest.main()
