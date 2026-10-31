"""Checks for the training-only surface first-visit exploration reward."""

from typing import Any, NamedTuple
import unittest

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.model import PhaseActorCritic
from beat.craftax.train import RunnerState, first_visit_reward, initial_visited, make_train_step


class State(NamedTuple):
    player_position: Any
    player_level: Any
    timestep: Any


class FirstVisitRewardTest(unittest.TestCase):
    def test_first_repeat_floor_terminal_and_decay(self):
        before = State(jnp.tile(jnp.asarray([5, 5]), (6, 1)),
                       jnp.asarray([0, 0, 0, 1, 0, 0]), jnp.zeros(6, dtype=jnp.int32))
        after = before._replace(
            player_position=jnp.tile(jnp.asarray([5, 6]), (6, 1)).at[5, 1].set(5),
            player_level=jnp.asarray([0, 0, 0, 0, 1, 0]))
        visited = initial_visited(before, True).at[1, 5, 6].set(True)
        terminal = jnp.asarray([False, False, True, False, False, False])
        for frames, first_reward in ((0, 0.005), (200_000_000, 0.0025),
                                     (400_000_000, 0.0), (800_000_000, 0.0)):
            reward, updated = first_visit_reward(before, after, visited, terminal,
                                                 frames, 0.005, 400_000_000)
            np.testing.assert_allclose(reward, [first_reward, 0, 0, 0, 0, 0], atol=1e-9)
            repeated, _ = first_visit_reward(after, after, updated, terminal,
                                             frames, 0.005, 400_000_000)
            np.testing.assert_array_equal(repeated, 0)
        self.assertEqual(initial_visited(None, False), ())

    def test_rollout_handoff_persistence_and_fresh_frontier_resets(self):
        class Environment:
            def reset(self, key, params):
                state = State(jnp.asarray([5, 5]), jnp.asarray(0), jnp.asarray(0))
                return jnp.zeros(1), state

            def step(self, key, state, action, params):
                time = state.timestep + 1
                column = jnp.asarray([5, 6, 5, 6, 7])[time]
                state = state._replace(player_position=jnp.stack((jnp.asarray(5), column)), timestep=time)
                return time[None].astype(float), state, jnp.asarray(0.0), time >= 4, {}

        network = PhaseActorCritic(2, 2, layer_width=4)
        states = State(jnp.tile(jnp.asarray([5, 5]), (2, 1)), jnp.zeros(2, dtype=jnp.int32),
                       jnp.zeros(2, dtype=jnp.int32))
        ids = jnp.zeros(2, dtype=jnp.int32)
        observation = jnp.zeros((2, 1))
        params = network.init(jax.random.PRNGKey(0), observation, ids)
        train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(1e-3))
        initial = RunnerState(states, observation, ids, states, jnp.zeros(2, dtype=bool),
                              jax.random.PRNGKey(1), visited=initial_visited(states, True))
        config = dict(num_envs=2, rollout_steps=2, num_minibatches=1, reset_ratio=1,
                      update_epochs=1, clip_eps=0.2, value_coef=0.5, entropy_coef=0.01,
                      frontier_reset_probability=0.0, gamma=0.99, gae_lambda=0.8,
                      first_visit_reward_scale=0.005, first_visit_decay_frames=400_000_000)
        step = make_train_step(
            environment=Environment(), environment_params=None, network=network,
            observe=lambda state: state.timestep[None].astype(float),
            advance_satisfied=lambda state, skill_ids, target: jnp.where(state.timestep >= 1, 1, skill_ids),
            skill_reward=lambda before, after, skill_ids: jnp.zeros(skill_ids.shape),
            goal_complete=lambda state: jnp.zeros(state.player_level.shape, dtype=bool), config=config)
        for replay in (0.0, 1.0):
            updated, runner, metrics = step(train_state, initial, jnp.asarray(1), replay, jnp.asarray(0))
            self.assertAlmostEqual(float(metrics["mean_reward"]), 0.0025)
            np.testing.assert_array_equal(runner.visited.sum(axis=(1, 2)), [2, 2])
            np.testing.assert_array_equal(runner.skill_ids, [1, 1])
            _, runner, metrics = step(updated, runner, jnp.asarray(1), replay, jnp.asarray(4))
            self.assertEqual(float(metrics["mean_reward"]), 0.0)
            np.testing.assert_array_equal(runner.visited.sum(axis=(1, 2)), [1, 1])
            np.testing.assert_array_equal(runner.visited[:, 5, 6 if replay else 5], [True, True])
        _, _, metrics = step(train_state, initial, jnp.asarray(1), 0.0, jnp.asarray(400_000_000))
        self.assertEqual(float(metrics["mean_reward"]), 0.0)


if __name__ == "__main__":
    unittest.main()
