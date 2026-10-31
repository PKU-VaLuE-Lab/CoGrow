"""Check endpoint telemetry against evaluator routing, stopping and scoring."""
import json
from types import SimpleNamespace
from typing import Any, NamedTuple
import unittest

from craftax.craftax_env import make_craftax_env_from_name
import jax
import jax.numpy as jnp
import numpy as np

from beat.craftax.adaptive import make_tree_evaluator
from beat.craftax.diagnostics import STATE_NAMES, summarize_evaluation_endpoints
from beat.craftax.model import PhaseActorCritic


class Target(NamedTuple):
    end: Any


class EndpointEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use actual Craftax state fields with a controlled transition function
        # so death, entry satisfaction, success and both limits are all covered.
        environment = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
        _, state = environment.reset(jax.random.PRNGKey(0), environment.default_params)
        cls.states = jax.tree.map(lambda x: jnp.repeat(x[None], 5, axis=0), state)
        cls.states = cls.states.replace(
            player_level=jnp.asarray([0, 1, 0, 0, 0]),
            player_health=jnp.asarray([1., 9., 9., 9., 9.]),
            player_food=jnp.full(5, 9), timestep=jnp.zeros(5, dtype=jnp.int32),
            inventory=cls.states.inventory.replace(wood=jnp.arange(5)),
        )

        class Environment:
            def step(self, key, state, action, params):
                tick = state.timestep + 1
                health = state.player_health - (state.inventory.wood == 0)
                state = state.replace(
                    timestep=tick, player_health=health,
                    player_food=state.player_food - action,
                    player_level=jnp.where((state.inventory.wood == 2) & (tick >= 2),
                                           1, state.player_level),
                )
                done = (health <= 0) | ((state.inventory.wood == 4) & (tick >= 1))
                return jnp.zeros(3), state, jnp.asarray(0.), done, {}

        def advance(states, ids, end):
            complete = states.player_level >= 1
            return (jnp.where(complete, 1, ids),
                    jnp.ones((ids.shape[0], 1), dtype=bool), complete[:, None])

        runtime = SimpleNamespace(skills=[{"name": "goal"}],
            advance_with_events=advance, goal_complete=lambda states: states.player_level >= 1)
        network = PhaseActorCritic(action_dim=2, skill_count=1, layer_width=4)
        cls.parameters = network.init(jax.random.PRNGKey(2), jnp.zeros((5, 3)), jnp.zeros(5, dtype=jnp.int32))
        options = dict(environment=Environment(), environment_params=None,
            network=network, observe=lambda state: jnp.asarray(
                [state.player_health, state.player_food, state.timestep], dtype=jnp.float32),
            runtime=runtime, deterministic=False)
        cls.evaluators = {limit: make_tree_evaluator(**options, max_steps=limit, record_endpoints=True)
                          for limit in (1, 2, 4)}
        cls.baseline = staticmethod(make_tree_evaluator(**options, max_steps=4))
        cls.arguments = (cls.parameters, jax.random.PRNGKey(5), cls.states,
                         jnp.zeros(5, dtype=jnp.int32), Target(jnp.asarray(0)))
        cls.endpoint_run = cls.evaluators[4](*cls.arguments)

    def test_telemetry_preserves_every_scoring_field_and_reports_endings(self):
        baseline = self.baseline(*self.arguments)
        for original, diagnosed in zip(baseline, self.endpoint_run.evaluation):
            np.testing.assert_array_equal(original, diagnosed)
        np.testing.assert_array_equal(self.endpoint_run.evaluation.steps, [1, 0, 2, 4, 1])
        np.testing.assert_array_equal(self.endpoint_run.evaluation.success, [False, True, True, False, False])
        summary = summarize_evaluation_endpoints(self.endpoint_run, ["goal"])
        self.assertEqual(summary["action_required_episodes"], 4)
        self.assertEqual(summary["entry_satisfied_episodes"], 1)
        self.assertEqual(summary["success_after_action"]["episodes"], 1)
        self.assertEqual(summary["failure"]["episodes"], 3)
        self.assertEqual(summary["failure_endings"], dict(
            nonpositive_health=1, environment_ended_alive=1, evaluation_limit_alive=1))
        self.assertEqual(summary["failure_by_phase"][0]["phase"], "goal")
        json.dumps(summary, allow_nan=False)

    def test_endpoint_values_freeze_when_each_episode_stops(self):
        after_one = self.evaluators[1](*self.arguments)
        after_two = self.evaluators[2](*self.arguments)
        for index in (0, 1, 4):
            np.testing.assert_array_equal(after_one.terminal_state_values[index],
                                          self.endpoint_run.terminal_state_values[index])
        np.testing.assert_array_equal(after_two.terminal_state_values[2],
                                      self.endpoint_run.terminal_state_values[2])
        self.assertEqual(float(self.endpoint_run.terminal_state_values[0, STATE_NAMES.index("player_health")]), 0.)

    def test_already_satisfied_entries_are_excluded_without_nan_groups(self):
        states = self.states.replace(player_level=jnp.ones(5, dtype=jnp.int32))
        arguments = (*self.arguments[:2], states, *self.arguments[3:])
        run = self.evaluators[4](*arguments)
        np.testing.assert_array_equal(run.evaluation.steps, np.zeros(5))
        summary = summarize_evaluation_endpoints(run, ["goal"])
        self.assertEqual(summary["entry_satisfied_episodes"], 5)
        self.assertEqual(summary["failure"], {"episodes": 0})
        self.assertEqual(summary["success_after_action"], {"episodes": 0})
        self.assertEqual(summary["failure_by_phase"], [])
        json.dumps(summary, allow_nan=False)

    def test_tree_exit_without_immutable_goal_is_still_a_failure(self):
        run = self.endpoint_run._replace(evaluation=self.endpoint_run.evaluation._replace(
            phase_ids=self.endpoint_run.evaluation.phase_ids.at[3].set(1)))
        summary = summarize_evaluation_endpoints(run, ["goal"])
        self.assertEqual(summary["failure"]["episodes"], 3)
        self.assertEqual(summary["failure_by_phase"][1]["phase"], "tree_exit_without_final_goal")
        self.assertEqual(summary["failure_by_phase"][1]["episodes"], 1)


if __name__ == "__main__":
    unittest.main()
