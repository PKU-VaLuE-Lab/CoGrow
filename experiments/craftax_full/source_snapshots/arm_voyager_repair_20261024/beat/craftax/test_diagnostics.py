"""Check which observable outcomes count in the planner's action diagnostics."""
import json
import unittest

from craftax.craftax.constants import Action
from craftax.craftax_env import make_craftax_env_from_name
import jax
import jax.numpy as jnp
import numpy as np

from beat.craftax.diagnostics import (
    ACTION_NAMES, COUNT_NAMES, empty_diagnostics, summarize_diagnostics,
    summarize_step,
)


class ActionDiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        environment = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
        _, state = environment.reset(jax.random.PRNGKey(0), environment.default_params)
        cls.state = state.replace(
            player_level=jnp.asarray(0),
            is_sleeping=jnp.asarray(False), is_resting=jnp.asarray(False),
            player_projectiles=state.player_projectiles.replace(
                mask=jnp.zeros_like(state.player_projectiles.mask)),
        )

        def summarize(before, after, actions):
            ids = jnp.zeros(actions.shape, dtype=jnp.int32)
            false = jnp.zeros(actions.shape, dtype=bool)
            zeros = jnp.zeros(actions.shape)
            return summarize_step(before, after, ids, ids, actions, zeros, zeros,
                zeros, zeros, false, false, false, jnp.asarray(0), 1)

        cls.summarize = staticmethod(jax.jit(summarize))

    def no_effect(self, before, after, action=Action.DO):
        before, after = [jax.tree.map(lambda x: x[None], state) for state in (before, after)]
        result = self.summarize(before, after, jnp.asarray([action.value]))
        return int(result["no_effect_action_counts"][0, action.value])

    def test_inactive_projectile_motion_is_not_an_outcome(self):
        # Craftax advances the stored positions even for inactive projectiles.
        projectile = self.state.player_projectiles
        after = self.state.replace(player_projectiles=projectile.replace(
            position=projectile.position + 1))
        self.assertEqual(self.no_effect(self.state, after), 1)

    def test_active_projectile_motion_and_spawn_are_outcomes(self):
        projectile = self.state.player_projectiles
        active = self.state.replace(player_projectiles=projectile.replace(
            mask=projectile.mask.at[0, 0].set(True)))
        moved = active.replace(player_projectiles=active.player_projectiles.replace(
            position=active.player_projectiles.position.at[0, 0, 0].add(1)))
        self.assertEqual(self.no_effect(active, moved), 0)
        self.assertEqual(self.no_effect(self.state, active), 0)
        self.assertEqual(self.no_effect(active, self.state), 0)

    def test_real_interaction_and_blocked_movement_remain_distinguishable(self):
        gained = self.state.replace(inventory=self.state.inventory.replace(
            wood=self.state.inventory.wood + 1))
        moved = self.state.replace(player_position=self.state.player_position + jnp.asarray([0, 1]))
        self.assertEqual(self.no_effect(self.state, self.state), 1)
        self.assertEqual(self.no_effect(self.state, gained), 0)
        self.assertEqual(self.no_effect(self.state, self.state, Action.RIGHT), 1)
        self.assertEqual(self.no_effect(self.state, moved, Action.RIGHT), 0)

    def test_sleeping_attempts_are_excluded(self):
        sleeping = self.state.replace(is_sleeping=jnp.asarray(True))
        self.assertEqual(self.no_effect(sleeping, sleeping), 0)


class ActionSummaryTest(unittest.TestCase):
    @staticmethod
    def make_window(skill_count=1):
        window = {key: np.array(value) for key, value in
                  empty_diagnostics(skill_count, 2).items()}
        hidden = Action.MAKE_IRON_SWORD
        excluded = (Action.NOOP, Action.SLEEP, Action.REST)
        ranked = [action for action in Action if action not in (*excluded, hidden)][:10]
        for action in ranked:
            window["action_counts"][0, action.value] = 100
            window["awake_action_counts"][0, action.value] = 1
        for action, sampled, awake in (
            (hidden, 5, 4), (Action.NOOP, 7, 3),
            (Action.SLEEP, 8, 2), (Action.REST, 9, 1),
        ):
            window["action_counts"][0, action.value] = sampled
            window["awake_action_counts"][0, action.value] = awake
        window["no_effect_action_counts"][0, hidden.value] = 1
        window["counts"][0, COUNT_NAMES.index("frames")] = 1029
        window["counts"][0, COUNT_NAMES.index("sleeping")] = 1009
        window["floor_counts"][0, 0] = 1029
        return window

    def test_ranked_out_actions_have_exact_awake_frequency(self):
        window = self.make_window()
        before = {key: value.copy() for key, value in window.items()}
        row = summarize_diagnostics(window, ["phase"])[0]
        self.assertNotIn("MAKE_IRON_SWORD", [a["action"] for a in row["top_actions"]])
        self.assertEqual(row["sampled_awake_attempts"], 20)
        self.assertEqual(row["awake_action_counts"]["MAKE_IRON_SWORD"], 4)
        self.assertEqual(row["awake_action_counts"]["LEVEL_UP_STRENGTH"], 0)
        self.assertEqual(set(row["awake_action_counts"]), set(ACTION_NAMES))
        self.assertEqual(row["no_effect_proxy"]["eligible_awake_attempts"], 14)
        self.assertEqual(row["awake_action_counts"]["MAKE_IRON_SWORD"] /
                         row["sampled_awake_attempts"], .2)
        self.assertEqual(json.loads(json.dumps(row)), row)
        for key in window:
            np.testing.assert_array_equal(window[key], before[key])

    def test_all_asleep_actions_have_zero_awake_denominator(self):
        window = self.make_window()
        window["awake_action_counts"][:] = 0
        window["no_effect_action_counts"][:] = 0
        window["counts"][0, COUNT_NAMES.index("sleeping")] = 1029
        row = summarize_diagnostics(window, ["phase"])[0]
        self.assertTrue(row["top_actions"])
        self.assertEqual(row["sampled_awake_attempts"], 0)
        self.assertEqual(set(row["awake_action_counts"].values()), {0})
        self.assertIsNone(row["no_effect_proxy"]["fraction"])

    def test_phase_summaries_keep_separate_denominators(self):
        window = self.make_window(3)
        window["counts"][1, COUNT_NAMES.index("frames")] = 6
        window["counts"][1, COUNT_NAMES.index("sleeping")] = 3
        window["action_counts"][1, Action.RIGHT.value] = 5
        window["action_counts"][1, Action.NOOP.value] = 1
        window["awake_action_counts"][1, Action.RIGHT.value] = 2
        window["awake_action_counts"][1, Action.NOOP.value] = 1
        window["floor_counts"][1, 0] = 6
        rows = summarize_diagnostics(window, ["first", "second", "untrained"])
        self.assertEqual(rows[0]["sampled_awake_attempts"], 20)
        self.assertEqual(rows[1]["sampled_awake_attempts"], 3)
        self.assertEqual(rows[1]["awake_action_counts"]["RIGHT"], 2)
        self.assertEqual(rows[1]["no_effect_proxy"]["eligible_awake_attempts"], 2)
        self.assertEqual(rows[2], {"phase": "untrained", "frames": 0})


if __name__ == "__main__":
    unittest.main()
