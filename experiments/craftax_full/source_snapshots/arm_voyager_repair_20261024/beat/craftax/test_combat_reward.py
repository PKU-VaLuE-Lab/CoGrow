"""Check combat damage, chest interactions, and immutable-goal completion rewards."""

import unittest

from craftax.craftax.constants import Action, BlockType
from craftax.craftax.game_logic import do_action, is_game_over, update_player_intrinsics
from craftax.craftax_env import make_craftax_env_from_name
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.model import PhaseActorCritic
from beat.craftax.train import (
    RunnerState, hydration_potential_reward, make_train_step, melee_damage, opened_chest,
)


class MeleeDamageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
        _, state = cls.environment.reset(jax.random.PRNGKey(0), cls.environment.default_params)
        cls.state = state.replace(
            player_level=jnp.asarray(1),
            player_position=jnp.asarray([12, 12]),
            player_direction=jnp.asarray(Action.RIGHT.value),
            inventory=state.inventory.replace(sword=jnp.asarray(2)),
            map=state.map.at[1, 12, 13].set(BlockType.PATH.value),
            melee_mobs=state.melee_mobs.replace(mask=jnp.zeros_like(state.melee_mobs.mask)),
            ranged_mobs=state.ranged_mobs.replace(mask=jnp.zeros_like(state.ranged_mobs.mask)),
            passive_mobs=state.passive_mobs.replace(mask=jnp.zeros_like(state.passive_mobs.mask)),
        )

    def with_enemy(self, field, health):
        mobs = getattr(self.state, field)
        return self.state.replace(**{field: mobs.replace(
            mask=mobs.mask.at[1, 0].set(True),
            position=mobs.position.at[1, 0].set(jnp.asarray([12, 13])),
            health=mobs.health.at[1, 0].set(health),
            type_id=mobs.type_id.at[1, 0].set(2),
        )})

    def test_hit_and_lethal_hit_match_environment_damage(self):
        interact = jax.jit(lambda state: do_action(
            jax.random.PRNGKey(1), state, jnp.asarray(Action.DO.value),
            self.environment.static_env_params,
        ))
        for field, health in (("melee_mobs", 9.0), ("ranged_mobs", 6.0), ("melee_mobs", 2.0)):
            with self.subTest(field=field, health=health):
                before = self.with_enemy(field, health)
                after = interact(before)
                actual = health - max(float(getattr(after, field).health[1, 0]), 0.0)
                self.assertAlmostEqual(float(melee_damage(before, Action.DO.value)), actual)
                self.assertAlmostEqual(actual, min(3.0, health))

    def test_only_valid_awake_floor_one_do_attacks_receive_shaping(self):
        state = self.with_enemy("melee_mobs", 9.0)
        states = [
            state,
            state.replace(player_direction=jnp.asarray(Action.LEFT.value)),
            self.state,
            state.replace(is_sleeping=jnp.asarray(True)),
            state.replace(is_resting=jnp.asarray(True)),
            state.replace(player_level=jnp.asarray(0)),
            state.replace(monsters_killed=state.monsters_killed.at[1].set(8)),
            state,
        ]
        actions = jnp.asarray([Action.DO.value] * 7 + [Action.NOOP.value])
        batch = jax.tree.map(lambda *values: jnp.stack(values), *states)
        actual = jax.jit(jax.vmap(melee_damage))(batch, actions)
        np.testing.assert_array_equal(actual, [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


    def test_chest_reward_requires_actual_awake_do_opening(self):
        chest_map = self.state.map.at[1, 12, 13].set(BlockType.CHEST.value)
        chest = self.state.replace(map=chest_map)
        states = [
            chest,
            self.with_enemy("melee_mobs", 9.0).replace(map=chest_map),
            self.with_enemy("melee_mobs", 2.0).replace(map=chest_map),
            chest,
            chest.replace(is_sleeping=jnp.asarray(True)),
            chest.replace(is_resting=jnp.asarray(True)),
            self.state,
        ]
        actions = jnp.asarray([Action.DO.value] * 3 + [Action.NOOP.value] + [Action.DO.value] * 3)
        before = jax.tree.map(lambda *values: jnp.stack(values), *states)

        def interact(state, action):
            # craftax_step masks sleeping/resting actions before calling do_action.
            effective_action = jnp.where(
                state.is_sleeping | state.is_resting, Action.NOOP.value, action
            )
            return do_action(jax.random.PRNGKey(1), state, effective_action,
                             self.environment.static_env_params)

        after = jax.jit(jax.vmap(interact))(before, actions)
        actual = jax.jit(jax.vmap(opened_chest))(before, after, actions)
        np.testing.assert_array_equal(actual, [True, False, False, False, False, False, False])
        np.testing.assert_array_equal(after.map[:3, 1, 12, 13],
                                      [BlockType.PATH.value, BlockType.CHEST.value, BlockType.CHEST.value])


    def test_hydration_potential_telescopes_for_success_and_death(self):
        state = self.state.replace(
            player_level=jnp.asarray(0),
            player_drink=jnp.asarray(2),
            player_thirst=jnp.asarray(20.0),
            map=self.state.map.at[0, 12, 13].set(BlockType.WATER.value),
        )
        consume = jax.jit(lambda state: update_player_intrinsics(
            state, Action.NOOP.value, self.environment.static_env_params))
        drink = jax.jit(lambda state: do_action(
            jax.random.PRNGKey(1), state, Action.DO.value, self.environment.static_env_params))
        path = [state, consume(state)]
        for _ in range(3):
            path.append(drink(path[-1]))
        np.testing.assert_array_equal([int(s.player_drink) for s in path], [2, 1, 2, 3, 4])

        for reason, terminal_state in (
            ("success", path[-1].replace(player_level=jnp.asarray(1))),
            ("death", path[-1].replace(player_health=jnp.asarray(0.0))),
        ):
            with self.subTest(reason=reason):
                before = jax.tree.map(lambda *values: jnp.stack(values), *path)
                after = jax.tree.map(lambda *values: jnp.stack(values), *(path[1:] + [terminal_state]))
                terminal = jax.vmap(lambda state: is_game_over(
                    state, self.environment.default_params, self.environment.static_env_params
                ) | (state.player_level >= 1))(after)
                np.testing.assert_array_equal(terminal, [False, False, False, False, True])
                shaping = 0.1 * hydration_potential_reward(before, after, terminal, 0.99)
                self.assertAlmostEqual(float(shaping[-1]), -0.3, places=6)
                discounted = np.dot(np.power(0.99, np.arange(len(path))), np.asarray(shaping))
                self.assertAlmostEqual(discounted, -0.2, places=6)


class GoalCompletionBonusTest(unittest.TestCase):
    def test_bonus_only_on_goal_transition_not_intermediate_completion(self):
        class Environment:
            def reset(self, key, params):
                state = jnp.asarray(0.0)
                return state[None], state

            def step(self, key, state, action, params):
                state = state + 1
                return state[None], state, jnp.asarray(3.0), jnp.asarray(False), {}

        network = PhaseActorCritic(action_dim=2, skill_count=2, layer_width=4)
        skill_ids = jnp.zeros(1, dtype=jnp.int32)
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network.init(jax.random.PRNGKey(0), jnp.zeros((1, 1)), skill_ids),
            tx=optax.adam(1e-3),
        )
        for bonus, initial_state, finish_intermediate, expected in (
            (None, 0.0, False, 3.75),
            (5.0, 0.0, False, 5.0),  # One goal transition in four steps.
            (5.0, 0.0, True, 3.75),  # Each intermediate success resets before the goal.
            (5.0, 2.0, False, 3.75),  # Already-complete goal pays nothing.
        ):
            with self.subTest(bonus=bonus, initial_state=initial_state,
                              finish_intermediate=finish_intermediate):
                state = jnp.full(1, initial_state)
                runner = RunnerState(state, state[:, None], skill_ids, state,
                                     jnp.zeros(1, dtype=jnp.bool_), jax.random.PRNGKey(1))
                config = dict(
                    num_envs=1, rollout_steps=4, num_minibatches=1, reset_ratio=1,
                    update_epochs=1, clip_eps=0.2, value_coef=0.5, entropy_coef=0.01,
                    frontier_reset_probability=0.0, gamma=0.99, gae_lambda=0.8,
                    add_native_reward=True,
                )
                if bonus is not None:
                    config["goal_completion_bonus"] = bonus
                advance = (lambda state, ids, target: jnp.where(state >= 1, 1, ids)) if finish_intermediate else (lambda state, ids, target: ids)
                train_step = make_train_step(
                    environment=Environment(), environment_params=None, network=network,
                    observe=lambda state: state[None], advance_satisfied=advance,
                    skill_reward=lambda before, after, ids: jnp.full(ids.shape, 0.75),
                    goal_complete=lambda state: state >= 2, config=config,
                )
                _, _, metrics = train_step(train_state, runner, jnp.asarray(0))
                self.assertAlmostEqual(float(metrics["mean_reward"]), expected)


if __name__ == "__main__":
    unittest.main()
