from __future__ import annotations

import json
from typing import Any, NamedTuple
import unittest

from craftax.craftax.constants import Achievement, BlockType, ItemType
from craftax.craftax_env import make_craftax_env_from_name
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax

from beat.craftax.tree import (
    apply_split,
    compile_tree_runtime,
    make_initial_curriculum,
    remap_phase_heads,
)
from beat.craftax.train import RunnerState, compile_skill_runtime, make_skill_runtime, make_train_step
from beat.craftax.model import PhaseActorCritic


from beat import ASSETS


class NativeRewardAdditionTest(unittest.TestCase):
    def test_train_step_adds_unscaled_native_reward_without_reclipping(self) -> None:
        class Environment:
            def reset(self, key, native_reward):
                state = jnp.asarray(0.0)
                return state[None], state

            def step(self, key, state, action, native_reward):
                state = state + 1
                return state[None], state, jnp.asarray(native_reward), jnp.asarray(False), {}

        network = PhaseActorCritic(action_dim=2, skill_count=1, layer_width=4)
        observation = jnp.zeros((1, 1))
        skill_ids = jnp.zeros(1, dtype=jnp.int32)
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network.init(jax.random.PRNGKey(0), observation, skill_ids),
            tx=optax.adam(1e-3),
        )
        runner = RunnerState(
            environment_state=jnp.zeros(1),
            observation=observation,
            skill_ids=skill_ids,
            frontier_states=jnp.zeros(1),
            frontier_valid=jnp.zeros(1, dtype=jnp.bool_),
            rng=jax.random.PRNGKey(1),
        )
        for enabled, native_reward, expected in (
            (None, 3.0, 0.75),
            (False, 3.0, 0.75),
            (True, 3.0, 3.75),
            (True, -2.0, -1.25),
        ):
            with self.subTest(enabled=enabled, native_reward=native_reward):
                config = {
                    "num_envs": 1,
                    "rollout_steps": 1,
                    "num_minibatches": 1,
                    "reset_ratio": 1,
                    "update_epochs": 1,
                    "clip_eps": 0.2,
                    "value_coef": 0.5,
                    "entropy_coef": 0.01,
                    "frontier_reset_probability": 0.0,
                    "gamma": 0.99,
                    "gae_lambda": 0.8,
                }
                if enabled is not None:
                    config["add_native_reward"] = enabled
                train_step = make_train_step(
                    environment=Environment(),
                    environment_params=native_reward,
                    network=network,
                    observe=lambda state: state[None],
                    advance_satisfied=lambda state, ids, target: ids,
                    skill_reward=lambda before, after, ids: jnp.full(ids.shape, 0.75),
                    goal_complete=lambda state: jnp.zeros(state.shape, dtype=jnp.bool_),
                    config=config,
                )
                _, _, metrics = train_step(train_state, runner, jnp.asarray(0))
                self.assertAlmostEqual(float(metrics["mean_reward"]), expected)


class LadderInventory(NamedTuple):
    wood: Any


class LadderState(NamedTuple):
    inventory: Any
    map: Any
    item_map: Any
    player_level: Any
    player_position: Any
    down_ladders: Any
    monsters_killed: Any
    achievements: Any
    player_health: Any
    player_food: Any
    player_drink: Any
    player_energy: Any


class DownLadderRuntimeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.state = LadderState(
            inventory=LadderInventory(jnp.asarray(0)),
            map=jnp.zeros((3, 3, 48), dtype=jnp.int32),
            item_map=jnp.zeros((3, 3, 48), dtype=jnp.int32)
            .at[0, 1, 10].set(ItemType.LADDER_DOWN.value)
            .at[1, 1, 40].set(ItemType.LADDER_DOWN.value)
            .at[2, 1, 20].set(ItemType.LADDER_DOWN.value),
            player_level=jnp.asarray(1),
            player_position=jnp.asarray([1, 35]),
            down_ladders=jnp.asarray([[1, 10], [1, 40], [1, 20]]),
            monsters_killed=jnp.asarray([10, 8, 8]),
            achievements=jnp.zeros(len(Achievement), dtype=jnp.bool_),
            player_health=jnp.asarray(9.0),
            player_food=jnp.asarray(9),
            player_drink=jnp.asarray(9),
            player_energy=jnp.asarray(9),
        )
        self.skill = {
            "name": "enter_floor_two",
            "success_condition": {"type": "player_level_at_least", "level": 2},
            "reward": {
                "progress": {"type": "inventory", "field": "wood", "target": 1},
                "dense_blocks": [],
                "dense_items": ["LADDER_DOWN"],
                "achievements": [],
            },
        }

    def compile(self, skill=None, auxiliary_conditions=(), **reward_options):
        return compile_skill_runtime(
            [self.skill if skill is None else skill],
            radius=30,
            dense_reward_scale=0.01,
            health_penalty_scale=0.1,
            auxiliary_conditions=auxiliary_conditions,
            **reward_options,
        )

    @staticmethod
    def batch(states):
        return jax.tree.map(lambda *values: jnp.stack(values), *states)

    def test_ladder_predicates_use_current_floor_and_actual_item(self) -> None:
        conditions = (
            {"type": "down_ladder_within", "distance": 5},
            {"type": "down_ladder_within", "distance": 0},
            {"type": "down_ladder_unlocked"},
            {"type": "all", "conditions": [
                {"type": "player_level_equals", "level": 1},
                {"type": "down_ladder_within", "distance": 0},
                {"type": "down_ladder_unlocked"},
            ]},
        )
        runtime = self.compile(auxiliary_conditions=conditions)
        on_ladder = self.state._replace(player_position=jnp.asarray([1, 40]))
        states = [
            self.state._replace(player_level=jnp.asarray(0), player_position=jnp.asarray([1, 10])),
            self.state._replace(monsters_killed=jnp.asarray([10, 7, 8])),
            on_ladder,
            on_ladder._replace(player_level=jnp.asarray(2)),
            on_ladder._replace(item_map=self.state.item_map.at[1, 1, 40].set(ItemType.LADDER_UP.value)),
        ]
        expected = [
            [True, True, True, False],
            [True, False, False, False],
            [True, True, True, True],
            [False, False, True, False],
            [False, False, False, False],
        ]
        for state, values in zip(states, expected, strict=True):
            self.assertEqual(runtime.auxiliary_satisfied(state).tolist(), values)
        self.assertEqual(
            jax.jit(runtime.auxiliary_satisfied)(self.batch(states)).tolist(), expected
        )
        adaptive = compile_tree_runtime(
            make_initial_curriculum([{**self.skill, "success_condition": conditions[-1]}]),
            radius=30, dense_reward_scale=0.01, health_penalty_scale=0.1,
        )
        self.assertTrue(bool(adaptive.goal_complete(on_ladder)))
        self.assertFalse(bool(adaptive.goal_complete(states[-1])))

    def test_planner_can_omit_empty_reward_lists(self) -> None:
        reward = dict(self.skill["reward"])
        del reward["dense_blocks"], reward["achievements"]
        runtime = self.compile({**self.skill, "reward": reward})
        closer = self.state._replace(player_position=jnp.asarray([1, 36]))
        value = runtime.reward(
            self.batch([self.state]), self.batch([closer]), jnp.asarray([0])
        )[0]
        self.assertAlmostEqual(float(value), 0.01, places=6)

    def test_unclipped_inventory_reward_removes_positive_spending_cycle(self) -> None:
        skill = {
            "name": "stock_wood",
            "success_condition": {
                "type": "inventory_at_least", "field": "wood", "target": 3,
            },
            "reward": {
                "progress": {"type": "inventory", "field": "wood", "target": 3},
            },
        }
        states = [
            self.state._replace(inventory=LadderInventory(jnp.asarray(wood)))
            for wood in (2, 0, 1, 2)
        ]
        for options, expected in (
            ({}, [-1.0, 1.0, 1.0]),
            ({"reward_clip": 1.0}, [-1.0, 1.0, 1.0]),
            ({"reward_clip": None}, [-2.0, 1.0, 1.0]),
        ):
            with self.subTest(options=options):
                runtime = self.compile(skill, **options)
                rewards = jax.jit(runtime.reward)(
                    self.batch(states[:-1]), self.batch(states[1:]),
                    jnp.zeros(3, dtype=jnp.int32),
                )
                self.assertEqual(rewards.tolist(), expected)
                self.assertAlmostEqual(float(rewards.sum()), sum(expected))
                self.assertFalse(bool(runtime.satisfied(self.batch(states)).any()))

    def test_kill_progress_scale_rewards_each_kill_and_preserves_default(self) -> None:
        skill = {
            **self.skill,
            "reward": {"progress": {"type": "current_level_kills", "target": 8}},
        }
        dungeon = self.state._replace(monsters_killed=jnp.asarray([10, 0, 0]))
        cleared = dungeon._replace(monsters_killed=jnp.asarray([10, 8, 0]))
        before = [dungeon, cleared, dungeon]
        after = [
            dungeon._replace(monsters_killed=jnp.asarray([10, 1, 0])),
            cleared._replace(monsters_killed=jnp.asarray([10, 9, 0])),
            dungeon._replace(player_level=jnp.asarray(0)),
        ]
        for options, expected in (
            ({}, [0.125, 0.0, 0.0]),
            ({"kill_progress_scale": 8.0, "reward_clip": None}, [1.0, 0.0, 0.0]),
        ):
            with self.subTest(options=options):
                rewards = jax.jit(self.compile(skill, **options).reward)(
                    self.batch(before), self.batch(after),
                    jnp.zeros(3, dtype=jnp.int32),
                )
                self.assertEqual(rewards.tolist(), expected)

    def test_ladder_shaping_is_bounded_local_distance_progress(self) -> None:
        closer = self.state._replace(player_position=jnp.asarray([1, 36]))
        farther = self.state._replace(player_position=jnp.asarray([1, 34]))
        blocked = self.state._replace(monsters_killed=jnp.asarray([10, 7, 8]))
        blocked_closer = closer._replace(monsters_killed=blocked.monsters_killed)
        missing = self.state._replace(
            item_map=self.state.item_map.at[1, 1, 40].set(ItemType.NONE.value)
        )
        cases = [
            (self.state, closer, 0.01),
            (self.state, farther, -0.01),
            (self.state, self.state, 0.0),
            (blocked, blocked_closer, 0.0),
            (blocked, closer, 0.0),
            (self.state, blocked_closer, 0.0),
            (self.state, closer._replace(player_level=jnp.asarray(2)), 0.0),
            (missing, closer, 0.0),
            (self.state, closer._replace(item_map=missing.item_map), 0.0),
            (self.state._replace(player_position=jnp.asarray([1, 8])),
             self.state._replace(player_position=jnp.asarray([1, 9])), 0.0),
            (self.state._replace(player_position=jnp.asarray([1, 9])),
             self.state._replace(player_position=jnp.asarray([1, 10])), 0.0),
            (self.state._replace(player_position=jnp.asarray([1, 10])),
             self.state._replace(player_position=jnp.asarray([1, 11])), 0.01),
        ]
        actual = jax.jit(self.compile().reward)(
            self.batch([before for before, _, _ in cases]),
            self.batch([after for _, after, _ in cases]),
            jnp.zeros(len(cases), dtype=jnp.int32),
        )
        for value, (_, _, expected) in zip(actual.tolist(), cases, strict=True):
            self.assertAlmostEqual(value, expected, places=6)

    def test_ladder_shaping_preserves_existing_reward_and_optional_schema(self) -> None:
        reward_without_items = {
            key: value for key, value in self.skill["reward"].items() if key != "dense_items"
        }
        old_runtime = self.compile({**self.skill, "reward": reward_without_items})
        closer = self.state._replace(player_position=jnp.asarray([1, 36]))
        self.assertEqual(float(old_runtime.reward(
            self.batch([self.state]), self.batch([closer]), jnp.asarray([0])
        )[0]), 0.0)
        for progress, before, after, expected in (
            ({"type": "player_level", "target": 2}, self.state,
             closer._replace(player_level=jnp.asarray(2)), 1.0),
            ({"type": "current_level_kills", "target": 8},
             self.state._replace(monsters_killed=jnp.asarray([10, 7, 8])), closer, 0.125),
        ):
            runtime = self.compile({
                **self.skill, "reward": {**self.skill["reward"], "progress": progress}
            })
            self.assertAlmostEqual(float(runtime.reward(
                self.batch([before]), self.batch([after]), jnp.asarray([0])
            )[0]), expected)

    def test_kill_progress_ignores_floor_changes_and_preserves_real_kills(self) -> None:
        dungeon = self.state._replace(monsters_killed=jnp.asarray([10, 0, 0]))
        surface = dungeon._replace(player_level=jnp.asarray(0))
        cleared_dungeon = dungeon._replace(monsters_killed=jnp.asarray([10, 8, 12]))
        cases = [
            (dungeon, surface, 0, 0),
            (surface, dungeon, 0, 0),
            (cleared_dungeon, cleared_dungeon._replace(player_level=jnp.asarray(2)), 0, 0),
            (dungeon, dungeon._replace(monsters_killed=jnp.asarray([10, 1, 0])), 1, 0.125),
            (dungeon._replace(monsters_killed=jnp.asarray([10, 7, 0])),
             dungeon._replace(monsters_killed=jnp.asarray([10, 8, 0])), 0, 0.125),
            (dungeon._replace(monsters_killed=jnp.asarray([10, 8, 0])),
             dungeon._replace(monsters_killed=jnp.asarray([10, 9, 0])), 0, 0),
            (surface, surface._replace(monsters_killed=jnp.asarray([11, 0, 0])), 0, 0),
            (dungeon, dungeon, 0, 0),
        ]
        for target in (1, 8):
            with self.subTest(target=target):
                runtime = self.compile({
                    **self.skill,
                    "reward": {
                        "progress": {"type": "current_level_kills", "target": target},
                        "dense_blocks": [],
                        "dense_items": [],
                        "achievements": [],
                    },
                })
                actual = jax.jit(runtime.reward)(
                    self.batch([case[0] for case in cases]),
                    self.batch([case[1] for case in cases]),
                    jnp.zeros(len(cases), dtype=jnp.int32),
                )
                for value, case in zip(actual.tolist(), cases, strict=True):
                    self.assertAlmostEqual(value, case[2 if target == 1 else 3])

    def test_player_level_progress_rewards_only_the_absolute_target_floor(self) -> None:
        transitions = [(0, 1), (1, 0), (1, 2), (2, 1), (1, 1)]
        for target, expected in (
            (None, [1, 0, 0, 0, 0]),
            (2, [0, 0, 1, 0, 0]),
        ):
            with self.subTest(target=target):
                progress = {"type": "player_level"}
                if target is not None:
                    progress["target"] = target
                runtime = self.compile({
                    **self.skill,
                    "reward": {
                        "progress": progress,
                        "dense_blocks": [],
                        "dense_items": [],
                        "achievements": [],
                    },
                })
                actual = jax.jit(runtime.reward)(
                    self.batch([
                        self.state._replace(player_level=jnp.asarray(before))
                        for before, _ in transitions
                    ]),
                    self.batch([
                        self.state._replace(player_level=jnp.asarray(after))
                        for _, after in transitions
                    ]),
                    jnp.zeros(len(transitions), dtype=jnp.int32),
                )
                self.assertEqual(actual.tolist(), expected)


class AdaptiveTreeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.skills = json.loads(
            (ASSETS / "craftax/strong_prior/collect_diamond.json").read_text()
        )["skills"]
        cls.curriculum = make_initial_curriculum(cls.skills)
        cls.runtime = compile_tree_runtime(
            cls.curriculum,
            radius=30,
            dense_reward_scale=0.01,
            health_penalty_scale=0.1,
        )
        cls.environment = make_craftax_env_from_name(
            "Craftax-Symbolic-v1",
            auto_reset=False,
        )
        _, cls.state = cls.environment.reset(
            jax.random.PRNGKey(0),
            cls.environment.default_params,
        )

    def test_initial_sequence_matches_scalar_advancement(self) -> None:
        _, scalar_advance, _, _ = make_skill_runtime(
            self.skills,
            radius=30,
            dense_reward_scale=0.01,
            health_penalty_scale=0.1,
        )
        state = self.state.replace(
            inventory=self.state.inventory.replace(
                wood=9,
                pickaxe=1,
                stone=5,
            )
        )
        for target_index in range(4):
            expected = scalar_advance(
                state,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(target_index, dtype=jnp.int32),
            )
            actual = self.runtime.advance(
                state,
                self.runtime.root_skill(state),
                jnp.asarray(target_index, dtype=jnp.int32),
            )
            self.assertEqual(int(actual), int(expected))

    def test_xor_routes_to_exactly_one_child(self) -> None:
        parent = self.skills[4]
        decision = {
            "target_phase": "collect_coal",
            "composition": "xor",
            "selector": {"type": "current_floor_has_diamond"},
            "children": [
                {**parent, "name": "coal_on_diamond_floor"},
                {**parent, "name": "coal_without_diamond"},
            ],
        }
        curriculum, _ = apply_split(self.curriculum, decision)
        runtime = compile_tree_runtime(
            curriculum,
            radius=30,
            dense_reward_scale=0.01,
            health_penalty_scale=0.1,
        )
        target = runtime.target(curriculum, curriculum["stage_node_ids"][4])
        cleared_map = self.state.map.at[self.state.player_level].set(
            jnp.where(
                self.state.map[self.state.player_level]
                == BlockType.DIAMOND.value,
                BlockType.GRASS.value,
                self.state.map[self.state.player_level],
            )
        )
        without_diamond_state = self.state.replace(map=cleared_map)
        without_diamond = runtime.target_entry_skill(
            without_diamond_state,
            target.entry_routes,
        )
        diamond_map = cleared_map.at[
            self.state.player_level, 0, 0
        ].set(BlockType.DIAMOND.value)
        with_diamond_state = self.state.replace(map=diamond_map)
        with_diamond = runtime.target_entry_skill(
            with_diamond_state,
            target.entry_routes,
        )
        self.assertEqual(int(with_diamond), int(target.start))
        self.assertEqual(int(without_diamond), int(target.end))

    def test_invalid_codex_condition_is_rejected_before_jit(self) -> None:
        parent = self.skills[4]
        curriculum, _ = apply_split(
            self.curriculum,
            {
                "target_phase": "collect_coal",
                "composition": "xor",
                "selector": {"type": "generated_expensive_scan"},
                "children": [
                    {**parent, "name": "coal_a"},
                    {**parent, "name": "coal_b"},
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "unsupported condition"):
            compile_tree_runtime(
                curriculum,
                radius=30,
                dense_reward_scale=0.01,
                health_penalty_scale=0.1,
            )

    def test_head_and_adam_trees_clone_the_parent_slot(self) -> None:
        tree = {
            "params": {
                "actor_shared": {"bias": jnp.arange(5)},
                "actor_expert_0": {
                    "bias": jnp.asarray([[10], [20], [30]])
                },
                "critic_output": {
                    "kernel": jnp.asarray([[[1]], [[2]], [[3]]])
                },
            }
        }
        remapped = remap_phase_heads(tree, 3, (0, 1, 1, 2))
        self.assertEqual(
            remapped["params"]["actor_expert_0"]["bias"].reshape(-1).tolist(),
            [10, 20, 20, 30],
        )
        self.assertEqual(
            remapped["params"]["critic_output"]["kernel"].reshape(-1).tolist(),
            [1, 2, 2, 3],
        )
        self.assertEqual(
            remapped["params"]["actor_shared"]["bias"].tolist(),
            [0, 1, 2, 3, 4],
        )

    def test_remapped_train_state_keeps_step_and_runs_new_head(self) -> None:
        old_network = PhaseActorCritic(
            action_dim=5,
            skill_count=3,
            layer_width=8,
        )
        parameters = old_network.init(
            jax.random.PRNGKey(1),
            jnp.zeros((2, 12), dtype=jnp.float32),
            jnp.zeros((2,), dtype=jnp.int32),
        )
        state = TrainState.create(
            apply_fn=old_network.apply,
            params=parameters,
            tx=optax.adam(1e-3),
        )
        state = state.apply_gradients(
            grads=jax.tree.map(jnp.ones_like, state.params)
        )
        new_network = PhaseActorCritic(
            action_dim=5,
            skill_count=4,
            layer_width=8,
        )
        state = state.replace(
            apply_fn=new_network.apply,
            params=remap_phase_heads(state.params, 3, (0, 1, 1, 2)),
            opt_state=remap_phase_heads(state.opt_state, 3, (0, 1, 1, 2)),
        )
        logits, values = state.apply_fn(
            state.params,
            jnp.zeros((4, 12), dtype=jnp.float32),
            jnp.arange(4, dtype=jnp.int32),
        )
        self.assertEqual(int(state.step), 1)
        self.assertEqual(logits.shape, (4, 5))
        self.assertEqual(values.shape, (4,))


if __name__ == "__main__":
    unittest.main()
