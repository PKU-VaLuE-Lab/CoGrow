from copy import deepcopy
from typing import Any, NamedTuple
import unittest

import jax.numpy as jnp

from beat.craftax.tree import (
    apply_revision,
    compile_tree_runtime,
    make_initial_curriculum,
    remap_phase_heads,
)


def skill(name, target):
    return {
        "name": name,
        "success_condition": {
            "type": "inventory_at_least", "field": "wood", "target": target,
        },
        "reward": {
            "progress": {"type": "inventory", "field": "wood", "target": target},
            "dense_blocks": [], "achievements": [],
        },
    }


def revision(skills, sources, focus=()):
    return {
        "tree": {
            "type": "seqand", "node_id": "new_root",
            "children": [
                {"type": "phase", "node_id": item["name"], "phase": item["name"]}
                for item in skills
            ],
        },
        "skills": skills,
        "head_sources": sources,
        "focus_node_ids": list(focus),
    }


class Inventory(NamedTuple):
    wood: Any


class State(NamedTuple):
    inventory: Inventory
    player_health: Any
    player_food: Any
    player_drink: Any
    player_energy: Any


class TreeRevisionTest(unittest.TestCase):
    def setUp(self):
        self.curriculum = make_initial_curriculum(
            [skill("first", 1), skill("second", 2), skill("goal", 3)]
        )

    def test_merge_uses_explicit_source_and_preserves_goal_and_input(self):
        original = deepcopy(self.curriculum)
        decision = revision(
            [skill("merged", 2), skill("goal", 3)],
            {"merged": "second", "goal": "goal"},
            ["merged", "goal"],
        )
        decision["skills"].reverse()  # Head order follows the tree, not this list.
        updated, sources = apply_revision(self.curriculum, decision)
        self.assertEqual(sources, (1, 2))
        self.assertEqual([item["name"] for item in updated["skills"]], ["merged", "goal"])
        self.assertEqual(updated["stage_node_ids"], ["new_root"])
        self.assertEqual(updated["stage_names"], ["goal"])
        self.assertEqual(updated["focus_node_ids"], ["merged", "goal"])
        self.assertEqual(updated["revision"], 1)
        self.assertEqual(updated["final_goal_condition"], original["final_goal_condition"])
        self.assertEqual(self.curriculum, original)
        heads = {
            "actor_output": {"bias": jnp.asarray([[10], [20], [30]])},
            "critic_output": {"bias": jnp.asarray([[1], [2], [3]])},
            "actor_shared": {"bias": jnp.asarray([4, 5, 6])},
        }
        remapped = remap_phase_heads(heads, 3, sources)
        self.assertEqual(remapped["actor_output"]["bias"].tolist(), [[20], [30]])
        self.assertEqual(remapped["critic_output"]["bias"].tolist(), [[2], [3]])
        self.assertEqual(remapped["actor_shared"]["bias"].tolist(), [4, 5, 6])
        decision["skills"][0]["success_condition"]["target"] = 99
        self.assertEqual(updated["skills"][1]["success_condition"]["target"], 3)

    def test_reward_update_keeps_heads_and_split_clones_chosen_source(self):
        decision = revision(
            deepcopy(self.curriculum["skills"]),
            {name: name for name in ("first", "second", "goal")},
        )
        decision["skills"][0]["reward"]["progress"]["target"] = 7
        updated, sources = apply_revision(self.curriculum, decision)
        self.assertEqual(sources, (0, 1, 2))
        self.assertEqual(updated["skills"][0]["reward"]["progress"]["target"], 7)
        self.assertEqual(self.curriculum["skills"][0]["reward"]["progress"]["target"], 1)
        split = revision(
            [skill("left", 1), skill("right", 2), skill("goal", 3)],
            {"left": "first", "right": "first", "goal": "goal"},
        )
        _, split_sources = apply_revision(updated, split)
        self.assertEqual(split_sources, (0, 0, 2))

    def test_goal_remains_independent_when_every_new_leaf_is_satisfied(self):
        decision = revision(
            [skill("one", 1), skill("two", 2)],
            {"one": "first", "two": "second"},
            ["two"],
        )
        updated, _ = apply_revision(self.curriculum, decision)
        runtime = compile_tree_runtime(
            updated, radius=1, dense_reward_scale=0.0, health_penalty_scale=0.0,
        )
        states = State(Inventory(jnp.asarray([2, 3])), *[jnp.ones(2)] * 4)
        target = runtime.target(updated, "new_root")
        self.assertEqual(runtime.advance(states, jnp.zeros(2, jnp.int32), target.end).tolist(), [2, 2])
        self.assertEqual(runtime.goal_complete(states).tolist(), [False, True])
        self.assertEqual(updated["focus_node_ids"], ["two"])

    def test_rejects_goal_changes_and_ambiguous_revisions(self):
        base = revision([skill("new", 2)], {"new": "second"})
        invalid_changes = [
            {"final_goal_condition": {"type": "inventory_at_least", "field": "wood", "target": 1}},
            {"skills": [skill("different", 2)]},
            {"skills": [skill("new", 2), skill("new", 2)]},
            {"head_sources": {}},
            {"head_sources": {"new": "second", "extra": "first"}},
            {"head_sources": {"new": "missing"}},
            {"focus_node_ids": ["missing"]},
        ]
        original = deepcopy(self.curriculum)
        for change in invalid_changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                apply_revision(self.curriculum, {**base, **change})
        self.assertEqual(self.curriculum, original)


if __name__ == "__main__":
    unittest.main()
