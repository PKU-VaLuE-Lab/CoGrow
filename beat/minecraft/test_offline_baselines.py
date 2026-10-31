import unittest
import random
from collections import Counter

from .extra_baselines import ALL_TASKS, SEED_START, case_for, variants
from .offline_agents import GraphAgent, graph_search
from .offline_baselines import cases
from .methods import Subgoal


def skill(item, consume=None, require=None, amount=1):
    return {"id": item, "kind": "craft" if consume else "mine", "item": item,
            "yield": amount, "consume": consume or {}, "require": require or {},
            "prompt": "get " + item, "timeout": 600}


class OfflineBaselinesTest(unittest.TestCase):
    def test_exact_balanced_disjoint_cases(self):
        for task in ALL_TASKS:
            test, dev = cases(task, "test"), cases(task, "development")
            self.assertEqual(len(test), 32)
            self.assertEqual(len(dev), 4)
            self.assertTrue({row["world_seed"] for row in test}.isdisjoint(row["world_seed"] for row in dev))
            counts = Counter(row["start_variant"] for row in test)
            self.assertEqual(len(counts), len(variants(task)))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            self.assertEqual(test, cases(task, "test"))

    def test_first_sixteen_cases_are_unchanged(self):
        for task in ALL_TASKS:
            names = list(variants(task))
            random.Random(SEED_START[task]).shuffle(names)
            original = [case_for(task, SEED_START[task] + index // len(names),
                                 names[index % len(names)]) for index in range(16)]
            self.assertEqual(cases(task, "test")[:16], original)

    def test_consumption_and_already_satisfied_inventory(self):
        skills = [skill("logs"), skill("planks", {"logs": 1}, amount=4),
                  skill("stick", {"planks": 2}, amount=4),
                  skill("tool", {"planks": 3, "stick": 2})]
        plan = graph_search("tool", {}, skills)
        self.assertEqual(plan[0]["item"], "logs")
        self.assertEqual(sum(row["item"] == "logs" for row in plan), 2)
        self.assertEqual(graph_search("tool", {"tool": 1}, skills), [])
        self.assertEqual(graph_search("tool", {"planks": 3, "stick": 2}, skills)[0]["item"], "tool")

    def test_cycle_and_alternate_producer(self):
        skills = [skill("iron_block", {"iron_ingot": 9}),
                  skill("iron_ingot", {"iron_block": 1}, amount=9),
                  {**skill("iron_ingot", {"iron_ore": 1}), "id": "smelt_ingot"}, skill("iron_ore")]
        self.assertEqual(graph_search("iron_ingot", {"iron_block": 1}, skills)[0]["item"], "iron_ingot")
        self.assertEqual(graph_search("iron_ingot", {}, skills)[0]["item"], "iron_ore")
        self.assertIsNone(graph_search("absent", {}, skills))

    def test_equipment_not_repeated_after_success(self):
        artifact = {"skills": [{**skill("logs"), "equip": "iron_axe"}]}
        agent = GraphAgent("logs", artifact, {"target_item": "logs", "max_steps": 2000})
        step = agent.current({"iron_axe": 1})
        self.assertEqual(step.kind, "equip")
        agent.succeeded(step)
        self.assertEqual(agent.current({"iron_axe": 1}).kind, "mine")
        agent.succeeded(Subgoal("craft", "planks", 4, "craft planks", 240))
        self.assertEqual(agent.current({"iron_axe": 1}).kind, "equip")


if __name__ == "__main__":
    unittest.main()
