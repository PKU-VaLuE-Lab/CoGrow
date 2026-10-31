import unittest

from .recent_bar import backward_plan, compile_bar, consistency_anchors


def producer(item, consume=None, require=None, output=1):
    return {"item": item, "kind": "craft" if consume else "mine", "yield": output,
            "consume": consume or {}, "require": require or {}, "prompt": "get " + item}


class BarStaticTest(unittest.TestCase):
    def test_shared_ingredients_and_output_yields(self):
        answer = {"goal": "tool", "decompositions": [
            producer("tool", {"planks": 3, "stick": 2}, {"crafting_table": 1}),
            producer("stick", {"planks": 2}, output=4),
            producer("crafting_table", {"planks": 4}),
            producer("planks", {"logs": 1}, output=4), producer("logs")]}
        steps, accounting = backward_plan(answer)
        counts = {step["item"]: step["count"] for step in steps[1:]}
        self.assertEqual(counts, {"logs": 3, "planks": 12, "stick": 4,
                                  "crafting_table": 1, "tool": 1})
        self.assertEqual(next(row for row in accounting if row["item"] == "planks")
                         ["consumed_demand"], 9)
        stock = {}
        recipes = {row["item"]: row for row in answer["decompositions"]}
        for step in steps[1:]:
            recipe = recipes[step["item"]]
            batches = step["count"] // recipe["yield"]
            for item, count in recipe["require"].items():
                self.assertGreaterEqual(stock[item], count)
            for item, count in recipe["consume"].items():
                self.assertGreaterEqual(stock[item], count * batches)
                stock[item] -= count * batches
            stock[step["item"]] = step["count"]
        self.assertEqual(stock["tool"], 1)

    def test_reusable_tools_not_summed(self):
        answer = {"goal": "goal", "decompositions": [
            producer("goal", {"a": 1, "b": 1}),
            producer("a", require={"tool": 1}),
            producer("b", require={"tool": 1}), producer("tool")]}
        steps, _ = backward_plan(answer)
        self.assertEqual([row["count"] for row in steps[1:] if row["item"] == "tool"], [1])

    def test_supplied_stations_tools_and_amortized_fuel(self):
        answer = {"goal": "bucket", "decompositions": [
            producer("bucket", {"iron_ingot": 3}, {"crafting_table": 1}),
            {**producer("iron_ingot", {"iron_ore": 1, "coal": 0.125}, {"furnace": 1}),
             "kind": "smelt"},
            producer("iron_ore", require={"iron_pickaxe": 1})]}
        stock = {"coal": 1, "furnace": 1, "crafting_table": 1, "iron_pickaxe": 1}
        steps, accounting = backward_plan(answer, stock)
        self.assertEqual([(row["item"], row["count"]) for row in steps[1:]],
                         [("iron_ore", 3), ("iron_ingot", 3), ("bucket", 1)])
        coal = next(row for row in accounting if row["item"] == "coal")
        self.assertEqual(coal["consumed_demand"], 0.375)
        self.assertEqual(coal["produced"], 0)
        answer["decompositions"].append(producer("coal"))
        del stock["coal"]
        steps, _ = backward_plan(answer, stock)
        self.assertEqual(next(row["count"] for row in steps if row["item"] == "coal"), 1)

    def test_partial_shared_stock_preserves_absolute_target(self):
        answer = {"goal": "bread", "decompositions": [
            producer("bread", {"wheat": 3}), producer("wheat")]}
        steps, accounting = backward_plan(answer, {"wheat": 1})
        self.assertEqual(next(row["count"] for row in steps if row["item"] == "wheat"), 3)
        self.assertEqual(next(row["produced"] for row in accounting if row["item"] == "wheat"), 2)

    def test_immutable_goal_rejected_before_later_calls(self):
        calls = []
        def ask(stage, prompt):
            calls.append(stage)
            return {"goal": "logs", "count": 1, "decompositions": [producer("logs")]}
        with self.assertRaisesRegex(ValueError, "immutable"):
            compile_bar("bucket", "test context", ask, goal="bucket")
        self.assertEqual(calls, ["backward_decomposition"])

    def test_cycle_is_not_an_executable_plan(self):
        with self.assertRaisesRegex(ValueError, "cyclic"):
            backward_plan({"goal": "a", "decompositions": [
                producer("a", {"b": 1}), producer("b", {"a": 1})]})

    def test_only_selected_anchors_are_replaced(self):
        stages = []

        def ask(stage, prompt):
            stages.append(stage)
            if stage == "backward_decomposition":
                return {"goal": "logs", "decompositions": [producer("logs")]}
            if stage == "state_consistency_scores":
                return {"scores": [{"index": 0, "score": 10}, {"index": 1, "score": 4}]}
            return {"repairs": [{"start_index": 1, "end_index": 1,
                "steps": [{"kind": "mine", "item": "logs", "count": 1,
                           "prompt": "chop down the tree", "timeout": 900}]}]}

        artifact = compile_bar("logs", "test context", ask)
        self.assertEqual(stages, ["backward_decomposition", "state_consistency_scores",
                                  "state_consistency_repair"])
        self.assertEqual(artifact["steps"][0], artifact["initial_steps"][0])
        self.assertEqual(artifact["steps"][1]["timeout"], 600)
        self.assertFalse(artifact["online_planner"])
        self.assertEqual(consistency_anchors(
            [{"index": i, "score": 4 if i in {1, 3} else 8} for i in range(8)], 8), [(1, 6)])


if __name__ == "__main__":
    unittest.main()
