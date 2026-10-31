import json
import unittest

from .recent_psn import PSNAgent, accept_refactor, episode_traces, initial_psn, update_psn, update_probability


def primitive(name, item=None, consume=None, amount=1):
    return {"id": name, "item": item or name, "yield": amount,
            "preconditions": {}, "consume": consume or {}, "children": [], "equip": "",
            "action": {"kind": "craft" if consume else "mine", "prompt": "get " + name,
                       "timeout": 600}}


def network(nodes, goal):
    return initial_psn(goal, "shared context", lambda stage, prompt: {"goal": goal, "skills": nodes})


class PSNTest(unittest.TestCase):
    def test_nested_invocations_backward_chaining_and_consumption(self):
        root = {"id": "tool_composite", "item": "tool", "yield": 1,
                "preconditions": {}, "consume": {}, "action": None,
                "children": [{"skill": "tool", "count": 1}]}
        artifact = network([root, primitive("logs"), primitive("planks", consume={"logs": 1}, amount=4),
                            primitive("stick", consume={"planks": 2}, amount=4),
                            primitive("tool", consume={"planks": 3, "stick": 2})], "tool")
        agent = PSNAgent("tool", artifact, {"target_item": "tool", "max_steps": 2000})
        inventory, calls = {}, []
        for _ in range(20):
            step = agent.current(inventory)
            if step is None:
                break
            calls.append(step.item)
            node = next(node for node in artifact["skills"] if node["id"] == step.item)
            batches = (step.count - inventory.get(step.item, 0) + node["yield"] - 1) // node["yield"]
            for item, amount in node["consume"].items():
                self.assertGreaterEqual(inventory.get(item, 0), amount * batches)
                inventory[item] -= amount * batches
            inventory[step.item] = inventory.get(step.item, 0) + node["yield"] * batches
            agent.succeeded(step)
        self.assertEqual(inventory["tool"], 1)
        self.assertEqual(calls, ["logs", "planks", "stick", "logs", "planks", "tool"])
        traces = agent.memory["psn_trace"]
        self.assertEqual(traces[1]["parent"], 0)
        self.assertTrue(all(trace["status"] == "success" for trace in traces))

    def test_reliable_alternative_and_trace_closure(self):
        artifact = network([primitive("bad", "ore"), primitive("good", "ore")], "ore")
        artifact["statistics"] = {"bad": {"attempts": 8, "successes": 0},
                                   "good": {"attempts": 8, "successes": 8}}
        agent = PSNAgent("ore", artifact, {"max_steps": 1000})
        step = agent.current({})
        self.assertEqual(agent.memory["psn_trace"][0]["skill"], "good")
        agent.succeeded(step)
        traces = episode_traces({"memory": agent.memory, "final_inventory": {"ore": 1}})
        self.assertEqual(traces[0]["status"], "success")
        self.assertEqual(traces[0]["after"], {"ore": 1})
        self.assertLess(update_probability({"attempts": 100, "successes": 100}),
                        update_probability({"attempts": 4, "successes": 0}))

    def test_failed_alternative_reuses_other_producer(self):
        artifact = network([primitive("first", "ore"), primitive("second", "ore")], "ore")
        agent = PSNAgent("ore", artifact, {"max_steps": 1000})
        step = agent.current({})
        agent.failed(step, {}, error={"reason": "no_ore"})
        agent.current({})
        self.assertEqual([trace["skill"] for trace in agent.memory["psn_trace"]], ["first", "second"])
        self.assertEqual(agent.memory["psn_trace"][0]["status"], "failure")

    def test_observed_source_applicability(self):
        sheep = {**primitive("sheep", "white_wool"), "when": {"nearby_mobs_any": ["sheep"]}}
        block = {**primitive("block", "white_wool"), "when": {"visible_blocks_any": ["white_wool"]}}
        agent = PSNAgent("white_wool", network([sheep, block], "white_wool"), {"max_steps": 1000})
        agent.env_info = {"visible_world_blocks": [{"name": "white_wool"}], "mobs": []}
        agent.current({})
        self.assertEqual(agent.memory["psn_trace"][0]["skill"], "block")

    def test_fractional_fuel_rounds_after_batch_scaling(self):
        ingot = primitive("ingot", "iron_ingot", consume={"iron_ore": 1, "coal": 0.125})
        ingot["action"]["kind"] = "smelt"
        ingot["preconditions"] = {"furnace": 1}
        bucket = primitive("bucket", consume={"iron_ingot": 3})
        artifact = network([bucket, ingot, primitive("coal")], "bucket")
        agent = PSNAgent("bucket", artifact, {"max_steps": 2000})
        step = agent.current({"iron_ore": 3, "coal": 1, "furnace": 1})
        self.assertEqual((step.kind, step.item, step.count), ("smelt", "iron_ingot", 3))
        self.assertEqual([trace["skill"] for trace in agent.memory["psn_trace"]], ["bucket", "ingot"])
        for bad in (float("inf"), float("nan"), 0, -0.125):
            with self.assertRaises(ValueError):
                network([primitive("bad", consume={"coal": bad})], "bad")
        ingot["preconditions"] = {"furnace": 0.5}
        with self.assertRaises(ValueError):
            network([ingot], "iron_ingot")

    def test_trace_local_bottom_up_patch_and_unexecuted_rejection(self):
        parent = {"id": "parent", "item": "ore", "yield": 1, "preconditions": {},
                  "consume": {}, "action": None, "children": [{"skill": "leaf", "count": 1}]}
        artifact = network([parent, primitive("leaf", "ore"), primitive("untouched")], "ore")
        agent = PSNAgent("ore", artifact, {"max_steps": 1000})
        step = agent.current({})
        agent.failed(step, {})
        row = {"success": False, "steps": 600, "memory": agent.memory, "final_inventory": {}}
        calls = []
        def ask(stage, prompt):
            calls.append(stage)
            if stage == "reflect":
                return {"assignments": [{"skill": name, "reason": "failure", "correction": "shorter"}
                                        for name in ("parent", "leaf", "untouched")]}
            replacements = []
            for node in artifact["skills"]:
                replacements.append({**node, "annotation": "edited"})
            return {"patches": replacements}
        candidate = update_psn(artifact, [row], ask, seed=1)
        self.assertEqual(calls, ["reflect", "patch"])
        self.assertEqual(candidate["update"]["bottom_up_applied"], ["leaf", "parent"])
        self.assertNotIn("annotation", candidate["skills"][-1])
        self.assertEqual(artifact["statistics"], {})

    def test_duplicate_refactor_and_paired_rollback(self):
        artifact = network([primitive("one", "ore"), primitive("two", "ore")], "ore")
        # Both code bodies are identical except IDs.
        artifact["skills"][1]["action"] = dict(artifact["skills"][0]["action"])
        before = [{"success": True, "steps": 10, "case": {"seed": 1}, "final_inventory": {"ore": 1},
                   "memory": {"psn_trace": [{"skill": "two", "depth": 0, "status": "success"}]}}]
        candidate = update_psn(artifact, before, lambda *args: self.fail("unexpected LLM call"))
        self.assertEqual(len(candidate["skills"]), 1)
        after = [{**before[0], "success": False, "steps": 100}]
        selected = accept_refactor(artifact, candidate, before, after)
        self.assertFalse(selected["acceptance"]["accepted"])
        self.assertEqual(len(selected["skills"]), 2)
        with self.assertRaises(ValueError):
            accept_refactor(artifact, candidate, before, [{**after[0], "case": {"seed": 2}}])

    def test_cached_and_in_memory_cases_pair_after_json_roundtrip(self):
        artifact = network([primitive("ore")], "ore")
        fresh = {"success": True, "steps": 10, "case": {
            "config_seed": 9086001, "start_variant": "ready",
            "initial_inventory_slots": {0: {"type": "coal", "quantity": 1}},
            "setup_commands": ("/clear",),
        }}
        cached = json.loads(json.dumps(fresh))
        self.assertNotEqual(fresh["case"], cached["case"])
        self.assertTrue(accept_refactor(artifact, artifact, [fresh], [cached])["acceptance"]["accepted"])
        self.assertTrue(accept_refactor(artifact, artifact, [cached], [fresh])["acceptance"]["accepted"])
        cached["case"]["initial_inventory_slots"]["0"]["quantity"] = 2
        with self.assertRaises(ValueError):
            accept_refactor(artifact, artifact, [fresh], [cached])


if __name__ == "__main__":
    unittest.main()
