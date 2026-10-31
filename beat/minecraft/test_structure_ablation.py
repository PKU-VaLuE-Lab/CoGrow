from __future__ import annotations

import unittest

from .code_agent import CodeAgent, compile_controller
from .methods import Subgoal
from .structure_ablation import normalize_chain_spec


SOURCE = '''def next_skill(state):
    inventory = state["inventory"]
    if inventory.get("torch", 0) >= 1:
        return None
    if inventory.get("coal", 0) < 1:
        return {"kind": "mine", "item": "coal", "count": 1, "prompt": "mine coal", "timeout": 200}
    return {"kind": "craft", "item": "torch", "count": 1, "prompt": "craft torch", "timeout": 100}
'''


class StructureAblationTest(unittest.TestCase):
    def test_controller_compiles_and_routes_from_inventory(self):
        controller = compile_controller(SOURCE)
        state = {
            "task": "torch", "target": "torch", "inventory": {},
            "visible_blocks": [], "nearby_mobs": [], "history": [],
            "last_error": {}, "episode_steps": 0, "max_steps": 1000,
        }
        self.assertEqual(controller(state)["item"], "coal")
        state["inventory"] = {"coal": 1}
        self.assertEqual(controller(state)["item"], "torch")

    def test_controller_rejects_nonterminating_loop(self):
        with self.assertRaisesRegex(ValueError, "While"):
            compile_controller("def next_skill(state):\n    while True:\n        pass\n")

    def test_code_agent_records_skill_outcomes(self):
        agent = CodeAgent("torch", {"source": SOURCE, "revision": 1}, {
            "target_item": "torch", "max_steps": 1000,
        })
        step = agent.current({})
        self.assertEqual(step, Subgoal("mine", "coal", 1, "mine coal", 200))
        agent.failed(step, {}, error={"reason": "timeout"})
        self.assertEqual(agent.history[-1]["result"], "failure")
        self.assertEqual(agent.history[-1]["kind"], "mine")
        self.assertEqual(agent.decision_count, 1)

    def test_chain_accepts_seqand_and_installs_script_executor(self):
        answer = {
            "phases": [
                {"name": "coal", "kind": "mine", "item": "coal", "count": 1,
                 "prompt": "mine coal", "timeout_steps": 200},
                {"name": "torch", "kind": "craft", "item": "torch", "count": 1,
                 "prompt": "craft torch", "timeout_steps": 100},
            ],
            "tree": {
                "type": "seqand", "node_id": "beat", "name": "beat", "description": "chain",
                "children": [
                    {"type": "phase", "node_id": "coal_leaf", "phase": "coal",
                     "executor": {"type": "rl"}},
                    {"type": "phase", "node_id": "torch_leaf", "phase": "torch",
                     "executor": {"type": "rl"}},
                ],
            },
            "reason": "test",
        }
        spec = normalize_chain_spec("torch", answer, 0)
        self.assertEqual(spec["tree"]["children"][1]["executor"]["type"], "script")

    def test_chain_rejects_xor(self):
        answer = {
            "phases": [],
            "tree": {"type": "xor", "node_id": "beat", "children": []},
            "reason": "test",
        }
        with self.assertRaisesRegex(ValueError, "only seqand"):
            normalize_chain_spec("torch", answer, 0)


if __name__ == "__main__":
    unittest.main()
