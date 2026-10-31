"""Pure checks of evidence, curation, frozen repair, and paired acceptance."""
from copy import deepcopy
import unittest

from .recent_mineevolve import (MineEvolveAgent, _steps, accept_mineevolve, curate,
                               episode_feedback, initial_mineevolve, need_remedy,
                               retrieve, typed_feedback, update_mineevolve)


def step(name, item=None, kind="mine"):
    return {"id": name, "kind": kind, "item": item or name, "count": 1,
            "prompt": "collect " + (item or name), "timeout": 600}


def initial():
    return initial_mineevolve("tool", "only public context", lambda stage, prompt:
                             {"goal": "tool", "steps": [step("logs"), step("tool", kind="craft")]}, goal="tool")


def trace(action=None, success=False, before=None, after=None, error=None, coords=()):
    action = _steps([action or step("tool", kind="craft")])[0]
    return {"action": action, "before": {"inventory": before or {}, "visible_blocks": [], "nearby_mobs": []},
            "after": {"inventory": after or {}, "visible_blocks": [], "nearby_mobs": []},
            "coords": list(coords), "status": "success" if success else "failure", "error": error or {},
            "plan_index": 0, "plan": [action]}


def remedy(evidence="failure", guard=None):
    return {"type": "remedy", "c": ["inventory lacks stick for tool"],
            "u": {"repair_action": [step("get_stick", "stick", "craft")],
                  "scope": "unfinished_plan_suffix", "category": "missing_prerequisite"},
            "phi": guard or {}, "rho": 0.7, "E": [evidence], "failure_type": "MISSING_ITEM"}


class MineEvolveTest(unittest.TestCase):
    def test_immutable_goal_and_observable_guards(self):
        with self.assertRaises(ValueError):
            initial_mineevolve("tool", "", lambda stage, prompt: {"goal": "diamond", "steps": []}, goal="tool")
        with self.assertRaises(ValueError):
            _steps([{**step("tool"), "when": {"start_variant": "supplied"}}])
        artifact = initial()
        self.assertEqual(artifact["steps"][0]["kind"], "inspect_chest")
        self.assertTrue(artifact["steps"][0]["optional"])

    def test_monitor_uses_actual_delta_missing_evidence_and_coordinates(self):
        feedback = typed_feedback(trace(before={"logs": 1}, after={"logs": 1},
                                        error={"reason": "missing_materials", "missing": {"stick": 1}}), "failure")
        self.assertEqual(feedback["f"], "MISSING_ITEM")
        self.assertTrue(feedback["l"])
        self.assertTrue(need_remedy([feedback]))
        unknown = typed_feedback(trace(action=step("ore")), "unknown")
        self.assertEqual(unknown["f"], "UNKNOWN")  # No fabricated NAV_STUCK without positions.
        moved = typed_feedback(trace(action=step("ore"), coords=[[0, 0, 0], [10, 0, 0]]), "moved")
        self.assertEqual(moved["f"], "TARGET_UNREACHABLE")
        gained = typed_feedback(trace(action=step("logs"), success=True, after={"logs": 1}), "success")
        self.assertEqual(gained["delta_v"], {"logs": 1})
        self.assertFalse(gained["l"])

    def test_curation_rejects_invented_evidence_and_merges_executable_duplicates(self):
        evidence = typed_feedback(trace(error={"reason": "missing_materials", "missing": {"stick": 1}}), "failure")
        one = remedy()
        two = deepcopy(one)
        two["u"]["repair_action"][0]["id"] = "same_action_different_id"
        store, rejected = curate([one, two, remedy("imagined")], [evidence])
        self.assertEqual(len(store), 1)
        self.assertEqual(store[0]["support_count"], 2)
        self.assertEqual(len(rejected), 1)
        unsupported_skill = {"type": "skill", "c": ["tool"], "u": {"steps": [step("tool")]},
                             "phi": {}, "rho": 0.9, "E": ["failure"]}
        self.assertEqual(curate([unsupported_skill], [evidence])[0], [])

    def test_budgeted_retrieval_enforces_real_inventory_guard(self):
        evidence = typed_feedback(trace(before={"logs": 1}, after={"logs": 1},
                                        error={"reason": "missing_materials"}), "failure")
        store, _ = curate([remedy(guard={"inventory_min": {"logs": 1}})], [evidence])
        self.assertEqual(retrieve(store, "tool", {"inventory": {}}, failures=["MISSING_ITEM"]), [])
        self.assertEqual(retrieve(store, "tool", {"inventory": {"logs": 1}}, budget_tokens=1), [])
        self.assertEqual(len(retrieve(store, "tool", {"inventory": {"logs": 1}}, failures=["MISSING_ITEM"])), 1)

    def test_terminal_attempt_closure_preserves_explicit_failure(self):
        event = trace(action=step("tool"))
        del event["after"]
        row = {"memory": {"mineevolve_trace": [event]}, "final_inventory": {"tool": 1}}
        self.assertEqual(episode_feedback(row)[0]["y"], 0)
        event["status"] = "action_success"
        self.assertEqual(episode_feedback(row)[0]["y"], 1)

    def test_terminal_closure_does_not_reuse_stale_visibility(self):
        event = trace(action=step("ore"))
        event["before"]["visible_blocks"] = ["iron_ore"]
        event["before"]["nearby_mobs"] = ["zombie"]
        del event["after"]
        feedback = episode_feedback({"memory": {"mineevolve_trace": [event]},
                                     "final_inventory": {}, "final_gui_open": True})[0]
        self.assertEqual(feedback["after"], {"inventory": {}, "gui_open": True})
        self.assertNotIn("visible_blocks", feedback["delta_s"])
        self.assertNotIn("nearby_mobs", feedback["delta_s"])
        self.assertEqual(feedback["f"], "GUI_FAIL")

    def test_full_induction_retrieval_and_frozen_prefix_suffix_repair(self):
        artifact = initial()
        agent = MineEvolveAgent("tool", artifact, {"max_steps": 3000})
        action = agent.current({})
        agent.succeeded(action)  # Optional inspection.
        action = agent.current({})
        agent.succeeded(action)  # Logs acquired.
        action = agent.current({"logs": 1})
        agent.failed(action, {"logs": 1}, error={"reason": "missing_materials", "missing": {"stick": 1}})
        row = {"memory": agent.memory, "final_inventory": {"logs": 1}, "success": False, "steps": 60}
        calls = []
        def ask(stage, prompt):
            calls.append(stage)
            if stage == "induce":
                return {"entries": [remedy("e0_2", {"inventory_min": {"logs": 1}}),
                    {"type": "skill", "c": ["obtain logs"], "u": {"steps": [step("collect_logs", "logs")]},
                     "phi": {}, "rho": 0.6, "E": ["e0_1"], "failure_type": "NONE"}]}
            return {"repairs": [{"request_id": "r0", "when": {"inventory_min": {"logs": 1}},
                                  "repaired_suffix": [step("stick", kind="craft"), step("fixed_tool", "tool", "craft")]}]}
        candidate = update_mineevolve(artifact, [row], ask)
        self.assertEqual(calls, ["induce", "adapt"])
        self.assertEqual(len(candidate["knowledge"]), 2)
        self.assertEqual(candidate["steps"], artifact["steps"])
        frozen = MineEvolveAgent("tool", candidate, {"max_steps": 3000})
        action = frozen.current({"logs": 1})
        frozen.succeeded(action)
        action = frozen.current({"logs": 1})
        self.assertEqual(action.item, "tool")
        frozen.failed(action, {"logs": 1}, error={"reason": "missing_materials", "missing": {"stick": 1}})
        action = frozen.current({"logs": 1})
        self.assertEqual(action.item, "stick")
        self.assertEqual(frozen.plan[:2], artifact["steps"][:2])
        self.assertEqual(frozen.memory["applied_repairs"][0]["prefix_length"], 2)
        self.assertEqual(calls, ["induce", "adapt"])  # Runtime has no planner callable.
        self.assertEqual(artifact["knowledge"], [])  # Input remains immutable.

    def test_acceptance_normalizes_complete_case_and_rolls_back(self):
        old = {"goal": "tool"}
        candidate = {"goal": "tool", "knowledge": ["new"]}
        before = [{"case": {"inventory_slots": {0: "logs"}, "seed": 1}, "success": True, "steps": 100}]
        after = [{"case": {"inventory_slots": {"0": "logs"}, "seed": 1}, "success": False, "steps": 10}]
        result = accept_mineevolve(old, candidate, before, after)
        self.assertFalse(result["acceptance"]["accepted"])
        self.assertNotIn("knowledge", result)
        after[0]["case"]["seed"] = 2
        with self.assertRaises(ValueError):
            accept_mineevolve(old, candidate, before, after)


if __name__ == "__main__":
    unittest.main()
