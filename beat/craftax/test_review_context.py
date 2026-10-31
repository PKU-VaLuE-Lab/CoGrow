"""Prevent asynchronous planner replies from undoing automatic graduation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from beat.craftax.online_control import apply_current_review, recover_review_context


class ReviewContextTest(unittest.TestCase):
    def test_graduated_focus_rejects_both_revision_and_keep_without_side_effects(self):
        context = dict(frame=308805632, revision=3,
                       focus_node_ids=["iron_pickaxe_phase", "diamond_phase"])
        for action in ["revise_curriculum", "keep_training"]:
            with self.subTest(action=action):
                learner = dict(focus=["diamond_phase"], memory="accepted experiment",
                               optimizer=[1, 2, 3], next_review_frame=400000000)
                original = deepcopy(learner)
                decision = dict(action=action,
                                focus_node_ids=["iron_pickaxe_phase", "diamond_phase"],
                                memory="outdated experiment")

                def mutate(reply):
                    learner.update(focus=reply["focus_node_ids"], memory=reply["memory"])

                apply = Mock(side_effect=mutate)
                result = apply_current_review(decision, context, 3, learner["focus"], apply)
                self.assertEqual(result["reason"], "focus_changed")
                self.assertEqual(result["source_focus_node_ids"], context["focus_node_ids"])
                self.assertEqual(result["current_focus_node_ids"], ["diamond_phase"])
                apply.assert_not_called()
                self.assertEqual(learner, original)

    def test_current_context_applies_the_exact_reply_once(self):
        context = dict(revision=3, focus_node_ids=["iron_pickaxe_phase", "diamond_phase"])
        decision = dict(action="revise_curriculum", config_changes={"entropy_coef": .001})
        apply = Mock()
        self.assertIsNone(apply_current_review(decision, context, 3,
                          ["iron_pickaxe_phase", "diamond_phase"], apply))
        apply.assert_called_once_with(decision)
        self.assertIs(apply.call_args.args[0], decision)

    def test_revision_change_rejects_even_if_focus_names_match(self):
        context = dict(revision=3, focus_node_ids=["diamond_phase"])
        apply = Mock()
        result = apply_current_review({}, context, 4, ["diamond_phase"], apply)
        self.assertEqual(result["reason"], "curriculum_changed")
        apply.assert_not_called()

    def test_a_fresh_review_can_intentionally_revisit_an_earlier_focus(self):
        context = dict(revision=3, focus_node_ids=["diamond_phase"])
        decision = dict(action="revise_curriculum",
                        focus_node_ids=["iron_pickaxe_phase", "diamond_phase"])
        apply = Mock()
        self.assertIsNone(apply_current_review(decision, context, 3, ["diamond_phase"], apply))
        apply.assert_called_once_with(decision)

    def test_unrecoverable_legacy_context_is_not_guessed(self):
        apply = Mock()
        result = apply_current_review({}, {"revision": 3}, 3, ["diamond_phase"], apply)
        self.assertEqual(result["reason"], "missing_focus_context")
        apply.assert_not_called()

    def test_legacy_context_recovers_the_original_focus_without_mutating_the_snapshot(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            evidence = Path(directory) / "evidence"
            evidence.mkdir()
            (evidence / "statistics.json").write_text(json.dumps(
                {"focus_node_ids": ["iron_pickaxe_phase", "diamond_phase"]}))
            original = dict(revision=3, directory=directory)
            context = recover_review_context(original)
            self.assertNotIn("focus_node_ids", original)
            apply = Mock()
            result = apply_current_review({}, context, 3, ["diamond_phase"], apply)
            self.assertEqual(result["reason"], "focus_changed")
            apply.assert_not_called()

    def test_missing_or_invalid_legacy_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            evidence = Path(directory) / "evidence"
            evidence.mkdir()
            for contents in [None, "invalid JSON"]:
                if contents is not None:
                    (evidence / "statistics.json").write_text(contents)
                context = recover_review_context(dict(revision=3, directory=directory))
                apply = Mock()
                result = apply_current_review({}, context, 3, ["diamond_phase"], apply)
                self.assertEqual(result["reason"], "missing_focus_context")
                apply.assert_not_called()

    def test_captured_focus_is_authoritative_without_reading_recovery_evidence(self):
        context = dict(revision=3, focus_node_ids=["diamond_phase"])
        self.assertIs(recover_review_context(context), context)

    def test_applicator_error_is_not_swallowed_or_called_a_stale_reply(self):
        apply = Mock(side_effect=ValueError("invalid curriculum"))
        with self.assertRaisesRegex(ValueError, "invalid curriculum"):
            apply_current_review({}, dict(revision=3, focus_node_ids=["diamond_phase"]),
                                 3, ["diamond_phase"], apply)
        apply.assert_called_once()


if __name__ == "__main__":
    unittest.main()
