"""Regression checks for asynchronous experiment timing in planner evidence."""
from copy import deepcopy
import json
import unittest

from beat.craftax.online_control import previous_decision_summary


class DecisionProgressTest(unittest.TestCase):
    def setUp(self):
        self.history = [dict(total_frames=frame, success_rate=frame/200)
                        for frame in range(10, 121, 10)]

    def test_first_pending_review_has_no_accepted_experiment(self):
        self.assertIsNone(previous_decision_summary([], self.history, 120))
        self.assertIsNone(previous_decision_summary(
            [dict(event="planner_started", frame=50)], self.history, 120))

    def test_keep_uses_application_instead_of_zero_or_evidence_frame(self):
        events = [dict(event="planner_started", frame=50),
                  dict(event="planner_kept_training", total_frames=80,
                       decision=dict(action="keep_training", review_after_frames=30))]
        result = previous_decision_summary(events, self.history, 120)
        self.assertEqual(result["evidence_frame"], 50)
        self.assertEqual(result["applied_frame"], 80)
        self.assertEqual(result["frames_since_application"], 40)
        self.assertEqual(result["requested_review_after_frames"], 30)
        progress = result["root_progress_since_application"]
        self.assertEqual(progress["evaluations_since"], 4)
        self.assertAlmostEqual(progress["baseline_mean"], .35)
        self.assertAlmostEqual(progress["recent_mean"], .55)

    def test_later_keep_survives_stale_failed_and_pending_reviews(self):
        events = [dict(event="planner_started", frame=20),
                  dict(event="planner_revision_applied", total_frames=40,
                       decision=dict(action="revise_curriculum")),
                  dict(event="planner_started", frame=60),
                  dict(event="planner_kept_training", total_frames=80,
                       decision=dict(action="keep_training")),
                  dict(event="planner_started", frame=90),
                  dict(event="planner_stale", total_frames=100),
                  dict(event="planner_started", frame=105),
                  dict(event="planner_error", total_frames=110),
                  dict(event="planner_started", frame=115)]
        result = previous_decision_summary(events, self.history, 120)
        self.assertEqual(result["action"], "keep_training")
        self.assertEqual(result["evidence_frame"], 60)
        self.assertEqual(result["applied_frame"], 80)
        self.assertIsNone(result["requested_review_after_frames"])

    def test_missing_source_is_not_guessed_and_json_recovery_is_identical(self):
        events = [dict(event="planner_started", frame=20),
                  dict(event="planner_error", total_frames=30),
                  dict(event="planner_revision_applied", total_frames=40,
                       decision=dict(action="revise_curriculum"))]
        original = deepcopy((events, self.history))
        result = previous_decision_summary(events, self.history, 120)
        self.assertIsNone(result["evidence_frame"])
        self.assertEqual(result["applied_frame"], 40)
        self.assertEqual(result, previous_decision_summary(
            json.loads(json.dumps(events)), json.loads(json.dumps(self.history)), 120))
        self.assertEqual((events, self.history), original)


if __name__ == "__main__":
    unittest.main()
