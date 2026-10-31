"""Exercise the actual graduation expressions without importing JAX trainers."""

import ast
from pathlib import Path
import unittest


class GoalGraduationTest(unittest.TestCase):
    def graduation_decision(self, trainer, stage, stage_count, root, conditional):
        path = Path(__file__).with_name(trainer)
        tree = ast.parse(path.read_text())
        assignments = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                assignments[node.targets[0].id] = node
        decision = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "graduation_rate >= threshold"
        )
        block = ast.Module(
            body=[
                assignments["threshold"],
                assignments["graduation_rate"],
                ast.If(test=decision.test, body=decision.body[:1], orelse=[]),
            ],
            type_ignores=[],
        )
        values = {
            "config": {"goal_success_rate": 0.99, "graduation_success_rate": 0.3},
            "target_skill": stage,
            "skills": [None] * stage_count,
            "stage_index": stage,
            "curriculum": {"stage_node_ids": [None] * stage_count},
            "goal_row": {"success_rate": root},
            "row": {"conditional_action_required_success_rate": conditional},
            "conditional_action_required_rate": conditional,
            "graduated": False,
        }
        exec(compile(ast.fix_missing_locations(block), str(path), "exec"), values)
        return values["graduated"]

    def test_final_stage_uses_root_success(self):
        for trainer in ("train.py", "adaptive.py"):
            for stage_count in (1, 3):
                for root, conditional, expected in (
                    (0.0, 1.0, False),
                    (253 / 256, 1.0, False),
                    (254 / 256, 0.0, True),
                    (1.0, 0.0, True),
                ):
                    with self.subTest(trainer=trainer, stages=stage_count, root=root):
                        self.assertEqual(
                            self.graduation_decision(
                                trainer, stage_count - 1, stage_count, root, conditional
                            ),
                            expected,
                        )

    def test_intermediate_stage_still_uses_conditional_success(self):
        for trainer in ("train.py", "adaptive.py"):
            for root, conditional, expected in ((0.0, 0.3, True), (1.0, 0.29, False)):
                with self.subTest(trainer=trainer, root=root):
                    self.assertEqual(
                        self.graduation_decision(trainer, 1, 3, root, conditional),
                        expected,
                    )


if __name__ == "__main__":
    unittest.main()
