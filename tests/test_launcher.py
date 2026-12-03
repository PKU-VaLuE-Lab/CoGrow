"""Check the public CLI contract without importing a simulator."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run


class LauncherTest(unittest.TestCase):
    def preview(self, *args):
        output = io.StringIO()
        with patch("run.subprocess.run") as spawn, contextlib.redirect_stdout(output):
            self.assertEqual(run.main([*args, "--dry-run"]), 0)
        spawn.assert_not_called()
        return output.getvalue()

    def test_environment_alone_selects_training_and_evaluation(self):
        for name in run.ENVIRONMENTS:
            with self.subTest(environment=name):
                task = run.route(name).TASKS[0]
                train_path = f"runs/{name}/{task}/cogrow/seed-0/train"
                self.assertIn(train_path, self.preview("train", "--env", name))
                self.assertIn(train_path, self.preview("evaluate", "--env", name))

    def test_robocasa_stage_boundaries_and_failed_stage(self):
        args = ["train", "--env", "robocasa", "--task", "OpenDrawer"]
        stages = self.preview(*args).splitlines()
        self.assertEqual(len(stages), 3)
        self.assertIn("--previous", stages[-1])
        self.assertEqual(len(self.preview("train", "--env", "robocasa", "--task", "OpenMicrowave").splitlines()), 1)
        with patch("run.subprocess.run", return_value=subprocess.CompletedProcess([], 17)) as spawn:
            self.assertEqual(run.main(args), 17)
            spawn.assert_called_once()

    def test_native_craftax_baselines_share_training_across_goals(self):
        for task in run.route("craftax").TASKS:
            args = ["--env", "craftax", "--method", "ppo", "--task", task]
            self.assertIn("all-goals/ppo/seed-0/train", self.preview("train", *args))
            evaluation = self.preview("evaluate", *args)
            self.assertIn("all-goals/ppo/seed-0/train", evaluation)
            self.assertIn(f"{task}/ppo/seed-0/evaluate", evaluation)

    def test_external_interpreter_and_custom_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "input"
            output = Path(temp) / "output"
            with patch.dict(os.environ, {"COGROW_PYTHON_ROBOCASA": sys.executable}), \
                 patch("run.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as spawn:
                run.main(["evaluate", "--env", "robocasa", "--checkpoint", str(checkpoint),
                          "--output", str(output), "--episodes", "7"])
            argv = spawn.call_args.args[0]
            self.assertEqual(Path(argv[0]), Path(sys.executable).resolve())
            for flag, expected in [("--checkpoint", str(checkpoint)), ("--output", str(output)), ("--episodes", "7")]:
                self.assertEqual(argv[argv.index(flag) + 1], expected)


if __name__ == "__main__":
    unittest.main()
