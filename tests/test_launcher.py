"""Check the public CLI contract without importing a simulator."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run
from cogrow_core.evaluation import save_result
from cogrow_core.routing import ROOT


class LauncherTest(unittest.TestCase):
    def preview(self, *args):
        output = io.StringIO()
        with patch("cogrow_core.runner.subprocess.run") as spawn, contextlib.redirect_stdout(output):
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

    def test_every_paper_route_resolves_and_hands_off_its_checkpoint(self):
        for env in run.ENVIRONMENTS:
            adapter = run.route(env)
            for task in adapter.TASKS:
                for method in adapter.METHODS:
                    with self.subTest(env=env, task=task, method=method):
                        args = ["--env", env, "--task", task, "--method", method]
                        frozen = method in getattr(adapter, "EVAL_ONLY", ())
                        if frozen:
                            args.insert(0, "evaluate")
                        with patch("cogrow_core.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as spawn:
                            self.assertEqual(run.main(args), 0)
                        calls = spawn.call_args_list
                        self.assertGreaterEqual(len(calls), 1 if frozen else 2)
                        for call in calls:
                            command, cwd = call.args[0], call.kwargs["cwd"]
                            entry = Path(*command[2].split(".")).with_suffix(".py") if command[1] == "-m" else Path(command[1])
                            self.assertTrue((cwd / entry).is_file(), str(cwd / entry))
                        evaluation = calls[-1].args[0]
                        self.assertIn(str(ROOT / "runs" / env / task / method / "seed-0/evaluate"), " ".join(evaluation))
                        if not frozen:
                            group = "all-goals" if method in getattr(adapter, "SHARED_TRAINING", ()) else task
                            train = str(ROOT / "runs" / env / group / method / "seed-0/train")
                            self.assertIn(train, " ".join(calls[0].args[0]))
                            self.assertIn(train, " ".join(evaluation))

    def test_one_command_with_custom_output_and_episode_count(self):
        for env in run.ENVIRONMENTS:
            with self.subTest(env=env):
                commands = self.preview("--env", env, "--output", "runs/example", "--episodes", "7").splitlines()
                self.assertIn("runs/example/train", commands[0])
                self.assertIn("runs/example/train", commands[-1])
                self.assertIn("runs/example/evaluate", commands[-1])
                self.assertIn("episodes 7", commands[-1])

    def test_training_failure_prevents_evaluation(self):
        with patch("cogrow_core.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 17)) as spawn:
            self.assertEqual(run.main(["--env", "craftax"]), 17)
            spawn.assert_called_once()

    def test_robocasa_evaluation_seed_is_independent_of_learner_seed(self):
        command = self.preview("evaluate", "--env", "robocasa", "--seed", "3")
        self.assertIn("seed-0/train", command)
        self.assertIn("seed-3/evaluate", command)

    def test_invalid_requests_fail_before_starting_any_process(self):
        with patch("cogrow_core.runner.subprocess.run") as spawn, contextlib.redirect_stderr(io.StringIO()):
            for request in [
                [], ["--env", "robocasa", "--seed", "2"],
                ["--env", "minecraft", "--method", "point"],
                ["--env", "craftax", "--task", "OpenDrawer"],
                ["--env", "language_table", "--checkpoint", "other-run"],
                ["--env", "craftax", "--", "--seed", "2"],
                ["evaluate", "--env", "robocasa", "--episodes", "0"],
            ]:
                with self.subTest(request=request), self.assertRaises(SystemExit):
                    run.main(request)
            spawn.assert_not_called()

    def test_recorded_results_without_simulators(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), patch("cogrow_core.runner.subprocess.run") as spawn:
            self.assertEqual(run.main(["results"]), 0)
        spawn.assert_not_called()
        for item in ("58.6%", "40.13%", "72.36%", "23.70%", "final training success"):
            self.assertIn(item, stream.getvalue())

    def test_result_preserves_metrics_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp) / "evaluate/evaluation.json"
            scores = dict(env="craftax", task="collect_diamond", method="cogrow", seed=0,
                          checkpoint="policy", episodes=4, successes=1, success_rate=0.25, world_seed=11)
            save_result(path, **scores)
            self.assertEqual(json.loads(path.read_text()), scores)
            with self.assertRaises(FileExistsError):
                save_result(path, **scores)
            with self.assertRaises(ValueError):
                save_result(path, **{**scores, "successes": 4})

    def test_robocasa_stage_boundaries_and_failed_stage(self):
        args = ["train", "--env", "robocasa", "--task", "OpenDrawer"]
        stages = self.preview(*args).splitlines()
        self.assertEqual(len(stages), 3)
        self.assertIn("--previous", stages[-1])
        self.assertEqual(len(self.preview("train", "--env", "robocasa", "--task", "OpenMicrowave").splitlines()), 1)
        with patch("cogrow_core.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 17)) as spawn:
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
                 patch("cogrow_core.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as spawn:
                run.main(["evaluate", "--env", "robocasa", "--checkpoint", str(checkpoint),
                          "--output", str(output), "--episodes", "7"])
            argv = spawn.call_args.args[0]
            self.assertEqual(Path(argv[0]), Path(sys.executable))
            for flag, expected in [("--checkpoint", str(checkpoint)), ("--output", str(output)), ("--episodes", "7")]:
                self.assertEqual(argv[argv.index(flag) + 1], expected)


if __name__ == "__main__":
    unittest.main()
