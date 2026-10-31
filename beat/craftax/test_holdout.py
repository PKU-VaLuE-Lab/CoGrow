"""Protocol checks using synthetic outcomes; no environment worlds are sampled."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from beat.craftax.holdout import EPISODES, WORLD_SEEDS, validate_result, validate_world_seeds


def example_result(world_seed=WORLD_SEEDS[0]):
    worlds = [dict(episode_index=i, success=i < 512) for i in range(EPISODES)]
    return dict(method="beat", task="collect_diamond", holdout_index=0,
                world_seed=world_seed, episodes=EPISODES, worlds=worlds,
                successes=512, success_rate=0.5)


class HoldoutContractTests(unittest.TestCase):
    def test_original_cohort_remains_default(self):
        validate_result(example_result())
        self.assertEqual(validate_world_seeds(WORLD_SEEDS), (100000000, 100010000))

    def test_new_cohort_requires_explicit_selection(self):
        seeds = (110000000, 110010000)
        result = example_result(seeds[0])
        validate_result(result, seeds)
        with self.assertRaisesRegex(ValueError, "world seed"):
            validate_result(result)
        with self.assertRaisesRegex(ValueError, "world seed"):
            validate_result(example_result(), seeds)

    def test_invalid_world_cohorts(self):
        for seeds in ((1,), (1, 2, 3), (1, 1), (-1, 2), (True, 2),
                      (1.0, 2), (2**32-1, 2)):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_world_seeds(seeds)

    def test_incomplete_and_corrupt_results_are_rejected(self):
        valid = example_result()
        cases = []
        short = deepcopy(valid); short["worlds"].pop(); cases.append(short)
        duplicate = deepcopy(valid); duplicate["worlds"][1]["episode_index"] = 0; cases.append(duplicate)
        nonboolean = deepcopy(valid); nonboolean["worlds"][0]["success"] = 1; cases.append(nonboolean)
        bad_count = deepcopy(valid); bad_count["successes"] += 1; cases.append(bad_count)
        bad_rate = deepcopy(valid); bad_rate["success_rate"] = 0.9; cases.append(bad_rate)
        nonfinite = deepcopy(valid); nonfinite["success_rate"] = float("nan"); cases.append(nonfinite)
        for index, result in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                validate_result(result)

    def test_cached_results_must_match_worlds_and_job(self):
        path = Path(__file__).resolve().parents[2]/"scripts/run_craftax_online_final_eval.py"
        spec = importlib.util.spec_from_file_location("test_final_eval_driver", path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        seeds = (110000000, 110010000)
        command = ["python", "evaluate.py", "--method", "beat", "--task", "collect_diamond",
                   "--holdout-index", "0", "--world-seed", str(seeds[0]), "--episodes", str(EPISODES)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"synthetic.json"
            output.write_text(json.dumps(example_result(seeds[0])))
            driver.validate_cached_result(output, command, seeds)
            output.write_text(json.dumps(example_result()))
            with self.assertRaisesRegex(ValueError, "world seed"):
                driver.validate_cached_result(output, command, seeds)
            wrong_task = example_result(seeds[0]); wrong_task["task"] = "enter_dungeon"
            output.write_text(json.dumps(wrong_task))
            with self.assertRaisesRegex(ValueError, "does not match"):
                driver.validate_cached_result(output, command, seeds)


if __name__ == "__main__":
    unittest.main()
