from __future__ import annotations

import unittest
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .rl_trajectory import PhaseTrajectories, phase_reward
from .rl_finetune import batch_cases, batch_variants, capture_training_rng, restore_training_rng
from .plot_rl_training import evaluation_directories
from .runner import _auto_mining_pickaxe
from .rl_finetune_shield_experts import EXPERT_PHASES, expert_actor_args, expert_cases
from self_evolution.components.rl.backends.minestudio.training.ppo import concat_ppo_trajectories
from self_evolution.components.rl.backends.minestudio.training.vpt_actor_rl import save_optimizer_checkpoint


def transition(head, condition=None):
    row = {key: np.zeros(2, dtype=np.float16) for key in (
        "latent", "value_latent", "aux", "base_buttons", "base_camera", "old_buttons", "old_camera",
    )}
    row.update(buttons=np.array([0]), camera=np.array([0]), old_logprob=np.float32(0),
               task_index=0, head_index=head, vpt_image=np.zeros((2, 2, 3), dtype=np.uint8))
    if condition is not None:
        row["policy_condition"] = condition
    return row


class RLFineTuneTest(unittest.TestCase):
    def test_split_experts_collect_128_distinct_cases_at_original_conditional_ratios(self):
        expected = {
            "wood": {"iron_ingot__tree_near": 16, "iron_ingot__tree_wide": 48,
                     "iron_block__tree_near": 16, "iron_block__tree_wide": 48},
            "iron": {"iron_world__tree_near": 64, "iron_world__tree_wide": 64},
        }
        for expert, counts in expected.items():
            cases = expert_cases(expert, 1103091, 128)
            self.assertEqual(len(cases), 128)
            self.assertEqual(len(set(cases)), 128)
            self.assertEqual(Counter(name for name, _ in cases), counts)
            next_seed = max(seed for _, seed in cases) + 1
            self.assertFalse(set(cases) & set(expert_cases(expert, next_seed, 128)))

    def test_split_expert_actors_pin_distinct_models_and_share_initial_replicas(self):
        cli = SimpleNamespace(actor_count=2, workers=32, actor_device="cuda:0", steve="steve")
        runtime = expert_actor_args(cli, {"wood": "wood.pt", "iron": "iron.pt"})
        self.assertEqual(runtime.rollout_vpt_actor_checkpoints, ["wood.pt", "iron.pt"])
        self.assertEqual(runtime.rollout_vpt_actor_checkpoint_map, {"wood.pt": [0], "iron.pt": [1]})
        runtime = expert_actor_args(cli, {"wood": "u015.pt", "iron": "u015.pt"})
        self.assertEqual(runtime.rollout_vpt_actor_checkpoint_map, {"u015.pt": [0, 1]})

    def test_runner_routes_and_clears_both_models_but_collects_only_target_phase(self):
        from .methods import Subgoal
        from .runner import run_episode
        phases = [EXPERT_PHASES["iron"], EXPERT_PHASES["wood"]]
        goals = [Subgoal("mine", "iron_block", 1, "mine iron", 20),
                 Subgoal("mine", "oak_log", 2, "gather oak logs", 20)]

        class Agent:
            index = 0
            memory = {}

            def current(self, inventory, frame):
                self.active_phase = phases[self.index]
                return goals[self.index]

            def succeeded(self, step):
                self.index += 1

        agent = Agent()
        env = SimpleNamespace(episode_steps=0, recoveries=0)
        info = {"inventory": {}, "benchmark_success": False}
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def step(env, args, previous_info, action, mixed):
            goal = goals[env.episode_steps]
            env.episode_steps += 1
            inventory = {**previous_info["inventory"], str(env.episode_steps):
                         {"type": goal.item, "quantity": goal.count}}
            return {}, {"inventory": inventory, "benchmark_success": env.episode_steps == 2}, None

        def sample(payload, **kwargs):
            return {}, True, transition(kwargs["head_index"], kwargs["obs"]["condition"])

        checkpoints = {phases[0]: "iron.pt", phases[1]: "wood.pt"}
        actor_map = {"iron.pt": [0], "wood.pt": [1]}
        with TemporaryDirectory() as directory, \
                patch("Minecraft.runner.patch_minestudio_text_sample_dtype"), \
                patch("Minecraft.runner._make_agent", return_value=agent), \
                patch("Minecraft.runner.init_worker_episode", return_value=(env, {}, info, None, None)), \
                patch("Minecraft.runner.extract_frame", return_value=frame), \
                patch("Minecraft.runner.step_env", side_effect=step), \
                patch("Minecraft.runner.sample_with_central_vpt", side_effect=sample) as sampler, \
                patch("Minecraft.runner.clear_central_vpt_episode_state") as clear, \
                patch("Minecraft.runner.close_worker_env"):
            result = run_episode({
                "method": "root", "task": "shield_tree_routes8", "output": directory,
                "proxy": "", "episode_index": 0, "jar": "test", "port_base": 50000,
                "port_pool_size": 96, "workers": 32, "structured_only": True,
                "case": {"world_seed": 1, "config_seed": 1, "max_steps": 10,
                         "task_name": "shield", "setting_profile": "test"},
                "rl_checkpoint": "u015.pt", "phase_checkpoints": checkpoints,
                "central_vpt_checkpoint_actor_map": actor_map,
                "phase_head_indices": {phases[0]: 5, phases[1]: 8},
                "collect_rl": True, "collect_phases": [phases[1]], "policy_train_scope": "full_vpt",
            })
        self.assertTrue(result["success"])
        self.assertEqual([call.args[0]["checkpoint"] for call in sampler.call_args_list], ["iron.pt", "wood.pt"])
        self.assertEqual([call.kwargs["collect_vpt_input"] for call in sampler.call_args_list], [False, True])
        self.assertEqual([call.kwargs["predict_value"] for call in sampler.call_args_list], [False, True])
        self.assertEqual([row["phase"] for row in result["trajectories"]], [phases[1]])
        self.assertEqual({call.args[0]["checkpoint"] for call in clear.call_args_list}, {"iron.pt", "wood.pt"})
        self.assertTrue(all(call.args[0]["central_vpt_checkpoint_actor_map"] == actor_map
                            for call in clear.call_args_list))

    def test_corrected_executor_controls_do_not_join_original_evaluations(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            control = Path(directory) / "corrected"
            history = [{"update": 5, "evaluation": {}}]
            self.assertEqual([(split, update) for split, update, _ in evaluation_directories(run, history)],
                             [("eval", 0), ("eval", 5)])
            summary = control / "eval_u000" / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.touch()
            history.append({"update": 6, "evaluation_control": str(control)})
            history.append({"update": 10, "evaluation": {}, "evaluation_control": str(control)})
            self.assertEqual([(split, update) for split, update, _ in evaluation_directories(run, history)],
                             [("eval", 0), ("eval", 10),
                              ("eval_previous_executor", 0), ("eval_previous_executor", 5)])
            summary = control / "eval_u005" / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.touch()
            entries = evaluation_directories(run, history)
            self.assertEqual([(split, update) for split, update, _ in entries],
                             [("eval", 0), ("eval", 5), ("eval", 10),
                              ("eval_previous_executor", 0), ("eval_previous_executor", 5)])
            self.assertEqual(entries[0][2], control / "eval_u000")
            self.assertEqual(entries[2][2], run / "eval_u010")

    def test_two_executor_repairs_keep_separate_paired_curves(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            tool_control = Path(directory) / "tool_fix"
            gui_control = Path(directory) / "gui_fix"
            for control, updates in ((tool_control, (0, 5)), (gui_control, (0, 10))):
                for update in updates:
                    summary = control / f"eval_u{update:03d}" / "summary.json"
                    summary.parent.mkdir(parents=True)
                    summary.touch()
            history = [{"update": 5, "evaluation": {}},
                       {"update": 10, "evaluation": {}, "evaluation_control": str(tool_control)}]
            entries = evaluation_directories(run, history, gui_control)
            expected = [("eval", 0), ("eval", 10),
                        ("eval_previous_executor", 0), ("eval_previous_executor", 5),
                        ("eval_previous_executor_1", 0), ("eval_previous_executor_1", 5),
                        ("eval_previous_executor_1", 10)]
            self.assertEqual([(split, update) for split, update, _ in entries], expected)
            self.assertEqual(entries[1][2], gui_control / "eval_u010")
            self.assertEqual(entries[-1][2], run / "eval_u010")
            history.append({"update": 11, "evaluation_control": str(gui_control)})
            self.assertEqual(evaluation_directories(run, history), entries)
            history.append({"update": 15, "evaluation": {}, "evaluation_control": str(gui_control)})
            entries = evaluation_directories(run, history)
            self.assertEqual([(update, path) for split, update, path in entries if split == "eval"],
                             [(0, gui_control / "eval_u000"), (10, gui_control / "eval_u010"),
                              (15, run / "eval_u015")])

    def test_auto_pickaxe_preserves_spec_sword_and_axe(self):
        inventory = {"iron_sword": 1, "iron_axe": 1, "iron_pickaxe": 1}
        for item in ("string", "oak_log", "jungle_log", "oak_wood", "crimson_stem",
                     "warped_hyphae", "logs", "wood", "dirt", "sand", "gravel"):
            with self.subTest(item=item):
                self.assertEqual(_auto_mining_pickaxe(item, inventory), "")
        for item in ("iron_ore", "iron_block", "diamond_ore", "diamond_block"):
            with self.subTest(item=item):
                self.assertEqual(_auto_mining_pickaxe(item, inventory), "iron_pickaxe")
                self.assertEqual(_auto_mining_pickaxe(item, {**inventory, "diamond_pickaxe": 1}),
                                 "diamond_pickaxe")
        self.assertEqual(_auto_mining_pickaxe("iron_ore", {}), "")

    def test_model_all_optimizers_and_rng_continue_the_same_next_update(self):
        self.addCleanup(restore_training_rng, capture_training_rng(()))
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)

        def make_model():
            model = torch.nn.ModuleDict({"actor": torch.nn.Linear(3, 2), "critic": torch.nn.Linear(3, 1)})
            return model, {name: torch.optim.Adam(head.parameters(), lr=0.01)
                           for name, head in model.items()}

        def step(model, optimizers):
            x = torch.randn(4, 3)[np.random.permutation(4)] * random.random()
            for optimizer in optimizers.values():
                optimizer.zero_grad()
            sum(head(x).square().mean() for head in model.values()).backward()
            for optimizer in optimizers.values():
                optimizer.step()

        model, optimizers = make_model()
        step(model, optimizers)
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pt"
            optimizer_path = Path(directory) / "optimizers.pt"
            torch.save(model.state_dict(), model_path)
            save_optimizer_checkpoint(optimizer_path, optimizers, {
                "update": 1, "rng_state": capture_training_rng(()),
            })
            step(model, optimizers)
            expected_model = deepcopy(model.state_dict())
            expected_optimizers = {name: deepcopy(opt.state_dict()) for name, opt in optimizers.items()}

            resumed_model, resumed_optimizers = make_model()
            resumed_model.load_state_dict(torch.load(model_path, weights_only=True))
            saved = torch.load(optimizer_path, weights_only=False)
            for name, optimizer in resumed_optimizers.items():
                optimizer.load_state_dict(saved["optimizer_state_dicts"][name])
            restore_training_rng(saved["metadata"]["rng_state"])
            step(resumed_model, resumed_optimizers)

        for name, value in resumed_model.state_dict().items():
            torch.testing.assert_close(value, expected_model[name], rtol=0, atol=0)
        for name, optimizer in resumed_optimizers.items():
            actual = optimizer.state_dict()
            self.assertEqual(actual["param_groups"], expected_optimizers[name]["param_groups"])
            for parameter, state in actual["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, expected_optimizers[name]["state"][parameter][key],
                                               rtol=0, atol=0)

    def test_bucket_training_focus_preserves_evaluation_distribution(self):
        self.assertEqual(batch_variants("bucket", True), ("vein",))
        self.assertEqual(set(batch_variants("bucket", False)), {"ready", "ore", "vein", "chest"})
        self.assertEqual(batch_variants("iron_nugget", True), ("ore", "block"))
        self.assertEqual(set(batch_variants("iron_nugget", False)), {"ready", "ore", "block", "chest"})
        self.assertEqual(batch_variants("shield_tree_routes8", True), batch_variants("shield_tree_routes8", False))

    def test_shield_iron_and_wide_wood_focus_keeps_balanced_evaluation(self):
        task, seed_start = "shield_tree_routes8", 1103051
        names = batch_variants(task, False)
        training = batch_cases(task, seed_start, 32, True)
        counts = Counter(name for name, _ in training)
        self.assertEqual(len(training), 32)
        self.assertEqual(len(set(training)), 32)
        self.assertEqual(counts, {
            "iron_ingot__tree_near": 2, "iron_ingot__tree_wide": 6,
            "iron_block__tree_near": 2, "iron_block__tree_wide": 6,
            "iron_world__tree_near": 8, "iron_world__tree_wide": 8,
        })
        next_seed = max(seed for _, seed in training) + 1
        self.assertEqual(next_seed, seed_start + 8)
        self.assertFalse(set(training) & set(batch_cases(task, next_seed, 32, True)))
        evaluation = batch_cases(task, 103001, 32, False)
        self.assertEqual(evaluation, [(names[index % 8], 103001 + index // 8) for index in range(32)])

    def test_other_task_case_schedules_are_unchanged(self):
        for task in ("bucket", "iron_nugget", "tripwire_hook_tree8", "jukebox_tree_routes8", "crossbow_combat16"):
            for collect in (False, True):
                with self.subTest(task=task, collect=collect):
                    names = batch_variants(task, collect)
                    expected = [(names[index % len(names)], 100 + index // len(names)) for index in range(32)]
                    self.assertEqual(batch_cases(task, 100, 32, collect), expected)

    def test_inventory_reward_only_pays_progress_and_completion(self):
        rewards = [phase_reward(0, 1, 3), phase_reward(1, 1, 3), phase_reward(1, 3, 3)]
        self.assertAlmostEqual(sum(rewards), 1.0)
        self.assertEqual(phase_reward(3, 4, 3), 0)
        self.assertEqual(phase_reward(1, 0, 3), 0)

    def test_retry_keeps_rewards_but_replays_new_condition_and_recurrent_reset(self):
        collector = PhaseTrajectories()
        condition = {"text": "mine iron", "cond_scale": 6.0, "target_count": 3}
        sampled1 = {**condition, "sample": [1.0]}
        sampled2 = {**condition, "sample": [2.0]}
        collector.append("ore", transition(2, sampled1), condition, True, 0, 0)
        collector.append("ore", transition(2), condition, False, 0, 1)
        collector.append("ore", transition(2, sampled2), condition, True, 1, 3)
        result = collector.results(7, "bucket")[0]
        self.assertEqual(result["episode_index"], 7)
        self.assertEqual(result["trajectory"]["recurrent_reset_steps"], [0, 2])
        self.assertEqual([s["start"] for s in result["trajectory"]["policy_condition_segments"]], [0, 2])
        data, metrics = concat_ppo_trajectories([result], SimpleNamespace(policy_train_scope="full_vpt"))
        self.assertEqual(metrics["ppo_kept_transition_count"], 3)
        np.testing.assert_array_equal(data["head_index"], [2, 2, 2])
        np.testing.assert_allclose(data["reward"], [0, 0.8 / 3, 0.8 * 2 / 3 + 0.2])

    def test_reacquiring_items_across_retries_does_not_repeat_reward(self):
        collector = PhaseTrajectories()
        condition = {"target_count": 2}
        counts = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        for index, (before, after) in enumerate(zip(counts, counts[1:])):
            collector.append("wood", transition(0), condition, index % 2 == 0, before, after)
        self.assertAlmostEqual(collector.results(0, "jukebox")[0]["episode_score"], 0.4)
        collector.append("wood", transition(0), condition, False, 1, 2)
        collector.append("wood", transition(0), condition, True, 2, 0)
        collector.append("wood", transition(0), condition, False, 0, 2)
        self.assertAlmostEqual(collector.results(0, "jukebox")[0]["episode_score"], 1.0)

    def test_best_progress_is_per_phase_and_excludes_initial_inventory(self):
        collector = PhaseTrajectories()
        condition = {"target_count": 2}
        collector.append("wood", transition(0), condition, True, 0, 1)
        collector.append("iron", transition(3), condition, True, 0, 1)
        collector.append("wood", transition(0), condition, True, 1, 0)
        collector.append("wood", transition(0), condition, False, 0, 1)
        collector.append("wood", transition(0), condition, False, 1, 2)
        collector.append("iron", transition(3), condition, False, 1, 2)
        collector.append("already_one", transition(4), condition, True, 1, 2)
        scores = {row["phase"]: row["episode_score"] for row in collector.results(0, "test")}
        self.assertAlmostEqual(scores["wood"], 1.0)
        self.assertAlmostEqual(scores["iron"], 1.0)
        self.assertAlmostEqual(scores["already_one"], 0.6)

    def test_two_phases_keep_independent_heads_and_root_identity(self):
        collector = PhaseTrajectories()
        condition = {"target_count": 1}
        collector.append("wood", transition(0), condition, True, 0, 1)
        collector.append("iron", transition(3), condition, True, 0, 0)
        rows = collector.results(4, "shield_tree_routes8")
        self.assertEqual([r["trajectory"]["head_index"] for r in rows], [0, 3])
        self.assertEqual([r["episode_index"] for r in rows], [4, 4])


if __name__ == "__main__":
    unittest.main()
