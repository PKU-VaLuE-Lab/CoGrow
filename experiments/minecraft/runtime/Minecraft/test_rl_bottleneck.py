import unittest
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .rl_bottleneck import (episode_cases, select_bottleneck, next_bottleneck,
                            phase_actor_map, task_output, train_task_pools,
                            pool_scores, task_update_count, resume_optimizer)
from .rl_collection import collect_batch
from .extra_baselines import variants
from .rl_finetune import write_json
from .rl_trajectory import PhaseTrajectories
from .test_rl_finetune import transition
from self_evolution.components.rl.backends.minestudio.training.ppo import _tbptt_optimizer_batches


class BottleneckTest(unittest.TestCase):
    def test_secondary_selection_excludes_trained_script_and_successful_episode_failures(self):
        spec = {"phases": [{"name": name, "kind": kind} for name, kind in
                           [("primary", "mine"), ("secondary", "mine"),
                            ("already_good", "mine"), ("craft", "craft")]]}
        rows = [{"task": "bucket", "case": {"start_variant": "vein"}, "success": False,
                 "rl_phase_stats": {"primary": {"attempts": 100, "successes": 0, "steps": 1000},
                                    "secondary": {"attempts": 3, "successes": 1, "steps": 500},
                                    "craft": {"attempts": 200, "successes": 0, "steps": 2000}}},
                {"task": "bucket", "case": {"start_variant": "vein"}, "success": True,
                 "rl_phase_stats": {"already_good": {"attempts": 20, "successes": 1, "steps": 3000}}}]
        selected = select_bottleneck(rows, spec, excluded=["primary"], failed_only=True)
        self.assertEqual(selected["phase"], "secondary")
        self.assertIsNone(select_bottleneck(rows, spec,
                                          excluded=["primary", "secondary"], failed_only=True))

    def test_task_pool_finishes_u30_preserves_models_and_resumes_pending_visit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries, calls = [], []
            for task in ("bucket", "iron_nugget"):
                spec = root / f"{task}_spec.json"
                write_json(spec, {"phases": [{"name": name, "kind": kind} for name, kind in
                                            [("primary", "mine"), ("first", "mine"),
                                             ("hidden", "mine"), ("craft", "craft")]]})
                entries.append({"task": task, "spec": str(spec)})

            def row(task, index):
                return {"task": task, "success": False,
                        "case": {"start_variant": variants(task)[0]},
                        "rl_phase_stats": {
                            "primary": {"attempts": 100, "successes": 0 if index == 1 else 100, "steps": 1000},
                            "first": {"attempts": 4, "successes": 0, "steps": 500},
                            "craft": {"attempts": 200, "successes": 0, "steps": 2000}}}

            def evaluate(task, index):
                output = task_output(root, task, index)
                if (output / "bottleneck.json").exists():
                    return
                write_json(output / "pool_eval" / "summary.json", {"episodes": 1})
                write_json(output / "pool_eval" / "case" / "result.json", row(task, index))

            def launch(task, bottleneck_round):
                calls.append((task, bottleneck_round))
                output = task_output(root, task, bottleneck_round)
                if not bottleneck_round:
                    write_json(output / "bottleneck.json", {"phase": "primary"})
                    (output / "initial.pt").touch()
                selection = json.loads((output / "bottleneck.json").read_text())
                offset = selection.get("phase_update_offset", 0)
                if bottleneck_round:
                    self.assertEqual(selection["phase"], "primary" if bottleneck_round == 1 else "first")
                    self.assertEqual(selection["phase_checkpoints"]["primary"],
                                     str(task_output(root, task, bottleneck_round - 1) / "checkpoints" / "u010.pt"))
                    self.assertNotIn("craft", selection["phase_checkpoints"])
                    self.assertNotIn("craft", selection["pool_scores"])
                    if bottleneck_round == 1:
                        self.assertEqual(offset, 10)
                        self.assertEqual(selection["resume_directory"], str(task_output(root, task)))
                        self.assertEqual(selection["initial_checkpoint"],
                                         str(task_output(root, task) / "checkpoints" / "u010.pt"))
                    if bottleneck_round == 2:
                        self.assertEqual(offset, 0)
                        self.assertEqual(selection["resume_directory"], "")
                        self.assertEqual(selection["baseline_directory"],
                                         str(task_output(root, task, 1) / "eval_u010"))
                checkpoint = output / "checkpoints" / "u010.pt"
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.touch()
                write_json(output / "history.json", [
                    {"update": u, "phase_update": offset + u,
                     "train": {"phase_episodes": 32, "success_rate": 0.75},
                     "rollouts": [{"episodes": 32}]} for u in range(1, 11)])
                write_json(output / "eval_u010" / "summary.json", {"episodes": 32, "successes": 0})
                write_json(output / "eval_u010" / "case" / "result.json", row(task, bottleneck_round + 1))

            with patch("Minecraft.rl_bottleneck.print"):
                train_task_pools(root, entries, launch, evaluate)
                self.assertEqual(calls, [("bucket", 0), ("bucket", 1), ("bucket", 2),
                                         ("iron_nugget", 0), ("iron_nugget", 1), ("iron_nugget", 2)])
                self.assertEqual(task_update_count(root, "bucket"), 30)
                calls.clear()
                train_task_pools(root, entries, launch, evaluate)
                self.assertEqual(calls, [])
                output = task_output(root, "bucket", 2)
                history = json.loads((output / "history.json").read_text())
                write_json(output / "history.json", history[:8])
                train_task_pools(root, entries, launch, evaluate)
                self.assertEqual(calls, [("bucket", 2)])
                self.assertEqual(task_update_count(root, "bucket"), 30)

    def test_failed_primary_prevents_secondary_rounds(self):
        with TemporaryDirectory() as directory:
            calls = []
            with self.assertRaisesRegex(AssertionError, "primary u10 unfinished"):
                train_task_pools(Path(directory), [{"task": "bucket"}],
                                 lambda task, index: calls.append((task, index)),
                                 lambda task, index: None)
            self.assertEqual(calls, [("bucket", 0)])

    def test_pool_scores_bound_retry_weight_and_measure_yield_and_learning(self):
        spec = {"phases": [{"name": name, "kind": kind} for name, kind in
                           [("leaf", "mine"), ("hidden", "mine"), ("script", "craft")]]}
        def row(attempts):
            return {"success": False, "case": {"start_variant": "v"},
                    "rl_phase_stats": {"leaf": {"attempts": attempts, "successes": 0},
                                       "script": {"attempts": 1000, "successes": 0}}}
        once = pool_scores([row(1)], spec, {})
        repeated = pool_scores([row(100)], spec, {})
        self.assertEqual(once["leaf"]["score"], repeated["leaf"]["score"])
        self.assertNotIn("script", once)
        self.assertEqual(once["hidden"]["score"], 0)
        passed = row(1)
        passed["success"] = True
        passed["rl_phase_stats"]["leaf"]["successes"] = 1
        perfect = pool_scores([passed], spec, {})
        self.assertGreater(perfect["leaf"]["score"], 0)
        self.assertLess(perfect["leaf"]["score"], once["leaf"]["score"])
        def history(samples, rates):
            return [{"update": i + 1, "train": {"phase_episodes": samples, "success_rate": rate},
                     "rollouts": [{"episodes": 32}]} for i, rate in enumerate(rates)]
        rich = pool_scores([row(1)], spec, {"leaf": history(32, [0.5] * 10)})
        scarce = pool_scores([row(1)], spec, {"leaf": history(18, [0.5] * 10)})
        self.assertLess(scarce["leaf"]["score"], rich["leaf"]["score"])
        stuck = pool_scores([row(1)], spec, {"leaf": history(32, [0] * 10)})
        improving = pool_scores([row(1)], spec, {"leaf": history(32, [0] * 7 + [0.5] * 3)})
        self.assertGreater(improving["leaf"]["score"], stuck["leaf"]["score"])
        self.assertGreater(stuck["leaf"]["score"], 0)

    def test_optimizer_resume_matches_uninterrupted_adam_step(self):
        data = torch.tensor([[1., 2.], [3., -1.]])
        def step(model, opt):
            opt.zero_grad()
            model(data).square().mean().backward()
            opt.step()
        for phase_updates in [10, 20]:
            policy = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-5)
            for _ in range(phase_updates):
                step(policy, optimizer)
            resumed = deepcopy(policy)
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=2e-5)
            metadata = {"update": 10, "rng_state": {"test": True}}
            if phase_updates == 20:
                metadata["phase_update"] = 20
            with TemporaryDirectory() as directory:
                path = Path(directory) / "optimizer.pt"
                torch.save({"optimizer_state_dicts": {"policy": optimizer.state_dict()},
                            "metadata": metadata}, path)
                with patch("Minecraft.rl_bottleneck.restore_training_rng") as restore:
                    resume_optimizer({"policy": resumed_optimizer}, path, phase_updates)
                    restore.assert_called_once_with({"test": True})
            step(policy, optimizer)
            step(resumed, resumed_optimizer)
            for original, continued in zip(policy.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(original, continued))
                for key in ["step", "exp_avg", "exp_avg_sq"]:
                    self.assertTrue(torch.equal(optimizer.state[original][key], resumed_optimizer.state[continued][key]))

    def test_each_phase_checkpoint_has_a_separate_actor(self):
        runtime = SimpleNamespace()
        mapping = phase_actor_map(runtime,
            {"primary": "primary_u010.pt", "previous": "previous_u010.pt",
             "target": "latest.pt", "untrained": "initial.pt"}, "latest.pt")
        self.assertEqual(mapping["latest.pt"], [0])
        self.assertEqual(runtime.rollout_vpt_actor_count, 4)
        self.assertEqual(len({index[0] for index in mapping.values()}), 4)

    def test_fixed_batch_does_not_replace_timed_out_rollout(self):
        cli = SimpleNamespace(task="bucket", workers=32, episodes=32, jar="test",
                              port_base=61000, train_scope="full_vpt")

        def episode(payload):
            if payload["episode_index"] == 0:
                raise TimeoutError("rollout timed out")
            return {"case": payload["case"], "success": False, "steps": 2,
                    "trajectories": [{"phase": "mining", "episode_score": 0,
                                      "source_index": payload["episode_index"],
                                      "trajectory": {"reward": np.zeros(2)}}]}

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=32) as executor, \
                patch("Minecraft.rl_collection.case_for", side_effect=lambda task, seed, variant:
                      {"world_seed": seed, "config_seed": seed, "start_variant": variant}), \
                patch("Minecraft.rl_collection.run_episode", side_effect=episode), \
                patch("Minecraft.rl_collection.print"):
            summary, trajectories = collect_batch(
                cli, {"phases": [{"name": "mining"}]}, "latest.pt", Path(directory) / "stream",
                1000, executor, selection={"phase": "mining", "training_variants": ["vein"]},
                phase_checkpoints={}, checkpoint_actor_map={}, payload_options={})
        self.assertEqual(summary["sampling"]["timeout_episodes"], 1)
        self.assertEqual(summary["sampling"]["scheduled_episodes"], 32)
        self.assertEqual(summary["next_seed"], 1032)
        self.assertEqual(len(trajectories), 31)
        self.assertTrue(all(row["source_index"] > 0 for row in trajectories))

    def test_fixed_batch_runs_32_fresh_rollouts_and_keeps_slow_failure(self):
        cli = SimpleNamespace(task="bucket", workers=32, episodes=32, jar="test",
                              port_base=61000, train_scope="full_vpt")
        spec = {"phases": [{"name": "mining"}]}
        fast_done, lock = Event(), Lock()
        submitted, sources = [], []

        def case(task, seed, variant):
            return {"world_seed": seed, "config_seed": seed, "start_variant": variant}

        def episode(payload):
            index = payload["episode_index"]
            source = payload.get("world_checkpoint_start")
            self.assertNotIn("world_checkpoint_start", payload)
            self.assertNotIn("world_checkpoint_dir", payload)
            with lock:
                submitted.append(index)
                sources.append((source, payload["case"]["config_seed"]))
            if index == 31:
                fast_done.set()
            if index == 0:
                self.assertTrue(fast_done.wait(5), "the last rollout was never submitted")
            collected = [{"phase": "mining", "episode_score": float(index % 2),
                          "source_index": index, "trajectory": {"reward": np.zeros(2)}}]
            return {"case": payload["case"], "success": False, "steps": 2,
                    "trajectories": collected}

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=32) as executor, \
                patch("Minecraft.rl_collection.case_for", side_effect=case), \
                patch("Minecraft.rl_collection.run_episode", side_effect=episode), \
                patch("Minecraft.rl_collection.print"):
            seed = 1000
            for update in range(1, 4):
                fast_done.clear()
                before = len(sources)
                summary, trajectories = collect_batch(
                    cli, spec, "latest.pt", Path(directory) / f"u{update}", seed, executor,
                    selection={"phase": "mining", "training_variants": ["a", "b", "c"]},
                    phase_checkpoints={}, checkpoint_actor_map={}, payload_options={})
                seed = summary["next_seed"]
                sampling = summary["sampling"]
                self.assertEqual(len(trajectories), 32)
                self.assertEqual(len(sources) - before, 32)
                self.assertEqual(summary["next_seed"], 1000 + update * 32)
                self.assertEqual(sorted(submitted[-32:]), list(range(32)))
                self.assertIn(0, [row["source_index"] for row in trajectories])
                self.assertEqual(sampling["mode"], "fixed_batch")
                self.assertEqual(sampling["peak_in_flight"], 32)
                self.assertEqual(sampling["fresh_selected"], 32)
                self.assertEqual(sampling["checkpoint_selected"], 0)
                self.assertFalse(sampling["world_checkpoint_enabled"])
                self.assertTrue(all(source is None for source, _ in sources[before:]))
            self.assertEqual(len({seed for _, seed in sources}), len(sources))

    def test_fixed_batch_keeps_variant_coverage(self):
        cli = SimpleNamespace(task="bucket", workers=32, episodes=32, jar="test",
                              port_base=61000, train_scope="full_vpt")
        names = ["a", "b", "c", "d"]

        def case(task, seed, variant):
            return {"world_seed": seed, "config_seed": seed, "start_variant": variant}

        def episode(payload):
            return {"case": payload["case"], "success": False, "steps": 2,
                    "trajectories": [{"phase": "mining", "episode_score": 0,
                                      "trajectory": {"reward": np.zeros(2)}}]}

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=32) as executor, \
                patch("Minecraft.rl_collection.case_for", side_effect=case), \
                patch("Minecraft.rl_collection.run_episode", side_effect=episode), \
                patch("Minecraft.rl_collection.print"):
            summary, trajectories = collect_batch(
                cli, {"phases": [{"name": "mining"}]}, "latest.pt", Path(directory) / "batch",
                1001, executor, selection={"phase": "mining", "training_variants": names},
                phase_checkpoints={}, checkpoint_actor_map={}, payload_options={})
        self.assertEqual(len(trajectories), 32)
        self.assertEqual([summary["by_variant"][name]["episodes"] for name in names], [8] * 4)
        self.assertEqual(summary["sampling"]["fresh_selected"], 32)

    def test_fixed_batch_does_not_replace_rollouts_missing_the_target_phase(self):
        cli = SimpleNamespace(task="bucket", workers=32, episodes=32, jar="test",
                              port_base=61000, train_scope="full_vpt")

        def case(task, seed, variant):
            return {"world_seed": seed, "config_seed": seed, "start_variant": variant}

        def episode(payload):
            reached = payload["episode_index"] < 8
            return {"case": payload["case"], "success": False, "steps": 2,
                    "trajectories": [{"phase": "mining", "episode_score": 0,
                                      "trajectory": {"reward": np.zeros(2)}}] if reached else []}

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=32) as executor, \
                patch("Minecraft.rl_collection.case_for", side_effect=case), \
                patch("Minecraft.rl_collection.run_episode", side_effect=episode), \
                patch("Minecraft.rl_collection.print"):
            summary, trajectories = collect_batch(
                cli, {"phases": [{"name": "mining"}]}, "latest.pt", Path(directory) / "batch",
                1000, executor, selection={"phase": "mining", "training_variants": ["vein"]},
                phase_checkpoints={}, checkpoint_actor_map={}, payload_options={})
        self.assertEqual(summary["episodes"], 32)
        self.assertEqual(summary["next_seed"], 1032)
        self.assertEqual(summary["sampling"]["fresh_selected"], 8)
        self.assertEqual(summary["sampling"]["checkpoint_selected"], 0)
        self.assertEqual(len(trajectories), 8)

    def test_world_restore_preserves_tree_progress_and_remaining_budget(self):
        from .root import RootAgent
        from .runner import run_episode
        spec = {"schema_version": 4, "spec_mode": "tree", "curriculum_id": "test",
                "max_steps": 20,
                "phases": [{"name": "prep", "kind": "craft", "item": "torch", "count": 1,
                            "prompt": "craft torch", "timeout_steps": 5},
                           {"name": "wheat", "kind": "mine", "item": "wheat", "count": 3,
                            "prompt": "harvest wheat", "timeout_steps": 2}],
                "tree": {"type": "seqand", "node_id": "root", "name": "test", "description": "test",
                         "children": [{"type": "phase", "node_id": "prep_leaf", "phase": "prep",
                                       "executor": {"type": "script", "skill": "craft", "arguments": {}}},
                                      {"type": "phase", "node_id": "wheat_leaf", "phase": "wheat",
                                       "executor": {"type": "rl"}}]}}
        case = {"world_seed": 1, "config_seed": 2, "max_steps": 20,
                "task_name": "bread", "setting_profile": "test"}
        source = RootAgent("bread", spec, case)
        source.cursor.completed.add("prep_leaf")
        state = {"cursor": {k: deepcopy(v) for k, v in source.cursor.__dict__.items()
                            if k not in {"index", "functions", "env"}},
                 "repairs": [], "repair_count": 0, "retry_count": 0, "phase_number": 2,
                 "environment": {"episode_steps": 12, "recoveries": 0, "ore_levels": set(),
                                 "height_steps": {}, "ore_rng_state": random.Random(1).getstate()}}
        env = SimpleNamespace(episode_steps=0, recoveries=0, ore_rng=random.Random())
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def step(env, *_):
            env.episode_steps += 1
            return {}, {"inventory": {"0": {"type": "wheat", "quantity": (env.episode_steps - 12) // 2}},
                        "benchmark_success": False}, None

        def sample(payload, **kwargs):
            return {}, True, transition(0, kwargs["obs"]["condition"])

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "world.json"
            checkpoint.with_suffix(".executor.pkl").write_bytes(pickle.dumps(state))
            with patch("Minecraft.runner.patch_minestudio_text_sample_dtype"), \
                    patch("Minecraft.runner.init_worker_episode", return_value=(env, {}, {"inventory": {}, "benchmark_success": False}, None, {})) as init, \
                    patch("Minecraft.runner.extract_frame", return_value=frame), \
                    patch("Minecraft.runner.step_env", side_effect=step), \
                    patch("Minecraft.runner.sample_with_central_vpt", side_effect=sample), \
                    patch("Minecraft.runner.clear_central_vpt_episode_state"), \
                    patch("Minecraft.runner.close_worker_env"):
                result = run_episode({"method": "root", "task": "bread", "root_spec": spec,
                    "output": directory, "proxy": "", "episode_index": 0, "jar": "test",
                    "port_base": 61000, "port_pool_size": 96, "workers": 32, "case": case,
                    "structured_only": True, "collect_rl": True, "collect_phases": ["wheat"],
                    "policy_train_scope": "full_vpt", "rl_reward_mode": "completion",
                    "stop_after_collect_phase": True, "world_checkpoint_start": str(checkpoint)})
            self.assertEqual(init.call_args.args[8], str(checkpoint))
            self.assertEqual(result["start_step"], 12)
            self.assertEqual(result["steps"], 18)
            self.assertEqual(result["rollout_steps"], 6)
            self.assertEqual(result["trajectories"][0]["trajectory"]["recurrent_reset_steps"], [0, 2, 4])
            self.assertTrue(all("mine_wheat" in event["phase"] for event in result["events"]))

    def test_terminal_reward_has_no_progress_shaping(self):
        collector = PhaseTrajectories("completion")
        condition = {"target_count": 3}
        for index, (before, after) in enumerate(((0, 1), (1, 2), (2, 3))):
            collector.append("wheat", transition(0, condition), condition, index == 0, before, after)
        row = collector.results(0, "bread")[0]
        self.assertEqual(row["trajectory"]["reward"].tolist(), [0, 0, 1])
        self.assertEqual(row["trajectory"]["recurrent_reset_steps"], [0])

    def test_full_phase_keeps_longest_episode_in_one_fragment(self):
        lengths = [5, 300, 1300, 2100]
        sequences = [{"advantage": [0] * n, "recurrent_reset_steps": [0]} for n in lengths]
        batches = list(_tbptt_optimizer_batches(sequences, list(range(4)), max(lengths), 1, 16, "context"))
        fragments = [fragment for _, batch in batches for fragment in batch]
        self.assertEqual(fragments, [([i], 0, n) for i, n in enumerate(lengths)])

    def test_selection_and_exact_batch_size(self):
        rows = [{"task": "bucket", "case": {"start_variant": "vein"}, "rl_phase_stats": {
            "mining": {"attempts": 3, "successes": 1, "steps": 500},
            "wood": {"attempts": 2, "successes": 2, "steps": 700}}}]
        spec = {"phases": [{"name": "mining", "kind": "mine"}, {"name": "wood", "kind": "mine"}]}
        selected = select_bottleneck(rows, spec)
        self.assertEqual(selected["phase"], "mining")
        self.assertEqual(selected["training_variants"], ("vein",))
        cases = episode_cases(("a", "b", "c"), 1000, 32)
        self.assertEqual(len(cases), 32)
        self.assertEqual(len(set(cases)), 32)

    def test_full_phase_preserves_only_real_retry_resets(self):
        sequence = {"advantage": [0] * 900, "recurrent_reset_steps": [0, 180, 360]}
        batches = list(_tbptt_optimizer_batches([sequence], [0], 900, 1, 16, "context"))
        self.assertEqual([fragment for _, batch in batches for fragment in batch],
                         [([0], 0, 180), ([0], 180, 180), ([0], 360, 540)])

    def test_collector_keeps_retries_and_stops_before_downstream_script(self):
        from .methods import Subgoal
        from .runner import run_episode
        goal = Subgoal("mine", "wheat", 3, "harvest wheat", 2)
        agent = SimpleNamespace(active_phase="wheat", current=lambda *_: goal,
                                succeeded=lambda *_: None, failed=lambda *_: None,
                                cursor=SimpleNamespace(completed={"prep"}, selected={}),
                                repairs=[], repair_count=0, retry_count=0)
        env = SimpleNamespace(episode_steps=0, recoveries=0, ore_rng=random.Random(1),
                              ore_levels=set(), height_steps={})
        info = {"inventory": {}, "benchmark_success": False}
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        def step(env, *_):
            env.episode_steps += 1
            inventory = {"0": {"type": "wheat", "quantity": env.episode_steps // 2}}
            return {}, {"inventory": inventory, "benchmark_success": False}, None

        def sample(payload, **kwargs):
            return {}, True, transition(0, kwargs["obs"]["condition"])

        with TemporaryDirectory() as directory, \
                patch("Minecraft.runner.patch_minestudio_text_sample_dtype"), \
                patch("Minecraft.runner._make_agent", return_value=agent), \
                patch("Minecraft.runner.init_worker_episode", return_value=(env, {}, info, None, None)), \
                patch("Minecraft.runner.extract_frame", return_value=frame), \
                patch("Minecraft.runner.step_env", side_effect=step), \
                patch("Minecraft.runner.sample_with_central_vpt", side_effect=sample), \
                patch("Minecraft.runner.write_phase_end_checkpoint", return_value={
                    "checkpoint_path": str(Path(directory) / "world.json")}) as save_world, \
                patch("Minecraft.runner.clear_central_vpt_episode_state"), \
                patch("Minecraft.runner.close_worker_env"):
            result = run_episode({"method": "root", "task": "bread", "output": directory,
                "proxy": "", "episode_index": 0, "jar": "test", "port_base": 50000,
                "port_pool_size": 96, "workers": 32, "structured_only": True,
                "case": {"world_seed": 1, "config_seed": 1, "max_steps": 20,
                         "task_name": "bread", "setting_profile": "test"},
                "collect_rl": True, "collect_phases": ["wheat"], "policy_train_scope": "full_vpt",
                "rl_reward_mode": "completion", "stop_after_collect_phase": True,
                "world_checkpoint_dir": directory})
            state = pickle.loads((Path(directory) / "world.executor.pkl").read_bytes())
            self.assertEqual(state["environment"]["episode_steps"], 0)
            self.assertEqual(state["cursor"]["completed"], {"prep"})
            self.assertEqual(save_world.call_count, 1)
        trajectory = result["trajectories"][0]["trajectory"]
        self.assertEqual(result["steps"], 6)
        self.assertEqual(trajectory["reward"].tolist(), [0, 0, 0, 0, 0, 1])
        self.assertEqual(trajectory["recurrent_reset_steps"], [0, 2, 4])


if __name__ == "__main__":
    unittest.main()
