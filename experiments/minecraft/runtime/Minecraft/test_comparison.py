from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from self_evolution.components.rl.backends.minestudio.benchmarks.jarvis1.environment import (
    JarvisTable2Environment,
    episode_commands,
    initial_inventory_slots,
)

from self_evolution.components.rl.backends.minestudio import gui_skills as gui
from self_evolution.components.rl.backends.minestudio.gui_skills import _can_craft, missing_materials, skill_action
from self_evolution.components.rl.backends.minestudio.tasks.dynamic_phase import inventory_count
from .methods import FixedJarvis, Subgoal, XenonStar, from_planner_step
from .root import STEVE_PROMPT_GUIDANCE, RootAgent, plan_to_spec, revise_spec, single_leaf, validation_score
from .settings import GOALS, HORIZONS, case_for


class ComparisonTest(unittest.TestCase):
    def test_codex_planner_reuses_completed_call_after_downstream_failure(self):
        from .methods import CodexPlanner
        with tempfile.TemporaryDirectory() as root:
            call = Path(root) / "call_01"
            call.mkdir()
            (call / "codex_stdout.log").write_text('{"cached": true}')
            planner = CodexPlanner(Path(root), limit=1)
            with patch("Minecraft.methods.run_codex_json", side_effect=AssertionError("called")):
                self.assertEqual(planner.ask("ignored"), {"cached": True})
        self.assertEqual(planner.calls, 1)

    def test_revision_normalizes_direct_condition_selector(self):
        from .mixed_pilot import revise
        planner = Mock()
        planner.ask.return_value = {
            "phases": [{"name": "a", "kind": "equip", "item": "iron_axe", "count": 1,
                        "prompt": "equip", "timeout_steps": 40},
                       {"name": "b", "kind": "equip", "item": "iron_axe", "count": 1,
                        "prompt": "equip", "timeout_steps": 40}],
            "tree": {"type": "xor", "node_id": "x", "name": "x", "description": "x",
                     "selector": {"type": "inventory_count_at_least", "items": ["stick"], "count": 1},
                     "children": [{"type": "phase", "node_id": "a1", "phase": "a",
                                   "executor": {"type": "script", "skill": "equip", "arguments": {"item": "iron_axe", "count": 1}}},
                                  {"type": "phase", "node_id": "b1", "phase": "b",
                                   "executor": {"type": "script", "skill": "equip", "arguments": {"item": "iron_axe", "count": 1}}}]},
            "reason": "test",
        }
        updated = revise("torch", {"tree": {}, "phases": []}, [], planner, 0)
        self.assertEqual(updated["tree"]["selector"]["type"], "minestudio_condition")

    def test_frozen_artifacts_select_best_development_spec_without_planner(self):
        from .mixed_pilot import frozen_artifacts
        with tempfile.TemporaryDirectory() as root:
            task_dir = Path(root) / "torch_routes8"
            task_dir.mkdir()
            (task_dir / "spec_r0.json").write_text(json.dumps({"curriculum_id": "r0"}))
            (task_dir / "spec_r2.json").write_text(json.dumps({"curriculum_id": "r2"}))
            (task_dir / "root_r0_summary.json").write_text(json.dumps({"episodes": 8, "successes": 7}))
            (task_dir / "root_r2_summary.json").write_text(json.dumps({"episodes": 8, "successes": 6}))
            for method in ("jarvis1_frozen", "xenon_star_frozen"):
                (task_dir / method).mkdir()
                (task_dir / method / "frozen_plan.json").write_text(json.dumps({"method": method}))
            spec, plans, source = frozen_artifacts("torch_routes8", [Path(root)])
        self.assertEqual(spec["curriculum_id"], "r0")
        self.assertEqual(set(plans), {"jarvis1_frozen", "xenon_star_frozen"})
        self.assertEqual(source.name, "torch_routes8")

    def test_frozen_artifacts_break_ties_toward_earlier_spec(self):
        from .mixed_pilot import frozen_artifacts
        with tempfile.TemporaryDirectory() as root:
            task_dir = Path(root) / "torch_routes8"
            task_dir.mkdir()
            for revision in (0, 1):
                (task_dir / f"spec_r{revision}.json").write_text(json.dumps({"curriculum_id": f"r{revision}"}))
                (task_dir / f"root_r{revision}_summary.json").write_text(
                    json.dumps({"episodes": 8, "successes": 7}))
            for method in ("jarvis1_frozen", "xenon_star_frozen"):
                (task_dir / method).mkdir()
                (task_dir / method / "frozen_plan.json").write_text(json.dumps({"method": method}))
            spec, _, _ = frozen_artifacts("torch_routes8", [Path(root)])
        self.assertEqual(spec["curriculum_id"], "r0")

    def test_campfire_routes_preserve_final_recipe_logs(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        self.assertEqual(len(TASKS["campfire_routes8"]["variants"]), 8)
        case = mixed_case("campfire_routes8", 17, "block_planks")
        self.assertEqual(case["target_item"], "campfire")
        self.assertEqual(case["initial_inventory"]["oak_log"], 3)
        self.assertTrue(any("minecraft:coal_block" in command for command in case["setup_commands"]))
        spec = library_spec("campfire_routes8")
        self.assertEqual(spec["tree"]["type"], "seqand")
        self.assertTrue(any(phase["item"] == "campfire" for phase in spec["phases"]))

    def test_compass_routes_cover_independent_source_product(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        self.assertEqual(len(TASKS["compass_routes16"]["variants"]), 16)
        held = mixed_case("compass_routes16", 17, "iron_block__red_block")
        self.assertEqual(held["initial_inventory"]["iron_block"], 1)
        self.assertEqual(held["initial_inventory"]["redstone_block"], 1)
        world = mixed_case("compass_routes16", 17, "iron_world__red_world")
        self.assertTrue(any("minecraft:iron_block" in command for command in world["setup_commands"]))
        self.assertTrue(any("minecraft:redstone_block" in command for command in world["setup_commands"]))
        spec = library_spec("compass_routes16")
        self.assertLessEqual(len(spec["phases"]), 16)
        self.assertEqual(spec["phases"][-1]["item"], "compass")

    def test_clock_routes_transfer_the_same_source_product_to_gold(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        self.assertEqual(len(TASKS["clock_routes16"]["variants"]), 16)
        held = mixed_case("clock_routes16", 17, "gold_ore__red_block")
        self.assertEqual(held["initial_inventory"]["gold_ore"], 4)
        self.assertEqual(held["initial_inventory"]["redstone_block"], 1)
        world = mixed_case("clock_routes16", 17, "gold_world__red_world")
        self.assertTrue(any("minecraft:gold_block" in command for command in world["setup_commands"]))
        self.assertTrue(any("minecraft:redstone_block" in command for command in world["setup_commands"]))
        spec = library_spec("clock_routes16")
        self.assertLessEqual(len(spec["phases"]), 16)
        self.assertEqual(spec["phases"][-1]["item"], "clock")

    def test_bookshelf_combat_routes_include_real_controller_bottlenecks(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        self.assertEqual(len(TASKS["bookshelf_combat12"]["variants"]), 12)
        hard = mixed_case("bookshelf_combat12", 17, "cows_field_tree")
        commands = hard["setup_commands"]
        self.assertEqual(sum("summon minecraft:cow" in command for command in commands), 5)
        self.assertTrue(any("minecraft:sugar_cane" in command for command in commands))
        self.assertTrue(any("minecraft:oak_log" in command for command in commands))
        spec = library_spec("bookshelf_combat12")
        self.assertLessEqual(len(spec["phases"]), 16)
        self.assertEqual(spec["phases"][-1]["item"], "bookshelf")

    def test_item_frame_combat_crosses_leather_and_wood_progress(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        self.assertEqual(len(TASKS["item_frame_combat12"]["variants"]), 12)
        hard = mixed_case("item_frame_combat12", 17, "cows_tree")
        commands = hard["setup_commands"]
        self.assertEqual(sum("summon minecraft:cow" in command for command in commands), 3)
        self.assertTrue(any("minecraft:oak_log" in command for command in commands))
        held = mixed_case("item_frame_combat12", 17, "hide_planks")
        self.assertEqual(held["initial_inventory"]["rabbit_hide"], 4)
        self.assertEqual(held["initial_inventory"]["oak_planks"], 4)
        spec = library_spec("item_frame_combat12")
        self.assertLessEqual(len(spec["phases"]), 16)
        self.assertEqual(spec["phases"][-1]["item"], "item_frame")

    def test_medium_route_tasks_remove_final_item_shortcuts(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        expected = {"white_bed_routes4": 4, "bread_routes4": 4,
                    "pumpkin_pie_routes4": 4, "lever_routes6": 6, "book_routes6": 6}
        for task, count in expected.items():
            with self.subTest(task=task):
                self.assertEqual(len(TASKS[task]["variants"]), count)
                target = TASKS[task]["target_item"]
                for variant in TASKS[task]["variants"]:
                    self.assertNotIn(target, mixed_case(task, 17, variant)["initial_inventory"])
                spec = library_spec(task)
                self.assertLessEqual(len(spec["phases"]), 16)
                self.assertEqual(spec["phases"][-1]["item"], target)

        held_wool = mixed_case("white_bed_routes4", 17, "heldwool_log")
        self.assertEqual(held_wool["initial_inventory"]["white_wool"], 3)
        wool_wall = mixed_case("white_bed_routes4", 17, "blocks_log")
        self.assertTrue(any("minecraft:white_wool" in c for c in wool_wall["setup_commands"]))
        bread = mixed_case("bread_routes4", 17, "hay_chest")
        self.assertTrue(any("minecraft:hay_block" in c for c in bread["setup_commands"]))
        self.assertTrue(any("minecraft:crafting_table" in c for c in bread["setup_commands"]))
        ready_bread = mixed_case("bread_routes4", 17, "wheat_table")
        self.assertEqual(ready_bread["initial_inventory"]["wheat"], 3)
        pie = mixed_case("pumpkin_pie_routes4", 17, "worldpumpkin_cane")
        self.assertTrue(any("minecraft:pumpkin" in c for c in pie["setup_commands"]))
        self.assertTrue(any("minecraft:sugar_cane" in c for c in pie["setup_commands"]))
        lever = mixed_case("lever_routes6", 17, "worldstone_log")
        self.assertTrue(any("minecraft:stone" in c for c in lever["setup_commands"]))
        book = mixed_case("book_routes6", 17, "hide_field")
        self.assertEqual(book["initial_inventory"]["rabbit_hide"], 4)

    def test_threshold_challenge_tasks_are_balanced_and_executable(self):
        from .mixed_tasks import TASKS, library_spec, mixed_case
        expected = {
            "shield_tree_routes8": 8,
            "white_bed_combat8": 8,
            "book_field_routes8": 8,
            "jukebox_tree_routes8": 8,
            "dispenser_combat16": 16,
            "sticky_piston_physical8": 8,
            "lead_combat8": 8,
            "map_field_routes16": 16,
            "bow_tree_combat8": 8,
            "fishing_rod_tree_combat8": 8,
            "note_block_tree8": 8,
            "smithing_table_tree8": 8,
            "tripwire_hook_tree8": 8,
            "stonecutter_physical8": 8,
            "grindstone_physical8": 8,
            "cartography_table_field8": 8,
            "loom_combat8": 8,
            "white_banner_combat8": 8,
            "cauldron_iron_table8": 8,
            "crossbow_combat16": 16,
            "detector_rail_physical16": 16,
            "enchanting_table_physical16": 16,
        }
        for task, count in expected.items():
            with self.subTest(task=task):
                self.assertEqual(len(TASKS[task]["variants"]), count)
                target = TASKS[task]["target_item"]
                for variant in TASKS[task]["variants"]:
                    self.assertNotIn(target, mixed_case(task, 23, variant)["initial_inventory"])
                spec = library_spec(task)
                self.assertEqual(spec["tree"]["type"], "seqand")
                self.assertEqual(spec["phases"][-1]["item"], target)

        shield = mixed_case("shield_tree_routes8", 23, "iron_world__tree_wide")
        self.assertTrue(any("iron_block" in c for c in shield["setup_commands"]))
        self.assertGreaterEqual(sum("oak_log" in c for c in shield["setup_commands"]), 2)
        bed = mixed_case("white_bed_combat8", 23, "wool_sheep__tree_near")
        self.assertGreaterEqual(sum("summon minecraft:sheep" in c for c in bed["setup_commands"]), 4)
        book = mixed_case("book_field_routes8", 23, "leather_cows__field_wide")
        self.assertTrue(any("sugar_cane" in c for c in book["setup_commands"]))
        dispenser = mixed_case("dispenser_combat16", 23, "bow_spiders__stone_world__red_world")
        self.assertTrue(any("difficulty normal" in c for c in dispenser["setup_commands"]))
        self.assertTrue(any("summon minecraft:spider" in c for c in dispenser["setup_commands"]))
        sticky = mixed_case("sticky_piston_physical8", 23, "wood_log__iron_ore__red_ore")
        self.assertTrue(any("slime_block" in c for c in sticky["setup_commands"]))
        map_case = mixed_case("map_field_routes16", 23, "iron_world__red_world")
        self.assertTrue(any("sugar_cane" in c for c in map_case["setup_commands"]))
        self.assertTrue(any("minecraft:sugar_cane" in c for c in book["setup_commands"]))
        bow = mixed_case("bow_tree_combat8", 23, "string_spiders__tree_wide")
        self.assertTrue(any("summon minecraft:spider" in c for c in bow["setup_commands"]))
        note = mixed_case("note_block_tree8", 23, "red_chest__tree_wide")
        self.assertTrue(any("minecraft:chest" in c for c in note["setup_commands"]))
        hook = mixed_case("tripwire_hook_tree8", 23, "iron_world__tree_wide")
        self.assertTrue(any("minecraft:iron_block" in c for c in hook["setup_commands"]))
        stonecutter = mixed_case("stonecutter_physical8", 23, "iron_world__stone_wide")
        self.assertGreaterEqual(sum("minecraft:stone" in c for c in stonecutter["setup_commands"]), 3)
        grindstone = mixed_case("grindstone_physical8", 23, "wood_tree_near__stone_world")
        self.assertTrue(any("minecraft:oak_log" in c for c in grindstone["setup_commands"]))
        cartography = mixed_case("cartography_table_field8", 23,
                                 "paper_field_wide__tree_near")
        self.assertTrue(any("minecraft:sugar_cane" in c for c in cartography["setup_commands"]))
        loom = mixed_case("loom_combat8", 23, "string_spiders__tree_wide")
        self.assertTrue(any("summon minecraft:spider" in c for c in loom["setup_commands"]))
        banner = mixed_case("white_banner_combat8", 23, "wool_sheep__tree_wide")
        self.assertGreaterEqual(sum("summon minecraft:sheep" in c for c in banner["setup_commands"]), 6)
        cauldron = mixed_case("cauldron_iron_table8", 23, "iron_world__table_chest")
        self.assertTrue(any("minecraft:iron_block" in c for c in cauldron["setup_commands"]))
        self.assertTrue(any("minecraft:chest" in c for c in cauldron["setup_commands"]))
        crossbow = mixed_case("crossbow_combat16", 23,
                              "string_cobweb__iron_ore__tree_near")
        self.assertTrue(any("minecraft:cobweb" in c for c in crossbow["setup_commands"]))
        detector = mixed_case("detector_rail_physical16", 23, "iron_world__red_world")
        self.assertTrue(any("minecraft:stone" in c for c in detector["setup_commands"]))
        enchanting = mixed_case("enchanting_table_physical16", 23,
                                "diamond_ore__book_parts__obsidian_world")
        self.assertTrue(any("minecraft:diamond_ore" in c for c in enchanting["setup_commands"]))
        self.assertTrue(any("minecraft:obsidian" in c for c in enchanting["setup_commands"]))

    def test_repair_chooses_available_conversion_or_harvest(self):
        plan = [{"kind": kind, "item": item, "count": count, "prompt": kind, "timeout": 600}
                for kind, item, count in [("craft", "bread", 1), ("craft", "wheat", 3),
                                          ("mine", "wheat", 3)]]
        for inventory, expected in [({"crafting_table": 1}, "mine"),
                                    ({"crafting_table": 1, "hay_block": 1}, "craft")]:
            with self.subTest(inventory=inventory):
                agent = RootAgent("bread", plan_to_spec("bread", 1800, plan), {})
                agent.failed(agent.current(inventory), inventory,
                             error={"reason": "missing_materials", "missing": {"wheat": 3}})
                self.assertEqual(agent.current(inventory).kind, expected)

    def test_chest_inspection_is_not_a_missing_material_producer(self):
        from .mixed_tasks import mixed_case
        plan = [{"kind": kind, "item": item, "count": 1, "prompt": prompt, "timeout": 600}
                for kind, item, prompt in [("inspect_chest", "white_wool", "inspect chest"),
                                          ("craft", "red_wool", "craft red wool"),
                                          ("mine", "white_wool", "collect wool")]]
        agent = RootAgent("red_wool", plan_to_spec("red_wool", 1200, plan),
                          mixed_case("red_wool", 17, "sheep"))
        inventory = {"red_dye": 1, "iron_axe": 1}
        agent.succeeded(agent.current(inventory), inventory)
        agent.failed(agent.current(inventory), inventory,
                     error={"reason": "missing_materials", "missing": {"white_wool": 1}})
        self.assertEqual(agent.current(inventory).kind, "mine")

    def test_workbench_revision_can_keep_tree_without_copying_nested_json(self):
        from .workbench_pilot import revise
        initial = plan_to_spec("crafting_table", 2000, [
            {"kind": "mine", "item": "logs", "count": 1, "prompt": "chop down the tree"}])
        planner = Mock()
        planner.ask.return_value = {"phases": initial["phases"], "tree": None, "reason": "keep structure"}
        updated = revise(initial, [], planner, 1)
        self.assertEqual(updated["tree"], initial["tree"])
        self.assertIn("return tree=null", planner.ask.call_args.args[0])

    def test_workbench_mixed_inventory_and_real_chest_setup(self):
        from .workbench_pilot import pilot_case
        planks = pilot_case(17, "planks")
        self.assertEqual(initial_inventory_slots(planks), {35: {"type": "oak_planks", "quantity": 4}})
        self.assertTrue(any("minecraft:oak_planks 4" in c for c in episode_commands(planks)))
        chest = pilot_case(17, "chest")
        self.assertEqual(initial_inventory_slots(chest), {})
        commands = episode_commands(chest)
        self.assertTrue(any("minecraft:chest" in c and "minecraft:crafting_table" in c for c in commands))
        self.assertFalse(any("/give" in c for c in commands))

    def test_inspect_chest_finishes_without_a_container(self):
        from self_evolution.components.rl.backends.minestudio import gui_skills
        info = {"inventory": {}, "is_gui_open": False}
        memory = {}
        with patch.object(gui_skills, "_encode", side_effect=lambda raw: raw):
            for _ in range(10):
                action, memory = skill_action("inspect_chest", {"item": "crafting_table"}, "inspect",
                                              SimpleNamespace(memory=memory, env_info=info))
                state = memory["minestudio_gui_skills"]["inspect"]
                if state["done"]:
                    break
        self.assertTrue(state["done"])
        self.assertEqual(state["inspection"], "no_container_opened")

    def test_auto_equip_closes_gui_and_returns_control_to_steve(self):
        from . import runner
        from self_evolution.components.rl.backends.minestudio import gui_skills
        env = SimpleNamespace(episode_steps=0, recoveries=0)
        info = {"inventory": {0: {"type": "wooden_pickaxe", "quantity": 1}},
                "benchmark_success": False, "is_gui_open": True}
        obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8)}
        case = {**case_for("stone_pickaxe", 17), "max_steps": 30}
        spec = plan_to_spec("stone_pickaxe", 30, [{"kind": "mine", "item": "cobblestone",
                            "count": 3, "prompt": "dig down", "timeout": 20}])
        actions = []

        def advance(_env, _args, _info, action, *_):
            actions.append(action)
            if action["button"] == "inventory":
                info["is_gui_open"] = not info["is_gui_open"]
            if action["button"] == "policy":
                self.assertFalse(info["is_gui_open"])
                info["benchmark_success"] = True
            env.episode_steps += 1
            return obs, info, None

        with tempfile.TemporaryDirectory() as output, \
             patch.object(runner, "patch_minestudio_text_sample_dtype"), \
             patch.object(runner.CodexPlanner, "ask", side_effect=AssertionError("Online planner called")), \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None, None)), \
             patch.object(gui_skills, "_encode", side_effect=lambda raw: raw), \
             patch.object(runner, "sample_with_central_vpt", return_value=({"button": "policy"}, None, None)), \
             patch.object(runner, "step_env", side_effect=advance), \
             patch.object(runner, "clear_central_vpt_episode_state"), \
             patch.object(runner, "close_worker_env"):
            result = runner.run_episode({"case": case, "output": output, "root_spec": spec,
                "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                "port_pool_size": 1, "workers": 1, "method": "root", "task": "stone_pickaxe"})
        self.assertTrue(result["success"])
        self.assertEqual(actions[0]["button"], "inventory")
        self.assertEqual(actions[-1]["button"], "policy")
        self.assertLess(result["steps"], 30)

    def test_frozen_rollout_never_calls_planner_even_at_reflection_interval(self):
        from . import runner
        env = SimpleNamespace(episode_steps=0, recoveries=0)
        info = {"inventory": {}, "benchmark_success": False, "is_gui_open": False}
        obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8)}
        case = {**case_for("stone_pickaxe", 17), "max_steps": 2400}
        plan = {"steps": [{"kind": "mine", "item": "logs", "count": 3,
                           "prompt": "chop down the tree", "timeout": 1800}]}

        def advance(*_):
            env.episode_steps += 1200
            return obs, info, None

        with tempfile.TemporaryDirectory() as output, \
             patch.object(runner, "patch_minestudio_text_sample_dtype"), \
             patch.object(runner.CodexPlanner, "ask", side_effect=AssertionError("Online planner called")) as ask, \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None, None)), \
             patch.object(runner, "sample_with_central_vpt", return_value=({}, None, None)), \
             patch.object(runner, "step_env", side_effect=advance), \
             patch.object(runner, "clear_central_vpt_episode_state"), \
             patch.object(runner, "close_worker_env"):
            result = runner.run_episode({"case": case, "output": output, "frozen_plan": plan,
                "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                "port_pool_size": 1, "workers": 1, "method": "optimus1_frozen", "task": "stone_pickaxe"})
        ask.assert_not_called()
        self.assertEqual(result["codex_calls"], 0)
        self.assertEqual(result["execution_mode"], "frozen_plan")
        self.assertEqual(result["retries"], 1)

    def test_finished_environment_is_not_stepped_again(self):
        from . import runner
        for terminated in (True, False):
            with self.subTest(terminated=terminated):
                env = SimpleNamespace(episode_steps=0, recoveries=0)
                info = {"inventory": {}, "benchmark_success": False, "is_gui_open": False}
                obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8)}
                case = {**case_for("stone_pickaxe", 17), "max_steps": 30}
                plan = {"steps": [{"kind": "mine", "item": "logs", "count": 3,
                                   "prompt": "chop down the tree", "timeout": 20}]}

                def advance(*_):
                    self.assertEqual(env.episode_steps, 0, "Stepped a finished environment")
                    env.episode_steps += 1
                    return obs, {**info, "done": True, "terminated": terminated,
                                 "truncated": not terminated}, None

                with tempfile.TemporaryDirectory() as output, \
                     patch.object(runner, "patch_minestudio_text_sample_dtype"), \
                     patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None, None)), \
                     patch.object(runner, "sample_with_central_vpt", return_value=({}, None, None)), \
                     patch.object(runner, "step_env", side_effect=advance) as step, \
                     patch.object(runner, "clear_central_vpt_episode_state"), \
                     patch.object(runner, "close_worker_env") as close:
                    result = runner.run_episode({"case": case, "output": output, "frozen_plan": plan,
                        "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                        "port_pool_size": 1, "workers": 1, "method": "optimus1_frozen", "task": "stone_pickaxe"})
                    self.assertEqual(json.loads((Path(output) / "result.json").read_text()), result)
                step.assert_called_once()
                close.assert_called_once_with(env)
                self.assertFalse(result["success"])
                self.assertEqual(result["steps"], 1)
                self.assertEqual(result["failure_reason"],
                                 "environment_terminated" if terminated else "environment_truncated")

    def test_simulator_connection_error_cannot_become_a_success(self):
        case = case_for("bucket", 17)
        sim = Mock()
        sim.step.return_value = ({}, 0, True, True, {
            "error": "Connection timed out!",
            "inventory": {0: {"type": "bucket", "quantity": 1}},
        })
        env = JarvisTable2Environment(sim, case)
        env.active_subgoal = ("mine", "iron_ore", 3)
        with self.assertRaisesRegex(ConnectionError, "Connection timed out"):
            env.step({})
        self.assertFalse(env.success)
        self.assertEqual(env.episode_steps, 0)
        sim.env.execute_cmd.assert_not_called()

    def test_baseline_connection_retry_keeps_the_same_case(self):
        from . import eval_main_baselines as evaluation
        payload = {"case": {"config_seed": 123}, "method": "plan4mc_frozen",
                   "task": "white_bed", "episode_index": 17}
        result = {"success": False}
        with patch.object(evaluation, "run_episode", side_effect=[ConnectionError("timeout"), result]) as run, \
             patch("builtins.print"):
            self.assertIs(evaluation.run_baseline_episode(payload), result)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(call.args == (payload,) for call in run.call_args_list))

    def test_exhausted_connection_retries_do_not_produce_a_result(self):
        from . import eval_main_baselines as evaluation
        payload = {"case": {"config_seed": 123}, "method": "plan4mc_frozen",
                   "task": "white_bed", "episode_index": 17}
        with patch.object(evaluation, "run_episode", side_effect=ConnectionError("timeout")) as run, \
             patch("builtins.print"), self.assertRaises(ConnectionError):
            evaluation.run_baseline_episode(payload)
        self.assertEqual(run.call_count, 3)

    def test_baseline_retries_simulator_reset_termination_only(self):
        from . import eval_main_baselines as evaluation
        payload = {"case": {"config_seed": 123}, "method": "reflexion_frozen",
                   "task": "bucket", "episode_index": 17}
        result = {"success": False}
        error = RuntimeError("Attempted to step an environment server with done=True")
        with patch.object(evaluation, "run_episode", side_effect=[error, result]) as run, \
             patch("builtins.print"):
            self.assertIs(evaluation.run_baseline_episode(payload), result)
        self.assertEqual(run.call_count, 2)
        with patch.object(evaluation, "run_episode", side_effect=RuntimeError("unrelated bug")) as run, \
             self.assertRaisesRegex(RuntimeError, "unrelated bug"):
            evaluation.run_baseline_episode(payload)
        run.assert_called_once_with(payload)

    def test_baseline_collection_reports_completed_episodes_before_retrying(self):
        from concurrent.futures import Future
        from . import eval_main_baselines as evaluation
        payload = {"method": "reflexion_frozen", "task": "bucket", "episode_index": 17}
        failed, completed, retried = Future(), Future(), Future()
        failed.set_exception(ConnectionError("timeout"))
        completed.set_result({"success": True})
        retried.set_result({"success": False})
        executor = Mock()
        executor.submit.return_value = retried
        with patch("builtins.print"):
            rows = evaluation.collect_episodes(executor, {failed: payload, completed: payload})
            self.assertEqual(next(rows), ("bucket", {"success": True}))
            executor.submit.assert_not_called()
            self.assertEqual(list(rows), [("bucket", {"success": False})])
        executor.submit.assert_called_once_with(evaluation.run_baseline_episode, payload)

    def test_baseline_collection_logs_unexpected_errors_and_keeps_other_results(self):
        from concurrent.futures import Future
        from . import eval_main_baselines as evaluation
        payload = {"method": "reflexion_frozen", "task": "bucket", "episode_index": 17}
        failed, completed = Future(), Future()
        failed.set_exception(ValueError("unexpected"))
        completed.set_result({"success": True})
        executor = Mock()
        with patch("builtins.print") as log:
            rows = evaluation.collect_episodes(executor, {failed: payload, completed: payload})
            self.assertEqual(next(rows), ("bucket", {"success": True}))
            with self.assertRaisesRegex(RuntimeError, "1 episodes failed"):
                next(rows)
        executor.submit.assert_not_called()
        self.assertIn("ValueError: unexpected", json.loads(log.call_args.args[0])["traceback"])

    def test_frozen_epr_compilation_uses_only_development_and_no_external_graph(self):
        from . import freeze_baselines
        with tempfile.TemporaryDirectory() as output, \
             patch.object(freeze_baselines, "development_evidence", return_value={"development_only": True}) as evidence, \
             patch.object(freeze_baselines, "_load_graph", side_effect=AssertionError("EPR graph leak")), \
             patch.object(freeze_baselines.CodexPlanner, "ask", return_value={"steps": [
                 {"kind": "mine", "item": "log", "count": 5, "prompt": "chop wood"}]}) as ask:
            destination = freeze_baselines.freeze(Path(output), "epr", "xenon_star", "bucket", "", Path(), Path())
            plan = json.loads(destination.read_text())
        evidence.assert_called_once_with(Path(output) / "epr/xenon_star/bucket")
        self.assertIn("No validation/test evidence is available", ask.call_args.args[0])
        self.assertEqual(plan["method"], "xenon_star_frozen")
        self.assertEqual(plan["steps"][0]["item"], "logs")
        self.assertEqual(plan["steps"][0]["count"], 5)

    def test_common_case(self):
        self.assertEqual(sum(len(items) for items in GOALS.values()), 67)
        case = case_for("bucket", 17)
        self.assertEqual(case["max_steps"], HORIZONS["iron"])
        self.assertEqual(case["world_seed"], 17)
        self.assertEqual(initial_inventory_slots(case), {})
        self.assertNotIn("/difficulty peaceful", episode_commands(case))
        self.assertIn("/gamerule keepInventory true", episode_commands(case))
        self.assertIn("/gamerule doImmediateRespawn true", episode_commands(case))
        self.assertIn("/gamerule doDaylightCycle false", episode_commands(case))
        self.assertEqual(case["preferred_spawn_biome"], "plains")
        self.assertEqual(FixedJarvis("bucket").plan[-1].item, "bucket")

    def test_ore_trick_is_shared_and_once_per_height(self):
        case = case_for("bucket", 17)
        sim = Mock()
        sim.env.execute_cmd.return_value = ({"pov": 1}, 0, False, {"location_stats": {"ypos": 40}})
        sim._wrap_obs_info.return_value = ({"image": 1}, {"location_stats": {"ypos": 40}})
        env = JarvisTable2Environment(sim, case)
        env.ore_rng.random = Mock(return_value=0.95)
        env.ore_rng.randint = Mock(return_value=-3)
        info = {"location_stats": {"ypos": 40}}
        env._spawn_shared_ore({}, info)
        env._spawn_shared_ore({}, info)
        sim.env.execute_cmd.assert_called_once_with("/setblock ~ ~-3 ~ minecraft:iron_ore")

    def test_root_starts_with_one_steve_leaf(self):
        case = case_for("stone_pickaxe", 17)
        agent = RootAgent("stone_pickaxe", single_leaf("stone_pickaxe", 7200), case)
        self.assertEqual(agent.current({}).item, "stone_pickaxe")
        self.assertEqual(agent.cursor.index.leaf_order, ("goal",))

    def test_planners_use_shared_mining_skill_text(self):
        mine = from_planner_step({"kind": "mine", "item": "logs", "count": 5,
                                  "prompt": "STEVE, mine 5 visible logs"})
        craft = from_planner_step({"kind": "craft", "item": "planks", "count": 12,
                                   "prompt": "craft planks"})
        self.assertEqual(mine.prompt, "chop down the tree")
        self.assertEqual(craft.prompt, "craft planks")
        self.assertEqual(from_planner_step({"kind": "craft", "item": "sticks", "count": 4,
                                            "prompt": "craft sticks"}).item, "stick")

    def test_epr_shared_initial_plan_supports_gui_leaf(self):
        spec = plan_to_spec("stone_pickaxe", 7200, [
            {"kind": "mine", "item": "logs", "count": 3, "prompt": "chop a tree"},
            {"kind": "craft", "item": "planks", "count": 12, "prompt": "craft planks"},
        ])
        agent = RootAgent("stone_pickaxe", spec, case_for("stone_pickaxe", 17))
        self.assertEqual(agent.current({}).item, "logs")
        agent.succeeded(agent.current({}), {"logs": 3})
        self.assertEqual(agent.current({"logs": 3}).kind, "craft")

    def test_xenon_relative_graph_keeps_unmet_waypoint_after_one_item(self):
        planner = Mock()
        planner.ask.return_value = {"kind": "mine", "item": "oak_log", "count": 1,
                                    "prompt": "chop down the tree"}
        agent = XenonStar.__new__(XenonStar)
        agent.task, agent.planner, agent.memory = "bucket", planner, {}
        agent.graph = Mock()
        agent.graph.compile.return_value = ("", [], ["logs", "planks"], [])
        agent.active, agent.active_waypoint, agent.waypoints = None, None, []
        agent.waypoint_index = 0
        first = agent.current({"logs": 0, "oak_log": 0})
        agent.succeeded(first)
        second = agent.current({"logs": 1, "oak_log": 1})
        self.assertEqual(second.item, "oak_log")
        self.assertEqual(second.count, 2)
        self.assertEqual(planner.ask.call_count, 1)

    def test_xenon_failure_reprompts_then_replans(self):
        planner = Mock()
        action = {"kind": "mine", "item": "oak_log", "count": 1, "prompt": "chop oak"}
        planner.ask.side_effect = [action, {"prompt": "look for a closer oak tree"}, action]
        agent = XenonStar.__new__(XenonStar)
        agent.task, agent.planner, agent.memory = "bucket", planner, {}
        agent.graph = Mock()
        agent.graph.compile.return_value = ("", [], ["logs"], [])
        agent.active, agent.active_waypoint, agent.waypoints = None, None, []
        agent.waypoint_index = 0
        first = agent.current({"logs": 0, "oak_log": 0})
        agent.succeeded(first)
        second = agent.current({"logs": 1, "oak_log": 1})
        agent.failed(second, {"logs": 1, "oak_log": 1})
        self.assertEqual(agent.current({"logs": 1, "oak_log": 1}).prompt,
                         "look for a closer oak tree")
        agent.failed(agent.active, {"logs": 1, "oak_log": 1})
        self.assertIsNone(agent.active)
        self.assertEqual(agent.current({"logs": 1, "oak_log": 1}).item, "oak_log")
        self.assertEqual(planner.ask.call_count, 3)

    def test_xenon_does_not_cache_support_action_as_waypoint_success(self):
        planner = Mock()
        planner.ask.side_effect = [
            {"kind": "equip", "item": "torch", "count": 1, "prompt": "equip torch"},
            {"kind": "mine", "item": "iron_ore", "count": 1, "prompt": "mine iron ore"},
        ]
        agent = XenonStar.__new__(XenonStar)
        agent.task, agent.planner, agent.memory = "bucket", planner, {}
        agent.graph = Mock()
        agent.graph.compile.return_value = ("", [], ["iron_ore"], [])
        agent.active, agent.active_waypoint, agent.waypoints = None, None, []
        agent.waypoint_index = 0
        support = agent.current({"iron_ore": 0})
        agent.succeeded(support)
        self.assertNotIn("iron_ore", agent.memory.get("success", {}))
        self.assertEqual(agent.current({"iron_ore": 0}).item, "iron_ore")
        self.assertEqual(planner.ask.call_count, 2)

    def test_dark_oak_does_not_satisfy_oak_recipe_goal(self):
        info = {"inventory": {0: {"type": "dark_oak_log", "quantity": 3}}}
        self.assertEqual(inventory_count(info, ["oak_log"]), 0)
        self.assertEqual(inventory_count(info, ["*_log"]), 3)
        self.assertFalse(_can_craft(info, "oak_planks", 12))
        self.assertTrue(_can_craft(info, "planks", 12))

    def test_missing_station_is_reported_without_waiting(self):
        info = {"inventory": {0: {"type": "cobblestone", "quantity": 3},
                              1: {"type": "stick", "quantity": 2}}}
        self.assertEqual(missing_materials("craft", "stone_pickaxe", 1, info), {"crafting_table": 1})

    def test_gui_success_requires_station_recovery(self):
        context = SimpleNamespace(
            memory={"minestudio_gui_skills": {"craft": {
                "queue": [], "done": False, "station": "crafting_table", "station_count": 1}}},
            env_info={"inventory": {0: {"type": "wooden_pickaxe", "quantity": 1}}, "pitch": 90},
        )
        with patch("self_evolution.components.rl.backends.minestudio.gui_skills._encode", side_effect=lambda x: x):
            _, memory = skill_action("craft", {"item": "wooden_pickaxe"}, "craft", context)
            state = memory["minestudio_gui_skills"]["craft"]
            self.assertFalse(state["done"])
            self.assertEqual(state["recovery_attempts"], 1)
            self.assertGreater(len(state["queue"]), 0)
            state["queue"] = []
            context.memory = memory
            context.env_info["inventory"][1] = {"type": "crafting_table", "quantity": 1}
            _, memory = skill_action("craft", {"item": "wooden_pickaxe"}, "craft", context)
            self.assertTrue(memory["minestudio_gui_skills"]["craft"]["done"])

    def test_station_equip_uses_inventory_after_tool_swap(self):
        for station in ("furnace", "crafting_table"):
            with self.subTest(station=station):
                inventory = {i: {"type": "cobblestone", "quantity": 64} for i in range(9)}
                inventory[0] = {"type": station, "quantity": 1}
                inventory[9] = {"type": "iron_pickaxe", "quantity": 1}
                info = {"inventory": inventory, "is_gui_open": False}
                queue = []
                gui._place_station(queue, info, station)
                marker = next(i for i, action in enumerate(queue) if "equip_item" in action)
                # The first queued equip has now swapped the tool and station.
                inventory[0], inventory[9] = inventory[9], inventory[0]
                context = SimpleNamespace(env_info=info, memory={"minestudio_gui_skills": {
                    "test": {"station": station, "station_count": 1, "queue": queue[marker:]}}})
                with patch.object(gui, "_encode", side_effect=lambda value: value), \
                        patch.object(gui, "_equip_slot", wraps=gui._equip_slot) as equip:
                    action, _ = skill_action("craft", {}, "test", context)
                self.assertEqual(equip.call_args.args[2], 9)
                self.assertEqual(action["button"], "inventory")

    def test_station_recipe_uses_inventory_after_placement(self):
        for skill, item, material, station in (
                ("craft", "bucket", "iron_ingot", "crafting_table"),
                ("smelt", "iron_ingot", "iron_ore", "furnace")):
            with self.subTest(skill=skill):
                inventory = {i: {"type": "cobblestone", "quantity": 64} for i in range(9)}
                inventory.update({0: {"type": material, "quantity": 3},
                                  1: {"type": "coal", "quantity": 1},
                                  2: {"type": station, "quantity": 1},
                                  9: {"type": "iron_pickaxe", "quantity": 1},
                                  10: {"type": "air", "quantity": 0}})
                info = {"inventory": inventory, "is_gui_open": False}
                queue = (gui._craft_queue if skill == "craft" else gui._smelt_queue)(info, item, 1)
                self.assertEqual(queue[-1]["station_recipe"], skill)
                # Tool equip moved the ingredient to 9; placement emptied slot 2.
                inventory[0], inventory[9] = inventory[9], inventory[0]
                inventory[2] = {"type": "air", "quantity": 0}
                info["is_gui_open"] = True
                context = SimpleNamespace(env_info=info, memory={"minestudio_gui_skills": {
                    "test": {"station": station, "station_count": 1,
                             "queue": [{"require_station_gui": True}, queue[-1]]}}})
                with patch.object(gui, "_encode", side_effect=lambda value: value), \
                        patch.object(gui, "_click", wraps=gui._click) as click:
                    _, memory = skill_action(skill, {}, "test", context)
                self.assertEqual(click.call_args_list[0].args[2], gui.INVENTORY_SLOTS[9])
                destination = gui.INVENTORY_SLOTS[2]
                self.assertEqual(click.call_args_list[-1].args[2],
                                 (destination[0] + 6, destination[1] + 6))
                self.assertEqual(memory["minestudio_gui_skills"]["test"]["queue"][-1],
                                 {"equip_item": "iron_pickaxe"})

    def test_post_craft_equip_uses_current_empty_hotbar_slot(self):
        for instruction in ({"equip_item": "iron_pickaxe"}, {"equip_slot": 9}):
            with self.subTest(instruction=instruction):
                info = {"inventory": {0: {"type": "iron_ingot", "quantity": 1},
                                      1: {"type": "air", "quantity": 0},
                                      9: {"type": "iron_pickaxe", "quantity": 1}},
                        "is_gui_open": False}
                context = SimpleNamespace(env_info=info, memory={"minestudio_gui_skills": {
                    "test": {"station": "furnace", "station_count": 1, "queue": [instruction]}}})
                with patch.object(gui, "_encode", side_effect=lambda value: value), \
                        patch.object(gui, "_click", wraps=gui._click) as click:
                    action, _ = skill_action("smelt", {}, "test", context)
                self.assertEqual(action["button"], "inventory")
                self.assertEqual(click.call_args_list[0].args[2], gui.INVENTORY_SLOTS[9])
                self.assertEqual(click.call_args_list[1].args[2], gui.INVENTORY_SLOTS[1])

    def test_player_grid_crafts_remain_direct_action_queues(self):
        for item, material, count in (("planks", "oak_log", 4), ("iron_ingot", "iron_block", 9)):
            with self.subTest(item=item):
                info = {"inventory": {0: {"type": material, "quantity": 1},
                                      1: {"type": "air", "quantity": 0}}}
                queue = gui._craft_queue(info, item, count)
                self.assertEqual(queue[0]["button"], "inventory")
                self.assertTrue(all(set(action) == {"button", "camera"} for action in queue))

    def test_xenon_does_not_reacquire_consumed_waypoints(self):
        agent = XenonStar.__new__(XenonStar)
        agent.graph = None
        agent.waypoints = [("logs", 3), ("planks", 12), ("crafting_table", 1)]
        agent.waypoint_index = 0
        self.assertEqual(agent._waypoint({"logs": 3}), ("planks", 12))
        self.assertEqual(agent._waypoint({"logs": 0, "planks": 12}), ("crafting_table", 1))
        self.assertIsNone(agent._waypoint({"logs": 0, "planks": 8, "crafting_table": 1}))

    def test_root_retries_and_repairs_using_its_own_producer(self):
        plan = [{"kind": "craft", "item": "crafting_table", "count": 1, "prompt": "craft table"},
                {"kind": "craft", "item": "stone_pickaxe", "count": 1, "prompt": "craft pickaxe"}]
        agent = RootAgent("stone_pickaxe", plan_to_spec("stone_pickaxe", 7200, plan), case_for("stone_pickaxe", 17))
        agent.succeeded(agent.current({}), {"crafting_table": 1})
        step = agent.current({"cobblestone": 3, "stick": 2})
        agent.failed(step, {})
        self.assertEqual(agent.current({}), step)
        agent.failed(step, {"oak_planks": 4}, error={"reason": "missing_materials", "missing": {"crafting_table": 1}})
        repair = agent.current({"oak_planks": 4})
        self.assertEqual(repair.item, "crafting_table")
        agent.succeeded(repair, {"crafting_table": 1})
        self.assertEqual(agent.current({"crafting_table": 1}), step)

    def test_root_revision_receives_horizon_and_prior_and_keeps_gui_budget(self):
        spec = plan_to_spec("bucket", 12000, [{"kind": "smelt", "item": "iron_ingot", "count": 3,
                                             "prompt": "smelt iron", "timeout": 135}])
        planner = Mock(calls=1)
        planner.ask.return_value = {"phases": spec["phases"], "tree": spec["tree"], "reason": "revision"}
        revised = revise_spec("bucket", spec, [], planner, horizon=12000, prior="supplied graph")
        prompt = planner.ask.call_args.args[0]
        self.assertIn("TOTAL episode budget is 12000", prompt)
        self.assertIn("supplied graph", prompt)
        self.assertIn(STEVE_PROMPT_GUIDANCE, prompt)
        self.assertNotIn("ideally 3-8 words", prompt)
        self.assertGreaterEqual(revised["phases"][0]["timeout_steps"], 2400)

    def test_progress_breaks_zero_success_validation_tie(self):
        initial = [{"success": False, "steps": 7200, "events": []}]
        revised = [{"success": False, "steps": 7200, "events": [
            {"phase": "1_mine_logs", "result": "success"},
            {"phase": "2_mine_logs", "result": "success"},
            {"phase": "3_craft_planks", "result": "success"}]}]
        self.assertGreater(validation_score(revised), validation_score(initial))
        self.assertEqual(validation_score(revised)[1], 2)

    def test_reflection_is_reached_before_leaf_timeout(self):
        from . import runner
        env = SimpleNamespace(episode_steps=0, recoveries=0)
        info = {"inventory": {}, "benchmark_success": False, "is_gui_open": False}
        obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8)}
        agent = Mock()
        agent.memory, agent.failure_reason = {}, ""
        agent.current.side_effect = lambda *_: None if agent.failed.called else Subgoal("mine", "logs", 3, "chop down the tree", 1800)
        agent.reflect.return_value = False
        def step_env(*_):
            env.episode_steps += 1
            return obs, info, None
        with tempfile.TemporaryDirectory() as output, \
             patch.object(runner, "patch_minestudio_text_sample_dtype"), \
             patch.object(runner, "_make_agent", return_value=agent), \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None, None)), \
             patch.object(runner, "sample_with_central_vpt", return_value=({}, None, None)), \
             patch.object(runner, "step_env", side_effect=step_env), \
             patch.object(runner, "clear_central_vpt_episode_state"), \
             patch.object(runner, "close_worker_env"):
            result = runner.run_episode({"case": case_for("stone_pickaxe", 17), "output": output,
                "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                "port_pool_size": 1, "workers": 1, "method": "optimus1", "task": "stone_pickaxe"})
        agent.reflect.assert_called_once()
        self.assertEqual(result["steps"], 1800)


if __name__ == "__main__":
    unittest.main()
