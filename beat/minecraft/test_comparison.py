from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from beat.minecraft.backend.benchmarks.jarvis1.environment import (
    JarvisTable2Environment,
    episode_commands,
    initial_inventory_slots,
)

from beat.minecraft.backend import gui_skills as gui
from beat.minecraft.backend.gui_skills import _can_craft, missing_materials, skill_action
from beat.minecraft.backend.tasks.dynamic_phase import inventory_count
from .methods import Subgoal
from .agent import STEVE_PROMPT_GUIDANCE, BEATAgent, plan_to_spec, revise_spec, single_leaf, validation_score
from .workbench_pilot import pilot_case


def case_for(task, seed):
    """Minimal synthetic case for controller tests without a simulator."""
    return {"setting_profile": "optimus_shared", "task_name": task,
            "task_type": "test", "target_item": task, "target_count": 1,
            "instruction": f"get {task}", "cond_scale": 6.0,
            "max_steps": 12000 if task == "bucket" else 7200,
            "world_seed": seed, "config_seed": seed, "initial_inventory": {},
            "preferred_spawn_biome": "plains"}


class ComparisonTest(unittest.TestCase):
    def test_codex_planner_reuses_completed_call_after_downstream_failure(self):
        from .methods import CodexPlanner
        with tempfile.TemporaryDirectory() as root:
            call = Path(root) / "call_01"
            call.mkdir()
            (call / "codex_stdout.log").write_text('{"cached": true}')
            planner = CodexPlanner(Path(root), limit=1)
            with patch("beat.minecraft.methods.run_codex_json", side_effect=AssertionError("called")):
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
            task_dir = Path(root) / "torch"
            task_dir.mkdir()
            (task_dir / "spec_r0.json").write_text(json.dumps({"curriculum_id": "r0"}))
            (task_dir / "spec_r2.json").write_text(json.dumps({"curriculum_id": "r2"}))
            (task_dir / "beat_r0_summary.json").write_text(json.dumps({"episodes": 8, "successes": 7}))
            (task_dir / "beat_r2_summary.json").write_text(json.dumps({"episodes": 8, "successes": 6}))
            for method in ("jarvis1_frozen", "xenon_star_frozen"):
                (task_dir / method).mkdir()
                (task_dir / method / "frozen_plan.json").write_text(json.dumps({"method": method}))
            spec, plans, source = frozen_artifacts("torch", [Path(root)])
        self.assertEqual(spec["curriculum_id"], "r0")
        self.assertEqual(set(plans), {"jarvis1_frozen", "xenon_star_frozen"})
        self.assertEqual(source.name, "torch")

    def test_frozen_artifacts_break_ties_toward_earlier_spec(self):
        from .mixed_pilot import frozen_artifacts
        with tempfile.TemporaryDirectory() as root:
            task_dir = Path(root) / "torch"
            task_dir.mkdir()
            for revision in (0, 1):
                (task_dir / f"spec_r{revision}.json").write_text(json.dumps({"curriculum_id": f"r{revision}"}))
                (task_dir / f"beat_r{revision}_summary.json").write_text(
                    json.dumps({"episodes": 8, "successes": 7}))
            for method in ("jarvis1_frozen", "xenon_star_frozen"):
                (task_dir / method).mkdir()
                (task_dir / method / "frozen_plan.json").write_text(json.dumps({"method": method}))
            spec, _, _ = frozen_artifacts("torch", [Path(root)])
        self.assertEqual(spec["curriculum_id"], "r0")


    def test_bookshelf_combat_routes_include_real_controller_bottlenecks(self):
        from .mixed_tasks import TASKS, mixed_case
        self.assertEqual(len(TASKS["bookshelf_combat12"]["variants"]), 12)
        hard = mixed_case("bookshelf_combat12", 17, "cows_field_tree")
        commands = hard["setup_commands"]
        self.assertEqual(sum("summon minecraft:cow" in command for command in commands), 5)
        self.assertTrue(any("minecraft:sugar_cane" in command for command in commands))
        self.assertTrue(any("minecraft:oak_log" in command for command in commands))

    def test_item_frame_combat_crosses_leather_and_wood_progress(self):
        from .mixed_tasks import TASKS, mixed_case
        self.assertEqual(len(TASKS["item_frame_combat12"]["variants"]), 12)
        hard = mixed_case("item_frame_combat12", 17, "cows_tree")
        commands = hard["setup_commands"]
        self.assertEqual(sum("summon minecraft:cow" in command for command in commands), 3)
        self.assertTrue(any("minecraft:oak_log" in command for command in commands))
        held = mixed_case("item_frame_combat12", 17, "hide_planks")
        self.assertEqual(held["initial_inventory"]["rabbit_hide"], 4)
        self.assertEqual(held["initial_inventory"]["oak_planks"], 4)


    def test_threshold_challenge_tasks_are_balanced_and_executable(self):
        from .mixed_tasks import TASKS, mixed_case
        expected = {
            "shield_tree_routes8": 8,
            "white_bed_combat8": 8,
            "book_field_routes8": 8,
            "jukebox_tree_routes8": 8,
            "dispenser_combat16": 16,
            "lead_combat8": 8,
            "bow_tree_combat8": 8,
            "fishing_rod_tree_combat8": 8,
            "tripwire_hook_tree8": 8,
            "cartography_table_field8": 8,
            "loom_combat8": 8,
            "white_banner_combat8": 8,
            "crossbow_combat16": 16,
        }
        for task, count in expected.items():
            with self.subTest(task=task):
                self.assertEqual(len(TASKS[task]["variants"]), count)
                target = TASKS[task]["target_item"]
                for variant in TASKS[task]["variants"]:
                    self.assertNotIn(target, mixed_case(task, 23, variant)["initial_inventory"])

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
        self.assertTrue(any("minecraft:sugar_cane" in c for c in book["setup_commands"]))
        bow = mixed_case("bow_tree_combat8", 23, "string_spiders__tree_wide")
        self.assertTrue(any("summon minecraft:spider" in c for c in bow["setup_commands"]))
        hook = mixed_case("tripwire_hook_tree8", 23, "iron_world__tree_wide")
        self.assertTrue(any("minecraft:iron_block" in c for c in hook["setup_commands"]))
        cartography = mixed_case("cartography_table_field8", 23,
                                 "paper_field_wide__tree_near")
        self.assertTrue(any("minecraft:sugar_cane" in c for c in cartography["setup_commands"]))
        loom = mixed_case("loom_combat8", 23, "string_spiders__tree_wide")
        self.assertTrue(any("summon minecraft:spider" in c for c in loom["setup_commands"]))
        banner = mixed_case("white_banner_combat8", 23, "wool_sheep__tree_wide")
        self.assertGreaterEqual(sum("summon minecraft:sheep" in c for c in banner["setup_commands"]), 6)
        crossbow = mixed_case("crossbow_combat16", 23,
                              "string_cobweb__iron_ore__tree_near")
        self.assertTrue(any("minecraft:cobweb" in c for c in crossbow["setup_commands"]))

    def test_repair_chooses_available_conversion_or_harvest(self):
        plan = [{"kind": kind, "item": item, "count": count, "prompt": kind, "timeout": 600}
                for kind, item, count in [("craft", "bread", 1), ("craft", "wheat", 3),
                                          ("mine", "wheat", 3)]]
        for inventory, expected in [({"crafting_table": 1}, "mine"),
                                    ({"crafting_table": 1, "hay_block": 1}, "craft")]:
            with self.subTest(inventory=inventory):
                agent = BEATAgent("bread", plan_to_spec("bread", 1800, plan), {})
                agent.failed(agent.current(inventory), inventory,
                             error={"reason": "missing_materials", "missing": {"wheat": 3}})
                self.assertEqual(agent.current(inventory).kind, expected)

    def test_chest_inspection_is_not_a_missing_material_producer(self):
        from .mixed_tasks import mixed_case
        plan = [{"kind": kind, "item": item, "count": 1, "prompt": prompt, "timeout": 600}
                for kind, item, prompt in [("inspect_chest", "white_wool", "inspect chest"),
                                          ("craft", "red_wool", "craft red wool"),
                                          ("mine", "white_wool", "collect wool")]]
        agent = BEATAgent("red_wool", plan_to_spec("red_wool", 1200, plan),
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
        from beat.minecraft.backend import gui_skills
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
        from beat.minecraft.backend import gui_skills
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
             patch("beat.minecraft.methods.CodexPlanner.ask", side_effect=AssertionError("Online planner called")), \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None)), \
             patch.object(gui_skills, "_encode", side_effect=lambda raw: raw), \
             patch.object(runner, "sample_with_central_vpt", return_value=({"button": "policy"}, None, None)), \
             patch.object(runner, "step_env", side_effect=advance), \
             patch.object(runner, "clear_central_vpt_episode_state"), \
             patch.object(runner, "close_worker_env"):
            result = runner.run_episode({"case": case, "output": output, "beat_spec": spec,
                "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                "port_pool_size": 1, "workers": 1, "method": "beat", "task": "stone_pickaxe"})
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
             patch("beat.minecraft.methods.CodexPlanner.ask", side_effect=AssertionError("Online planner called")) as ask, \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None)), \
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


    def test_common_case(self):
        case = pilot_case(17, "empty")
        self.assertEqual(case["max_steps"], 2000)
        self.assertEqual(case["world_seed"], 17)
        self.assertEqual(initial_inventory_slots(case), {})
        self.assertNotIn("/difficulty peaceful", episode_commands(case))
        self.assertIn("/gamerule keepInventory true", episode_commands(case))
        self.assertIn("/gamerule doImmediateRespawn true", episode_commands(case))
        self.assertIn("/gamerule doDaylightCycle false", episode_commands(case))
        self.assertEqual(case["preferred_spawn_biome"], "plains")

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
        agent = BEATAgent("stone_pickaxe", single_leaf("stone_pickaxe", 7200), case)
        self.assertEqual(agent.current({}).item, "stone_pickaxe")
        self.assertEqual(agent.cursor.index.leaf_order, ("goal",))


    def test_compiled_plan_supports_gui_leaf(self):
        spec = plan_to_spec("stone_pickaxe", 7200, [
            {"kind": "mine", "item": "logs", "count": 3, "prompt": "chop a tree"},
            {"kind": "craft", "item": "planks", "count": 12, "prompt": "craft planks"},
        ])
        agent = BEATAgent("stone_pickaxe", spec, case_for("stone_pickaxe", 17))
        self.assertEqual(agent.current({}).item, "logs")
        agent.succeeded(agent.current({}), {"logs": 3})
        self.assertEqual(agent.current({"logs": 3}).kind, "craft")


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
        with patch("beat.minecraft.backend.gui_skills._encode", side_effect=lambda x: x):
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


    def test_beat_retries_and_repairs_using_its_own_producer(self):
        plan = [{"kind": "craft", "item": "crafting_table", "count": 1, "prompt": "craft table"},
                {"kind": "craft", "item": "stone_pickaxe", "count": 1, "prompt": "craft pickaxe"}]
        agent = BEATAgent("stone_pickaxe", plan_to_spec("stone_pickaxe", 7200, plan), case_for("stone_pickaxe", 17))
        agent.succeeded(agent.current({}), {"crafting_table": 1})
        step = agent.current({"cobblestone": 3, "stick": 2})
        agent.failed(step, {})
        self.assertEqual(agent.current({}), step)
        agent.failed(step, {"oak_planks": 4}, error={"reason": "missing_materials", "missing": {"crafting_table": 1}})
        repair = agent.current({"oak_planks": 4})
        self.assertEqual(repair.item, "crafting_table")
        agent.succeeded(repair, {"crafting_table": 1})
        self.assertEqual(agent.current({"crafting_table": 1}), step)

    def test_beat_revision_receives_horizon_and_prior_and_keeps_gui_budget(self):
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

    def test_rollout_stops_at_leaf_timeout(self):
        from . import runner
        env = SimpleNamespace(episode_steps=0, recoveries=0)
        info = {"inventory": {}, "benchmark_success": False, "is_gui_open": False}
        obs = {"image": np.zeros((4, 4, 3), dtype=np.uint8)}
        agent = Mock()
        agent.memory, agent.failure_reason = {}, ""
        agent.active_phase = "mine"
        agent.current.side_effect = lambda *_: None if agent.failed.called else Subgoal("mine", "logs", 3, "chop down the tree", 1800)
        agent.reflect.return_value = False
        def step_env(*_):
            env.episode_steps += 1
            return obs, info, None
        with tempfile.TemporaryDirectory() as output, \
             patch.object(runner, "patch_minestudio_text_sample_dtype"), \
             patch.object(runner, "_make_agent", return_value=agent), \
             patch.object(runner, "init_worker_episode", return_value=(env, obs, info, None)), \
             patch.object(runner, "sample_with_central_vpt", return_value=({}, None, None)), \
             patch.object(runner, "step_env", side_effect=step_env), \
             patch.object(runner, "clear_central_vpt_episode_state"), \
             patch.object(runner, "close_worker_env"):
            result = runner.run_episode({"case": case_for("stone_pickaxe", 17), "output": output,
                "proxy": "", "episode_index": 0, "jar": "", "port_base": 0,
                "port_pool_size": 1, "workers": 1, "method": "beat", "task": "stone_pickaxe"})
        agent.failed.assert_called_once()
        self.assertEqual(result["steps"], 1800)


if __name__ == "__main__":
    unittest.main()
