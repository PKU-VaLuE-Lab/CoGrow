"""Short mixed-start tasks: fixed library, frozen prior plan, and adaptive ROOT."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import as_completed
from copy import deepcopy
from pathlib import Path

from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor
from self_evolution.components.spec_modes.tree.model import build_tree_index

from .methods import COUNT_RULE, CodexPlanner, _load_graph, canonical_item
from .mixed_tasks import TASKS, library_spec, mixed_case
from .root import STEVE_PROMPT_GUIDANCE, plan_to_spec, single_leaf
from .runner import DEFAULT_JAR, DEFAULT_STEVE, DEFAULT_XENON, actor_args, run_episode
from .workbench_pilot import write_json


from .paths import RUNS_ROOT

OUTPUT = str(RUNS_ROOT / "minecraft_mixed_acquisition_20260920")
METHODS = ("jarvis1_frozen", "xenon_star_frozen")
LABELS = {"jarvis1_frozen": "JARVIS-style 固定库（适配版）", "xenon_star_frozen": "XENON 先验冻结计划",
          "root_r0": "ROOT 初始 r0", "root_r1": "ROOT r1", "root_r2": "ROOT 最后 r2",
          "root_r3": "ROOT r3", "root_r4": "ROOT r4", "root_r5": "ROOT r5",
          "root_frozen": "ROOT 冻结独立测试",
          "calibration": "工具与控制器调试（不计主表）"}


def context(task: str) -> str:
    cfg = TASKS[task]
    target = cfg.get("target_item", task)
    tools = sorted(set(cfg.get("variant_tools", {}).values()) or {cfg["tool"]})
    crafting = ("3x3 recipes use the supplied crafting table through GUI placement and recovery. "
                if cfg.get("crafting_grid", 2) == 3 else "All crafts here fit the player 2x2 grid. ")
    return (
        f"Minecraft 1.16.5 custom short acquisition task: obtain one {target} in inventory. "
        f"Total control budget {cfg['horizon']} frames including scripts. "
        f"{len(cfg['variants'])} equally common starts: "
        f"{cfg['scene']}. Initial inventories excluding the shared tool: {json.dumps(list(cfg['variants'].values()))}. "
        f"The initially selected tool is one of {tools}, as described by the starts. The surroundings are cleared "
        "flat plains. The resource/chest is nearby, not hidden in a far-away cave. Sheep are live and can move. "
        "Prefer checking a nearby chest before gathering. No high-level LLM runs inside an episode. "
        "No screenshot, seed, scenario ID, or setup command is available to your execution logic. "
        "Actual inventory and measured nearby mobs / visible blocks are available. "
        f"Shared recipe knowledge: {cfg['recipes']}. "
        f"GUI inspect_chest(item={cfg['chest_item']},count=1) tries the crosshair block, transfers first slot "
        "if a container opens, closes GUI, and otherwise finishes cheaply. It is not a search/navigation "
        "skill and completes even if nothing was obtained. Scripts craft, smelt, equip work through real GUI. "
        "STEVE mine skills collect an item from the physical world and finish when its inventory target "
        "is met. Short candidate behaviors: 'kill sheep', 'break wool blocks', 'mine coal', 'mine stone', "
        "'chop down the tree', 'break oak plank blocks', 'break the iron/gold/redstone block', "
        "'mine iron/gold/redstone ore', 'cut cobwebs', 'kill spiders', 'mine diamond ore', "
        "'mine obsidian', 'harvest wheat'. There is no low-level online planner. "
        "The selected hotbar tool persists across phases and STEVE does not reliably switch tools. "
        "Insert an explicit equip script before a physical skill whenever the preceding phase may leave "
        "the wrong tool selected: sword for combat/cobwebs, axe for logs, and pickaxe for ore/stone. "
        + STEVE_PROMPT_GUIDANCE + COUNT_RULE +
        "The episode ends immediately when the goal is held. Already satisfied leaves are skipped. "
        "A timed-out mine leaf retries with a fresh STEVE condition. Missing crafting materials can invoke "
        "producer leaves anywhere in the current spec, then resume the interrupted craft; this repair "
        "mechanism is shared by every method. A repair producer uses the shared legacy minimum timeout "
        "(usually 1800 frames), still subject to the total episode cap. Only existing producer leaves may "
        "be used. Repair prefers an existing producer whose GUI ingredients are currently held, or a "
        "mine producer; if none is immediately executable it recursively collects prerequisites for "
        "the first producer. Multiple mine producers remain ordered, not selected by visual source. "
        "No commands, teleportation, spawning or item creation are available to a skill. "
        "Use only mine/craft/smelt/equip/inspect_chest. " + crafting +
        "Do not read files or call any tools. "
    )


def evidence(rows: list[dict]) -> list[dict]:
    result = []
    for r in rows:
        sensors = r.get("initial_sensors", {})
        mobs = sensors.get("mobs") or []
        if isinstance(mobs, dict):
            mobs = mobs.get("mobs", [])
        blocks = sensors.get("visible_world_blocks") or []
        result.append({"spec_id": r.get("spec_id"), "success": r["success"], "steps": r["steps"],
                       "initial_inventory": r["initial_inventory"], "final_inventory": r["final_inventory"],
                       "nearby_mob_types": sorted({str(m.get("name", m.get("type"))) for m in mobs}),
                       "visible_block_types": sorted({str(b.get("name", b.get("type"))) for b in blocks}),
                       "events": r["events"], "failure_reason": r["failure_reason"]})
    return result


def revise(task: str, spec: dict, rows: list[dict], planner: CodexPlanner, round_index: int) -> dict:
    answer = planner.ask(
        context(task) + "You are ROOT's feedback-driven skill organizer. Generate or revise a compact "
        "SeqAND/XOR tree. Prefer a simple initial executable solution; do not manufacture a weak initial "
        "spec to create an improvement. Change structure/instructions/timeouts only when useful. "
        "Preserve working routes. An unchanged spec is allowed. "
        "Return phases and tree. Each phase: {name,kind,item,count,prompt,timeout_steps}. "
        "Tree nodes: phase={type:'phase',node_id,phase,executor:{type:'rl'}} for mine, or "
        "executor={type:'script',skill:kind,arguments:{item,count}} for GUI. "
        "Sequence={type:'seqand',node_id,name,description,children:[nodes...]}. "
        "Branch={type:'xor',node_id,name,description,selector:{type:'minestudio_condition',condition:...},"
        "children:[true_node,false_node]}. Conditions: inventory_count_at_least with items list and count; "
        "mob_in_range with a concrete mob name and max_distance; block_visible with blocks list; block_in_range with "
        "blocks list and max_distance (use this for route choices that must survive camera motion); or all/any conditions "
        "list, or not condition. These read real observations, never hidden scenario labels. "
        "Every leaf phase name and every node_id must be unique. phases follow tree leaf order. "
        "Use at most 16 leaves. timeout_steps is per attempt; the sum need not equal the episode budget. "
        "If structure is unchanged, return tree=null to keep the current tree. "
        f"Current spec: {json.dumps(spec)}. Feedback: {json.dumps(evidence(rows))}. "
        'Return only {"phases":[...],"tree":{...} or null,"reason":"change and evidence"}.'
    )
    updated = {**deepcopy(spec), "phases": answer["phases"],
               "tree": answer["tree"] if answer["tree"] is not None else spec["tree"],
               "curriculum_id": f"{task}_mixed_r{round_index}", "max_steps": TASKS[task]["horizon"],
               "change_reason": answer["reason"]}
    def normalize_selector(node):
        if node["type"] == "xor" and node["selector"].get("type") != "minestudio_condition":
            node["selector"] = {"type": "minestudio_condition", "condition": node["selector"]}
        for child in node.get("children", []):
            normalize_selector(child)
    normalize_selector(updated["tree"])
    for p in updated["phases"]:
        p["item"] = canonical_item(p["item"])
        p["count"] = int(p["count"])
        p["timeout_steps"] = min(updated["max_steps"], max(40, int(p["timeout_steps"])))
        assert p["kind"] in {"mine", "craft", "smelt", "equip", "inspect_chest"} and p["count"] > 0
    index = build_tree_index(updated)
    assert list(index.leaf_order) == [p["name"] for p in updated["phases"]]
    assert len(updated["phases"]) <= 16
    def observable(condition):
        assert condition["type"] in {"inventory_count_at_least", "mob_in_range", "block_visible",
                                     "block_in_range", "all", "any", "not"}
        for child in condition.get("conditions", []):
            observable(child)
        if condition["type"] == "not":
            observable(condition["condition"])
    for node in index.nodes.values():
        if node["type"] == "xor":
            assert node["selector"]["type"] == "minestudio_condition"
            observable(node["selector"]["condition"])
    return updated


def frozen_plan(task: str, method: str, directory: Path, args) -> dict:
    path = directory / method / "frozen_plan.json"
    if path.is_file():
        return json.loads(path.read_text())
    cfg = TASKS[task]
    target = cfg.get("target_item", task)
    def step(kind, item, count=1, prompt=None):
        return {"kind": kind, "item": item, "count": count, "prompt": prompt or f"{kind} {item.replace('_', ' ')}",
                "timeout": 600 if kind == "mine" else 240}
    if method == "jarvis1_frozen":
        # Retain the fixed skill/recipe sequence, removing prerequisites supplied
        # in every start (dye and tools). Later producer skills support shared repair.
        steps = [step("inspect_chest", cfg["chest_item"]),
                 step("mine", cfg["resource"], cfg.get("resource_count", 1),
                      prompt="kill animals" if task in {"red_wool", "white_bed", "red_carpet",
                                                        "red_carpet_routing"} else cfg["mine_prompt"])]
        if task not in {"red_wool", "white_bed", "bread", "red_carpet", "red_carpet_routing"}:
            steps.append(step("craft", "stick"))
        if task in {"red_carpet", "red_carpet_routing"}:
            steps.append(step("craft", "red_wool", 2))
        steps.append(step("craft", target))
        if task in {"torch", "lever", "white_bed"}:
            steps.append(step("craft", "planks", 4))
        if task == "white_bed":
            steps.append(step("mine", "oak_log", prompt="chop down the tree, gather wood"))
        if task == "bread":
            steps.append(step("craft", "wheat", 9))
        if task == "bucket":
            steps = [step("inspect_chest", "bucket"), step("craft", "bucket"),
                     step("smelt", "iron_ingot", 3), step("mine", "iron_ore", 3, "mine iron ore")]
        if task == "painting":
            steps = [step("inspect_chest", "painting"), step("craft", "painting"),
                     step("craft", "stick", 8), step("craft", "planks", 4),
                     step("mine", "oak_log", prompt="chop down the tree, gather wood"),
                     step("mine", "white_wool", prompt="kill animals")]
        if task in {"cookie", "cookie_routing"}:
            steps = [step("inspect_chest", "cookie"), step("craft", "cookie"),
                     step("craft", "wheat", 9),
                     step("mine", "hay_block", prompt="break hay bales, collect hay blocks"),
                     step("mine", "wheat", 2, prompt=cfg["mine_prompt"])]
        if task == "pumpkin_pie":
            steps = [step("inspect_chest", task), step("craft", task), step("craft", "sugar"),
                     step("mine", "sugar_cane", prompt="harvest sugar cane, collect sugar cane"),
                     step("mine", "pumpkin", prompt=cfg["mine_prompt"])]
        if task == "iron_nugget":
            steps = [step("inspect_chest", task), step("craft", task),
                     step("smelt", "iron_ingot"), step("mine", "iron_ore", prompt=cfg["mine_prompt"]),
                     step("craft", "iron_ingot", 9),
                     step("mine", "iron_block", prompt="break the iron block, pick up the iron block")]
        if task == "lantern":
            steps = [step("inspect_chest", "torch"), step("craft", "lantern"),
                     step("craft", "iron_nugget", 8), step("craft", "iron_ingot"),
                     step("mine", "iron_block", prompt="break the exposed iron block, pick it up"),
                     step("smelt", "iron_ingot"), step("mine", "iron_ore", prompt=cfg["mine_prompt"]),
                     step("craft", "torch", 4), step("craft", "stick", 4)]
        if task == "redstone_torch":
            steps = [step("inspect_chest", "redstone"), step("craft", task),
                     step("craft", "redstone"), step("mine", "redstone_block", prompt=cfg["mine_prompt"]),
                     step("equip", "iron_pickaxe"), step("craft", "iron_pickaxe")]
        if task == "hopper":
            steps = [step("craft", "hopper"), step("smelt", "iron_ingot", 5),
                     step("craft", "iron_ingot", 5),
                     step("mine", "iron_block", prompt=cfg["mine_prompt"]),
                     step("craft", "chest"), step("craft", "oak_planks", 8),
                     step("mine", "oak_log", 2, prompt="chop down the nearby tree, gather wood")]
        if task == "powered_rail_routing":
            steps = [step("mine", "gold_block", prompt="break the nearby gold block, pick it up"),
                     step("craft", "gold_ingot", 6),
                     step("mine", "redstone_block", prompt="break the nearby redstone block, pick it up"),
                     step("craft", "redstone"), step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, pick it up"),
                     step("craft", "oak_planks", 2), step("craft", "stick"),
                     step("craft", "powered_rail")]
        if task == "piston_routing":
            steps = [step("mine", "iron_ore", prompt="mine the nearby iron ore, collect iron ore"),
                     step("smelt", "iron_ingot"),
                     step("mine", "redstone", prompt="mine the nearby redstone ore, collect redstone"),
                     step("equip", "iron_axe"),
                     step("mine", "oak_planks", 3, prompt="break the nearby oak plank blocks, collect planks"),
                     step("craft", "piston")]
        if task == "torch_routes8":
            steps = [step("mine", "coal", prompt="mine the coal ore directly in front, collect coal"),
                     step("craft", "planks", 4), step("craft", "stick", 4),
                     step("craft", "torch", 4)]
        if task == "campfire_routes8":
            steps = [step("mine", "coal", prompt="mine the coal ore directly in front, collect coal"),
                     step("craft", "planks", 4), step("craft", "stick", 3),
                     step("craft", "campfire")]
        if task == "compass_routes16":
            steps = [step("smelt", "iron_ingot", 4), step("inspect_chest", "redstone"),
                     step("craft", "compass")]
        if task == "clock_routes16":
            steps = [step("smelt", "gold_ingot", 4), step("inspect_chest", "redstone"),
                     step("craft", "clock")]
        if task == "bookshelf_combat12":
            steps = [step("mine", "leather", 3, prompt="kill the nearby cows, collect three leather"),
                     step("mine", "sugar_cane", 9,
                          prompt="harvest the nearby sugar cane, collect nine sugar cane"),
                     step("craft", "paper", 9),
                     step("mine", "oak_log", 2, prompt="chop the nearby oak tree, collect two logs"),
                     step("craft", "planks", 8), step("craft", "book", 3),
                     step("craft", "bookshelf")]
        if task == "item_frame_combat12":
            steps = [step("mine", "leather", prompt="kill a nearby cow, collect one leather"),
                     step("craft", "stick", 8), step("craft", "item_frame"),
                     step("craft", "planks", 4),
                     step("mine", "oak_log", prompt="chop the nearby oak tree, collect one log")]
        if task == "shield_tree_routes8":
            steps = [step("smelt", "iron_ingot"),
                     step("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                     step("craft", "oak_planks", 6), step("craft", "shield")]
        if task == "white_bed_combat8":
            steps = [step("inspect_chest", "white_wool"),
                     step("mine", "white_wool", 3, prompt=cfg["mine_prompt"]),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 3), step("craft", "white_bed")]
        if task == "book_field_routes8":
            steps = [step("inspect_chest", "leather"),
                     step("mine", "leather", prompt="kill a nearby cow, collect one leather"),
                     step("mine", "sugar_cane", 3, prompt=cfg["mine_prompt"]),
                     step("craft", "paper", 3), step("craft", "book")]
        if task == "jukebox_tree_routes8":
            steps = [step("equip", "iron_pickaxe"),
                     step("mine", "diamond", prompt="mine the exposed diamond ore, collect a diamond"),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                     step("craft", "oak_planks", 8), step("craft", "jukebox")]
        if task == "dispenser_combat16":
            steps = [step("inspect_chest", "string"),
                     step("mine", "string", 3, prompt=cfg["mine_prompt"]),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 2), step("craft", "stick", 3),
                     step("craft", "bow"),
                     step("equip", "iron_pickaxe"),
                     step("mine", "cobblestone", 7,
                          prompt="mine the nearby stone blocks, collect seven cobblestone"),
                     step("mine", "redstone_block",
                          prompt="break the nearby redstone block, collect it"),
                     step("craft", "redstone"), step("craft", "dispenser")]
        if task == "sticky_piston_physical8":
            steps = [step("mine", "iron_ore", prompt="mine nearby iron ore, collect it"),
                     step("smelt", "iron_ingot"),
                     step("mine", "redstone", prompt="mine nearby redstone ore, collect redstone"),
                     step("equip", "iron_axe"),
                     step("mine", "oak_planks", 3,
                          prompt="break the nearby oak plank blocks, collect three planks"),
                     step("mine", "slime_block", prompt=cfg["mine_prompt"]),
                     step("craft", "slime_ball"), step("craft", "piston"),
                     step("craft", "sticky_piston")]
        if task == "lead_combat8":
            steps = [step("inspect_chest", "string"),
                     step("mine", "string", 4, prompt=cfg["mine_prompt"]),
                     step("mine", "slime_block",
                          prompt="break the nearby slime block, collect it"),
                     step("craft", "slime_ball"), step("craft", "lead")]
        if task == "map_field_routes16":
            steps = [step("smelt", "iron_ingot", 4), step("inspect_chest", "redstone"),
                     step("mine", "sugar_cane", 8, prompt=cfg["mine_prompt"]),
                     step("craft", "paper", 8), step("craft", "compass"), step("craft", "map")]
        if task in {"bow_tree_combat8", "fishing_rod_tree_combat8"}:
            needed = 3 if task == "bow_tree_combat8" else 2
            steps = [step("inspect_chest", "string"),
                     step("mine", "string", needed, prompt=cfg["mine_prompt"]),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 2), step("craft", "stick", 3),
                     step("craft", cfg["target_item"])]
        if task == "note_block_tree8":
            steps = [step("inspect_chest", "redstone"),
                     step("mine", "redstone_block",
                          prompt="break the exposed redstone block, collect it"),
                     step("craft", "redstone"),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                     step("craft", "oak_planks", 8), step("craft", "note_block")]
        if task == "smithing_table_tree8":
            steps = [step("smelt", "iron_ingot", 2),
                     step("mine", "iron_block",
                          prompt="break the exposed iron block, collect it"),
                     step("craft", "iron_ingot", 2),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt=cfg["mine_prompt"]),
                     step("craft", "oak_planks", 4), step("craft", "smithing_table")]
        if task == "tripwire_hook_tree8":
            steps = [step("smelt", "iron_ingot"),
                     step("mine", "iron_block",
                          prompt="break the exposed iron block, collect it"),
                     step("craft", "iron_ingot"),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt=cfg["mine_prompt"]),
                     step("craft", "oak_planks", 4), step("craft", "stick"),
                     step("craft", "tripwire_hook")]
        if task == "stonecutter_physical8":
            steps = [step("smelt", "iron_ingot"),
                     step("mine", "iron_block",
                          prompt="break the exposed iron block, collect it"),
                     step("craft", "iron_ingot"),
                     step("mine", "cobblestone", 3, prompt=cfg["mine_prompt"]),
                     step("smelt", "stone", 3), step("craft", "stonecutter")]
        if task == "grindstone_physical8":
            steps = [step("equip", "iron_axe"),
                     step("mine", "oak_log",
                          prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 4), step("craft", "stick", 2),
                     step("equip", "iron_pickaxe"),
                     step("mine", "cobblestone", 3, prompt=cfg["mine_prompt"]),
                     step("smelt", "stone", 3), step("craft", "stone_slab"),
                     step("craft", "grindstone")]
        if task == "cartography_table_field8":
            steps = [step("mine", "sugar_cane", 3, prompt=cfg["mine_prompt"]),
                     step("craft", "paper", 2),
                     step("mine", "oak_log",
                          prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 4), step("craft", "cartography_table")]
        if task == "loom_combat8":
            steps = [step("inspect_chest", "string"),
                     step("mine", "string", 2, prompt=cfg["mine_prompt"]),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 2), step("craft", "loom")]
        if task == "white_banner_combat8":
            steps = [step("inspect_chest", "white_wool"),
                     step("mine", "white_wool", 6, prompt=cfg["mine_prompt"]),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 2), step("craft", "stick"),
                     step("craft", "white_banner")]
        if task == "cauldron_iron_table8":
            steps = [step("inspect_chest", "crafting_table"),
                     step("smelt", "iron_ingot", 7),
                     step("mine", "iron_block", prompt=cfg["mine_prompt"]),
                     step("craft", "iron_ingot", 7), step("craft", "cauldron")]
        if task == "crossbow_combat16":
            steps = [step("inspect_chest", "string"),
                     step("mine", "string", 2, prompt=cfg["mine_prompt"]),
                     step("smelt", "iron_ingot", 2),
                     step("equip", "iron_axe"),
                     step("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                     step("craft", "oak_planks", 4), step("craft", "stick", 4),
                     step("craft", "tripwire_hook"), step("craft", "crossbow")]
        if task == "detector_rail_physical16":
            steps = [step("smelt", "iron_ingot", 6), step("inspect_chest", "redstone"),
                     step("mine", "redstone_block",
                          prompt="break the exposed redstone block, collect it"),
                     step("craft", "redstone"),
                     step("mine", "cobblestone", 2, prompt=cfg["mine_prompt"]),
                     step("smelt", "stone", 2), step("craft", "stone_pressure_plate"),
                     step("craft", "detector_rail")]
        if task == "enchanting_table_physical16":
            steps = [step("mine", "diamond", 2,
                          prompt="mine the exposed diamond ore, collect two diamonds"),
                     step("craft", "diamond", 2), step("craft", "book"),
                     step("mine", "obsidian", 4, prompt=cfg["mine_prompt"]),
                     step("craft", "enchanting_table")]
        if task == "white_bed_routes4":
            steps = [step("mine", "white_wool", 3, prompt="break wool blocks, collect three white wool"),
                     step("craft", "oak_planks", 3), step("craft", "white_bed")]
        if task == "bread_routes4":
            steps = [step("inspect_chest", "crafting_table"),
                     step("mine", "wheat", 3, prompt="harvest mature wheat, collect three wheat"),
                     step("craft", "wheat", 3), step("craft", "bread")]
        if task == "pumpkin_pie_routes4":
            steps = [step("mine", "pumpkin", prompt="break the pumpkin, collect it"),
                     step("mine", "sugar_cane", prompt="harvest sugar cane, collect one sugar cane"),
                     step("craft", "sugar"), step("craft", "pumpkin_pie")]
        if task == "lever_routes6":
            steps = [step("mine", "cobblestone", prompt="mine the stone block, collect cobblestone"),
                     step("craft", "stick"), step("craft", "oak_planks", 2), step("craft", "lever")]
        if task == "book_routes6":
            steps = [step("craft", "leather"),
                     step("mine", "sugar_cane", 3,
                          prompt="harvest the nearby sugar cane, collect three sugar cane"),
                     step("craft", "paper", 3), step("craft", "book")]
        prior = cfg["recipes"]
        reason = "Fixed JARVIS-style skill/recipe chain adapted to supplied tools/materials; not an unmodified released task."
        calls = 0
    else:
        graph = _load_graph(Path(args.xenon_source), "relative_graph.py")
        if task in {"bread", "bread_routes4", "cookie", "cookie_routing"}:
            # Recursive compilation cycles wheat -> hay_block -> wheat. Keep
            # the released recipe edges; the disclosed starts supply a base
            # wheat source (held wheat, crops, or a physical hay bale).
            prior = {item: graph.get_recipe(item) for item in (target, "wheat")}
            prior["note"] = "Do not recursively expand wheat through hay_block; use the disclosed physical or held wheat source."
        elif task in {"sticky_piston_physical8", "lead_combat8"}:
            # The released graph also contains the reversible
            # slime_ball <-> slime_block conversion and recursively loops.
            # Preserve its local recipe facts while exposing the non-cyclic
            # piston subgraph separately for the sticky-piston task.
            prior = {"target": graph.get_recipe(target),
                     "slime_ball": graph.get_recipe("slime_ball"),
                     "note": "Do not recursively expand slime_ball through slime_block; use the disclosed held or physical slime source."}
            if task == "sticky_piston_physical8":
                prior["piston"] = graph.compile("piston", 1, {})
        else:
            prior = graph.compile(target, 1, {})
        planner = CodexPlanner(directory / method / "compilation", limit=1, proxy=args.proxy)
        answer = planner.ask(context(task) +
            f"Prepare one XENON-prior FROZEN linear plan. Released dependency prior: {json.dumps(prior)}. "
            "That graph describes from-scratch crafting, not the supplies/resources of these modified starts. "
            "Use the actual shared setting to omit unnecessary prerequisites. This is a one-shot frozen "
            "planning variant, not full online XENON. No development feedback is available. "
            "The fixed sequence can skip targets already held and use the shared missing-material repair. "
            "It does not automatically skip earlier raw-material goals because downstream materials exist. "
            "Producer skills may be placed after their consumer so that repair calls only those needed. "
            "No branches or online LLM calls. Mining text is YOUR chosen short STEVE instruction, not "
            "overwritten by a task name. Initial skill timeouts: mine 600, scripts 240. "
            "A frozen linear sequence must not contain mutually exclusive physical-source routes as "
            "consecutive requirements: without a branch, choose one coherent source route. "
            'Return {"steps":[{"kind":"mine|craft|smelt|equip|inspect_chest","item":"name","count":1,'
            '"prompt":"short instruction"}],"reason":"rationale"}.')
        steps = [step(str(s["kind"]), canonical_item(s["item"]), int(s["count"]), str(s["prompt"])) for s in answer["steps"]]
        reason, calls = answer["reason"], planner.calls
    plan_to_spec(target, cfg["horizon"], steps)
    plan = {"method": method, "steps": steps, "reason": reason, "external_prior": prior,
            "compilation_codex_calls": calls, "online_planner": False}
    write_json(path, plan)
    return plan


def frozen_artifacts(task: str, sources: list[Path]) -> tuple[dict, dict[str, dict], Path]:
    """Load the best completed development artifacts without invoking a planner.

    Selection uses development success only.  Ties keep the earlier revision so
    that an unnecessary structural edit cannot silently replace an equally good,
    simpler spec before the independent-seed test.
    """
    candidates = [source / task for source in sources if (source / task).is_dir()]
    if len(candidates) != 1:
        raise ValueError(f"expected one frozen source for {task}, found {candidates}")
    directory = candidates[0]
    specs = sorted(directory.glob("spec_r*.json"),
                   key=lambda path: int(path.stem.removeprefix("spec_r")))
    if not specs:
        raise FileNotFoundError(f"no ROOT spec found in {directory}")
    scored_specs = []
    for path in specs:
        revision = int(path.stem.removeprefix("spec_r"))
        summary_path = directory / f"root_r{revision}_summary.json"
        summary = json.loads(summary_path.read_text())
        scored_specs.append((int(summary["successes"]), -revision, path))
    selected_spec = max(scored_specs)[2]
    plans = {}
    for method in METHODS:
        path = directory / method / "frozen_plan.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        plans[method] = json.loads(path.read_text())
    return json.loads(selected_spec.read_text()), plans, directory


def report(output: Path) -> None:
    setting_path = output / "setting.json"
    setting = json.loads(setting_path.read_text()) if setting_path.is_file() else {}
    frozen_test = bool(setting.get("frozen_sources"))
    protocol = ("独立新 seeds 的冻结测试；所有 spec/plan 从开发目录复制，不调用 Codex，不修订。"
                if frozen_test else
                "每方法/轮均衡覆盖任务定义中的全部起点，复用开发种子；无独立测试。ROOT 从单 leaf 开始并按反馈修订。")
    lines = ["# 短程混合起点实验", "", "冻结 STEVE-1；不训练 PPO；最多 32 环境、最多 8 个并发 reset。",
             "自定义简化场景，不是官方 benchmark：平原清理出平地、提供工具/部分材料、附近放资源或箱子；所有方法完全共享。",
             protocol,
             "baseline 一次生成后冻结，执行中无 LLM；XENON 是先验冻结规划变体，不是完整论文方法。",
             "执行器可读取真实库存和附近目标传感信息，不可读取起点标签。Codex 不接收图片。", ""]
    for task in TASKS:
        directory = output / task
        if not directory.exists():
            continue
        cfg = TASKS[task]
        lines.extend([f"## {cfg['title']}（上限 {cfg['horizon']} 帧）", "", cfg["scene"], "",
                      "| 方法 | " + " | ".join(cfg["variants"]) + " | 合计 | 平均帧（含失败） |",
                      "|---|" + "---:|" * (len(cfg["variants"]) + 2)])
        root_groups = sorted((p.name for p in directory.glob("root_r*") if p.is_dir()),
                             key=lambda name: int(name.removeprefix("root_r")))
        groups = (*METHODS, *root_groups, "root_frozen", "calibration")
        for group in groups:
            rows = [json.loads(p.read_text()) for p in sorted((directory / group).glob("*/result.json"))]
            if not rows:
                continue
            cells = []
            for variant in cfg["variants"]:
                rs = [r for r in rows if r["case"]["start_variant"] == variant]
                cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)}")
            lines.append(f"| {LABELS.get(group, group)} | " + " | ".join(cells) +
                         f" | {sum(r['success'] for r in rows)}/{len(rows)} | {sum(r['steps'] for r in rows)/len(rows):.1f} |")
        for path in sorted(directory.glob("spec_r*.json")):
            spec = json.loads(path.read_text())
            lines.extend(["", f"**{path.stem}**：{spec['change_reason']}", "",
                          "；".join(f"{p['name']}: {p['kind']} {p['item']}×{p['count']} / {p['timeout_steps']}帧 / {p['prompt']}"
                                    for p in spec["phases"]), ""])
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


def batch(task, group, spec, plan, directory, args, executor):
    futures, rows = [], []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for variant_index, variant in enumerate(TASKS[task]["variants"]):
            episode_dir = directory / group / f"{variant}_{seed}"
            if (episode_dir / "result.json").is_file():
                rows.append(json.loads((episode_dir / "result.json").read_text()))
                continue
            payload = {"method": "root" if spec is not None else group, "task": task,
                "case": mixed_case(task, seed, variant),
                "episode_index": ((seed - args.seed_start) * len(TASKS[task]["variants"]) + variant_index),
                "output": str(episode_dir), "root_spec": spec, "frozen_plan": plan,
                "jar": args.jar, "proxy": args.proxy, "workers": args.workers,
                "port_base": args.port_base, "port_pool_size": args.workers * 3,
                "development": not bool(args.frozen_sources), "structured_only": True,
                "record_initial": args.calibrate, "save_feedback_frame": args.calibrate}
            futures.append(executor.submit(run_episode, payload))
    for future in as_completed(futures):
        row = future.result()
        assert row["codex_calls"] == 0
        rows.append(row)
        report(Path(args.output))
        print(json.dumps({"task": task, "group": group, "seed": row["seed"],
            "variant": row["case"]["start_variant"], "success": row["success"],
            "steps": row["steps"], "finished": len(rows)}, ensure_ascii=False), flush=True)
    write_json(directory / f"{group}_summary.json", {"episodes": len(rows), "successes": sum(r["success"] for r in rows)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--actor-count", type=int, default=1,
                        help="Central STEVE replicas; two improve long-rollout throughput when memory allows.")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=82001)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--proxy", default="http://127.0.0.1:17891")
    parser.add_argument("--port-base", type=int, default=24800)
    parser.add_argument("--xenon-source", default=DEFAULT_XENON)
    parser.add_argument("--frozen-sources", nargs="+", default=[], metavar="DIR",
                        help="Run independent seeds from final artifacts in one or more development roots; no Codex calls.")
    args = parser.parse_args()
    assert 1 <= args.workers <= 32
    assert 1 <= args.actor_count <= args.workers
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    output = Path(args.output)
    args.frozen_sources = [str(Path(path).resolve()) for path in args.frozen_sources]
    assert not (args.calibrate and args.frozen_sources)
    write_json(output / "setting.json", {**vars(args), "tasks_config": TASKS, "setup_settle_frames": 20,
               "online_planner": False,
               "evaluation": "independent_frozen_test" if args.frozen_sources else "development_only"})
    with rollout_executor(actor_args(args), args.workers) as executor:
        for task in args.tasks:
            directory = output / task
            directory.mkdir(exist_ok=True)
            if args.frozen_sources:
                spec, plans, source = frozen_artifacts(task, [Path(path) for path in args.frozen_sources])
                write_json(directory / "frozen_root_spec.json", spec)
                write_json(directory / "frozen_source.json", {"source": str(source),
                           "root_curriculum_id": spec.get("curriculum_id")})
                batch(task, "root_frozen", spec, None, directory, args, executor)
                for method in METHODS:
                    write_json(directory / method / "frozen_plan.json", plans[method])
                    batch(task, method, None, plans[method], directory, args, executor)
                print(f"FROZEN TEST COMPLETE: {task}", flush=True)
                continue
            if args.calibrate:
                batch(task, "calibration", library_spec(task), None, directory, args, executor)
                continue
            planner = CodexPlanner(directory / "revisions", limit=args.rounds, proxy=args.proxy)
            target = TASKS[task].get("target_item", task)
            spec, rows = single_leaf(target, TASKS[task]["horizon"]), []
            for r in range(args.rounds):
                path = directory / f"spec_r{r}.json"
                if path.is_file():
                    spec = json.loads(path.read_text())
                    planner.calls = r + 1
                else:
                    spec = revise(task, spec, rows, planner, r)
                    write_json(path, spec)
                rows = batch(task, f"root_r{r}", spec, None, directory, args, executor)
            for method in METHODS:
                plan = frozen_plan(task, method, directory, args)
                batch(task, method, None, plan, directory, args, executor)
            print(f"TASK COMPLETE: {task}", flush=True)
    report(output)
    print("ALL REQUESTED TASKS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
