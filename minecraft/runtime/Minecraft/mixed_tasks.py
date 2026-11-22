"""Small, explicitly modified Minecraft acquisition tasks; not an official benchmark."""

from __future__ import annotations

import random

from self_evolution.components.spec_modes.tree.model import build_tree_index


TASKS = {
    "red_wool": {
        "title": "红色羊毛", "horizon": 1200, "tool": "iron_axe", "resource": "white_wool",
        "chest_item": "white_wool", "mine_prompt": "break wool blocks",
        "recipes": "1 red_dye + 1 white_wool -> 1 red_wool (player 2x2 crafting)",
        "variants": {"ready": {"red_dye": 1, "white_wool": 1}, "sheep": {"red_dye": 1},
                     "block": {"red_dye": 1}, "chest": {"red_dye": 1}},
        "scene": "ready: materials held; sheep: one adult white sheep nearby; block: white wool block "
                 "under the initial crosshair; chest: first slot contains one white_wool, not the final goal",
    },
    "torch": {
        "title": "火把", "horizon": 1000, "tool": "iron_pickaxe", "resource": "coal",
        "chest_item": "torch", "mine_prompt": "mine coal",
        "recipes": "1 coal + 1 stick -> 4 torch; 2 planks -> 4 stick; 1 log -> 4 planks (all player 2x2)",
        "variants": {"ready": {"coal": 1, "stick": 1}, "planks": {"coal": 1, "oak_planks": 2},
                     "ore": {"stick": 1}, "chest": {}},
        "scene": "ready: materials held; planks: coal and two planks held; ore: stick held and coal ore "
                 "block under initial crosshair; chest: first slot contains four torches",
    },
    "lever": {
        "title": "拉杆", "horizon": 1000, "tool": "iron_pickaxe", "resource": "cobblestone",
        "chest_item": "lever", "mine_prompt": "mine stone",
        "recipes": "1 cobblestone + 1 stick -> 1 lever; 2 planks -> 4 stick; 1 log -> 4 planks (all player 2x2)",
        "variants": {"ready": {"cobblestone": 1, "stick": 1}, "log": {"cobblestone": 1, "oak_log": 1},
                     "stone": {"stick": 1}, "chest": {}},
        "scene": "ready: materials held; log: cobblestone and one log held; stone: stick held and stone "
                 "block under initial crosshair; chest: first slot contains one lever",
    },
    "white_bed": {
        "title": "白床", "horizon": 2000, "tool": "iron_axe", "resource": "white_wool",
        "resource_count": 3, "crafting_grid": 3,
        "chest_item": "white_bed", "mine_prompt": "break wool blocks, collect wool",
        "recipes": "3 white_wool + 3 planks -> 1 white_bed (3x3 crafting table); "
                   "1 oak_log -> 4 oak_planks (player 2x2). Every start supplies a crafting_table in inventory; "
                   "the GUI craft script places and opens it, then recovers it. No sticks are needed.",
        "variants": {"sheep": {"crafting_table": 1, "oak_planks": 3},
                     "block": {"crafting_table": 1, "oak_planks": 3},
                     "wood": {"crafting_table": 1, "white_wool": 3},
                     "chest": {"crafting_table": 1}},
        "scene": "sheep: three adult white sheep nearby, planks held; block: three adjacent white wool "
                 "blocks nearby, planks held; wood: three white wool held and a small oak tree ahead, "
                 "but no planks; chest: first slot contains one white_bed",
    },
    "bread": {
        "title": "面包", "horizon": 1800, "tool": "iron_hoe", "resource": "wheat",
        "resource_count": 3, "crafting_grid": 3,
        "chest_item": "bread", "mine_prompt": "harvest wheat, collect wheat",
        "recipes": "3 wheat -> 1 bread (3x3 crafting table); 1 hay_block -> 9 wheat (player 2x2). "
                   "Every start supplies a crafting_table in inventory. Harvesting mature wheat directly "
                   "and converting an already held hay_block are alternative sources, not consecutive requirements.",
        "variants": {"ready": {"crafting_table": 1, "wheat": 3},
                     "farm": {"crafting_table": 1},
                     "hay": {"crafting_table": 1, "hay_block": 1},
                     "chest": {"crafting_table": 1}},
        "scene": "ready: three wheat held; farm: nine mature wheat crops in a nearby 3x3 patch, "
                 "collect three; hay: one hay_block held in inventory, convert it to wheat; "
                 "chest: first slot contains one bread",
    },
    "red_carpet": {
        "title": "红地毯", "horizon": 1600, "tool": "iron_axe", "resource": "white_wool",
        "resource_count": 2, "chest_item": "red_carpet", "mine_prompt": "break wool blocks, collect wool",
        "recipes": "1 white_wool + 1 red_dye -> 1 red_wool; 2 red_wool -> 3 red_carpet "
                   "(both player 2x2). Obtain at least one red_carpet; dye two wool before crafting carpet.",
        "variants": {"ready": {"red_dye": 2, "white_wool": 2}, "sheep": {"red_dye": 2},
                     "block": {"red_dye": 2}, "chest": {}},
        "scene": "ready: two white wool and two red dye held; sheep: two red dye held and three white "
                 "sheep nearby, collect two wool; block: two red dye held and three adjacent white wool "
                 "blocks nearby, collect two wool; chest: first slot contains one red_carpet",
    },
    "bucket": {
        "title": "铁桶", "horizon": 2000, "tool": "iron_pickaxe", "resource": "iron_ore",
        "resource_count": 3, "crafting_grid": 3, "chest_item": "bucket", "mine_prompt": "mine iron ore",
        "recipes": "3 iron_ore + fuel -> 3 iron_ingot through the furnace GUI (200 frames per ingot); "
                   "3 iron_ingot -> 1 bucket through the 3x3 crafting GUI. Every start supplies a furnace, "
                   "a crafting_table, and one coal, which fuels all three smelts. Do not collect ore when "
                   "enough ingots are held. A goal-first fixed recipe library with deferred producers is valid.",
        "variants": {"ready": {"furnace": 1, "crafting_table": 1, "coal": 1, "iron_ingot": 3},
                     "ore": {"furnace": 1, "crafting_table": 1, "coal": 1, "iron_ore": 3},
                     "vein": {"furnace": 1, "crafting_table": 1, "coal": 1},
                     "chest": {"furnace": 1, "crafting_table": 1, "coal": 1}},
        "scene": "ready: three iron ingots held; ore: three iron ores held, smelt them; vein: a nearby "
                 "3x3 wall of nine iron ore blocks, collect three then smelt; chest: first slot contains one bucket",
    },
    "painting": {
        "title": "画", "horizon": 1800, "tool": "iron_axe", "resource": "white_wool",
        "crafting_grid": 3, "chest_item": "painting", "mine_prompt": "kill sheep",
        "recipes": "1 wool + 8 stick -> 1 painting (3x3 crafting table); 2 planks -> 4 stick; "
                   "1 oak_log -> 4 oak_planks. Thus one log supplies all eight sticks. Every start supplies "
                   "a crafting_table. Held sticks make gathering logs unnecessary; held wool makes hunting "
                   "unnecessary. A goal-first fixed recipe library with deferred producers is valid.",
        "variants": {"ready": {"crafting_table": 1, "white_wool": 1, "stick": 8},
                     "sheep": {"crafting_table": 1, "stick": 8},
                     "wood": {"crafting_table": 1, "white_wool": 1},
                     "chest": {"crafting_table": 1}},
        "scene": "ready: one white wool and eight sticks held; sheep: eight sticks held and one adult "
                 "white sheep nearby; wood: one white wool held and a small oak tree ahead, but no sticks "
                 "or planks; chest: first slot contains one painting",
    },
    "cookie": {
        "title": "曲奇", "horizon": 1800, "tool": "iron_hoe", "resource": "wheat",
        "resource_count": 2, "crafting_grid": 3,
        "chest_item": "cookie", "mine_prompt": "harvest wheat, collect wheat",
        "recipes": "2 wheat + 1 cocoa_beans -> 8 cookie (3x3 crafting table); "
                   "1 hay_block -> 9 wheat (player 2x2). Every start supplies a crafting_table, "
                   "and every non-chest start supplies cocoa beans. Harvesting mature crops and breaking "
                   "a hay bale then converting it are alternative wheat sources. The hay bale starts "
                   "in the world, not in inventory. A goal-first fixed recipe library with deferred producers is valid.",
        "variants": {"ready": {"crafting_table": 1, "cocoa_beans": 1, "wheat": 2},
                     "farm": {"crafting_table": 1, "cocoa_beans": 1},
                     "hay": {"crafting_table": 1, "cocoa_beans": 1},
                     "chest": {"crafting_table": 1}},
        "scene": "ready: two wheat and one cocoa bean held; farm: cocoa bean held and nine mature "
                 "wheat crops in a nearby 3x3 patch, collect two wheat; hay: cocoa bean held and a hay "
                 "bale under the initial crosshair, break it then convert it to wheat; "
                 "chest: first slot contains one cookie",
    },
    "pumpkin_pie": {
        "title": "南瓜派", "horizon": 1400, "tool": "iron_axe", "resource": "pumpkin",
        "chest_item": "pumpkin_pie", "mine_prompt": "break pumpkins, collect pumpkins",
        "recipes": "1 pumpkin + 1 sugar + 1 egg -> 1 pumpkin_pie; 1 sugar_cane -> 1 sugar "
                   "(both player 2x2). All non-chest starts supply the egg. Pumpkin gathering is not "
                   "needed when a pumpkin is held; sugar cane gathering is not needed when sugar is held. "
                   "A goal-first fixed recipe library with deferred producers is valid.",
        "variants": {"ready": {"egg": 1, "pumpkin": 1, "sugar": 1},
                     "pumpkin": {"egg": 1, "sugar": 1},
                     "cane": {"egg": 1, "pumpkin": 1}, "chest": {}},
        "scene": "ready: all three ingredients held; pumpkin: sugar and egg held, a pumpkin block "
                 "under the initial crosshair; cane: pumpkin and egg held, three mature sugar cane "
                 "stalks by nearby water, collect one sugar cane and convert to sugar; chest: first slot "
                 "contains one pumpkin_pie",
    },
    "iron_nugget": {
        "title": "铁粒", "horizon": 1600, "tool": "iron_pickaxe", "resource": "iron_ore",
        "chest_item": "iron_nugget", "mine_prompt": "mine iron ore",
        "recipes": "1 iron_ingot -> 9 iron_nugget; 1 iron_block -> 9 iron_ingot "
                   "(both player 2x2). Alternatively 1 iron_ore + fuel -> 1 iron_ingot through "
                   "the furnace GUI (200 smelting frames). Every start supplies a furnace and one coal. "
                   "Iron blocks and iron ore are alternative physical sources, not consecutive requirements. "
                   "A goal-first fixed recipe library with deferred producers is valid.",
        "variants": {"ready": {"furnace": 1, "coal": 1, "iron_ingot": 1},
                     "ore": {"furnace": 1, "coal": 1},
                     "block": {"furnace": 1, "coal": 1},
                     "chest": {"furnace": 1, "coal": 1}},
        "scene": "ready: one iron ingot held; ore: one iron ore block under the initial crosshair, "
                 "mine it then smelt; block: one solid iron block under the initial crosshair, mine "
                 "it and convert to ingots without smelting; chest: first slot contains one iron_nugget",
    },
    "lantern": {
        "title": "灯笼", "horizon": 2600, "tool": "iron_pickaxe", "resource": "iron_ore",
        "crafting_grid": 3, "chest_item": "torch", "mine_prompt": "mine the exposed iron ore",
        "recipes": "8 iron_nugget + 1 torch -> 1 lantern (3x3 crafting table); "
                   "1 iron_ingot -> 9 iron_nugget; 1 iron_block -> 9 iron_ingot; "
                   "1 iron_ore + fuel -> 1 iron_ingot; 1 coal + 1 stick -> 4 torch; "
                   "2 planks -> 4 stick. Iron block versus iron ore and chest torch versus crafted "
                   "torch are alternative sources, not consecutive requirements.",
        "variants": {
            "block_torch": {"crafting_table": 1, "torch": 1},
            "block_craft": {"crafting_table": 1, "coal": 1, "oak_planks": 2},
            "ore_torch": {"crafting_table": 1, "furnace": 1, "coal": 1, "torch": 1},
            "ore_craft": {"crafting_table": 1, "furnace": 1, "coal": 2, "oak_planks": 2},
        },
        "scene": "block_torch: an iron block is exposed and one torch is held; "
                 "block_craft: an iron block is exposed and coal plus planks are held; "
                 "ore_torch: iron ore is exposed and furnace, fuel, and one torch are held; "
                 "ore_craft: iron ore is exposed and furnace, two coal, and planks are held",
    },
    "redstone_torch": {
        "title": "红石火把", "horizon": 2200, "tool": "iron_pickaxe", "resource": "redstone_block",
        "chest_item": "redstone", "mine_prompt": "break the redstone block, pick up the redstone block",
        "recipes": "1 redstone + 1 stick -> 1 redstone_torch (player 2x2 crafting). Redstone is "
                   "either in a nearby chest or converted from an exposed redstone block. The block route uses an iron pickaxe; "
                   "some starts instead supply 3 iron_ingot, 3 stick, and a crafting_table so the pickaxe "
                   "must first be crafted and equipped.",
        "variant_tools": {"chest_ready": "iron_pickaxe", "chest_make_tool": "iron_axe",
                          "block_ready": "iron_pickaxe", "block_make_tool": "iron_axe"},
        "variants": {
            "chest_ready": {"stick": 1},
            "chest_make_tool": {"stick": 3, "iron_ingot": 3, "crafting_table": 1},
            "block_ready": {"stick": 1},
            "block_make_tool": {"stick": 3, "iron_ingot": 3, "crafting_table": 1},
        },
        "scene": "chest_ready: an iron pickaxe and stick are held and a chest contains redstone; "
                 "chest_make_tool: pickaxe ingredients are held although the chest already contains redstone; "
                 "block_ready: an iron pickaxe and stick are held and a redstone block is exposed; "
                 "block_make_tool: a redstone block is exposed and an iron pickaxe must be crafted and equipped",
    },
    "hopper": {
        "title": "漏斗", "horizon": 3600, "tool": "iron_pickaxe", "resource": "iron_ore",
        "crafting_grid": 3, "chest_item": "chest", "mine_prompt": "break the exposed iron block and pick it up",
        "recipes": "5 iron_ingot + 1 chest -> 1 hopper (3x3 crafting table); "
                   "1 iron_block -> 9 iron_ingot; alternatively 5 held iron_ore + fuel -> 5 iron_ingot; "
                   "8 planks -> 1 chest and 1 log -> 4 planks. The iron and chest sources vary independently.",
        "variants": {
            "block_chest": {"crafting_table": 1, "chest": 1},
            "block_wood": {"crafting_table": 2},
            "ore_chest": {"crafting_table": 1, "chest": 1, "furnace": 1, "coal": 1, "iron_ore": 5},
            "ore_wood": {"crafting_table": 2, "furnace": 1, "coal": 1, "iron_ore": 5},
        },
        "scene": "block_chest: an iron block is exposed and a chest item is held; block_wood: an iron "
                 "block and a small oak tree are nearby; ore_chest: five iron ores, fuel, furnace, and a "
                 "chest item are held; ore_wood: five iron ores, fuel, and furnace are held and a tree is nearby",
    },
    "cookie_routing": {
        "title": "曲奇来源路由", "target_item": "cookie", "horizon": 1800,
        "tool": "iron_hoe", "resource": "wheat", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "cookie", "mine_prompt": "harvest wheat, collect wheat",
        "recipes": "2 wheat + 1 cocoa_beans -> 8 cookie (3x3 crafting table); "
                   "1 hay_block -> 9 wheat (player 2x2). Every start supplies cocoa beans and a "
                   "crafting table. Exactly one physical wheat source is present: mature crops or hay bales.",
        "variants": {
            "farm_near": {"crafting_table": 1, "cocoa_beans": 1},
            "farm_wide": {"crafting_table": 1, "cocoa_beans": 1},
            "hay_near": {"crafting_table": 1, "cocoa_beans": 1},
            "hay_row": {"crafting_table": 1, "cocoa_beans": 1},
        },
        "scene": "farm_near: a nearby 3x3 mature crop patch; farm_wide: a nearby 5x3 mature crop patch; "
                 "hay_near: one hay bale under the initial crosshair; hay_row: three adjacent hay bales. "
                 "No ready-material or final-item start is included",
    },
    "red_carpet_routing": {
        "title": "红地毯来源路由", "target_item": "red_carpet", "horizon": 1600,
        "tool": "iron_axe", "resource": "white_wool", "resource_count": 2,
        "chest_item": "red_carpet", "mine_prompt": "break wool blocks, collect wool",
        "recipes": "1 white_wool + 1 red_dye -> 1 red_wool; 2 red_wool -> 3 red_carpet. "
                   "Every start supplies two red dyes. Exactly one physical wool source is present: "
                   "live sheep or placed wool blocks.",
        "variants": {
            "sheep_near": {"red_dye": 2},
            "sheep_spread": {"red_dye": 2},
            "block_near": {"red_dye": 2},
            "block_row": {"red_dye": 2},
        },
        "scene": "sheep_near: three adult white sheep nearby; sheep_spread: four sheep spread across the "
                 "cleared area; block_near: three adjacent white wool blocks; block_row: five wool blocks "
                 "in a wider row. No ready-material or final-item start is included",
    },
    "white_bed_routes4": {
        "title": "白床四路依赖进度", "target_item": "white_bed", "horizon": 2400,
        "tool": "iron_axe", "resource": "white_wool", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "white_bed",
        "mine_prompt": "break the white wool blocks, collect three white wool",
        "recipes": "3 white_wool + 3 oak_planks -> 1 white_bed at a crafting table. Wool is either "
                   "already held or collected from a 3x3 wool wall, while wood independently "
                   "starts as three held planks or one held oak log. No final item is supplied.",
        "variants": {
            f"{wool}_{wood}": {"crafting_table": 1,
                                 **({"white_wool": 3} if wool == "heldwool" else {}),
                                 **({"oak_planks": 3} if wood == "planks" else {"oak_log": 1})}
            for wool in ("heldwool", "blocks") for wood in ("planks", "log")
        },
        "scene": "the Cartesian product of held wool versus a 3x3 placed wool wall and held planks "
                 "versus a held log. Every route must finish the 3x3 recipe",
    },
    "bread_routes4": {
        "title": "面包四路来源与工作台", "target_item": "bread", "horizon": 2200,
        "tool": "iron_hoe", "resource": "wheat", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "crafting_table",
        "mine_prompt": "break the hay bale, collect the hay block",
        "recipes": "3 wheat -> 1 bread at a crafting table; 1 hay_block -> 9 wheat. Wheat is either "
                   "already held or obtained from a placed hay bale. Independently, the crafting "
                   "table is either held or must be taken from a nearby chest. No bread is supplied.",
        "variants": {
            f"{source}_{table}": {
                **({"wheat": 3} if source == "wheat" else {}),
                **({"crafting_table": 1} if table == "table" else {}),
            }
            for source in ("wheat", "hay") for table in ("table", "chest")
        },
        "scene": "the Cartesian product of held wheat versus a hay bale and a held crafting table "
                 "versus one stored in a nearby chest",
    },
    "pumpkin_pie_routes4": {
        "title": "南瓜派四路原料进度", "target_item": "pumpkin_pie", "horizon": 2000,
        "tool": "iron_axe", "resource": "pumpkin", "chest_item": "pumpkin_pie",
        "mine_prompt": "break the pumpkin directly ahead, collect the pumpkin",
        "recipes": "1 pumpkin + 1 sugar + 1 egg -> 1 pumpkin_pie; 1 sugar_cane -> 1 sugar. "
                   "The pumpkin and sugar dependencies independently start complete or as a nearby "
                   "physical pumpkin/sugar-cane source. Every start supplies one egg; no pie is supplied.",
        "variants": {
            f"{pumpkin}_{sugar}": {"egg": 1,
                                     **({"pumpkin": 1} if pumpkin == "heldpumpkin" else {}),
                                     **({"sugar": 1} if sugar == "heldsugar" else {})}
            for pumpkin in ("heldpumpkin", "worldpumpkin")
            for sugar in ("heldsugar", "cane")
        },
        "scene": "the Cartesian product of held versus physical pumpkin and held sugar versus a "
                 "nearby sugar-cane patch",
    },
    "lever_routes6": {
        "title": "拉杆六路依赖进度", "target_item": "lever", "horizon": 1600,
        "tool": "iron_pickaxe", "resource": "cobblestone", "chest_item": "lever",
        "mine_prompt": "mine the stone block directly ahead, collect cobblestone",
        "recipes": "1 cobblestone + 1 stick -> 1 lever; 2 planks -> 4 sticks; 1 log -> 4 planks. "
                   "The stone dependency is held cobblestone or one physical stone block, crossed with "
                   "wood progress at held stick, held planks, or held log. No lever is supplied.",
        "variants": {
            f"{stone}_{wood}": {
                **({"cobblestone": 1} if stone == "cobble" else {}),
                **({"stick": 1} if wood == "stick" else
                   {"oak_planks": 2} if wood == "planks" else {"oak_log": 1}),
            }
            for stone in ("cobble", "worldstone") for wood in ("stick", "planks", "log")
        },
        "scene": "the Cartesian product of held cobblestone versus a physical stone block and three "
                 "observable wood-progress states",
    },
    "book_routes6": {
        "title": "书六路依赖进度", "target_item": "book", "horizon": 2000,
        "tool": "iron_axe", "resource": "sugar_cane", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "book",
        "mine_prompt": "harvest the nearby sugar cane, collect three sugar cane",
        "recipes": "1 leather + 3 paper -> 1 book; 4 rabbit_hide -> 1 leather; "
                   "3 sugar_cane -> 3 paper. Leather starts as leather or rabbit hide, crossed with "
                   "paper progress at paper, sugar cane, or a nearby live cane patch. No book is supplied.",
        "variants": {
            f"{leather}_{paper}": {
                "crafting_table": 1,
                **({"leather": 1} if leather == "leather" else {"rabbit_hide": 4}),
                **({"paper": 3} if paper == "paper" else
                   {"sugar_cane": 3} if paper == "cane" else {}),
            }
            for leather in ("leather", "hide") for paper in ("paper", "cane", "field")
        },
        "scene": "the Cartesian product of held leather versus rabbit hides and held paper, held "
                 "sugar cane, or a nearby cane patch",
    },
    "powered_rail_routing": {
        "title": "动力铁轨三资源路由", "target_item": "powered_rail", "horizon": 6000,
        "tool": "iron_pickaxe", "resource": "gold_ore", "resource_count": 6,
        "crafting_grid": 3, "chest_item": "powered_rail",
        "mine_prompt": "mine the nearby gold ore, collect gold ore",
        "recipes": "6 gold_ingot + 1 stick + 1 redstone -> 6 powered_rail (3x3 crafting table). "
                   "Gold is obtained either by mining one gold_block and unpacking it into 9 ingots, "
                   "or by mining and smelting 6 gold_ore with the supplied furnace and coal. Redstone "
                   "is obtained either by mining one redstone_block and unpacking it, or directly by "
                   "mining exposed redstone_ore. A stick comes either from a physical oak log or by "
                   "breaking nearby oak-plank blocks and crafting sticks. The three source choices "
                   "vary independently, producing eight equally frequent physical routes.",
        "variants": {
            f"{gold}_{redstone}_{wood}": {"crafting_table": 1, "furnace": 1, "coal": 1,
                                           "iron_axe": 1}
            for gold in ("goldblock", "goldore")
            for redstone in ("redblock", "redore")
            for wood in ("log", "planks")
        },
        "scene": "the Cartesian product of gold_block versus gold_ore, redstone_block versus "
                 "redstone_ore, and oak_log versus oak_planks. No source or final item is held. "
                 "Sources form a short forward corridor in dependency order: removing the centered "
                 "gold source exposes redstone, then wood",
    },
    "piston_routing": {
        "title": "活塞八路来源组合", "target_item": "piston", "horizon": 4200,
        "tool": "iron_pickaxe", "resource": "iron_ore", "crafting_grid": 3,
        "chest_item": "piston", "mine_prompt": "mine nearby iron ore, collect iron ore",
        "recipes": "3 planks + 4 cobblestone + 1 iron_ingot + 1 redstone -> 1 piston. Every start "
                   "supplies cobblestone, a crafting table, a furnace, coal, an iron pickaxe, and an "
                   "iron axe. Independently, iron is either an already held iron_ingot or one nearby "
                   "iron_ore to mine and smelt; redstone is either already held or one nearby "
                   "redstone_ore to mine; wood is either one nearby oak_log to turn into planks or "
                   "three nearby oak_planks to collect. Thus there are eight dependency routes.",
        "variants": {
            f"{wood}_{iron}_{redstone}": {
                "crafting_table": 1, "furnace": 1, "coal": 1,
                "cobblestone": 4, "iron_axe": 1,
                **({"iron_ingot": 1} if iron == "readyiron" else {}),
                **({"redstone": 1} if redstone == "readyred" else {}),
            }
            for wood in ("log", "planks")
            for iron in ("readyiron", "ironore")
            for redstone in ("readyred", "redore")
        },
        "scene": "the Cartesian product of held iron_ingot versus physical iron_ore, held redstone "
                 "versus physical redstone_ore, and physical oak_log versus three oak_planks. Only "
                 "the missing physical sources are present, arranged in dependency order along a short "
                 "forward corridor. No final item is held",
    },
    "painting_palette": {
        "title": "绘画八色羊毛路由", "target_item": "painting", "horizon": 1800,
        "tool": "iron_axe", "resource": "white_wool", "crafting_grid": 3,
        "chest_item": "painting", "mine_prompt": "break the white wool block in front, collect white wool",
        "recipes": "8 sticks + 1 wool of any color -> 1 painting at a 3x3 crafting table. Every start "
                   "supplies the eight sticks, crafting table, and iron axe. Exactly one wool block is "
                   "placed directly ahead; its color is one of eight equally frequent alternatives.",
        "variants": {
            color: {"crafting_table": 1, "stick": 8}
            for color in ("white", "black", "red", "blue", "green", "yellow", "orange", "pink")
        },
        "scene": "one of white, black, red, blue, green, yellow, orange, or pink wool is directly "
                 "ahead. The source color is observable but no source or final item is held",
    },
    "torch_routes8": {
        "title": "火把八路依赖进度", "target_item": "torch", "horizon": 1800,
        "tool": "iron_pickaxe", "resource": "coal", "crafting_grid": 2,
        "chest_item": "torch", "mine_prompt": "mine the coal ore directly in front, collect coal",
        "recipes": "1 coal + 1 stick -> 4 torches; 2 planks -> 4 sticks; 1 log -> 4 planks; "
                   "1 coal_block -> 9 coal. Starts expose different dependency progress: the goal may "
                   "already be held, coal and stick may be held, or coal comes from exactly one nearby "
                   "coal_ore/coal_block while the wood side starts at stick, planks, or log.",
        "variants": {
            "ready": {"torch": 1},
            "held": {"coal": 1, "stick": 1},
            "ore_stick": {"stick": 1},
            "ore_planks": {"oak_planks": 2},
            "ore_log": {"oak_log": 1},
            "block_stick": {"stick": 1},
            "block_planks": {"oak_planks": 2},
            "block_log": {"oak_log": 1},
        },
        "scene": "eight equally frequent progress states: torch already held; coal and stick held; or "
                 "the Cartesian product of physical coal_ore versus coal_block and held stick, two "
                 "planks, or one log. A physical coal source, when required, is directly ahead",
    },
    "campfire_routes8": {
        "title": "营火八路资源保留", "target_item": "campfire", "horizon": 2000,
        "tool": "iron_pickaxe", "resource": "coal", "crafting_grid": 3,
        "chest_item": "campfire", "mine_prompt": "mine the coal ore directly in front, collect coal",
        "recipes": "3 logs + 3 sticks + 1 coal -> 1 campfire at a 3x3 crafting table; "
                   "2 planks -> 4 sticks; 1 log -> 4 planks; 1 coal_block -> 9 coal. "
                   "All unfinished starts hold a crafting table and enough oak logs for the final "
                   "recipe. Converting a log unnecessarily can leave fewer than the three logs needed, "
                   "so the plan must preserve completed dependencies rather than replay a raw recipe chain.",
        "variants": {
            "ready": {"campfire": 1},
            "held": {"crafting_table": 1, "coal": 1, "oak_log": 3, "stick": 3},
            "ore_stick": {"crafting_table": 1, "oak_log": 3, "stick": 3},
            "ore_planks": {"crafting_table": 1, "oak_log": 3, "oak_planks": 2},
            "ore_log": {"crafting_table": 1, "oak_log": 5},
            "block_stick": {"crafting_table": 1, "oak_log": 3, "stick": 3},
            "block_planks": {"crafting_table": 1, "oak_log": 3, "oak_planks": 2},
            "block_log": {"crafting_table": 1, "oak_log": 5},
        },
        "scene": "eight equally frequent progress states: campfire already held; all final ingredients "
                 "held; or physical coal_ore versus coal_block crossed with ready sticks, two planks, "
                 "or two surplus logs. The physical coal source is directly ahead. Unnecessary log "
                 "conversion can destroy a material still required by the final recipe",
    },
    "compass_routes16": {
        "title": "指南针十六路依赖形态", "target_item": "compass", "horizon": 2400,
        "tool": "iron_pickaxe", "resource": "iron_block", "crafting_grid": 3,
        "chest_item": "redstone", "mine_prompt": "break the iron block directly in front, collect it",
        "recipes": "4 iron_ingot + 1 redstone -> 1 compass at a 3x3 crafting table. "
                   "Iron is supplied as four ingots, one held iron_block, four held iron_ore to smelt, "
                   "or one exposed iron_block. Redstone is supplied as dust, one held redstone_block, "
                   "one nearby chest containing dust, or one exposed redstone_block. Every start has "
                   "a crafting table, furnace, one coal, and an iron pickaxe. The two source forms vary "
                   "independently; they are alternatives, not consecutive requirements.",
        "variants": {
            f"iron_{iron}__red_{red}": {
                "crafting_table": 1, "furnace": 1, "coal": 1,
                **({"iron_ingot": 4} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 4} if iron == "ore" else {}),
                **({"redstone": 1} if red == "dust" else
                   {"redstone_block": 1} if red == "block" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for red in ("dust", "block", "chest", "world")
        },
        "scene": "the Cartesian product of four observable iron states (four ingots, held iron block, "
                 "four held ores, or an exposed iron block) and four observable redstone states (dust, "
                 "held redstone block, a nearby chest, or an exposed redstone block). World blocks and "
                 "the chest are placed on the initial sight line; no hidden variant label is available",
    },
    "clock_routes16": {
        "title": "时钟十六路依赖形态", "target_item": "clock", "horizon": 3000,
        "tool": "iron_pickaxe", "resource": "gold_block", "crafting_grid": 3,
        "chest_item": "redstone", "mine_prompt": "break the gold block directly in front, collect it",
        "recipes": "4 gold_ingot + 1 redstone -> 1 clock at a 3x3 crafting table. Gold is supplied "
                   "as four ingots, one held gold_block, four held gold_ore to smelt, or one exposed "
                   "gold_block. Redstone is supplied as dust, one held redstone_block, one nearby "
                   "chest containing dust, or one exposed redstone_block. Every start has a crafting "
                   "table, furnace, one coal, and an iron pickaxe.",
        "variants": {
            f"gold_{gold}__red_{red}": {
                "crafting_table": 1, "furnace": 1, "coal": 1,
                **({"gold_ingot": 4} if gold == "ingot" else
                   {"gold_block": 1} if gold == "block" else
                   {"gold_ore": 4} if gold == "ore" else {}),
                **({"redstone": 1} if red == "dust" else
                   {"redstone_block": 1} if red == "block" else {}),
            }
            for gold in ("ingot", "block", "ore", "world")
            for red in ("dust", "block", "chest", "world")
        },
        "scene": "the Cartesian product of four observable gold states and four observable redstone "
                 "states, matching compass_routes16 but transferring the organization problem to a "
                 "different smelting material and final recipe",
    },
    "bookshelf_combat12": {
        "title": "书架十二路战斗长流程", "target_item": "bookshelf", "horizon": 4200,
        "tool": "iron_axe", "resource": "leather", "resource_count": 3, "crafting_grid": 3,
        "chest_item": "bookshelf", "mine_prompt": "kill the nearby cows, collect three leather",
        "recipes": "3 leather + 9 paper -> 3 books; 3 books + 6 planks -> 1 bookshelf. "
                   "Four rabbit_hide craft one leather, three sugar_cane craft three paper, and one "
                   "oak_log crafts four planks. Each dependency is either complete, held one step "
                   "upstream, or physically acquired from nearby cows, sugar cane, or oak logs. "
                   "The longest routes require combat, harvesting, tree chopping, and GUI crafting.",
        "variants": {
            "leather_paper_planks": {"crafting_table": 1, "leather": 3, "paper": 9, "oak_planks": 6},
            "leather_cane_logs": {"crafting_table": 1, "leather": 3, "sugar_cane": 9, "oak_log": 2},
            "leather_field_tree": {"crafting_table": 1, "leather": 3},
            "hide_paper_logs": {"crafting_table": 1, "rabbit_hide": 12, "paper": 9, "oak_log": 2},
            "hide_cane_tree": {"crafting_table": 1, "rabbit_hide": 12, "sugar_cane": 9},
            "hide_field_planks": {"crafting_table": 1, "rabbit_hide": 12, "oak_planks": 6},
            "cows_paper_tree": {"crafting_table": 1, "paper": 9},
            "cows_cane_planks": {"crafting_table": 1, "sugar_cane": 9, "oak_planks": 6},
            "cows_field_logs": {"crafting_table": 1, "oak_log": 2},
            "cows_field_tree": {"crafting_table": 1},
            "cows_cane_tree": {"crafting_table": 1, "sugar_cane": 9},
            "hide_field_tree": {"crafting_table": 1, "rabbit_hide": 12},
        },
        "scene": "twelve disclosed combinations over leather progress (leather, rabbit hide, or live "
                 "cows), paper progress (paper, sugar cane, or a live cane patch), and wood progress "
                 "(planks, logs, or a small tree). Every start is solvable, but difficult variants "
                 "require up to three distinct physical controller skills before the final recipes",
    },
    "item_frame_combat12": {
        "title": "物品展示框十二路战斗路由", "target_item": "item_frame", "horizon": 3000,
        "tool": "iron_axe", "resource": "leather", "resource_count": 1, "crafting_grid": 3,
        "chest_item": "item_frame", "mine_prompt": "kill a nearby cow, collect one leather",
        "recipes": "1 leather + 8 sticks -> 1 item_frame at a 3x3 crafting table. Four rabbit_hide "
                   "craft one leather; four planks craft eight sticks; one oak_log supplies four "
                   "planks. Leather is held, converted from rabbit hide, or acquired from live cows, "
                   "while the wood side independently starts as sticks, planks, logs, or a small tree.",
        "variants": {
            f"{leather}_{wood}": {
                "crafting_table": 1,
                **({"leather": 1} if leather == "leather" else
                   {"rabbit_hide": 4} if leather == "hide" else {}),
                **({"stick": 8} if wood == "sticks" else
                   {"oak_planks": 4} if wood == "planks" else
                   {"oak_log": 1} if wood == "logs" else {}),
            }
            for leather in ("leather", "hide", "cows")
            for wood in ("sticks", "planks", "logs", "tree")
        },
        "scene": "the Cartesian product of three leather states (held leather, four held rabbit "
                 "hides, or three live cows) and four wood-progress states (sticks, planks, log, or "
                 "a small tree). The longest routes combine animal combat, tree chopping, two wood "
                 "conversions, and final 3x3 crafting",
    },
    "shield_tree_routes8": {
        "title": "盾牌八路铁源与伐木", "target_item": "shield", "horizon": 3600,
        "tool": "iron_axe", "resource": "oak_log", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "shield",
        "mine_prompt": "chop the nearby oak logs, collect two oak logs",
        "recipes": "6 planks + 1 iron_ingot -> 1 shield. Every start requires two physical oak "
                   "logs. Iron independently starts as an ingot, an iron block, one ore with fuel, "
                   "or an exposed iron block. No shield is supplied.",
        "variants": {
            f"iron_{iron}__tree_{tree}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "iron_pickaxe": 1,
                **({"iron_ingot": 1} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 1} if iron == "ore" else {}),
            }
            for iron in ("ingot", "block", "ore", "world") for tree in ("near", "wide")
        },
        "scene": "four observable iron-progress states crossed with a compact or separated pair "
                 "of physical oak logs; every route includes real tree collection",
    },
    "white_bed_combat8": {
        "title": "白床八路羊毛与伐木", "target_item": "white_bed", "horizon": 3000,
        "tool": "iron_axe", "resource": "white_wool", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "white_wool",
        "mine_prompt": "kill the nearby sheep, collect three white wool",
        "recipes": "3 white_wool + 3 planks -> 1 white_bed. Wool is held, mined from blocks, "
                   "collected from live sheep, or taken from a nearby chest. Every start also "
                   "requires a physical oak log. No bed is supplied.",
        "variants": {
            f"wool_{wool}__tree_{tree}": {
                "crafting_table": 1,
                **({"white_wool": 3} if wool == "held" else {}),
            }
            for wool in ("held", "blocks", "sheep", "chest") for tree in ("near", "wide")
        },
        "scene": "four observable wool routes crossed with two physical tree layouts; sheep routes "
                 "combine animal combat with tree chopping before the final recipe",
    },
    "book_field_routes8": {
        "title": "书八路皮革与甘蔗田", "target_item": "book", "horizon": 3000,
        "tool": "iron_axe", "resource": "sugar_cane", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "leather",
        "mine_prompt": "harvest the nearby sugar cane, collect three sugar cane",
        "recipes": "1 leather + 3 paper -> 1 book; 4 rabbit_hide -> 1 leather; 3 sugar_cane -> "
                   "3 paper. Leather is held, converted from rabbit hide, collected from cows, or "
                   "taken from a nearby chest. Every start requires a live cane patch.",
        "variants": {
            f"leather_{leather}__field_{field}": {
                "crafting_table": 1,
                **({"leather": 1} if leather == "held" else
                   {"rabbit_hide": 4} if leather == "hide" else {}),
            }
            for leather in ("held", "hide", "cows", "chest") for field in ("near", "wide")
        },
        "scene": "four observable leather routes crossed with two live sugar-cane layouts; all "
                 "routes contain physical harvesting and cow routes additionally require combat",
    },
    "jukebox_tree_routes8": {
        "title": "唱片机八路钻石与伐木", "target_item": "jukebox", "horizon": 3800,
        "tool": "iron_axe", "resource": "oak_log", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "jukebox",
        "mine_prompt": "chop the nearby oak logs, collect two oak logs",
        "recipes": "8 planks + 1 diamond -> 1 jukebox. Every start requires two physical oak logs. "
                   "The diamond independently starts as a diamond, a diamond block, one exposed "
                   "diamond ore, or one exposed diamond block.",
        "variants": {
            f"diamond_{diamond}__tree_{tree}": {
                "crafting_table": 1, "iron_pickaxe": 1,
                **({"diamond": 1} if diamond == "gem" else
                   {"diamond_block": 1} if diamond == "block" else {}),
            }
            for diamond in ("gem", "block", "ore", "world") for tree in ("near", "wide")
        },
        "scene": "four observable diamond-progress states crossed with compact or separated oak "
                 "logs; every route includes physical wood collection",
    },
    "dispenser_combat16": {
        "title": "发射器十六路战斗长流程", "target_item": "dispenser", "horizon": 5600,
        "tool": "iron_sword", "resource": "string", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect three string",
        "recipes": "3 sticks + 3 string -> 1 bow; 7 cobblestone + 1 bow + 1 redstone -> 1 "
                   "dispenser. Bow/string, cobblestone, and redstone each have mutually exclusive "
                   "held or physical routes. Non-bow routes also require one nearby oak log.",
        "variants": {
            f"bow_{bow}__stone_{stone}__red_{red}": {
                "crafting_table": 1, "iron_pickaxe": 1, "iron_axe": 1,
                **({"bow": 1} if bow == "ready" else
                   {"string": 3} if bow == "string" else {}),
                **({"cobblestone": 7} if stone == "held" else {}),
                **({"redstone": 1} if red == "held" else {}),
            }
            for bow in ("ready", "string", "cobweb", "spiders")
            for stone in ("held", "world") for red in ("held", "world")
        },
        "scene": "four bow-progress routes crossed with held versus physical cobblestone and "
                 "redstone. The longest routes require spider combat, tree chopping, stone mining, "
                 "redstone collection, and two 3x3 recipes",
    },
    "sticky_piston_physical8": {
        "title": "粘性活塞八路物理依赖", "target_item": "sticky_piston", "horizon": 5600,
        "tool": "iron_pickaxe", "resource": "slime_block", "resource_count": 1,
        "crafting_grid": 3, "chest_item": "sticky_piston",
        "mine_prompt": "break the nearby slime block, collect the slime block",
        "recipes": "3 planks + 4 cobblestone + 1 iron_ingot + 1 redstone -> 1 piston; 1 piston + "
                   "1 slime_ball -> 1 sticky_piston; 1 slime_block -> 9 slime_ball. Every start "
                   "requires a physical slime block. Iron, redstone, and wood each vary independently.",
        "variants": {
            f"wood_{wood}__iron_{iron}__red_{red}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "cobblestone": 4,
                "iron_axe": 1,
                **({"iron_ingot": 1} if iron == "ready" else {}),
                **({"redstone": 1} if red == "ready" else {}),
            }
            for wood in ("log", "planks") for iron in ("ready", "ore")
            for red in ("ready", "ore")
        },
        "scene": "three independent physical/source choices from the piston task plus a common "
                 "slime-block acquisition and an additional final conversion",
    },
    "lead_combat8": {
        "title": "拴绳八路蛛丝与黏液", "target_item": "lead", "horizon": 4200,
        "tool": "iron_sword", "resource": "string", "resource_count": 4,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect four string",
        "recipes": "4 string + 1 slime_ball -> 2 leads; 1 slime_block -> 9 slime_ball. String is "
                   "held, taken from a chest, cut from cobwebs, or collected from spiders; slime "
                   "is held or obtained from a physical slime block.",
        "variants": {
            f"string_{string}__slime_{slime}": {
                "crafting_table": 1,
                **({"string": 4} if string == "held" else {}),
                **({"slime_ball": 1} if slime == "held" else {}),
            }
            for string in ("held", "chest", "cobweb", "spiders") for slime in ("held", "block")
        },
        "scene": "four mutually exclusive string routes crossed with held versus physical slime; "
                 "the hardest routes combine hostile combat or cobweb cutting with block collection",
    },
    "map_field_routes16": {
        "title": "地图十六路罗盘与造纸", "target_item": "map", "horizon": 5600,
        "tool": "iron_pickaxe", "resource": "sugar_cane", "resource_count": 8,
        "crafting_grid": 3, "chest_item": "redstone",
        "mine_prompt": "harvest the nearby sugar cane, collect eight sugar cane",
        "recipes": "4 iron_ingot + 1 redstone -> 1 compass; 8 paper + 1 compass -> 1 map; "
                   "3 sugar_cane -> 3 paper. Four iron forms and four redstone forms are crossed, "
                   "and every route additionally requires a live sugar-cane field.",
        "variants": {
            f"iron_{iron}__red_{red}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "iron_axe": 1,
                **({"iron_ingot": 4} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 4} if iron == "ore" else {}),
                **({"redstone": 1} if red == "dust" else
                   {"redstone_block": 1} if red == "block" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for red in ("dust", "block", "chest", "world")
        },
        "scene": "the sixteen compass source combinations followed by a common physical cane-field "
                 "bottleneck and a second 3x3 recipe",
    },
    "bow_tree_combat8": {
        "title": "弓八路蛛丝与伐木", "target_item": "bow", "horizon": 3600,
        "tool": "iron_sword", "resource": "string", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect three string",
        "recipes": "3 sticks + 3 string -> 1 bow. String is held, in a nearby chest, in "
                   "cobwebs, or dropped by nearby spiders. Every start also requires one physical "
                   "oak log; one log supplies enough planks for three sticks.",
        "variants": {
            f"string_{string}__tree_{tree}": {
                "crafting_table": 1, "iron_axe": 1,
                **({"string": 3} if string == "held" else {}),
            }
            for string in ("held", "chest", "cobweb", "spiders")
            for tree in ("near", "wide")
        },
        "scene": "four observable string sources crossed with two physical tree layouts; the "
                 "hardest starts combine hostile combat or cobweb cutting with tree collection",
    },
    "fishing_rod_tree_combat8": {
        "title": "钓鱼竿八路蛛丝与伐木", "target_item": "fishing_rod", "horizon": 3600,
        "tool": "iron_sword", "resource": "string", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect two string",
        "recipes": "3 sticks + 2 string -> 1 fishing_rod. String is held, in a nearby chest, "
                   "in cobwebs, or dropped by nearby spiders. Every start also requires one "
                   "physical oak log.",
        "variants": {
            f"string_{string}__tree_{tree}": {
                "crafting_table": 1, "iron_axe": 1,
                **({"string": 2} if string == "held" else {}),
            }
            for string in ("held", "chest", "cobweb", "spiders")
            for tree in ("near", "wide")
        },
        "scene": "four observable string sources crossed with compact versus separated physical "
                 "oak; all routes require tree collection and the hardest also require combat",
    },
    "note_block_tree8": {
        "title": "音符盒八路红石与伐木", "target_item": "note_block", "horizon": 3800,
        "tool": "iron_pickaxe", "resource": "oak_log", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "redstone",
        "mine_prompt": "chop the nearby oak logs, collect two oak logs",
        "recipes": "8 planks + 1 redstone -> 1 note_block. Every start requires two physical "
                   "oak logs. Redstone independently starts as dust, a block, in a nearby chest, "
                   "or as an exposed block in the world.",
        "variants": {
            f"red_{red}__tree_{tree}": {
                "crafting_table": 1, "iron_axe": 1,
                **({"redstone": 1} if red == "dust" else
                   {"redstone_block": 1} if red == "block" else {}),
            }
            for red in ("dust", "block", "chest", "world")
            for tree in ("near", "wide")
        },
        "scene": "four observable redstone-progress states crossed with compact or separated "
                 "physical oak logs; no final item is supplied",
    },
    "smithing_table_tree8": {
        "title": "锻造台八路铁源与伐木", "target_item": "smithing_table", "horizon": 4000,
        "tool": "iron_pickaxe", "resource": "oak_log", "resource_count": 1,
        "crafting_grid": 3, "chest_item": "iron_ingot",
        "mine_prompt": "chop the nearby oak log, collect one oak log",
        "recipes": "4 planks + 2 iron_ingot -> 1 smithing_table. Every start requires one "
                   "physical oak log. Iron starts as two ingots, one iron block, two ore with "
                   "fuel, or one exposed iron block.",
        "variants": {
            f"iron_{iron}__tree_{tree}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "iron_axe": 1,
                **({"iron_ingot": 2} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 2} if iron == "ore" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for tree in ("near", "wide")
        },
        "scene": "four iron-progress states crossed with two physical tree layouts; the ore and "
                 "world routes add smelting or block collection before the final recipe",
    },
    "tripwire_hook_tree8": {
        "title": "绊线钩八路铁源与伐木", "target_item": "tripwire_hook", "horizon": 3800,
        "tool": "iron_pickaxe", "resource": "oak_log", "resource_count": 1,
        "crafting_grid": 3, "chest_item": "iron_ingot",
        "mine_prompt": "chop the nearby oak log, collect one oak log",
        "recipes": "1 iron_ingot + 1 stick + 1 plank -> 2 tripwire_hook. Every start requires "
                   "one physical oak log. Iron starts as an ingot, an iron block, one ore with "
                   "fuel, or one exposed iron block.",
        "variants": {
            f"iron_{iron}__tree_{tree}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "iron_axe": 1,
                **({"iron_ingot": 1} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 1} if iron == "ore" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for tree in ("near", "wide")
        },
        "scene": "four observable iron-progress states crossed with compact or separated physical "
                 "oak; the recipe requires preserving planks while also making a stick",
    },
    "stonecutter_physical8": {
        "title": "切石机八路铁源与采石", "target_item": "stonecutter", "horizon": 4200,
        "tool": "iron_pickaxe", "resource": "cobblestone", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "iron_ingot",
        "mine_prompt": "mine the nearby stone blocks, collect three cobblestone",
        "recipes": "1 iron_ingot + 3 stone -> 1 stonecutter. Every start requires mining three "
                   "stone blocks and smelting the resulting cobblestone. Iron independently starts "
                   "as an ingot, a block, one ore with fuel, or one exposed iron block.",
        "variants": {
            f"iron_{iron}__stone_{stone}": {
                "crafting_table": 1, "furnace": 1, "coal": 2,
                **({"iron_ingot": 1} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 1} if iron == "ore" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for stone in ("near", "wide")
        },
        "scene": "four iron-progress states crossed with compact versus separated stone blocks; "
                 "every route includes physical mining and a smelting dependency",
    },
    "grindstone_physical8": {
        "title": "砂轮八路木材与采石", "target_item": "grindstone", "horizon": 4400,
        "tool": "iron_pickaxe", "resource": "cobblestone", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "stone",
        "mine_prompt": "mine the nearby stone blocks, collect three cobblestone",
        "recipes": "2 sticks + 1 stone_slab + 2 planks -> 1 grindstone; 3 stone -> 6 stone_slab. "
                   "Wood starts as planks, a log, or a physical tree; stone is held or obtained by "
                   "mining three blocks and smelting the cobblestone.",
        "variants": {
            f"wood_{wood}__stone_{stone}": {
                "crafting_table": 1, "furnace": 1, "coal": 1, "iron_axe": 1,
                **({"oak_planks": 4} if wood == "planks" else
                   {"oak_log": 1} if wood == "log" else {}),
                **({"stone": 3} if stone == "held" else {}),
            }
            for wood in ("planks", "log", "tree_near", "tree_wide")
            for stone in ("held", "world")
        },
        "scene": "four wood-progress states crossed with held versus physically mined stone; "
                 "the physical routes combine logging, mining, smelting, and two recipes",
    },
    "cartography_table_field8": {
        "title": "制图台八路造纸与伐木", "target_item": "cartography_table", "horizon": 3800,
        "tool": "iron_axe", "resource": "sugar_cane", "resource_count": 3,
        "crafting_grid": 3, "chest_item": "paper",
        "mine_prompt": "harvest the nearby sugar cane, collect three sugar cane",
        "recipes": "2 paper + 4 planks -> 1 cartography_table; 3 sugar_cane -> 3 paper. Paper "
                   "starts ready, as held cane, or in a physical cane patch. Every start also "
                   "requires one physical oak log.",
        "variants": {
            f"paper_{paper}__tree_{tree}": {
                "crafting_table": 1,
                **({"paper": 2} if paper == "ready" else
                   {"sugar_cane": 3} if paper == "cane" else {}),
            }
            for paper in ("ready", "cane", "field_near", "field_wide")
            for tree in ("near", "wide")
        },
        "scene": "four paper-progress states crossed with compact or separated physical oak; "
                 "field routes require harvesting before the shared logging and final recipe",
    },
    "loom_combat8": {
        "title": "织布机八路蛛丝与伐木", "target_item": "loom", "horizon": 3400,
        "tool": "iron_sword", "resource": "string", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect two string",
        "recipes": "2 string + 2 planks -> 1 loom. String is held, in a nearby chest, cut "
                   "from cobwebs, or dropped by nearby spiders. Every start additionally "
                   "requires one physical oak log, with an iron axe supplied in inventory.",
        "variants": {
            f"string_{string}__tree_{tree}": {
                "crafting_table": 1, "iron_axe": 1,
                **({"string": 2} if string == "held" else {}),
            }
            for string in ("held", "chest", "cobweb", "spiders")
            for tree in ("near", "wide")
        },
        "scene": "four observable string sources crossed with compact versus separated physical "
                 "oak; the hardest starts combine combat or cobweb cutting with logging",
    },
    "white_banner_combat8": {
        "title": "白旗八路羊毛与伐木", "target_item": "white_banner", "horizon": 3800,
        "tool": "iron_axe", "resource": "white_wool", "resource_count": 6,
        "crafting_grid": 3, "chest_item": "white_wool",
        "mine_prompt": "kill the nearby sheep, collect six white wool",
        "recipes": "6 white_wool + 1 stick -> 1 white_banner. Wool is held, mined from "
                   "blocks, collected from nearby sheep, or taken from a chest. Every start "
                   "also requires one physical oak log for the stick.",
        "variants": {
            f"wool_{wool}__tree_{tree}": {
                "crafting_table": 1,
                **({"white_wool": 6} if wool == "held" else {}),
            }
            for wool in ("held", "blocks", "sheep", "chest")
            for tree in ("near", "wide")
        },
        "scene": "four observable six-wool routes crossed with compact versus separated physical "
                 "oak; sheep starts require extended combat before logging and final crafting",
    },
    "cauldron_iron_table8": {
        "title": "炼药锅八路铁源与工作台", "target_item": "cauldron", "horizon": 4400,
        "tool": "iron_pickaxe", "resource": "iron_ingot", "resource_count": 7,
        "crafting_grid": 3, "chest_item": "crafting_table",
        "mine_prompt": "break the exposed iron block, collect the iron block",
        "recipes": "7 iron_ingot -> 1 cauldron. Iron starts as seven ingots, one iron block, "
                   "seven ore with furnace fuel, or one exposed iron block. Independently, the "
                   "crafting table is held or must be recovered from the nearby chest.",
        "variants": {
            f"iron_{iron}__table_{table}": {
                "furnace": 1, "coal": 1,
                **({"crafting_table": 1} if table == "held" else {}),
                **({"iron_ingot": 7} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 7} if iron == "ore" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for table in ("held", "chest")
        },
        "scene": "four observable iron-progress states crossed with a held versus chest-supplied "
                 "crafting table; ore routes add seven real furnace operations",
    },
    "crossbow_combat16": {
        "title": "弩十六路战斗依赖", "target_item": "crossbow", "horizon": 5600,
        "tool": "iron_sword", "resource": "string", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "string",
        "mine_prompt": "kill the nearby spiders, collect two string",
        "recipes": "3 sticks + 2 string + 1 iron_ingot + 1 tripwire_hook -> 1 crossbow; "
                   "1 iron_ingot + 1 stick + 1 plank -> 1 tripwire_hook. String has four "
                   "observable sources, iron is held or smelted from two ore, and every start "
                   "requires one physical oak log.",
        "variants": {
            f"string_{string}__iron_{iron}__tree_{tree}": {
                "crafting_table": 1, "furnace": 1, "coal": 1,
                "iron_pickaxe": 1, "iron_axe": 1,
                **({"string": 2} if string == "held" else {}),
                **({"iron_ingot": 2} if iron == "held" else {"iron_ore": 2}),
            }
            for string in ("held", "chest", "cobweb", "spiders")
            for iron in ("held", "ore") for tree in ("near", "wide")
        },
        "scene": "four string routes crossed with held versus smelted iron and two physical tree "
                 "layouts; the longest routes combine combat, logging, smelting, and two recipes",
    },
    "detector_rail_physical16": {
        "title": "探测铁轨十六路物理依赖", "target_item": "detector_rail", "horizon": 6200,
        "tool": "iron_pickaxe", "resource": "cobblestone", "resource_count": 2,
        "crafting_grid": 3, "chest_item": "redstone",
        "mine_prompt": "mine the nearby stone blocks, collect two cobblestone",
        "recipes": "6 iron_ingot + 1 redstone + 1 stone_pressure_plate -> 6 detector_rail; "
                   "2 stone -> 1 stone_pressure_plate. Four iron forms and four redstone forms "
                   "are crossed. Every start also requires mining two stone and smelting the "
                   "cobblestone back into stone.",
        "variants": {
            f"iron_{iron}__red_{red}": {
                "crafting_table": 1, "furnace": 1, "coal": 2,
                **({"iron_ingot": 6} if iron == "ingot" else
                   {"iron_block": 1} if iron == "block" else
                   {"iron_ore": 6} if iron == "ore" else {}),
                **({"redstone": 1} if red == "dust" else
                   {"redstone_block": 1} if red == "block" else {}),
            }
            for iron in ("ingot", "block", "ore", "world")
            for red in ("dust", "block", "chest", "world")
        },
        "scene": "sixteen iron/redstone progress combinations followed by a shared physical "
                 "stone, smelting, pressure-plate, and detector-rail chain",
    },
    "enchanting_table_physical16": {
        "title": "附魔台十六路钻石书本与黑曜石", "target_item": "enchanting_table", "horizon": 6200,
        "tool": "diamond_pickaxe", "resource": "obsidian", "resource_count": 4,
        "crafting_grid": 3, "chest_item": "book",
        "mine_prompt": "mine the nearby obsidian blocks, collect four obsidian",
        "recipes": "1 book + 2 diamond + 4 obsidian -> 1 enchanting_table. Diamonds start as "
                   "two gems, a diamond block, two exposed ores, or one exposed diamond block. "
                   "The book is held or crafted from held leather and paper. Obsidian is held or "
                   "must be mined from four physical blocks with the supplied diamond pickaxe.",
        "variants": {
            f"diamond_{diamond}__book_{book}__obsidian_{obsidian}": {
                "crafting_table": 1,
                **({"diamond": 2} if diamond == "gem" else
                   {"diamond_block": 1} if diamond == "block" else {}),
                **({"book": 1} if book == "ready" else {"leather": 1, "paper": 3}),
                **({"obsidian": 4} if obsidian == "held" else {}),
            }
            for diamond in ("gem", "block", "ore", "world")
            for book in ("ready", "parts") for obsidian in ("held", "world")
        },
        "scene": "four diamond states crossed with ready versus craftable book and held versus "
                 "physical obsidian; the hardest routes require two mining skills and two recipes",
    },
}


def mixed_case(task: str, seed: int, variant: str) -> dict:
    cfg = TASKS[task]
    target = cfg.get("target_item", task)
    tool = cfg.get("variant_tools", {}).get(variant, cfg["tool"])
    inventory = {tool: 1, **cfg["variants"][variant]}
    slots = {0: {"type": tool, "quantity": 1}, **{
        35 - i: {"type": item, "quantity": count} for i, (item, count) in enumerate(cfg["variants"][variant].items())}}
    commands = ["/difficulty peaceful", "/gamerule doMobSpawning false", "/weather clear",
                "/kill @e[type=!player]",
                "/execute at @p align xyz run fill ~-8 ~-1 ~-8 ~8 ~-1 ~8 minecraft:grass_block",
                "/execute at @p align xyz run fill ~-8 ~ ~-8 ~8 ~4 ~8 minecraft:air",
                "/execute at @p align xyz run tp @p ~0.5 ~ ~0.5 0 25", "/spawnpoint"]
    if task == "lantern":
        block = "iron_block" if variant.startswith("block") else "iron_ore"
        commands.append(f"/fill ~-1 ~ ~2 ~1 ~2 ~2 minecraft:{block}")
    elif task == "redstone_torch":
        if variant.startswith("chest"):
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:redstone",Count:1b}]}')
        else:
            commands.append("/fill ~-1 ~ ~2 ~1 ~2 ~2 minecraft:redstone_block")
    elif task == "hopper":
        if variant.startswith("block"):
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if variant.endswith("wood"):
            commands.extend(["/fill ~2 ~ ~3 ~2 ~2 ~3 minecraft:oak_log[axis=y]",
                             "/fill ~1 ~3 ~3 ~3 ~3 ~4 minecraft:oak_leaves[persistent=true]"])
    elif task == "cookie_routing":
        if variant == "farm_near":
            commands.extend(["/fill ~-1 ~-1 ~2 ~1 ~-1 ~4 minecraft:farmland[moisture=7]",
                             "/setblock ~2 ~-1 ~3 minecraft:water",
                             "/fill ~-1 ~ ~2 ~1 ~ ~4 minecraft:wheat[age=7]"])
        elif variant == "farm_wide":
            commands.extend(["/fill ~-2 ~-1 ~2 ~2 ~-1 ~4 minecraft:farmland[moisture=7]",
                             "/setblock ~3 ~-1 ~3 minecraft:water",
                             "/fill ~-2 ~ ~2 ~2 ~ ~4 minecraft:wheat[age=7]"])
        elif variant == "hay_near":
            commands.append("/setblock ~ ~ ~2 minecraft:hay_block")
        else:
            commands.append("/fill ~-1 ~ ~2 ~1 ~ ~2 minecraft:hay_block")
    elif task == "red_carpet_routing":
        rng = random.Random(seed)
        if variant == "sheep_near":
            positions = [(x + rng.uniform(-0.15, 0.15), 2.5 + rng.uniform(-0.2, 0.2))
                         for x in (-1.2, 0.0, 1.2)]
            for x, z in positions:
                commands.append(f'/summon minecraft:sheep ~{x:.3f} ~ ~{z:.3f} {{Age:0,Color:0b}}')
        elif variant == "sheep_spread":
            positions = [(-2.5, 3.0), (2.5, 3.0), (-1.5, 5.0), (1.5, 5.0)]
            for x, z in positions:
                commands.append(f'/summon minecraft:sheep ~{x:.3f} ~ ~{z:.3f} {{Age:0,Color:0b}}')
        elif variant == "block_near":
            commands.append("/fill ~-1 ~ ~2 ~1 ~ ~2 minecraft:white_wool")
        else:
            commands.append("/fill ~-2 ~ ~2 ~2 ~ ~2 minecraft:white_wool")
    elif task == "white_bed_routes4":
        wool, _wood = variant.split("_")
        if wool == "blocks":
            commands.append("/fill ~-1 ~ ~2 ~1 ~2 ~2 minecraft:white_wool")
    elif task == "bread_routes4":
        source, table = variant.split("_")
        if source == "hay":
            commands.append("/setblock ~ ~ ~3 minecraft:hay_block")
        if table == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:crafting_table",Count:1b}]}')
    elif task == "pumpkin_pie_routes4":
        pumpkin, sugar = variant.split("_")
        if pumpkin == "worldpumpkin":
            commands.append("/setblock ~-1 ~ ~2 minecraft:pumpkin")
        if sugar == "cane":
            commands.extend(["/fill ~1 ~-1 ~2 ~3 ~-1 ~2 minecraft:sand",
                             "/fill ~1 ~-1 ~3 ~3 ~-1 ~3 minecraft:water",
                             "/fill ~1 ~ ~2 ~3 ~1 ~2 minecraft:sugar_cane[age=15]"])
    elif task == "lever_routes6":
        stone, _wood = variant.split("_")
        if stone == "worldstone":
            commands.append("/setblock ~ ~ ~2 minecraft:stone")
    elif task == "book_routes6":
        _leather, paper = variant.split("_")
        if paper == "field":
            commands.extend(["/fill ~-1 ~-1 ~3 ~1 ~-1 ~3 minecraft:sand",
                             "/fill ~-1 ~-1 ~4 ~1 ~-1 ~4 minecraft:water",
                             "/fill ~-1 ~ ~3 ~1 ~1 ~3 minecraft:sugar_cane[age=15]"])
    elif task == "powered_rail_routing":
        gold = "gold_block" if "goldblock" in variant else "gold_ore"
        redstone = "redstone_block" if "redblock" in variant else "redstone_ore"
        if gold == "gold_block":
            commands.append("/setblock ~ ~ ~2 minecraft:gold_block")
        else:
            commands.append("/fill ~-1 ~ ~2 ~1 ~1 ~2 minecraft:gold_ore")
        commands.append(f"/setblock ~ ~ ~4 minecraft:{redstone}")
        if variant.endswith("_log"):
            commands.extend(["/fill ~0 ~ ~6 ~0 ~2 ~6 minecraft:oak_log[axis=y]",
                             "/fill ~-1 ~3 ~5 ~1 ~3 ~7 minecraft:oak_leaves[persistent=true]"])
        else:
            commands.append("/fill ~-1 ~ ~6 ~1 ~ ~6 minecraft:oak_planks")
    elif task == "piston_routing":
        wood, iron, redstone = variant.split("_")
        sources = []
        if iron == "ironore":
            sources.append(("single", "iron_ore"))
        if redstone == "redore":
            sources.append(("single", "redstone_ore"))
        sources.append(("single" if wood == "log" else "triple",
                        "oak_log" if wood == "log" else "oak_planks"))
        for index, (shape, block) in enumerate(sources):
            z = 2 + 2 * index
            if shape == "single":
                commands.append(f"/setblock ~ ~ ~{z} minecraft:{block}")
            else:
                commands.append(f"/fill ~-1 ~ ~{z} ~1 ~ ~{z} minecraft:{block}")
    elif task == "painting_palette":
        commands.append(f"/setblock ~ ~ ~2 minecraft:{variant}_wool")
    elif task in {"compass_routes16", "clock_routes16"}:
        material = "iron" if task == "compass_routes16" else "gold"
        source, red = (part.removeprefix(prefix) for part, prefix in
                       zip(variant.split("__"), (f"{material}_", "red_")))
        z = 2
        if source == "world":
            commands.append(f"/setblock ~ ~ ~{z} minecraft:{material}_block")
            z += 2
        if red == "chest":
            commands.append('/setblock ~ ~ ~' + str(z) +
                            ' minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:redstone",Count:1b}]}')
        elif red == "world":
            commands.append(f"/setblock ~ ~ ~{z} minecraft:redstone_block")
    elif task == "bookshelf_combat12":
        leather, paper, wood = variant.split("_")
        if leather == "cows":
            for x, z in ((-1.5, 2.5), (0.0, 3.0), (1.5, 2.5), (-0.8, 4.0), (0.8, 4.0)):
                commands.append(f'/summon minecraft:cow ~{x:.1f} ~ ~{z:.1f} {{Age:0}}')
        if paper == "field":
            commands.extend([
                "/fill ~-4 ~-1 ~4 ~-2 ~-1 ~6 minecraft:sand",
                "/fill ~-1 ~-1 ~4 ~-1 ~-1 ~6 minecraft:water",
                "/fill ~-4 ~ ~4 ~-2 ~2 ~6 minecraft:sugar_cane[age=15]",
            ])
        if wood == "tree":
            commands.extend([
                "/fill ~3 ~ ~5 ~3 ~2 ~5 minecraft:oak_log[axis=y]",
                "/fill ~2 ~3 ~4 ~4 ~4 ~6 minecraft:oak_leaves[persistent=true]",
            ])
    elif task == "item_frame_combat12":
        leather, wood = variant.split("_")
        if leather == "cows":
            for x, z in ((-1.3, 2.5), (0.0, 3.0), (1.3, 2.5)):
                commands.append(f'/summon minecraft:cow ~{x:.1f} ~ ~{z:.1f} {{Age:0}}')
        if wood == "tree":
            commands.extend([
                "/fill ~3 ~ ~5 ~3 ~2 ~5 minecraft:oak_log[axis=y]",
                "/fill ~2 ~3 ~4 ~4 ~4 ~6 minecraft:oak_leaves[persistent=true]",
            ])
    elif task == "shield_tree_routes8":
        iron = variant.split("__")[0].removeprefix("iron_")
        tree = variant.split("__")[1].removeprefix("tree_")
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if tree == "near":
            commands.append("/fill ~2 ~ ~3 ~2 ~1 ~3 minecraft:oak_log[axis=y]")
        else:
            commands.extend(["/setblock ~-3 ~ ~4 minecraft:oak_log",
                             "/setblock ~3 ~ ~5 minecraft:oak_log"])
    elif task == "white_bed_combat8":
        wool = variant.split("__")[0].removeprefix("wool_")
        tree = variant.split("__")[1].removeprefix("tree_")
        if wool == "blocks":
            commands.append("/fill ~-1 ~ ~2 ~1 ~ ~2 minecraft:white_wool")
        elif wool == "sheep":
            for x, z in ((-1.5, 2.5), (0.0, 3.0), (1.5, 2.5), (0.0, 4.2)):
                commands.append(f'/summon minecraft:sheep ~{x:.1f} ~ ~{z:.1f} {{Age:0,Color:0b}}')
        elif wool == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:white_wool",Count:3b}]}')
        if tree == "near":
            commands.append("/setblock ~2 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-3 ~ ~5 minecraft:oak_log")
    elif task == "book_field_routes8":
        leather = variant.split("__")[0].removeprefix("leather_")
        field = variant.split("__")[1].removeprefix("field_")
        if leather == "cows":
            for x, z in ((-1.3, 2.5), (0.0, 3.0), (1.3, 2.5)):
                commands.append(f'/summon minecraft:cow ~{x:.1f} ~ ~{z:.1f} {{Age:0}}')
        elif leather == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:leather",Count:1b}]}')
        x0, x1, z = ((-1, 1, 4) if field == "near" else (-3, -1, 6))
        commands.extend([f"/fill ~{x0} ~-1 ~{z} ~{x1} ~-1 ~{z} minecraft:sand",
                         f"/fill ~{x0} ~-1 ~{z + 1} ~{x1} ~-1 ~{z + 1} minecraft:water",
                         f"/fill ~{x0} ~ ~{z} ~{x1} ~1 ~{z} minecraft:sugar_cane[age=15]"])
    elif task == "jukebox_tree_routes8":
        diamond = variant.split("__")[0].removeprefix("diamond_")
        tree = variant.split("__")[1].removeprefix("tree_")
        if diamond in {"ore", "world"}:
            block = "diamond_ore" if diamond == "ore" else "diamond_block"
            commands.append(f"/setblock ~ ~ ~2 minecraft:{block}")
        if tree == "near":
            commands.append("/fill ~2 ~ ~3 ~2 ~1 ~3 minecraft:oak_log[axis=y]")
        else:
            commands.extend(["/setblock ~-3 ~ ~4 minecraft:oak_log",
                             "/setblock ~3 ~ ~5 minecraft:oak_log"])
    elif task == "dispenser_combat16":
        bow, stone, red = (part.split("_", 1)[1] for part in variant.split("__"))
        if bow == "cobweb":
            commands.append("/fill ~-1 ~ ~2 ~1 ~ ~2 minecraft:cobweb")
        elif bow == "spiders":
            commands.extend(["/difficulty normal", "/effect give @p resistance 100000 4 true"])
            for x, z in ((-2, 3), (0, 3), (2, 3), (-2, 5), (0, 5), (2, 5), (0, 7), (2, 7)):
                commands.append(f'/summon minecraft:spider ~{x} ~ ~{z} {{Health:4.0f}}')
        if bow != "ready":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        if stone == "world":
            commands.append("/fill ~-3 ~ ~7 ~3 ~ ~7 minecraft:stone")
        if red == "world":
            commands.append("/setblock ~ ~ ~5 minecraft:redstone_block")
    elif task == "sticky_piston_physical8":
        wood, iron, red = (part.split("_", 1)[1] for part in variant.split("__"))
        sources = []
        if iron == "ore":
            sources.append("iron_ore")
        if red == "ore":
            sources.append("redstone_ore")
        sources.append("oak_log" if wood == "log" else "oak_planks")
        sources.append("slime_block")
        for index, block in enumerate(sources):
            z = 2 + 2 * index
            if block == "oak_planks":
                commands.append(f"/fill ~-1 ~ ~{z} ~1 ~ ~{z} minecraft:oak_planks")
            else:
                commands.append(f"/setblock ~ ~ ~{z} minecraft:{block}")
    elif task == "lead_combat8":
        string, slime = (part.split("_", 1)[1] for part in variant.split("__"))
        if string == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:string",Count:4b}]}')
        elif string == "cobweb":
            commands.append("/fill ~-1 ~ ~2 ~2 ~ ~2 minecraft:cobweb")
        elif string == "spiders":
            commands.extend(["/difficulty normal", "/effect give @p resistance 100000 4 true"])
            for x, z in ((-2, 3), (0, 3), (2, 3), (-2, 5), (0, 5), (2, 5), (0, 7), (2, 7), (-2, 7)):
                commands.append(f'/summon minecraft:spider ~{x} ~ ~{z} {{Health:4.0f}}')
        if slime == "block":
            commands.append("/setblock ~3 ~ ~4 minecraft:slime_block")
    elif task == "map_field_routes16":
        iron, red = (part.split("_", 1)[1] for part in variant.split("__"))
        z = 2
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
            z = 4
        if red == "chest":
            commands.append('/setblock ~ ~ ~' + str(z) +
                            ' minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:redstone",Count:1b}]}')
        elif red == "world":
            commands.append(f"/setblock ~ ~ ~{z} minecraft:redstone_block")
        commands.extend(["/fill ~-4 ~-1 ~5 ~-1 ~-1 ~5 minecraft:sand",
                         "/fill ~-4 ~-1 ~6 ~-1 ~-1 ~6 minecraft:water",
                         "/fill ~-4 ~ ~5 ~-1 ~1 ~5 minecraft:sugar_cane[age=15]"])
    elif task in {"bow_tree_combat8", "fishing_rod_tree_combat8", "loom_combat8",
                  "crossbow_combat16"}:
        parts = {part.split("_", 1)[0]: part.split("_", 1)[1]
                 for part in variant.split("__")}
        string, tree = parts["string"], parts["tree"]
        if string == "chest":
            count = 3 if task == "bow_tree_combat8" else 2
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            f'{{Slot:0b,id:"minecraft:string",Count:{count}b}}]}}')
        elif string == "cobweb":
            commands.append("/fill ~-1 ~ ~2 ~1 ~ ~2 minecraft:cobweb")
        elif string == "spiders":
            commands.extend(["/difficulty normal", "/effect give @p resistance 100000 4 true"])
            for x, z in ((-2, 3), (0, 3), (2, 3), (-2, 5), (0, 5), (2, 5), (0, 7), (2, 7)):
                commands.append(f'/summon minecraft:spider ~{x} ~ ~{z} {{Health:4.0f}}')
        if tree == "near":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
    elif task == "white_banner_combat8":
        wool, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if wool == "blocks":
            commands.append("/fill ~-2 ~ ~2 ~2 ~1 ~2 minecraft:white_wool")
        elif wool == "sheep":
            for x, z in ((-2, 3), (0, 3), (2, 3), (-2, 5), (0, 5), (2, 5), (0, 7), (2, 7)):
                commands.append(f'/summon minecraft:sheep ~{x} ~ ~{z} {{Age:0,Color:0b}}')
        elif wool == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:white_wool",Count:6b}]}')
        if tree == "near":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
    elif task == "cauldron_iron_table8":
        iron, table = (part.split("_", 1)[1] for part in variant.split("__"))
        if table == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:crafting_table",Count:1b}]}')
        if iron == "world":
            commands.append("/setblock ~ ~ ~4 minecraft:iron_block")
    elif task == "note_block_tree8":
        red, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if red == "chest":
            commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:['
                            '{Slot:0b,id:"minecraft:redstone",Count:1b}]}')
        elif red == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:redstone_block")
        if tree == "near":
            commands.append("/fill ~3 ~ ~4 ~3 ~1 ~4 minecraft:oak_log[axis=y]")
        else:
            commands.extend(["/setblock ~-4 ~ ~5 minecraft:oak_log",
                             "/setblock ~4 ~ ~6 minecraft:oak_log"])
    elif task == "smithing_table_tree8":
        iron, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if tree == "near":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
    elif task == "tripwire_hook_tree8":
        iron, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if tree == "near":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
    elif task == "stonecutter_physical8":
        iron, stone = (part.split("_", 1)[1] for part in variant.split("__"))
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if stone == "near":
            commands.append("/fill ~-1 ~ ~4 ~1 ~ ~4 minecraft:stone")
        else:
            commands.extend(["/setblock ~-3 ~ ~5 minecraft:stone",
                             "/setblock ~0 ~ ~6 minecraft:stone",
                             "/setblock ~3 ~ ~5 minecraft:stone"])
    elif task == "grindstone_physical8":
        wood, stone = (part.split("_", 1)[1] for part in variant.split("__"))
        if wood == "tree_near":
            commands.append("/setblock ~3 ~ ~5 minecraft:oak_log")
        elif wood == "tree_wide":
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
        if stone == "world":
            commands.append("/fill ~-1 ~ ~3 ~1 ~ ~3 minecraft:stone")
    elif task == "cartography_table_field8":
        paper, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if paper.startswith("field"):
            x0, x1, z = ((-1, 1, 3) if paper == "field_near" else (-4, -2, 5))
            commands.extend([f"/fill ~{x0} ~-1 ~{z} ~{x1} ~-1 ~{z} minecraft:sand",
                             f"/fill ~{x0} ~-1 ~{z + 1} ~{x1} ~-1 ~{z + 1} minecraft:water",
                             f"/fill ~{x0} ~ ~{z} ~{x1} ~1 ~{z} minecraft:sugar_cane[age=15]"])
        if tree == "near":
            commands.append("/setblock ~3 ~ ~6 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~7 minecraft:oak_log")
    elif task == "detector_rail_physical16":
        iron, red = (part.split("_", 1)[1] for part in variant.split("__"))
        z = 2
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
            z = 4
        if red == "chest":
            commands.append('/setblock ~ ~ ~' + str(z) +
                            ' minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:redstone",Count:1b}]}')
        elif red == "world":
            commands.append(f"/setblock ~ ~ ~{z} minecraft:redstone_block")
        commands.append("/fill ~-1 ~ ~7 ~1 ~ ~7 minecraft:stone")
    elif task == "enchanting_table_physical16":
        diamond, _book, obsidian = (part.split("_", 1)[1] for part in variant.split("__"))
        if diamond == "ore":
            commands.append("/fill ~-1 ~ ~2 ~0 ~ ~2 minecraft:diamond_ore")
        elif diamond == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:diamond_block")
        if obsidian == "world":
            commands.append("/fill ~-2 ~ ~6 ~1 ~ ~6 minecraft:obsidian")
    elif task in {"torch_routes8", "campfire_routes8"} and variant.startswith(("ore_", "block_")):
        block = "coal_ore" if variant.startswith("ore_") else "coal_block"
        commands.append(f"/setblock ~ ~ ~2 minecraft:{block}")
    elif variant == "chest":
        count = 4 if task == "torch" else 1
        commands.append('/setblock ~ ~ ~2 minecraft:chest[facing=north]{Items:[{Slot:0b,id:"minecraft:'
                        + cfg["chest_item"] + '",Count:' + str(count) + 'b}]}')
    elif variant == "sheep":
        rng = random.Random(seed)
        if task in {"white_bed", "red_carpet"}:
            positions = [(x + rng.uniform(-0.15, 0.15), 2.5 + rng.uniform(-0.2, 0.2))
                         for x in (-1.2, 0.0, 1.2)]
        else:
            positions = [(rng.uniform(-0.6, 0.6), rng.uniform(2.0, 3.0))]
        for x, z in positions:
            commands.append(f'/summon minecraft:sheep ~{x:.3f} ~ ~{z:.3f} {{Age:0,Color:0b}}')
    elif task == "bucket" and variant == "vein":
        commands.append("/fill ~-1 ~ ~2 ~1 ~2 ~2 minecraft:iron_ore")
    elif task == "cookie" and variant == "hay":
        commands.append("/setblock ~ ~ ~2 minecraft:hay_block")
    elif task == "iron_nugget" and variant in {"ore", "block"}:
        block = "iron_ore" if variant == "ore" else "iron_block"
        commands.append(f"/setblock ~ ~ ~2 minecraft:{block}")
    elif task == "pumpkin_pie" and variant == "pumpkin":
        commands.append("/setblock ~ ~ ~2 minecraft:pumpkin")
    elif task == "pumpkin_pie" and variant == "cane":
        commands.extend(["/fill ~-1 ~-1 ~3 ~1 ~-1 ~3 minecraft:water",
                         "/fill ~-1 ~ ~2 ~1 ~2 ~2 minecraft:sugar_cane[age=15]"])
    elif variant in {"block", "ore", "stone"} and task != "bucket":
        block = {"block": "white_wool", "ore": "coal_ore", "stone": "stone"}[variant]
        commands.append(f"/setblock ~ ~ ~2 minecraft:{block}")
        if task in {"white_bed", "red_carpet"}:
            commands.extend(["/setblock ~-1 ~ ~2 minecraft:white_wool", "/setblock ~1 ~ ~2 minecraft:white_wool"])
    elif variant == "wood":
        commands.extend(["/fill ~ ~ ~2 ~ ~2 ~2 minecraft:oak_log[axis=y]",
                         "/fill ~-1 ~3 ~1 ~1 ~3 ~3 minecraft:oak_leaves[persistent=true]"])
    elif variant == "farm":
        commands.extend(["/fill ~-1 ~-1 ~2 ~1 ~-1 ~4 minecraft:farmland[moisture=7]",
                         "/setblock ~2 ~-1 ~3 minecraft:water",
                         "/fill ~-1 ~ ~2 ~1 ~ ~4 minecraft:wheat[age=7]"])
    if task in {"bread_routes4", "pumpkin_pie_routes4", "lever_routes6", "book_routes6", "powered_rail_routing",
                "piston_routing", "painting_palette", "torch_routes8",
                "campfire_routes8", "compass_routes16", "clock_routes16"}:
        # Chunk population can materialize passive mobs after the first kill;
        # clear them only after all hard-task source blocks have been placed.
        commands.append("/kill @e[type=!player]")
    return {"benchmark": "optimus_shared", "setting_profile": "optimus_shared", "mixed_pilot": True,
            "task_name": task, "task_id": task, "task_type": "mixed_acquisition", "group": "mixed_acquisition",
            "target_item": target, "target_count": 1, "instruction": f"get {target.replace('_', ' ')}",
            "cond_scale": 6.0, "max_steps": cfg["horizon"], "world_seed": seed, "config_seed": seed,
            "initial_inventory": inventory, "initial_inventory_slots": slots, "setup_commands": commands,
            "preferred_spawn_biome": "plains", "start_variant": variant, "adaptive_codex_evidence": True}


def library_spec(task: str) -> dict:
    """Strong fixed recipe/skill-library control, adapted to the disclosed mixed starts."""
    cfg, phases = TASKS[task], []
    target = cfg.get("target_item", task)
    serial = 0

    def leaf(kind, item, count=1, prompt=None):
        nonlocal serial
        serial += 1
        name = f"skill_{serial}_{kind}_{item}"
        phases.append({"name": name, "kind": kind, "item": item, "count": count,
                       "prompt": prompt or f"{kind} {item.replace('_', ' ')}",
                       "timeout_steps": 600 if kind == "mine" else 240})
        return {"type": "phase", "node_id": name, "phase": name,
                "executor": {"type": "rl"} if kind == "mine" else
                {"type": "script", "skill": kind, "arguments": {"item": item, "count": count}}}

    def seq(*children):
        nonlocal serial
        serial += 1
        return {"type": "seqand", "node_id": f"seq_{serial}", "name": "sequence",
                "description": "fixed library dependencies", "children": list(children)}

    def branch(condition, yes, no):
        nonlocal serial
        serial += 1
        return {"type": "xor", "node_id": f"if_{serial}", "name": "observable condition",
                "description": "route on actual observations, never a scenario label",
                "selector": {"type": "minestudio_condition", "condition": condition}, "children": [yes, no]}

    def has(item, count=1):
        return {"type": "inventory_count_at_least", "items": [item], "count": count}

    def nearby(block, distance=10):
        return {"type": "block_in_range", "blocks": [block], "max_distance": distance}

    def diagnostic_spec(tree, reason):
        spec = {"schema_version": 4, "spec_mode": "tree", "curriculum_id": f"{task}_fixed_library",
                "max_steps": cfg["horizon"], "phases": phases, "tree": tree,
                "change_reason": reason}
        index = build_tree_index(spec)
        by_name = {phase["name"]: phase for phase in phases}
        spec["phases"] = [by_name[name] for name in index.leaf_order]
        return spec

    def finish():
        if task in {"red_wool", "bread", "cookie", "cookie_routing"}:
            return leaf("craft", target)
        if task in {"red_carpet", "red_carpet_routing"}:
            return seq(leaf("craft", "red_wool", 2), leaf("craft", target))
        if task == "white_bed":
            return branch(has("planks", 3), leaf("craft", task),
                          seq(leaf("mine", "oak_log", prompt="chop down the tree, gather wood"),
                              leaf("craft", "oak_planks", 4), leaf("craft", task)))
        if task == "painting":
            return branch(has("stick", 8), leaf("craft", task),
                          branch(has("planks", 4), seq(leaf("craft", "stick", 8), leaf("craft", task)),
                                 seq(leaf("mine", "oak_log", prompt="chop down the tree, gather wood"),
                                     leaf("craft", "oak_planks", 4), leaf("craft", "stick", 8),
                                     leaf("craft", task))))
        return branch(has("stick"), leaf("craft", target),
                      branch(has("planks", 2), seq(leaf("craft", "stick", 4), leaf("craft", target)),
                             seq(leaf("craft", "planks", 4), leaf("craft", "stick", 4), leaf("craft", target))))

    inspect = leaf("inspect_chest", cfg["chest_item"])
    if task == "lantern":
        iron = branch({"type": "block_visible", "blocks": ["iron_block"]},
                      seq(leaf("mine", "iron_block", prompt="break the exposed iron block, pick it up"),
                          leaf("craft", "iron_ingot", 1)),
                      seq(leaf("mine", "iron_ore", prompt=cfg["mine_prompt"]),
                          leaf("smelt", "iron_ingot")))
        torch = branch(has("torch"), leaf("craft", task),
                       seq(leaf("craft", "stick", 4), leaf("craft", "torch", 4), leaf("craft", task)))
        tree = seq(inspect, iron, leaf("craft", "iron_nugget", 8), torch)
        return diagnostic_spec(tree, "Oracle diagnostic tree with independent iron and torch routes; no feedback.")
    if task == "redstone_torch":
        block_route = seq(leaf("mine", "redstone_block", prompt=cfg["mine_prompt"]),
                          leaf("craft", "redstone", 1), leaf("craft", task))
        acquire = branch(has("redstone"), leaf("craft", task),
                         branch(has("iron_pickaxe"),
                                block_route,
                                seq(leaf("craft", "iron_pickaxe"), leaf("equip", "iron_pickaxe"),
                                    leaf("mine", "redstone_block", prompt=cfg["mine_prompt"]),
                                    leaf("craft", "redstone", 1), leaf("craft", task))))
        tree = seq(inspect, acquire)
        return diagnostic_spec(tree, "Oracle diagnostic tree routes on redstone and tool state; no feedback.")
    if task == "hopper":
        iron = branch(has("iron_ore", 5), leaf("smelt", "iron_ingot", 5),
                      seq(leaf("mine", "iron_block", prompt=cfg["mine_prompt"]),
                          leaf("craft", "iron_ingot", 5)))
        chest = branch(has("chest"), leaf("craft", task),
                       seq(leaf("mine", "oak_log", 2, prompt="chop down the nearby tree, gather wood"),
                           leaf("craft", "oak_planks", 8), leaf("craft", "chest"), leaf("craft", task)))
        tree = seq(iron, chest)
        return diagnostic_spec(tree, "Oracle diagnostic tree with independent iron and chest routes; no feedback.")
    if task == "white_bed_routes4":
        wool = branch(has("white_wool", 3), leaf("equip", "iron_axe"),
                      leaf("mine", "white_wool", 3, prompt=cfg["mine_prompt"]))
        wood = branch(has("oak_planks", 3), leaf("equip", "iron_axe"),
                      leaf("craft", "oak_planks", 3))
        tree = seq(wool, wood, leaf("craft", "white_bed"))
        return diagnostic_spec(tree, "Oracle routes independently on physical wool source and held wood progress; no feedback.")
    if task == "bread_routes4":
        table = branch(has("crafting_table"), leaf("equip", "iron_hoe"),
                       leaf("inspect_chest", "crafting_table"))
        wheat = branch(has("wheat", 3), leaf("equip", "iron_hoe"),
                       seq(leaf("mine", "hay_block", prompt=cfg["mine_prompt"]),
                           leaf("craft", "wheat", 3)))
        tree = seq(table, wheat, leaf("craft", "bread"))
        return diagnostic_spec(tree, "Oracle routes on table availability and the physical wheat source; no feedback.")
    if task == "pumpkin_pie_routes4":
        pumpkin = branch(has("pumpkin"), leaf("equip", "iron_axe"),
                         leaf("mine", "pumpkin", prompt=cfg["mine_prompt"]))
        sugar = branch(has("sugar"), leaf("equip", "iron_axe"),
                       seq(leaf("mine", "sugar_cane",
                                prompt="harvest the nearby sugar cane, collect one sugar cane"),
                           leaf("craft", "sugar")))
        tree = seq(pumpkin, sugar, leaf("craft", "pumpkin_pie"))
        return diagnostic_spec(tree, "Oracle routes independently on pumpkin and sugar dependency progress; no feedback.")
    if task == "lever_routes6":
        stone = branch(has("cobblestone"), leaf("equip", "iron_pickaxe"),
                       leaf("mine", "cobblestone", prompt=cfg["mine_prompt"]))
        wood = branch(has("stick"), leaf("equip", "iron_pickaxe"),
                      branch(has("oak_planks", 2), leaf("craft", "stick"),
                             seq(leaf("craft", "oak_planks", 2), leaf("craft", "stick"))))
        tree = seq(stone, wood, leaf("craft", "lever"))
        return diagnostic_spec(tree, "Oracle routes on stone acquisition and three wood-progress states; no feedback.")
    if task == "book_routes6":
        leather = branch(has("leather"), leaf("equip", "iron_axe"),
                         leaf("craft", "leather"))
        paper = branch(has("paper", 3), leaf("equip", "iron_axe"),
                       branch(has("sugar_cane", 3), leaf("craft", "paper", 3),
                              seq(leaf("mine", "sugar_cane", 3, prompt=cfg["mine_prompt"]),
                                  leaf("craft", "paper", 3))))
        tree = seq(leather, paper, leaf("craft", "book"))
        return diagnostic_spec(tree, "Oracle routes over leather form and three paper-progress states; no feedback.")
    if task == "powered_rail_routing":
        gold = branch(nearby("gold_block"),
                      seq(leaf("mine", "gold_block", prompt="break the nearby gold block, pick it up"),
                          leaf("craft", "gold_ingot", 6)),
                      seq(leaf("mine", "gold_ore", 6, prompt=cfg["mine_prompt"]),
                          leaf("smelt", "gold_ingot", 6)))
        redstone = branch(nearby("redstone_block"),
                          seq(leaf("mine", "redstone_block",
                                   prompt="break the nearby redstone block, pick it up"),
                              leaf("craft", "redstone", 1)),
                          leaf("mine", "redstone", 1,
                               prompt="mine the nearby redstone ore, collect redstone"))
        wood = branch(nearby("oak_log"),
                      seq(leaf("mine", "oak_log", prompt="chop the nearby oak log, pick it up"),
                          leaf("craft", "oak_planks", 2), leaf("craft", "stick")),
                      seq(leaf("mine", "oak_planks", 2,
                               prompt="break the nearby oak plank blocks, collect planks"),
                          leaf("craft", "stick")))
        tree = seq(gold, redstone, leaf("equip", "iron_axe"), wood, leaf("craft", target))
        return diagnostic_spec(tree, "Oracle diagnostic tree with three independent physical source routes; no feedback.")
    if task == "piston_routing":
        iron = branch(has("iron_ingot"),
                      leaf("equip", "iron_pickaxe"),
                      seq(leaf("mine", "iron_ore",
                               prompt="mine iron ore, break the nearby iron ore, collect iron ore"),
                          leaf("smelt", "iron_ingot")))
        redstone = branch(has("redstone"),
                          leaf("equip", "iron_pickaxe"),
                          leaf("mine", "redstone", prompt="mine redstone ore, break the nearby redstone ore, collect redstone"))
        wood = branch(nearby("oak_log"),
                      seq(leaf("mine", "oak_log",
                               prompt="chop the nearby oak log, collect oak log, pick up oak log"),
                          leaf("craft", "planks", 3)),
                      leaf("mine", "oak_planks", 3,
                           prompt="break the nearby oak plank blocks, collect three oak planks"))
        tree = seq(iron, redstone, leaf("equip", "iron_axe"), wood, leaf("craft", target))
        return diagnostic_spec(tree, "Oracle diagnostic tree over three independent binary ingredient routes; no feedback.")
    if task == "painting_palette":
        colors = tuple(cfg["variants"])
        route = leaf("mine", f"{colors[-1]}_wool",
                     prompt="break the wool block directly in front, collect wool")
        for color in reversed(colors[:-1]):
            route = branch(nearby(f"{color}_wool"),
                           leaf("mine", f"{color}_wool",
                                prompt="break the wool block directly in front, collect wool"),
                           route)
        tree = seq(route, leaf("craft", "painting"))
        return diagnostic_spec(tree, "Oracle diagnostic tree selects one of eight observed wool colors; no feedback.")
    if task == "torch_routes8":
        coal = branch(has("coal"), leaf("equip", "iron_pickaxe"),
                      branch(nearby("coal_block"),
                             seq(leaf("mine", "coal_block",
                                      prompt="break the coal block directly in front, collect the coal block"),
                                 leaf("craft", "coal")),
                             leaf("mine", "coal",
                                  prompt="mine the coal ore directly in front, collect coal")))
        wood = branch(has("stick"), leaf("equip", "iron_pickaxe"),
                      branch(has("planks", 2), leaf("craft", "stick", 4),
                             seq(leaf("craft", "planks", 4), leaf("craft", "stick", 4))))
        tree = seq(coal, wood, leaf("craft", "torch", 4))
        return diagnostic_spec(tree, "Oracle diagnostic tree routes on coal source and wood-side dependency progress; no feedback.")
    if task == "campfire_routes8":
        coal = branch(has("coal"), leaf("equip", "iron_pickaxe"),
                      branch(nearby("coal_block"),
                             seq(leaf("mine", "coal_block",
                                      prompt="break the coal block directly in front, collect the coal block"),
                                 leaf("craft", "coal")),
                             leaf("mine", "coal",
                                  prompt="mine the coal ore directly in front, collect coal")))
        sticks = branch(has("stick", 3), leaf("equip", "iron_pickaxe"),
                        branch(has("planks", 2), leaf("craft", "stick", 4),
                               seq(leaf("craft", "planks", 4), leaf("craft", "stick", 4))))
        tree = seq(coal, sticks, leaf("craft", "campfire"))
        return diagnostic_spec(
            tree,
            "Oracle diagnostic tree routes on coal source, preserves the three final-recipe logs, "
            "and converts only surplus wood; no feedback.",
        )
    if task == "compass_routes16":
        iron = branch(has("iron_ingot", 4), leaf("equip", "iron_pickaxe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot", 4),
                             branch(has("iron_ore", 4), leaf("smelt", "iron_ingot", 4),
                                    seq(leaf("mine", "iron_block", prompt=cfg["mine_prompt"]),
                                        leaf("craft", "iron_ingot", 4)))))
        redstone = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                          branch(has("redstone_block"), leaf("craft", "redstone"),
                                 branch(nearby("chest"), leaf("inspect_chest", "redstone"),
                                        seq(leaf("mine", "redstone_block",
                                                 prompt="break the redstone block directly in front, collect it"),
                                            leaf("craft", "redstone")))))
        tree = seq(iron, redstone, leaf("craft", "compass"))
        return diagnostic_spec(
            tree,
            "Oracle diagnostic tree independently routes over four iron forms and four redstone forms; no feedback.",
        )
    if task == "clock_routes16":
        gold = branch(has("gold_ingot", 4), leaf("equip", "iron_pickaxe"),
                      branch(has("gold_block"), leaf("craft", "gold_ingot", 4),
                             branch(has("gold_ore", 4), leaf("smelt", "gold_ingot", 4),
                                    seq(leaf("mine", "gold_block", prompt=cfg["mine_prompt"]),
                                        leaf("craft", "gold_ingot", 4)))))
        redstone = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                          branch(has("redstone_block"), leaf("craft", "redstone"),
                                 branch(nearby("chest"), leaf("inspect_chest", "redstone"),
                                        seq(leaf("mine", "redstone_block",
                                                 prompt="break the redstone block directly in front, collect it"),
                                            leaf("craft", "redstone")))))
        tree = seq(gold, redstone, leaf("craft", "clock"))
        return diagnostic_spec(
            tree,
            "Oracle diagnostic tree independently routes over four gold forms and four redstone forms; no feedback.",
        )
    if task == "shield_tree_routes8":
        iron = branch(has("iron_ingot"), leaf("equip", "iron_axe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot"),
                             branch(has("iron_ore"), leaf("smelt", "iron_ingot"),
                                    seq(leaf("equip", "iron_pickaxe"),
                                        leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot")))))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                   leaf("craft", "oak_planks", 6))
        return diagnostic_spec(seq(iron, wood, leaf("craft", "shield")),
                               "Oracle routes four iron forms before the shared physical tree bottleneck.")
    if task == "white_bed_combat8":
        wool = branch(has("white_wool", 3), leaf("equip", "iron_axe"),
                      branch({"type": "mob_in_range", "mob": "sheep", "max_distance": 12},
                             leaf("mine", "white_wool", 3, prompt=cfg["mine_prompt"]),
                             leaf("mine", "white_wool", 3,
                                  prompt="break the nearby white wool blocks, collect three wool")))
        tree = seq(leaf("mine", "oak_log", prompt="chop the nearby oak log, collect one oak log"),
                   leaf("craft", "oak_planks", 3))
        return diagnostic_spec(seq(leaf("inspect_chest", "white_wool"), wool, tree,
                                   leaf("craft", "white_bed")),
                               "Oracle checks the chest, routes wool by observable state, then performs shared tree collection.")
    if task == "book_field_routes8":
        leather = branch(has("leather"), leaf("equip", "iron_axe"),
                         branch(has("rabbit_hide", 4), leaf("craft", "leather"),
                                leaf("mine", "leather",
                                     prompt="kill a nearby cow, collect one leather")))
        paper = seq(leaf("mine", "sugar_cane", 3, prompt=cfg["mine_prompt"]),
                    leaf("craft", "paper", 3))
        return diagnostic_spec(seq(leaf("inspect_chest", "leather"), leather, paper,
                                   leaf("craft", "book")),
                               "Oracle routes four leather forms and retains physical cane harvesting in every start.")
    if task == "jukebox_tree_routes8":
        diamond = branch(has("diamond"), leaf("equip", "iron_axe"),
                         branch(has("diamond_block"), leaf("craft", "diamond"),
                                branch(nearby("diamond_ore"),
                                       seq(leaf("equip", "iron_pickaxe"),
                                           leaf("mine", "diamond",
                                                prompt="mine the exposed diamond ore, collect one diamond")),
                                       seq(leaf("equip", "iron_pickaxe"),
                                           leaf("mine", "diamond_block",
                                                prompt="break the exposed diamond block, collect it"),
                                           leaf("craft", "diamond")))))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                   leaf("craft", "oak_planks", 8))
        return diagnostic_spec(seq(diamond, wood, leaf("craft", "jukebox")),
                               "Oracle routes four diamond forms before the shared two-log collection bottleneck.")
    if task == "dispenser_combat16":
        string = branch(has("string", 3), leaf("equip", "iron_axe"),
                        branch(nearby("cobweb"),
                               leaf("mine", "string", 3,
                                    prompt="cut the nearby cobwebs, collect three string"),
                               leaf("mine", "string", 3, prompt=cfg["mine_prompt"])))
        make_bow = seq(string, leaf("equip", "iron_axe"),
                       leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                       leaf("craft", "oak_planks", 2), leaf("craft", "stick", 3),
                       leaf("craft", "bow"), leaf("equip", "iron_pickaxe"))
        bow = branch(has("bow"), leaf("equip", "iron_pickaxe"), make_bow)
        stone = leaf("mine", "cobblestone", 7,
                     prompt="mine the nearby stone blocks, collect seven cobblestone")
        red = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                     seq(leaf("mine", "redstone_block",
                              prompt="break the nearby redstone block, collect it"),
                         leaf("craft", "redstone")))
        return diagnostic_spec(seq(leaf("inspect_chest", "string"), bow, stone, red,
                                   leaf("craft", "dispenser")),
                               "Controller-limited oracle routes bow, stone, and redstone sources independently.")
    if task == "sticky_piston_physical8":
        iron = branch(has("iron_ingot"), leaf("equip", "iron_pickaxe"),
                      seq(leaf("mine", "iron_ore",
                               prompt="mine the nearby iron ore, collect iron ore"),
                          leaf("smelt", "iron_ingot")))
        red = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                     leaf("mine", "redstone",
                          prompt="mine the nearby redstone ore, collect redstone"))
        wood = branch(nearby("oak_log"),
                      seq(leaf("equip", "iron_axe"),
                          leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                          leaf("craft", "oak_planks", 3)),
                      seq(leaf("equip", "iron_axe"),
                          leaf("mine", "oak_planks", 3,
                               prompt="break the nearby oak plank blocks, collect three planks")))
        slime = seq(leaf("mine", "slime_block", prompt=cfg["mine_prompt"]),
                    leaf("craft", "slime_ball"))
        return diagnostic_spec(seq(iron, red, wood, slime, leaf("craft", "piston"),
                                   leaf("craft", "sticky_piston")),
                               "Extreme oracle extends three piston source routes with a common physical slime dependency.")
    if task == "lead_combat8":
        string = branch(has("string", 4), leaf("equip", "iron_sword"),
                        branch(nearby("cobweb"),
                               leaf("mine", "string", 4,
                                    prompt="cut the nearby cobwebs, collect four string"),
                               leaf("mine", "string", 4, prompt=cfg["mine_prompt"])))
        slime = branch(has("slime_ball"), leaf("equip", "iron_sword"),
                       seq(leaf("mine", "slime_block",
                                prompt="break the nearby slime block, collect it"),
                           leaf("craft", "slime_ball")))
        return diagnostic_spec(seq(leaf("inspect_chest", "string"), string, slime,
                                   leaf("craft", "lead")),
                               "Controller-limited oracle routes four string sources and two slime sources.")
    if task == "map_field_routes16":
        iron = branch(has("iron_ingot", 4), leaf("equip", "iron_pickaxe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot", 4),
                             branch(has("iron_ore", 4), leaf("smelt", "iron_ingot", 4),
                                    seq(leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot", 4)))))
        red = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                     branch(has("redstone_block"), leaf("craft", "redstone"),
                            branch(nearby("chest"), leaf("inspect_chest", "redstone"),
                                   seq(leaf("mine", "redstone_block",
                                            prompt="break the exposed redstone block, collect it"),
                                       leaf("craft", "redstone")))))
        paper = seq(leaf("mine", "sugar_cane", 8, prompt=cfg["mine_prompt"]),
                    leaf("craft", "paper", 8))
        return diagnostic_spec(seq(iron, red, paper, leaf("craft", "compass"),
                                   leaf("craft", "map")),
                               "Extreme oracle extends sixteen compass routes with shared physical papermaking.")
    if task in {"bow_tree_combat8", "fishing_rod_tree_combat8"}:
        needed = 3 if task == "bow_tree_combat8" else 2
        string = branch(has("string", needed), leaf("equip", "iron_axe"),
                        branch(nearby("cobweb"),
                               leaf("mine", "string", needed,
                                    prompt=f"cut the nearby cobwebs, collect {needed} string"),
                               leaf("mine", "string", needed, prompt=cfg["mine_prompt"])))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                   leaf("craft", "oak_planks", 2), leaf("craft", "stick", 3))
        return diagnostic_spec(seq(leaf("inspect_chest", "string"), string, wood,
                                   leaf("craft", target)),
                               "Oracle routes four string sources before the shared physical tree dependency.")
    if task == "note_block_tree8":
        red = branch(has("redstone"), leaf("equip", "iron_axe"),
                     branch(has("redstone_block"), leaf("craft", "redstone"),
                            branch(nearby("chest"), leaf("inspect_chest", "redstone"),
                                   seq(leaf("mine", "redstone_block",
                                            prompt="break the exposed redstone block, collect it"),
                                       leaf("craft", "redstone")))))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", 2, prompt=cfg["mine_prompt"]),
                   leaf("craft", "oak_planks", 8))
        return diagnostic_spec(seq(red, wood, leaf("craft", target)),
                               "Oracle routes four redstone forms before a shared two-log dependency.")
    if task == "smithing_table_tree8":
        iron = branch(has("iron_ingot", 2), leaf("equip", "iron_axe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot", 2),
                             branch(has("iron_ore", 2), leaf("smelt", "iron_ingot", 2),
                                    seq(leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot", 2)))))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt=cfg["mine_prompt"]),
                   leaf("craft", "oak_planks", 4))
        return diagnostic_spec(seq(iron, wood, leaf("craft", target)),
                               "Oracle routes four iron forms before the shared physical tree dependency.")
    if task == "tripwire_hook_tree8":
        iron = branch(has("iron_ingot"), leaf("equip", "iron_axe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot"),
                             branch(has("iron_ore"), leaf("smelt", "iron_ingot"),
                                    seq(leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot")))))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt=cfg["mine_prompt"]),
                   leaf("craft", "oak_planks", 4), leaf("craft", "stick"))
        return diagnostic_spec(seq(iron, wood, leaf("craft", target)),
                               "Oracle routes four iron forms before shared physical logging.")
    if task == "stonecutter_physical8":
        iron = branch(has("iron_ingot"), leaf("equip", "iron_pickaxe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot"),
                             branch(has("iron_ore"), leaf("smelt", "iron_ingot"),
                                    seq(leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot")))))
        stone = seq(leaf("mine", "cobblestone", 3, prompt=cfg["mine_prompt"]),
                    leaf("smelt", "stone", 3))
        return diagnostic_spec(seq(iron, stone, leaf("craft", target)),
                               "Oracle routes iron progress before shared physical stone acquisition.")
    if task == "grindstone_physical8":
        wood = branch(has("oak_planks", 4), leaf("equip", "iron_pickaxe"),
                      branch(has("oak_log"), leaf("craft", "oak_planks", 4),
                             seq(leaf("equip", "iron_axe"),
                                 leaf("mine", "oak_log",
                                      prompt="chop the nearby oak log, collect it"),
                                 leaf("craft", "oak_planks", 4))))
        stone = branch(has("stone", 3), leaf("equip", "iron_pickaxe"),
                       seq(leaf("equip", "iron_pickaxe"),
                           leaf("mine", "cobblestone", 3, prompt=cfg["mine_prompt"]),
                           leaf("smelt", "stone", 3)))
        tree = seq(wood, leaf("craft", "stick", 2), stone,
                   leaf("craft", "stone_slab"), leaf("craft", target))
        return diagnostic_spec(tree,
                               "Oracle routes wood and stone progress before the two final recipes.")
    if task == "cartography_table_field8":
        paper = branch(has("paper", 2), leaf("equip", "iron_axe"),
                       branch(has("sugar_cane", 3), leaf("craft", "paper", 2),
                              seq(leaf("mine", "sugar_cane", 3, prompt=cfg["mine_prompt"]),
                                  leaf("craft", "paper", 2))))
        wood = seq(leaf("mine", "oak_log",
                        prompt="chop the nearby oak log, collect it"),
                   leaf("craft", "oak_planks", 4))
        return diagnostic_spec(seq(paper, wood, leaf("craft", target)),
                               "Oracle routes four paper states before shared physical logging.")
    if task == "loom_combat8":
        string = branch(has("string", 2), leaf("equip", "iron_axe"),
                        branch(nearby("cobweb"),
                               leaf("mine", "string", 2,
                                    prompt="cut the nearby cobwebs, collect two string"),
                               leaf("mine", "string", 2, prompt=cfg["mine_prompt"])))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                   leaf("craft", "oak_planks", 2))
        return diagnostic_spec(seq(leaf("inspect_chest", "string"), string, wood,
                                   leaf("craft", target)),
                               "Oracle routes four string sources before physical logging.")
    if task == "white_banner_combat8":
        wool = branch(has("white_wool", 6), leaf("equip", "iron_axe"),
                      branch(nearby("white_wool"),
                             leaf("mine", "white_wool", 6,
                                  prompt="break the nearby wool blocks, collect six white wool"),
                             leaf("mine", "white_wool", 6, prompt=cfg["mine_prompt"])))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                   leaf("craft", "oak_planks", 2), leaf("craft", "stick"))
        return diagnostic_spec(seq(leaf("inspect_chest", "white_wool"), wool, wood,
                                   leaf("craft", target)),
                               "Oracle routes four wool sources before physical logging.")
    if task == "cauldron_iron_table8":
        table = branch(has("crafting_table"), leaf("equip", "iron_pickaxe"),
                       leaf("inspect_chest", "crafting_table"))
        iron = branch(has("iron_ingot", 7), leaf("equip", "iron_pickaxe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot", 7),
                             branch(has("iron_ore", 7), leaf("smelt", "iron_ingot", 7),
                                    seq(leaf("mine", "iron_block", prompt=cfg["mine_prompt"]),
                                        leaf("craft", "iron_ingot", 7)))))
        return diagnostic_spec(seq(table, iron, leaf("craft", target)),
                               "Oracle independently routes station availability and four iron states.")
    if task == "crossbow_combat16":
        string = branch(has("string", 2), leaf("equip", "iron_axe"),
                        branch(nearby("cobweb"),
                               leaf("mine", "string", 2,
                                    prompt="cut the nearby cobwebs, collect two string"),
                               leaf("mine", "string", 2, prompt=cfg["mine_prompt"])))
        iron = branch(has("iron_ingot", 2), leaf("equip", "iron_axe"),
                      leaf("smelt", "iron_ingot", 2))
        wood = seq(leaf("equip", "iron_axe"),
                   leaf("mine", "oak_log", prompt="chop the nearby oak log, collect it"),
                   leaf("craft", "oak_planks", 4), leaf("craft", "stick", 4))
        tree = seq(leaf("inspect_chest", "string"), string, iron, wood,
                   leaf("craft", "tripwire_hook"), leaf("craft", target))
        return diagnostic_spec(tree,
                               "Controller-limited oracle routes string and iron before physical logging and two recipes.")
    if task == "detector_rail_physical16":
        iron = branch(has("iron_ingot", 6), leaf("equip", "iron_pickaxe"),
                      branch(has("iron_block"), leaf("craft", "iron_ingot", 6),
                             branch(has("iron_ore", 6), leaf("smelt", "iron_ingot", 6),
                                    seq(leaf("mine", "iron_block",
                                             prompt="break the exposed iron block, collect it"),
                                        leaf("craft", "iron_ingot", 6)))))
        red = branch(has("redstone"), leaf("equip", "iron_pickaxe"),
                     branch(has("redstone_block"), leaf("craft", "redstone"),
                            branch(nearby("chest"), leaf("inspect_chest", "redstone"),
                                   seq(leaf("mine", "redstone_block",
                                            prompt="break the exposed redstone block, collect it"),
                                       leaf("craft", "redstone")))))
        stone = seq(leaf("mine", "cobblestone", 2, prompt=cfg["mine_prompt"]),
                    leaf("smelt", "stone", 2), leaf("craft", "stone_pressure_plate"))
        return diagnostic_spec(seq(iron, red, stone, leaf("craft", target)),
                               "Extreme oracle extends sixteen metal routes with physical stone and a second recipe.")
    if task == "enchanting_table_physical16":
        diamond = branch(has("diamond", 2), leaf("equip", "diamond_pickaxe"),
                         branch(has("diamond_block"), leaf("craft", "diamond", 2),
                                branch(nearby("diamond_ore"),
                                       leaf("mine", "diamond", 2,
                                            prompt="mine the exposed diamond ore, collect two diamonds"),
                                       seq(leaf("mine", "diamond_block",
                                                prompt="break the exposed diamond block, collect it"),
                                           leaf("craft", "diamond", 2)))))
        book = branch(has("book"), leaf("equip", "diamond_pickaxe"), leaf("craft", "book"))
        obsidian = branch(has("obsidian", 4), leaf("equip", "diamond_pickaxe"),
                          leaf("mine", "obsidian", 4, prompt=cfg["mine_prompt"]))
        return diagnostic_spec(seq(diamond, book, obsidian, leaf("craft", target)),
                               "Extreme oracle routes diamond and book progress before held or physical obsidian.")
    if task == "bookshelf_combat12":
        leather = branch(has("leather", 3), leaf("equip", "iron_axe"),
                         branch(has("rabbit_hide", 12), leaf("craft", "leather", 3),
                                leaf("mine", "leather", 3, prompt=cfg["mine_prompt"])))
        paper = branch(has("paper", 9), leaf("equip", "iron_axe"),
                       branch(has("sugar_cane", 9), leaf("craft", "paper", 9),
                              seq(leaf("mine", "sugar_cane", 9,
                                       prompt="harvest the nearby sugar cane, collect nine sugar cane"),
                                  leaf("craft", "paper", 9))))
        wood = branch(has("planks", 6), leaf("equip", "iron_axe"),
                      branch(has("logs", 2), leaf("craft", "planks", 8),
                             seq(leaf("mine", "oak_log", 2,
                                      prompt="chop the nearby oak tree, collect two logs"),
                                 leaf("craft", "planks", 8))))
        tree = seq(leather, paper, wood, leaf("craft", "book", 3), leaf("craft", "bookshelf"))
        return diagnostic_spec(
            tree,
            "Controller-limited oracle routes three dependency-progress axes, including combat and two harvesting skills; no feedback.",
        )
    if task == "item_frame_combat12":
        leather = branch(has("leather"), leaf("equip", "iron_axe"),
                         branch(has("rabbit_hide", 4), leaf("craft", "leather"),
                                leaf("mine", "leather", prompt=cfg["mine_prompt"])))
        sticks = branch(has("stick", 8), leaf("equip", "iron_axe"),
                        branch(has("planks", 4), leaf("craft", "stick", 8),
                               branch(has("logs"),
                                      seq(leaf("craft", "planks", 4), leaf("craft", "stick", 8)),
                                      seq(leaf("mine", "oak_log",
                                               prompt="chop the nearby oak tree, collect one log"),
                                          leaf("craft", "planks", 4), leaf("craft", "stick", 8)))))
        tree = seq(leather, sticks, leaf("craft", "item_frame"))
        return diagnostic_spec(
            tree,
            "Controller-limited oracle independently routes leather acquisition and four wood-progress states; no feedback.",
        )
    if task == "iron_nugget":
        tree = seq(inspect, branch(has("iron_ingot"), leaf("craft", task),
                   branch({"type": "block_visible", "blocks": ["iron_block"]},
                          seq(leaf("mine", "iron_block", prompt="break the iron block, pick up the iron block"),
                              leaf("craft", "iron_ingot", 9), leaf("craft", task)),
                          seq(leaf("mine", "iron_ore", prompt=cfg["mine_prompt"]),
                              leaf("smelt", "iron_ingot"), leaf("craft", task)))))
        return {"schema_version": 4, "spec_mode": "tree", "curriculum_id": f"{task}_fixed_library",
                "max_steps": cfg["horizon"], "phases": phases, "tree": tree,
                "change_reason": "Diagnostic recipe tree: use held ingots, unpack iron blocks, or smelt ore; no feedback."}
    if task == "pumpkin_pie":
        tree = seq(inspect, leaf("mine", "pumpkin", prompt=cfg["mine_prompt"]),
                   branch(has("sugar"), leaf("craft", task),
                          seq(leaf("mine", "sugar_cane", prompt="harvest sugar cane, collect sugar cane"),
                              leaf("craft", "sugar"), leaf("craft", task))))
        return {"schema_version": 4, "spec_mode": "tree", "curriculum_id": f"{task}_fixed_library",
                "max_steps": cfg["horizon"], "phases": phases, "tree": tree,
                "change_reason": "Diagnostic recipe tree: collect only the missing ingredient, then craft; no feedback."}
    if task == "bucket":
        tree = seq(inspect, branch(has("iron_ingot", 3), leaf("craft", task),
                   seq(leaf("mine", "iron_ore", 3, prompt=cfg["mine_prompt"]),
                       leaf("smelt", "iron_ingot", 3), leaf("craft", task))))
        return {"schema_version": 4, "spec_mode": "tree", "curriculum_id": f"{task}_fixed_library",
                "max_steps": cfg["horizon"], "phases": phases, "tree": tree,
                "change_reason": "Diagnostic recipe tree: use held ingots, or collect/smelt ore; no feedback."}
    ready = finish()
    resource_count = cfg.get("resource_count", 1)
    if task in {"red_wool", "white_bed", "red_carpet", "red_carpet_routing"}:
        gather = branch({"type": "mob_in_range", "mob": "sheep", "max_distance": 12},
                        leaf("mine", "white_wool", resource_count, prompt="kill sheep"),
                        leaf("mine", "white_wool", resource_count, prompt=cfg["mine_prompt"]))
    elif task == "bread":
        gather = branch(has("hay_block"), leaf("craft", "wheat", 9),
                        leaf("mine", "wheat", 3, prompt=cfg["mine_prompt"]))
    elif task in {"cookie", "cookie_routing"}:
        gather = branch({"type": "block_visible", "blocks": ["hay_block"]},
                        seq(leaf("mine", "hay_block", prompt="break hay bales, collect hay blocks"),
                            leaf("craft", "wheat", 9)),
                        leaf("mine", "wheat", 2, prompt=cfg["mine_prompt"]))
    else:
        gather = leaf("mine", cfg["resource"], prompt=cfg["mine_prompt"])
    tree = seq(inspect, branch(has(cfg["resource"], resource_count), ready, seq(gather, finish())))
    spec = {"schema_version": 4, "spec_mode": "tree", "curriculum_id": f"{task}_fixed_library",
            "max_steps": cfg["horizon"], "phases": phases, "tree": tree,
            "change_reason": "Fixed inventory-aware recipe library with physical source selection; no feedback revisions."}
    index = build_tree_index(spec)
    by_name = {p["name"]: p for p in phases}
    spec["phases"] = [by_name[name] for name in index.leaf_order]
    return spec
