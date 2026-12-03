"""Small, explicitly modified Minecraft acquisition tasks; not an official benchmark."""

from __future__ import annotations

import random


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
    elif task == "tripwire_hook_tree8":
        iron, tree = (part.split("_", 1)[1] for part in variant.split("__"))
        if iron == "world":
            commands.append("/setblock ~ ~ ~2 minecraft:iron_block")
        if tree == "near":
            commands.append("/setblock ~3 ~ ~4 minecraft:oak_log")
        else:
            commands.append("/setblock ~-4 ~ ~6 minecraft:oak_log")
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
