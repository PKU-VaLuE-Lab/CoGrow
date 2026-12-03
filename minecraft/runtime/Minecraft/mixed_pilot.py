"""Task descriptions for the Minecraft planners."""
import json

from .methods import COUNT_RULE
from .mixed_tasks import TASKS
from .root import STEVE_PROMPT_GUIDANCE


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
