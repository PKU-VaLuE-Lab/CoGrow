"""BAR-static (2025), adapted to the shared STEVE-1/GUI controller.

Sources: https://aclanthology.org/2025.findings-acl.318/
https://github.com/SCUNLP/BAR/blob/main/bar/utils/reverse_planning.py

We batch goal decompositions into one LLM request, then perform dependency
expansion, quantity accounting, and reverse-stack ordering in Python. A separate
step-scoring pass selects three-step anchors for forward consistency repair.
This is the static planning variant: no stage-memory learning, dynamic planning,
or test-time LLM calls. It is not a reproduction of BAR's original controller.
The item-keyed acyclic graph selects one producer per item, so alternative source
routes and cyclic conversions are excluded; shared executor repairs remain active.
"""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from typing import Callable


LABEL = "BAR-static (2025, shared-controller adaptation)"
TIMEOUTS = {"mine": 600, "craft": 240, "smelt": 240, "equip": 240,
            "inspect_chest": 120}

DECOMPOSITION = '''
Construct BAR's recursive backward goal decomposition, batching the local
decomposition answers into this one JSON response. For each item goal, identify
the FINAL action that obtains it, then the immediate prerequisite item goals.
Continue recursively to physical collection leaves. Do not output a flat plan:
Python will expand the goal queue and reverse the dependency stack itself.
Return {"goal":"actual_target_item", "count":1, "decompositions":[
 {"item":"item", "kind":"mine|craft|smelt", "yield":1,
  "consume":{"ingredient":1}, "require":{"retained_tool_or_station":1},
  "equip":"tool_or_empty_string", "prompt":"single controller instruction",
  "timeout":600}], "reason":"brief explanation"}.
Provide exactly one producer per item needing acquisition, including recursive
prerequisites not already covered by the guaranteed common initial inventory.
yield is the NUMBER OF ITEMS PRODUCED PER ACTION/RECIPE BATCH, not a target count.
consume gives materials SPENT per batch; require gives retained tools/stations,
which are not multiplied by the batch count. Include smelting fuel consumption.
Consumable amounts may be positive fractions for amortized fuel: a coal fuels
eight ordinary smelts, so coal consumption is 0.125 per smelted output. Python
aggregates fractional demand before rounding to whole physical items.
If equip is nonempty, that tool must also appear in require.
The dependency graph must be acyclic: e.g. do not make both iron_ingot from
iron_block and iron_block from iron_ingot. Use a physical acquisition route for
such raw items and the shared repair mechanism to exploit supplied materials.
Names must be canonical Minecraft 1.16.5 names: logs/planks for generic wood,
stick (not sticks), iron_ore (not raw_iron). No fictional inventory items for
movement or location. The GUI obtains and recovers stations automatically;
require the station item. Physical collection is kind=mine.
The compiler will insert shared inspect_chest first. Do not duplicate it here.
All starts are disclosed in the context, but no actual episode state or hidden
scenario is available. The frozen executor skips already held inventory targets
and can invoke producers in the plan to repair missing ingredients. Give the
complete goal dependency graph so this works for each disclosed starting state.
Use only the supplied shared skill interfaces. Per-attempt maximum timeouts are
mine=600, craft/smelt/equip=240, inspect_chest=120 frames.
'''


def _step(row: dict) -> dict:
    kind = row["kind"]
    if kind not in TIMEOUTS:
        raise ValueError(f"unsupported BAR primitive: {kind}")
    count = int(row.get("count", 1))
    timeout = int(row.get("timeout", TIMEOUTS[kind]))
    if count <= 0 or timeout <= 0:
        raise ValueError("BAR counts and timeouts must be positive")
    return {"kind": kind, "item": str(row["item"]), "count": count,
            "prompt": str(row["prompt"]), "timeout": min(timeout, TIMEOUTS[kind])}


def backward_plan(answer: dict, initial_inventory: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Expand local decompositions and reserve shared materials before execution.

    Parent-before-child accounting aggregates all consumable demands before
    rounding a producer's recipe yield. Reusable requirements take a maximum,
    so multiple consumers neither duplicate tools nor lose shared ingredients.
    """
    stock = initial_inventory or {}
    producers = {row["item"]: row for row in answer["decompositions"]}
    if len(producers) != len(answer["decompositions"]):
        raise ValueError("BAR requires one decomposition per item")
    goal = answer["goal"]
    queue, discovered, dependencies = deque([goal]), set(), {}
    while queue:
        item = queue.popleft()
        if item in discovered:
            continue
        discovered.add(item)
        producer = producers.get(item)
        if producer is None:
            if stock.get(item, 0) <= 0:
                raise ValueError(f"BAR prerequisite has no producer or guaranteed supply: {item}")
            dependencies[item] = []
            continue
        if producer["kind"] not in {"mine", "craft", "smelt"}:
            raise ValueError("decomposition must produce an item")
        for field in ("consume", "require"):
            if any(float(n) <= 0 for n in producer.get(field, {}).values()):
                raise ValueError("dependency quantities must be positive")
        if int(producer["yield"]) <= 0:
            raise ValueError("recipe yield must be positive")
        tool = producer.get("equip", "")
        if tool and tool not in producer.get("require", {}):
            raise ValueError("equipped tool is missing from require")
        dependencies[item] = list(dict.fromkeys(
            [*producer.get("consume", {}), *producer.get("require", {})]))
        queue.extend(dependencies[item])

    # Kahn order, with edges pointing from goal to prerequisites. Unlike merely
    # reversing BFS discovery, this handles prerequisites shared at unequal depths.
    incoming = Counter(child for children in dependencies.values() for child in children)
    queue = deque(item for item in dependencies if incoming[item] == 0)
    stack = []
    while queue:
        item = queue.popleft()
        stack.append(item)
        for child in dependencies[item]:
            incoming[child] -= 1
            if incoming[child] == 0:
                queue.append(child)
    if len(stack) != len(dependencies):
        raise ValueError("cyclic BAR goal decomposition")

    consume, retained = Counter(), Counter({goal: int(answer.get("count", 1))})
    production, accounting = {}, []
    for item in stack:
        producer = producers.get(item)
        needed = consume[item] + retained[item]
        shortage = max(0, needed - stock.get(item, 0))
        if shortage and producer is None:
            raise ValueError(f"BAR guaranteed supply is insufficient for {item}: need {needed}")
        batches = math.ceil(shortage / int(producer["yield"])) if shortage else 0
        production[item] = batches * int(producer["yield"]) if batches else 0
        if batches:
            for child, amount in producer.get("consume", {}).items():
                consume[child] += batches * float(amount)
            for child, amount in producer.get("require", {}).items():
                retained[child] = max(retained[child], float(amount))
        accounting.append({"item": item, "consumed_demand": consume[item],
                           "retained_demand": retained[item], "batches": batches,
                           "guaranteed_initial": stock.get(item, 0),
                           "produced": production[item]})

    steps = [_step({"kind": "inspect_chest", "item": goal, "count": 1,
                    "prompt": "inspect chest", "timeout": 120})]
    for item in reversed(stack):
        if production[item] == 0:
            continue
        producer = producers[item]
        tool = producer.get("equip", "")
        if tool:
            steps.append(_step({"kind": "equip", "item": tool, "count": 1,
                                "prompt": "equip " + tool.replace("_", " ")}))
        steps.append(_step({**producer, "count": stock.get(item, 0) + production[item]}))
    return steps, accounting


def consistency_anchors(scores: list[dict], step_count: int) -> list[tuple[int, int]]:
    """BAR's score < 5 start anchors, k=3; merge overlapping repair windows."""
    if sorted(int(row["index"]) for row in scores) != list(range(step_count)):
        raise ValueError("BAR consistency scores must cover each step once")
    spans = []
    for row in sorted(scores, key=lambda row: int(row["index"])):
        if not 1 <= int(row["score"]) <= 10:
            raise ValueError("BAR consistency score must be in [1,10]")
        if int(row["score"]) >= 5:
            continue
        start = int(row["index"])
        end = min(start + 3, step_count - 1)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


def compile_bar(task: str, context: str, ask: Callable[[str, str], dict], *,
                initial_inventory: dict | None = None, goal: str | None = None) -> dict:
    """initial_inventory is the public intersection of ALL disclosed starts."""
    stock = dict(initial_inventory or {})
    facts = ("\nGuaranteed initial inventory common to ALL disclosed starts: " + json.dumps(stock) +
             ". These are terminal facts: a fully supplied prerequisite needs no producer. "
             "Do not manufacture supplied tools/stations. Include a producer if a shared "
             "consumable can be exhausted. Other starting ingredients are unknown until execution.")
    if goal is not None:
        facts += f"\nThe immutable task goal is exactly one {goal}; return goal={json.dumps(goal)}, count=1."
    decomposition = ask("backward_decomposition", context + DECOMPOSITION + facts)
    if goal is not None and decomposition["goal"] != goal:
        raise ValueError(f"BAR changed the immutable task goal: {decomposition['goal']} != {goal}")
    if int(decomposition.get("count", 1)) != 1:
        raise ValueError("BAR acquisition task requires a goal count of exactly one")
    initial, accounting = backward_plan(decomposition, stock)
    score_answer = ask("state_consistency_scores", context + facts +
        "\nScore each step in this BAR backward plan from 1 to 10. A score below 5 "
        "means the next few steps are inconsistent with inventory, equipment, "
        "location, or shared GUI state. Evaluate transitions using forward "
        "reasoning; do not treat a disclosed possible start as the actual start. "
        "Existing absolute inventory targets include all downstream consumption; "
        "already satisfied targets are skipped. No environment run has occurred. "
        'Return {"scores":[{"index":0,"score":8,"issue":"brief reason"},...]} '
        "with every zero-based step index exactly once. Plan: " + json.dumps(initial))
    anchors = consistency_anchors(score_answer["scores"], len(initial))
    repaired, repair_answer = list(initial), None
    if anchors:
        repair_answer = ask("state_consistency_repair", context + facts +
            "\nUse BAR's forward state-consistency correction for ONLY these anchor "
            "intervals. Simulate the state before each start and after each end; "
            "replace each inclusive interval with a consistent partial plan. "
            "Preserve sufficient total ingredient quantities and all prerequisite "
            "producers; count remains an absolute inventory target. Include both "
            "anchor steps in each replacement. Unselected steps remain unchanged. "
            "Do not infer actual hidden starting states. This is static reasoning "
            "without rollout feedback. Use only mine/craft/smelt/equip/inspect_chest, "
            "with maximum timeouts 600/240/240/240/120 respectively. "
            'Return {"repairs":[{"start_index":0,"end_index":3,"steps":'
            '[{"kind":"mine","item":"logs","count":1,"prompt":"chop down '
            'the tree","timeout":600}],"reason":"state conflict fixed"}]}. '
            "Return one replacement for each listed interval. Plan: " + json.dumps(initial) +
            "\nScores: " + json.dumps(score_answer) + "\nAnchors: " + json.dumps(anchors))
        patches = {(int(row["start_index"]), int(row["end_index"])): row
                   for row in repair_answer["repairs"]}
        if set(patches) != set(anchors) or len(patches) != len(repair_answer["repairs"]):
            raise ValueError("BAR repair intervals must match selected anchors")
        for start, end in reversed(anchors):
            repaired[start:end + 1] = [_step(row) for row in patches[start, end]["steps"]]

    return {"method": "bar_static", "label": LABEL, "task": task,
            "target": decomposition["goal"], "online_planner": False,
            "steps": repaired, "initial_steps": initial,
            "decomposition": decomposition, "quantity_accounting": accounting,
            "guaranteed_initial_inventory": stock,
            "consistency_scores": score_answer["scores"], "anchors": anchors,
            "consistency_repairs": repair_answer,
            "limitations": ["batched local decomposition instead of recursive LLM calls",
                            "shared STEVE-1 and GUI controller",
                            "one acyclic producer per item; no alternative-source branches",
                            "static planning only; stage memory and dynamic planning excluded"]}
