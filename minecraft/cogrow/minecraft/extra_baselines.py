"""Fast frozen-plan baselines for the 30-task mixed-start Minecraft suite."""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from cogrow.minecraft.backend.rollout.episode_runtime import rollout_executor

from .methods import COUNT_RULE, CodexPlanner, _load_graph, canonical_item
from .mixed_pilot import context
from .mixed_tasks import TASKS, mixed_case
from .agent import plan_to_spec
from .runner import DEFAULT_JAR, DEFAULT_OPTIMUS, DEFAULT_STEVE, actor_args, run_episode
from runtime.Minecraft.workbench_pilot import VARIANTS as WORKBENCH_VARIANTS, pilot_case, write_json


METHODS = ("deps_frozen", "gpt56_goal_only_frozen", "optimus1_frozen")
ALL_METHODS = METHODS + ("gpt56_direct_frozen",)
LABELS = {
    "deps_frozen": "DEPS-style frozen",
    "gpt56_goal_only_frozen": "GPT-5.6 goal-only frozen",
    "gpt56_direct_frozen": "GPT-5.6 contextual direct (diagnostic)",
    "optimus1_frozen": "Optimus-1-prior frozen",
}

SIMPLE = (
    "crafting_table", "red_wool", "torch", "lever", "pumpkin_pie",
    "painting", "bread", "bucket", "iron_nugget", "red_carpet",
)
MEDIUM = (
    "white_bed", "redstone_torch", "item_frame_combat12", "book_field_routes8",
    "shield_tree_routes8", "white_bed_combat8", "cartography_table_field8",
    "tripwire_hook_tree8", "loom_combat8", "white_banner_combat8",
)
HARD = (
    "lantern", "bookshelf_combat12", "piston_routing", "lead_combat8",
    "powered_rail_routing", "bow_tree_combat8", "fishing_rod_tree_combat8",
    "jukebox_tree_routes8", "dispenser_combat16", "crossbow_combat16",
)
ALL_TASKS = SIMPLE + MEDIUM + HARD
PAPER_COLUMNS = {
    "bucket", "iron_nugget", "shield_tree_routes8", "tripwire_hook_tree8",
    "jukebox_tree_routes8", "crossbow_combat16", "bread", "white_bed", "lantern",
}
SEED_START = {
    "crafting_table": 81001,
    "red_wool": 82001, "torch": 82001, "lever": 82001,
    "white_bed": 83001, "bread": 84001, "red_carpet": 85001,
    "bucket": 86001, "painting": 87001, "pumpkin_pie": 89001,
    "iron_nugget": 90001, "lantern": 93001,
    "redstone_torch": 102001, "item_frame_combat12": 102001,
    "shield_tree_routes8": 103001, "powered_rail_routing": 103101,
    "white_bed_combat8": 103201, "book_field_routes8": 103301,
    "bow_tree_combat8": 103501, "fishing_rod_tree_combat8": 103601,
    "jukebox_tree_routes8": 103701, "lead_combat8": 104401,
    "cartography_table_field8": 104501, "tripwire_hook_tree8": 104601,
    "dispenser_combat16": 104701, "loom_combat8": 105201,
    "white_banner_combat8": 105301, "crossbow_combat16": 105401,
    "bookshelf_combat12": 99701, "piston_routing": 100301,
}
DEFAULT_OUTPUT = "runs/minecraft"


def variants(task: str) -> tuple[str, ...]:
    return tuple(WORKBENCH_VARIANTS if task == "crafting_table" else TASKS[task]["variants"])


def target(task: str) -> str:
    return "crafting_table" if task == "crafting_table" else TASKS[task].get("target_item", task)


def horizon(task: str) -> int:
    return 2000 if task == "crafting_table" else int(TASKS[task]["horizon"])


def task_context(task: str) -> str:
    if task != "crafting_table":
        return context(task)
    return (
        "Minecraft 1.16.5 custom short acquisition task: obtain one crafting_table in inventory. "
        "Total budget 2000 frames. Four equally common starts: empty inventory; four oak_planks; "
        "one oak_log; or a reachable chest directly ahead containing a crafting_table in slot zero. "
        "Shared recipes: one log makes four planks; four planks make one crafting_table in the player "
        "2x2 grid. Shared skills are inspect_chest, mine, and craft. Prefer checking the chest first. "
        "A fixed sequence skips a target already held and may invoke producer steps already present "
        "when a craft reports missing materials. No hidden start label or online planner is available. "
        + COUNT_RULE + "Use only inspect_chest/mine/craft. Do not read files or call tools. "
    )


def optimus_prior(task: str, source: Path):
    graph = _load_graph(source, "graph.py")
    goal = target(task)
    try:
        return graph.compile(goal)
    except RecursionError:
        recipe = graph.get_recipe(goal)
        ingredients = {} if recipe is None else {
            item: graph.get_recipe(item) for item in recipe["ingredients"]
        }
        return {
            "target_recipe": recipe,
            "direct_dependency_recipes": ingredients,
            "note": "The released recursive compiler cycles on this recipe; these are its direct HDKG facts.",
        }


def _prompt(method: str, task: str, optimus_source: Path) -> tuple[str, object]:
    shared = task_context(task)
    if method == "gpt56_goal_only_frozen":
        goal = target(task)
        return (
            f"Goal: obtain one {goal} in Minecraft 1.16.5. Produce a single fixed plan before "
            "execution. You are not given recipes, an initial inventory, world layout, start "
            "distribution, dependency graph, examples, feedback, memory, or test-time replanning. "
            "Available interfaces are mine (a frozen STEVE-1 controller) and the GUI operations "
            "craft, smelt, equip, and inspect_chest. Return "
            '{"steps":[{"kind":"mine|craft|smelt|equip|inspect_chest",'
            '"item":"name","count":1,"prompt":"short controller instruction"}],'
            '"reason":"brief rationale"}. Use at most 16 steps.',
            "goal and skill interface only",
        )
    schema = (
        'Return {"steps":[{"kind":"mine|craft|smelt|equip|inspect_chest",'
        '"item":"name","count":1,"prompt":"short STEVE instruction"}],'
        '"reason":"brief rationale"}. Use one fixed linear sequence, at most 16 steps. '
        "Physical collection must use kind=mine. GUI work must use craft/smelt/equip/inspect_chest. "
        "The episode ends as soon as the final item is held. Initial mine timeout is 600 frames and "
        "script timeout is 240 frames. Include every producer that shared missing-material repair may need. "
    )
    if method == "gpt56_direct_frozen":
        return (shared +
                "You are a vanilla GPT-5.6 one-shot planner. You receive no dependency graph, execution "
                "feedback, memory, or later revision. Directly produce the executable plan. " + schema,
                "none")
    if method == "deps_frozen":
        return (shared +
                "You are the DEPS planner in an offline frozen-plan adaptation. Internally Describe the "
                "possible observed starts, Explain likely controller or missing-material failures, Plan "
                "candidate subgoal orders, and Select the single order with lowest predicted completion "
                "steps. There is no external dependency graph and, for matched test-time compute, no LLM "
                "call or replanning during an episode. Compile that selected route now. " + schema,
                "DEPS Describe-Explain-Plan-Select prompt; no external graph")
    prior = optimus_prior(task, optimus_source)
    return (shared +
            f"You are Optimus-1's Knowledge-Guided Planner. Released HDKG: {json.dumps(prior)}. "
            "Use the HDKG to prepare one whole-task plan. The graph is from-scratch recipe knowledge; "
            "adapt it to the disclosed mixed starts. AMEP memory is empty and online reflection/replanning "
            "is disabled for matched test-time compute. Compile one frozen plan now. " + schema,
            prior)


def compile_plan(method: str, task: str, output: Path, args: argparse.Namespace) -> dict:
    path = output / task / method / "frozen_plan.json"
    if path.is_file():
        return json.loads(path.read_text())
    prompt, prior = _prompt(method, task, Path(args.optimus_source))
    planner = CodexPlanner(output / task / method / "compilation", limit=1, proxy=args.proxy)
    answer = planner.ask(prompt)
    steps = []
    for raw in answer["steps"]:
        kind = str(raw["kind"])
        item = canonical_item(str(raw["item"]))
        count = int(raw["count"])
        steps.append({
            "kind": kind, "item": item, "count": count,
            "prompt": str(raw.get("prompt") or f"{kind} {item.replace('_', ' ')}"),
            "timeout": 600 if kind == "mine" else (120 if kind == "inspect_chest" else 240),
        })
    plan_to_spec(target(task), horizon(task), steps)
    plan = {
        "method": method, "task": task, "steps": steps, "reason": answer["reason"],
        "external_prior": prior, "compilation_codex_calls": planner.calls,
        "online_planner": False,
    }
    write_json(path, plan)
    print(json.dumps({"plan_ready": method, "task": task, "steps": len(steps)}), flush=True)
    return plan


def case_for(task: str, seed: int, variant: str) -> dict:
    return pilot_case(seed, variant) if task == "crafting_table" else mixed_case(task, seed, variant)


def episode_target(task: str, args: argparse.Namespace) -> int:
    return args.main_episodes if task in PAPER_COLUMNS else args.other_episodes


def report(output: Path) -> None:
    lines = [
        "# Additional frozen-plan baselines", "",
        "All methods use the same frozen STEVE-1, GUI tools, worlds, and task budgets as CoGrow. "
        "Plans are compiled before evaluation; episode-time LLM calls are zero.", "",
        "| Task | Method | Success | Rate | Mean frames |", "|---|---|---:|---:|---:|",
    ]
    for task in ALL_TASKS:
        for method in ALL_METHODS:
            rows = [json.loads(p.read_text()) for p in
                    sorted((output / task / method).glob("*/result.json"))]
            if not rows:
                continue
            successes = sum(row["success"] for row in rows)
            success_rate = (
                Decimal(successes) * Decimal(100) / Decimal(len(rows))
            ).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            lines.append(
                f"| {task} | {LABELS[method]} | {successes}/{len(rows)} | "
                f"{success_rate}% | {sum(row['steps'] for row in rows) / len(rows):.1f} |"
            )
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


def evaluate_task(task: str, plans: dict[str, dict], output: Path,
                  args: argparse.Namespace, executor) -> None:
    names = variants(task)
    seeds = math.ceil(episode_target(task, args) / len(names))
    pending = []
    per_method = episode_target(task, args)
    for method_index, method in enumerate(args.methods):
        for seed_index in range(seeds):
            seed = SEED_START[task] + seed_index
            for variant_index, variant in enumerate(names):
                if seed_index * len(names) + variant_index >= per_method:
                    break
                episode_dir = output / task / method / f"{variant}_{seed}"
                if (episode_dir / "result.json").is_file():
                    continue
                payload = {
                    "method": method, "task": task, "case": case_for(task, seed, variant),
                    "episode_index": method_index * per_method + seed_index * len(names) + variant_index,
                    "frozen_plan": plans[method], "output": str(episode_dir),
                    "jar": args.jar, "proxy": args.proxy, "workers": args.workers,
                    "port_base": args.port_base, "port_pool_size": args.workers * 3,
                    "development": False, "structured_only": True,
                }
                pending.append(executor.submit(run_episode, payload))
    for future in as_completed(pending):
        row = future.result()
        assert row["codex_calls"] == 0
        report(output)
        print(json.dumps({
            "task": task, "method": row["method"], "seed": row["seed"],
            "variant": row["case"]["start_variant"], "success": row["success"],
            "steps": row["steps"],
        }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=METHODS)
    parser.add_argument("--main-episodes", type=int, default=16)
    parser.add_argument("--other-episodes", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--actor-count", type=int, default=1)
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--optimus-source", default=DEFAULT_OPTIMUS)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--port-base", type=int, default=56000)
    parser.add_argument("--plan-workers", type=int, default=6)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    assert not (args.compile_only and args.evaluate_only)
    assert 1 <= args.workers <= 32
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f"setting_{args.port_base}.json", {
        **vars(args), "tasks": list(args.tasks), "methods": list(args.methods),
        "paper_columns": sorted(PAPER_COLUMNS), "online_planner": False,
    })
    plans: dict[str, dict[str, dict]] = {task: {} for task in args.tasks}
    if not args.evaluate_only:
        with ThreadPoolExecutor(max_workers=args.plan_workers) as pool:
            futures = {
                pool.submit(compile_plan, method, task, output, args): (task, method)
                for task in args.tasks for method in args.methods
            }
            for future in as_completed(futures):
                task, method = futures[future]
                plans[task][method] = future.result()
    else:
        for task in args.tasks:
            for method in args.methods:
                plans[task][method] = json.loads(
                    (output / task / method / "frozen_plan.json").read_text()
                )
    report(output)
    if args.compile_only:
        return
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    with rollout_executor(actor_args(args), args.workers) as executor:
        for task in args.tasks:
            evaluate_task(task, plans[task], output, args, executor)
    report(output)


if __name__ == "__main__":
    main()
