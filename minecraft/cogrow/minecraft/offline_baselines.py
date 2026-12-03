"""Plan4MC / Reflexion shared-controller offline adaptations.

Thirty tasks, exactly 32 paired test cases each. Only the four held-out
development cases may feed compilation. Test artifacts never change.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from cogrow.minecraft.backend.rollout.episode_runtime import rollout_executor

from .extra_baselines import ALL_TASKS, SIMPLE, MEDIUM, HARD, SEED_START
from .extra_baselines import case_for, horizon, task_context, variants
from .methods import CodexPlanner, canonical_item
from .offline_agents import normalized_step
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode


METHODS = ("plan4mc_frozen", "reflexion_frozen")
LABELS = {"plan4mc_frozen": "Plan4MC-style frozen graph", "reflexion_frozen": "Reflexion-offline"}
OUTPUT = "runs/minecraft"
PAPER_TASKS = ("bucket", "iron_nugget", "bread", "shield_tree_routes8", "tripwire_hook_tree8",
               "white_bed", "jukebox_tree_routes8", "crossbow_combat16", "lantern")
REPORT_LOCK = threading.Lock()
TEST_EPISODES = 32


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def cases(task, split):
    """Exact counts; balanced variants, fixed random order independent of outcomes."""
    names = list(variants(task))
    rng = random.Random(SEED_START[task] + (730000 if split == "development" else 0))
    rng.shuffle(names)
    n = 4 if split == "development" else TEST_EPISODES
    seed_start = SEED_START[task] + (730000 if split == "development" else 0)
    return [case_for(task, seed_start + index // len(names), names[index % len(names)])
            for index in range(n)]


def feedback(rows):
    # No seed, scenario ID, setup command, or privileged scene metadata.
    return [{key: row[key] for key in ("success", "steps", "failure_reason", "initial_inventory",
             "final_inventory", "events", "memory", "code_trace") if key in row} for row in rows]


GRAPH_CONTRACT = '''
Generate a fixed Plan4MC-style consume/require/obtain skill graph. Inventory-based
recursive search selects prerequisite skills and recomputes after execution.
Return {"skills":[{"id":"unique_name","kind":"mine|craft|smelt","item":"produced_item",
"yield":1,"consume":{"ingredient":1},"require":{"reusable_tool":1},
"equip":"tool_or_empty_string","prompt":"one short skill instruction","timeout":600}],
"entry_steps":[{"kind":"inspect_chest","item":"item","count":1,
"prompt":"inspect chest","timeout":120}],"reason":"brief explanation"}.
The yield is items per recipe or collection batch, consume lists quantities spent,
require lists quantities retained (tools and stations). Production skills with no
dependencies use empty maps. Include all relevant intermediate resources. A graph
may have alternate producers for one item (e.g. block conversion or mining).
Keep inventory names consistent, use aggregate logs/planks where recipes allow.
Use the disclosed real recipes including output yields and smelting fuel. Equip
tools with the equip field, not fake inventory-producing equip skills. The shared
GUI craft skill places and recovers stations; require their item, not a nearby
pseudo-item. entry_steps may contain only chest inspection, executed once before
search. At runtime graph alternatives are ranked by plan length, ties use graph
order; two failed attempts disable that producer for the episode. There is no
learned graph update and no supplied hidden scenario ID. Use at most 40 skills.
'''

PLAN_CONTRACT = '''
Return {"steps":[{"kind":"mine|craft|smelt|equip|inspect_chest","item":"name",
"count":1,"prompt":"short STEVE instruction","timeout":600}],"reason":"brief rationale"}.
Use at most 16 steps. Counts are absolute inventory targets, not additional units.
Use the shared executor's satisfied-goal skipping and missing-material repair.
Include producers needed by that repair. Typical per-attempt timeouts: mine=600,
GUI=240, chest=120; the overall task horizon remains unchanged.
'''

def shared_context(task):
    return task_context(task) + "\nDo not write files or invoke tools. Return only the requested JSON."


def ask(task, method, stage, prompt, args):
    planner = CodexPlanner(Path(args.output) / task / method / "compilation" / stage,
                           limit=1, proxy=args.proxy)
    return planner.ask(prompt)


def normalize(method, task, answer):
    artifact = {**answer, "method": method, "task": task, "online_planner": False}
    if method == "plan4mc_frozen":
        for skill in artifact["skills"]:
            skill.update(normalized_step(skill, horizon(task)))
            skill["yield"] = int(skill["yield"])
            if skill["yield"] <= 0:
                raise ValueError("skill yield must be positive")
            for field in ("consume", "require"):
                skill[field] = {canonical_item(k): int(v) for k, v in skill.get(field, {}).items()}
        artifact["entry_steps"] = [normalized_step(row, horizon(task))
                                   for row in artifact.get("entry_steps", [])]
        if any(row["kind"] != "inspect_chest" for row in artifact["entry_steps"]):
            raise ValueError("graph entry steps must be chest inspections")
    elif method == "reflexion_frozen":
        artifact["steps"] = [normalized_step(row, horizon(task)) for row in artifact["steps"]]
    else:
        raise ValueError(method)
    return artifact


def initial_artifact(task, method, args):
    path = Path(args.output) / task / method / "initial.json"
    if path.is_file():
        return json.loads(path.read_text())
    context = shared_context(task)
    instruction = {"plan4mc_frozen": GRAPH_CONTRACT,
                   "reflexion_frozen": "Prepare the initial Reflexion actor plan. " + PLAN_CONTRACT}[method]
    artifact = normalize(method, task, ask(task, method, "initial", context + instruction, args))
    write_json(path, artifact)
    if method == "plan4mc_frozen":
        write_json(path.with_name("frozen.json"), artifact)
    print(json.dumps({"initial_ready": method, "task": task}), flush=True)
    return artifact


def final_artifact(task, method, initial, rows, args):
    path = Path(args.output) / task / method / "frozen.json"
    if path.is_file():
        return json.loads(path.read_text())
    context = shared_context(task)
    evidence = json.dumps(feedback(rows))
    if method == "reflexion_frozen":
        reflection = ask(task, method, "reflection", context +
            "Reflect on the observed initial-plan trials. Diagnose failures using actual outcomes and "
            "write concise reusable episodic memory for the next attempt. Do not invent new feedback. "
            f"Initial plan: {json.dumps(initial)}. Evidence: {evidence}. "
            'Return {"memory":["lesson grounded in feedback",...]}.', args)
        write_json(path.with_name("reflection.json"), reflection)
        prompt = (context + "Revise the fixed actor plan using this Reflexion episodic memory. "
                  + json.dumps(reflection) + " Initial plan: " + json.dumps(initial) + PLAN_CONTRACT)
    else:
        raise ValueError("Only Reflexion revises its plan from development feedback")
    artifact = normalize(method, task, ask(task, method, "final", prompt, args))
    write_json(path, artifact)
    print(json.dumps({"frozen_ready": method, "task": task,
                      "compile_error": artifact.get("compile_error")}), flush=True)
    return artifact


def batch(task, method, split, artifact, args, executor):
    rows, futures = [], []
    for index, case in enumerate(cases(task, split)):
        directory = Path(args.output) / task / method / split / f"case_{index:02d}"
        result = directory / "result.json"
        if result.is_file():
            rows.append(json.loads(result.read_text()))
            continue
        payload = {"method": method, "task": task, "case": case,
                   "episode_index": ALL_TASKS.index(task) * 100 + index + (32 if split == "development" else 0),
                   "output": str(directory), "jar": args.jar, "proxy": args.proxy,
                   "workers": args.workers, "port_base": args.port_base, "port_pool_size": args.workers * 3,
                   "development": split == "development", "save_feedback_frame": False,
                   "structured_only": True, "artifact": artifact}
        if method == "reflexion_frozen":
            payload["frozen_plan"] = artifact
        futures.append(executor.submit(run_episode, payload))
    for future in as_completed(futures):
        row = future.result()
        if split == "test" and row["codex_calls"] != 0:
            raise RuntimeError("test rollout invoked the high-level planner")
        rows.append(row)
        print(json.dumps({"completed": method, "task": task, "split": split,
                          "success": row["success"], "steps": row["steps"],
                          "seconds": row["wall_seconds"], "batch_done": len(rows)}), flush=True)
    write_json(Path(args.output) / task / method / split / "summary.json", {
        "episodes": len(rows), "successes": sum(row["success"] for row in rows),
        "mean_steps": statistics.mean(row["steps"] for row in rows),
        "mean_wall_seconds": statistics.mean(row["wall_seconds"] for row in rows),
        "online_calls": sum(row["codex_calls"] for row in rows)})
    return rows


def report(output):
    with REPORT_LOCK:
        table = []
        for method in METHODS:
            for task in ALL_TASKS:
                rows = [json.loads(path.read_text()) for path in sorted((output / task / method / "test").glob("*/result.json"))]
                if rows:
                    table.append({"method": method, "task": task, "episodes": len(rows),
                                  "successes": sum(row["success"] for row in rows),
                                  "success_rate": sum(row["success"] for row in rows) / len(rows),
                                  "mean_steps": statistics.mean(row["steps"] for row in rows),
                                  "mean_wall_seconds": statistics.mean(row["wall_seconds"] for row in rows)})
        with (output / "task_results.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=("method", "task", "episodes", "successes",
                                    "success_rate", "mean_steps", "mean_wall_seconds"))
            writer.writeheader()
            writer.writerows(table)
        lines = ["# Offline Minecraft adaptations", "",
                 f"Exactly {TEST_EPISODES} test cases per task; 4 separate development cases where used. "
                 "Frozen STEVE-1 and shared GUI tools. No test-time LLM.", "",
                 "| Method | Finished tasks | Test episodes | Simple | Medium | Hard | Overall |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        latex = []
        for method in METHODS:
            own = {row["task"]: row for row in table if row["method"] == method}
            def cell(task):
                row = own.get(task)
                return f"{100 * row['success_rate']:.1f}" if row and row["episodes"] == TEST_EPISODES else "--"
            def average(tasks, tex=False):
                if not all(task in own and own[task]["episodes"] == TEST_EPISODES for task in tasks):
                    return "--"
                rates = [100 * own[task]["success_rate"] for task in tasks]
                mean, sd = statistics.mean(rates), statistics.pstdev(rates)
                return (f"{mean:.1f}{{\\scriptsize$\\pm${sd:.1f}}}" if tex else f"{mean:.1f} ± {sd:.1f}")
            lines.append(f"| {LABELS[method]} | {sum(row['episodes'] == TEST_EPISODES for row in own.values())}/30 | "
                         f"{sum(row['episodes'] for row in own.values())}/{TEST_EPISODES * len(ALL_TASKS)} | "
                         + " | ".join(average(group) for group in (SIMPLE, MEDIUM, HARD, ALL_TASKS)) + " |")
            values = []
            for offset, group in zip((0, 3, 6), (SIMPLE, MEDIUM, HARD)):
                values.extend(cell(task) for task in PAPER_TASKS[offset:offset + 3])
                values.append(average(group, True))
            values.append(average(ALL_TASKS, True))
            latex.append("      " + LABELS[method] + "\n        & " + " & ".join(values) + r" \\")
        lines += ["", "| Task | Method | Successes / completed | Rate | Mean frames |",
                  "|---|---|---:|---:|---:|"]
        lines += [f"| {row['task']} | {row['method']} | {row['successes']}/{row['episodes']} | "
                  f"{100*row['success_rate']:.2f}% | {row['mean_steps']:.0f} |" for row in table]
        (output / "RESULTS.md").write_text("\n".join(lines) + "\n")
        (output / "main_table_rows.tex").write_text("\n".join(latex) + "\n")


def run_task(task, method, initial_future, args, executor):
    initial = initial_future.result()
    frozen = Path(args.output) / task / method / "frozen.json"
    if not frozen.is_file():
        rows = batch(task, method, "development", initial, args, executor)
        artifact = final_artifact(task, method, initial, rows, args)
    else:
        artifact = json.loads(frozen.read_text())
    batch(task, method, "test", artifact, args, executor)
    report(Path(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--actor-count", type=int, default=4)
    parser.add_argument("--actor-device", default="cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--plan-workers", type=int, default=6)
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--port-base", type=int, default=58000)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("workers must be 1..32")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report(output)
        return
    write_json(output / "setting.json", {**vars(args), "test_episodes_per_task": TEST_EPISODES,
               "development_episodes_per_task": 4, "test_online_llm": False,
               "evaluation": "shared-controller offline adaptations; not original full agents"})
    write_json(output / "cases.json", {task: {split: cases(task, split) for split in ("development", "test")}
                                      for task in args.tasks})
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.plan_workers) as compilers:
        initial = {(method, task): compilers.submit(initial_artifact, task, method, args)
                   for method in args.methods for task in args.tasks}
        if args.compile_only:
            for future in as_completed(initial.values()):
                future.result()
            return
        with rollout_executor(actor_args(args), args.workers) as executor:
            for method in args.methods:
                print(json.dumps({"method_start": method, "elapsed_hours": (time.monotonic()-started)/3600}), flush=True)
                # Multiple tasks share one bounded environment pool, without
                # idle task boundaries or extra environments for compilers.
                with ThreadPoolExecutor(max_workers=8) as coordinators:
                    futures = {coordinators.submit(run_task, task, method, initial[method, task], args, executor): task
                               for task in args.tasks}
                    errors = []
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as exc:
                            task = futures[future]
                            write_json(output / task / method / "run_error.json",
                                       {"error": f"{type(exc).__name__}: {exc}"})
                            errors.append(task)
                            print(json.dumps({"task_error": task, "method": method, "error": str(exc)}), flush=True)
                report(output)
                if errors:
                    raise RuntimeError(
                        f"{method} incomplete: {', '.join(errors)}; resume this method before the next"
                    )
                print(json.dumps({"method_finished": method, "errors": errors,
                                  "elapsed_hours": (time.monotonic()-started)/3600}), flush=True)
    report(output)
    print("BASELINE QUEUE FINISHED; inspect RESULTS.md and any run_error.json", flush=True)


if __name__ == "__main__":
    main()
