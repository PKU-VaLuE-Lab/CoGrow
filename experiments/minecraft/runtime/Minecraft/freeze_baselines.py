"""Compile development-only baseline experience into a fixed linear plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .methods import COUNT_RULE, SKILL_RULES, CodexPlanner, _load_graph, from_planner_step
from .root import plan_to_spec
from .runner import DEFAULT_OPTIMUS, DEFAULT_XENON
from .settings import OUTPUT, PILOT_TASKS, SPLIT_SEEDS, case_for


def development_evidence(directory: Path) -> dict:
    episodes = []
    for seed in SPLIT_SEEDS["development"]:
        episode = directory / str(seed)
        result = json.loads((episode / "result.json").read_text())
        episodes.append({
            "seed": seed, "success": result["success"], "steps": result["steps"],
            "events": result["events"],
            "initial_decision": json.loads((episode / "planner/call_01/codex_stdout.log").read_text()),
        })
    return {"memory": json.loads((directory / "development_memory.json").read_text()),
            "episodes": episodes}


def freeze(output: Path, track: str, method: str, task: str, proxy: str,
           optimus_source: Path, xenon_source: Path) -> Path:
    frozen_method = method + "_frozen"
    directory = output / track / frozen_method / task
    destination = directory / "frozen_plan.json"
    if destination.is_file():
        return destination
    evidence = development_evidence(output / track / method / task)
    prior = "No externally supplied dependency graph or human recipe plan."
    if track == "prior":
        graph = _load_graph(optimus_source if method == "optimus1" else xenon_source,
                            "graph.py" if method == "optimus1" else "relative_graph.py")
        prior = graph.compile(task) if method == "optimus1" else graph.compile(task, 1, {})
    planner = CodexPlanner(directory / "compilation", limit=1, proxy=proxy)
    result = planner.ask(
        f"Compile the following {method} DEVELOPMENT experience into one frozen linear Minecraft plan. "
        f"Goal: obtain one {task}. Every new world starts with empty inventory. "
        f"Total episode budget: {case_for(task, 0)['max_steps']} environment steps. "
        f"External prior: {json.dumps(prior)}. "
        + SKILL_RULES + COUNT_RULE +
        "Use the experience to correct unsuccessful plans, not to copy one world's ending state. "
        "No validation/test evidence is available. Do not inspect any other files or use online tools. "
        "Execution has no LLM, reflection, or replanning. It follows this fixed sequence. "
        "The shared executor can retry timed-out skills and reacquire missing materials using only "
        "producer skills already in this plan. Include all required tools, stations, and fuel. "
        "Do not invent branches, new skills, or a dependency graph supplied by a human. "
        f"Development evidence: {json.dumps(evidence)}. "
        'Return {"steps":[{"kind":"mine|craft|smelt|equip","item":"name",'
        '"count":1,"prompt":"short skill instruction"}]}.'
    )
    steps = [vars(from_planner_step(row)) for row in result["steps"]]
    plan_to_spec(task, case_for(task, 0)["max_steps"], steps)
    directory.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "method": frozen_method, "source_method": method, "task": task, "track": track,
        "development_seeds": list(SPLIT_SEEDS["development"]),
        "compilation_codex_calls": planner.calls, "steps": steps,
    }, indent=2) + "\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", default=PILOT_TASKS)
    parser.add_argument("--tracks", nargs="+", choices=("prior", "epr"), default=("prior", "epr"))
    parser.add_argument("--methods", nargs="+", choices=("optimus1", "xenon_star"),
                        default=("optimus1", "xenon_star"))
    parser.add_argument("--proxy", default="http://127.0.0.1:17891")
    parser.add_argument("--optimus-source", default=DEFAULT_OPTIMUS)
    parser.add_argument("--xenon-source", default=DEFAULT_XENON)
    args = parser.parse_args()
    for track in args.tracks:
        for method in args.methods:
            for task in args.tasks:
                print(freeze(Path(args.output), track, method, task, args.proxy,
                             Path(args.optimus_source), Path(args.xenon_source)), flush=True)


if __name__ == "__main__":
    main()
