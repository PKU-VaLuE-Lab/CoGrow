"""Feedback-matched Chain and frozen-Code ablations for the 30-task suite."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import as_completed
from copy import deepcopy
from pathlib import Path

from cogrow.minecraft.backend.rollout.episode_runtime import rollout_executor
from cogrow.tree.model import build_tree_index

from .code_agent import compile_controller
from .extra_baselines import (
    ALL_TASKS,
    HARD,
    MEDIUM,
    PAPER_COLUMNS,
    SEED_START,
    case_for,
    horizon,
    target,
    task_context,
    variants,
)
from .methods import CodexPlanner, canonical_item
from .mixed_pilot import evidence
from .agent import single_leaf
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode


METHODS = ("chain", "code")
DEFAULT_OUTPUT = "runs/minecraft"
CODE_CONTRACT = '''
Return a pure Python function as a JSON string. The complete source must have exactly this interface:

def next_skill(state):
    ...

The function returns either None when no useful action remains, or one dictionary
{"kind":"mine|craft|smelt|equip|inspect_chest", "item":"name", "count":1,
 "prompt":"short STEVE instruction", "timeout":600}.
`count` is the absolute desired inventory count. State contains only: task, target,
inventory (item->count, including aggregate logs and planks), visible_blocks,
nearby_mobs, history, last_error, episode_steps, and max_steps. Each history entry
contains kind, item, count, prompt, timeout, result, and, after a failure, error and
inventory. Use dictionary/list
operations, assignments, if/elif/else, and returns. Do not use imports, loops,
comprehensions, exceptions, classes, lambdas, file/network access, dunder names, or
external state. The program is called only at skill boundaries. It must inspect
inventory and history so it does not repeat a completed or failed action forever.
Physical collection/combat uses mine. Crafting, smelting, equipping, and chest
inspection use the corresponding GUI skill. Return source without Markdown fences.
'''


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _script_executor(phase: dict) -> dict:
    return {
        "type": "script",
        "skill": phase["kind"],
        "arguments": {"item": phase["item"], "count": int(phase["count"])},
    }


def normalize_chain_spec(task: str, answer: dict, revision: int) -> dict:
    phases = deepcopy(answer["phases"])
    for phase in phases:
        phase["item"] = canonical_item(str(phase["item"]))
        phase["count"] = int(phase["count"])
        phase["timeout_steps"] = min(horizon(task), max(40, int(phase["timeout_steps"])))
        if phase["kind"] not in {"mine", "craft", "smelt", "equip", "inspect_chest"}:
            raise ValueError(f"unsupported chain skill: {phase['kind']}")
        if phase["count"] <= 0:
            raise ValueError("chain count must be positive")
    tree = deepcopy(answer["tree"])
    phase_by_name = {phase["name"]: phase for phase in phases}
    for node in _walk(tree):
        if node["type"] not in {"seqand", "phase"}:
            raise ValueError("Chain permits only seqand and phase nodes")
        if node["type"] == "phase":
            phase = phase_by_name[node["phase"]]
            node["executor"] = (
                _script_executor(phase)
                if phase["kind"] in {"craft", "smelt", "equip", "inspect_chest"}
                else {"type": "rl"}
            )
    spec = {
        "schema_version": 4,
        "spec_mode": "tree",
        "curriculum_id": f"{task}_chain_r{revision}",
        "max_steps": horizon(task),
        "change_reason": answer["reason"],
        "phases": phases,
        "tree": tree,
    }
    index = build_tree_index(spec)
    if list(index.leaf_order) != [phase["name"] for phase in phases]:
        raise ValueError("chain phases must follow tree leaf order")
    if len(phases) > 16:
        raise ValueError("chain exceeds 16 leaves")
    return spec


def _walk(node: dict):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def revise_chain(
    task: str,
    current: dict,
    rows: list[dict],
    planner: CodexPlanner,
    revision: int,
) -> dict:
    answer = planner.ask(
        task_context(task)
        + "You are the feedback-matched Chain variant. Generate or revise one executable linear "
        "skill chain. You receive exactly the same development feedback as CoGrow, and may revise "
        "skill order, leaf instructions, quantities, and timeouts. The representation may contain "
        "only phase leaves and SeqAND nodes: XOR, selectors, branches, and hidden start labels are "
        "forbidden. Already-satisfied absolute inventory goals are skipped by the shared executor; "
        "missing-material repair may invoke producer leaves already present in the chain. Preserve "
        "working behavior and change it only when feedback supports a change. Use at most 16 leaves. "
        "Each phase is {name,kind,item,count,prompt,timeout_steps}. A phase node is "
        "{type:'phase',node_id,phase,executor:{type:'rl'}} for mine or uses the shared script executor. "
        "A sequence is {type:'seqand',node_id,name,description,children:[nodes...]}. "
        f"Current chain: {json.dumps(current)}. Feedback: {json.dumps(evidence(rows))}. "
        'Return only {"phases":[...],"tree":{...},"reason":"change and evidence"}.'
    )
    return normalize_chain_spec(task, answer, revision)


def revise_code(
    task: str,
    current: dict | None,
    rows: list[dict],
    planner: CodexPlanner,
    revision: int,
) -> dict:
    answer = planner.ask(
        task_context(task)
        + "You are the frozen-Code variant. Write or revise a complete high-level skill controller. "
        "Unlike CoGrow, you are not restricted to SeqAND/XOR or the tree condition DSL; decide freely "
        "which shared skill to call from the observable state and prior skill outcomes. During final "
        "evaluation this source is frozen and no language model is called. Preserve working behavior "
        "and use the feedback only to fix observed failures. "
        + CODE_CONTRACT
        + f"Current artifact: {json.dumps(current)}. Feedback: {json.dumps(evidence(rows))}. "
        'Return only {"source":"complete Python source","reason":"change and evidence"}.'
    )
    source = str(answer["source"]).strip()
    compile_controller(source)
    return {
        "method": "code",
        "task": task,
        "revision": revision,
        "source": source,
        "reason": str(answer["reason"]),
        "online_planner": False,
    }


def episode_count(task: str, args: argparse.Namespace) -> int:
    return args.simple_episodes if task not in MEDIUM + HARD else args.other_episodes


def batch(
    task: str,
    method: str,
    revision: int,
    artifact: dict,
    output: Path,
    args: argparse.Namespace,
    executor,
) -> list[dict]:
    names = variants(task)
    seeds = math.ceil(episode_count(task, args) / len(names))
    group = output / task / method / f"r{revision}"
    futures, rows = [], []
    for seed_index in range(seeds):
        seed = SEED_START[task] + seed_index
        for variant_index, variant in enumerate(names):
            if seed_index * len(names) + variant_index >= episode_count(task, args):
                break
            episode_dir = group / f"{variant}_{seed}"
            result_path = episode_dir / "result.json"
            if result_path.is_file():
                rows.append(json.loads(result_path.read_text()))
                continue
            payload = {
                "method": method,
                "task": task,
                "case": case_for(task, seed, variant),
                "episode_index": seed_index * len(names) + variant_index,
                "output": str(episode_dir),
                "jar": args.jar,
                "steve": args.steve,
                "proxy": args.proxy,
                "workers": args.workers,
                "port_base": args.port_base,
                "port_pool_size": args.workers * 3,
                "development": True,
                "structured_only": True,
            }
            if method == "chain":
                payload["cogrow_spec"] = artifact
            else:
                payload["code_artifact"] = artifact
            futures.append(executor.submit(run_episode, payload))
    for future in as_completed(futures):
        row = future.result()
        if row["codex_calls"] != 0:
            raise ValueError("structure-ablation evaluation made an online Codex call")
        rows.append(row)
        print(json.dumps({
            "task": task, "method": method, "revision": revision,
            "seed": row["seed"], "variant": row["case"]["start_variant"],
            "success": row["success"], "steps": row["steps"],
            "finished": len(rows),
        }), flush=True)
    write_json(group / "summary.json", {
        "episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "mean_steps": sum(row["steps"] for row in rows) / len(rows),
    })
    return rows


def select_revision(task_dir: Path, method: str, rounds: int) -> int:
    scores = []
    for revision in range(rounds):
        summary = json.loads((task_dir / method / f"r{revision}" / "summary.json").read_text())
        scores.append((summary["successes"], -summary["mean_steps"], -revision, revision))
    return max(scores)[-1]


def report(output: Path) -> None:
    lines = [
        "# Minecraft structure ablation", "",
        "Chain permits feedback-revised SeqAND only. Code is a feedback-revised pure Python skill "
        "controller. Both are frozen during every rollout and make zero episode-time Codex calls.", "",
        "| Task | Method | Selected revision | Success | Mean frames |", "|---|---|---:|---:|---:|",
    ]
    for task in ALL_TASKS:
        for method in METHODS:
            selected = output / task / method / "selected.json"
            if not selected.is_file():
                continue
            revision = int(json.loads(selected.read_text())["revision"])
            summary = json.loads((output / task / method / f"r{revision}" / "summary.json").read_text())
            success_percent = 100 * summary["successes"] / summary["episodes"]
            lines.append(
                f"| {task} | {method} | r{revision} | {summary['successes']}/{summary['episodes']} "
                f"({success_percent + 1e-9:.1f}%) | {summary['mean_steps']:.1f} |"
            )
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n")


def run_method(
    task: str,
    method: str,
    output: Path,
    args: argparse.Namespace,
    executor,
) -> None:
    task_dir = output / task
    planner = CodexPlanner(task_dir / method / "revisions", limit=args.rounds, proxy=args.proxy)
    rows: list[dict] = []
    current: dict | None = single_leaf(target(task), horizon(task)) if method == "chain" else None
    for revision in range(args.rounds):
        artifact_path = task_dir / method / f"artifact_r{revision}.json"
        if artifact_path.is_file():
            current = json.loads(artifact_path.read_text())
            planner.calls = revision + 1
        else:
            current = (
                revise_chain(task, current, rows, planner, revision)
                if method == "chain"
                else revise_code(task, current, rows, planner, revision)
            )
            write_json(artifact_path, current)
        rows = batch(task, method, revision, current, output, args, executor)
        report(output)
    selected_revision = select_revision(task_dir, method, args.rounds)
    selected_artifact = json.loads(
        (task_dir / method / f"artifact_r{selected_revision}.json").read_text()
    )
    write_json(task_dir / method / "selected.json", {
        "revision": selected_revision,
        "artifact": selected_artifact,
        "selection": "highest development success; mean steps then earlier revision break ties",
    })
    report(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--simple-episodes", type=int, default=32)
    parser.add_argument("--other-episodes", type=int, default=16)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--actor-count", type=int, default=2)
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--port-base", type=int, default=60000)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 1 <= args.actor_count <= args.workers:
        parser.error("workers and actor-count are out of range")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "setting.json", {
        **vars(args),
        "tasks": list(args.tasks),
        "methods": list(args.methods),
        "paper_columns": sorted(PAPER_COLUMNS),
        "online_planner": False,
    })
    environment = Path(sys.executable).resolve().parents[1]
    if (environment / "bin" / "java").is_file():
        os.environ["JAVA_HOME"] = str(environment)
        os.environ["PATH"] = f"{environment / 'bin'}:{os.environ['PATH']}"
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    with rollout_executor(actor_args(args), args.workers) as executor:
        for task in args.tasks:
            for method in args.methods:
                run_method(task, method, output, args, executor)
                print(json.dumps({"task_complete": task, "method": method}), flush=True)
    report(output)
    print("ALL REQUESTED STRUCTURE ABLATIONS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
