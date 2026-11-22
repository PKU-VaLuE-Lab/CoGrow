"""Recent Minecraft methods, explicitly shared-controller adaptations.

Reuse the current 30-task protocol, including its deterministic evaluation case
generator. Development feedback never includes the main-table evaluation cases.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback

from self_evolution.core.codex import run_codex_json
from self_evolution.components.rl.backends.minestudio.rollout.episode_runtime import rollout_executor
from .eval_main_baselines import REPRESENTATIVES, table_values, fmt
from .extra_baselines import ALL_TASKS, SIMPLE, MEDIUM, SEED_START, case_for, variants, task_context, target
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode
from .paths import EXPERIMENT_ROOT, RUNS_ROOT


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bar_static_frozen", "psn_frozen", "mineevolve_frozen")
DEFAULT_METHODS = METHODS[:2]
LABELS = {"bar_static_frozen": r"BAR-static (2025)$^{\dagger}$~\citep{du2025bar}",
          "psn_frozen": r"PSN (2026)$^{\dagger}$~\citep{psn2026}",
          "mineevolve_frozen": r"MineEvolve (2026)$^{\dagger}$~\citep{xie2026mineevolve}"}
ENTRIES = [{"task": t, "tier": "Simple" if t in SIMPLE else "Medium" if t in MEDIUM else "Hard"}
           for t in ALL_TASKS]
PAPER_TASKS = tuple(t for _, tasks in REPRESENTATIVES for t in tasks)
REPORT_LOCK = threading.Lock()
PLANNER_SLOTS = threading.BoundedSemaphore(2)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def make_cases(task, split, count):
    # Exactly the ordering used by rl_bottleneck.episode_cases, including the
    # uneven 32-case allocation for twelve-variant tasks.
    offset = 3_000_000 if split == "evaluation" else 9_000_000
    names = variants(task)
    return [case_for(task, SEED_START[task] + offset + i // len(names), names[i % len(names)])
            for i in range(count)]


def common_inventory(task):
    inventories = [case_for(task, SEED_START[task], name)["initial_inventory"]
                   for name in variants(task)]
    for inventory in inventories:
        inventory["planks"] = sum(v for k, v in inventory.items() if k.endswith("_planks"))
        inventory["logs"] = sum(v for k, v in inventory.items()
                                if k.endswith(("_log", "_wood", "_stem", "_hyphae")))
    return {item: min(inv.get(item, 0) for inv in inventories)
            for item in inventories[0] if all(inv.get(item, 0) > 0 for inv in inventories)}


def validate_goal(task, method, artifact):
    key = "target" if method == "bar_static_frozen" else "goal"
    if artifact.get(key) != target(task):
        raise ValueError(f"{method} {task}: planner changed the immutable benchmark target")


def planner(task, method, args, *, repair_attempt=0, validation_error=""):
    def ask(stage, prompt):
        directory = args.output / method / task / "compilation" / stage
        if repair_attempt:
            base = directory.parent
            previous = (directory if repair_attempt == 1 else
                        base / f"validation_retry_{repair_attempt - 1}" / stage) / "answer.json"
            directory = base / f"validation_retry_{repair_attempt}" / stage
            prompt += ("\nA prior attempt did not pass structural validation. Correct the following "
                       "interface error without changing the task or accessing any evaluation data: "
                       + validation_error)
            if previous.is_file():
                prompt += "\nPrevious answer for this stage: " + previous.read_text()
        answer = directory / "answer.json"
        if answer.is_file():
            return json.loads(answer.read_text())
        directory.mkdir(parents=True, exist_ok=True)
        prompt += ("\nDo not invoke tools, inspect files, or access other results. "
                   "Use only the provided task facts and development evidence. "
                   "Return exactly the requested JSON object, without Markdown.")
        (directory / "prompt.txt").write_text(prompt)
        with PLANNER_SLOTS:
            result = run_codex_json(prompt, repo_root=ROOT, output_dir=directory,
                                    model=args.model, reasoning_effort=args.reasoning_effort,
                                    proxy=args.proxy, timeout_seconds=900,
                                    session_dir=directory / "session")
        write_json(answer, result)
        return result
    return ask


def compile_validated(task, method, args, build):
    """Only repair interface-invalid outputs; never use evaluation performance."""
    versions, errors = {}, {}
    last_stage = None

    def ask(stage, prompt):
        nonlocal last_stage
        last_stage = stage
        callback = planner(task, method, args, repair_attempt=versions.get(stage, 0),
                           validation_error="; ".join(errors.get(stage, [])))
        return callback(stage, prompt)

    while True:
        try:
            artifact = build(ask)
            validate_goal(task, method, artifact)
            return artifact
        except (ValueError, KeyError, TypeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
            if last_stage is None or versions.get(last_stage, 0) >= 2:
                raise
            versions[last_stage] = versions.get(last_stage, 0) + 1
            errors.setdefault(last_stage, []).append(error)
            print(json.dumps({"structural_validation_retry":versions[last_stage],"stage":last_stage,
                              "task":task,"method":method,"error":error}),flush=True)


def evaluate(task, method, artifact, split, stage, job_index, executor, args):
    count = args.episodes if split == "evaluation" else args.development_episodes
    cases = make_cases(task, split, count)
    directory = args.output / method / task / stage
    rows, futures = [], {}
    for index, case in enumerate(cases):
        output = directory / f"{case['start_variant']}_{case['config_seed']}"
        result = output / "result.json"
        if result.is_file():
            rows.append(json.loads(result.read_text()))
            continue
        payload = {
            "method": method, "task": task, "artifact": artifact, "frozen_plan": artifact,
            "case": case, "episode_index": job_index * 10000 + (0 if split == "evaluation" else 1000) + index,
            "output": str(output), "jar": args.jar, "proxy": "", "workers": args.workers,
            "port_base": args.port_base, "port_pool_size": args.workers * 3,
            "development": split != "evaluation", "structured_only": True, "save_feedback_frame": False,
        }
        futures[executor.submit(run_episode, payload)] = output
    for future in as_completed(futures):
        row = future.result()
        if row["codex_calls"] != 0:
            raise ValueError("Frozen evaluator unexpectedly invoked an online planner")
        rows.append(row)
        print(json.dumps({"episode_complete": method, "task": task, "stage": stage,
                          "finished": len(rows), "total": count, "success": row["success"],
                          "steps": row["steps"], "seconds": row["wall_seconds"]}), flush=True)
    summary = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
               "environment_steps": sum(r["steps"] for r in rows), "online_llm_calls": 0,
               "case_source": "reconstructed from rl_bottleneck deterministic case recipe",
               "split": split}
    summary["success_rate"] = summary["successes"] / summary["episodes"]
    write_json(directory / "summary.json", summary)
    rows.sort(key=lambda row: (row["case"]["start_variant"], row["case"]["config_seed"]))
    return rows


def update_table(path, completed, methods=DEFAULT_METHODS):
    """Preserve all measured old rows; fill only complete new task summaries."""
    text = path.read_text()
    start, end = text.index("\nGPT-5.6~") + 1, text.index(r"\bottomrule")
    rows = []
    for block in text[start:end].strip().split("\n\n"):
        if block.lstrip().startswith(r"\multicolumn"):
            continue
        parts = block.strip().split("&")
        if len(parts) != 11:
            continue
        values = []
        for cell in parts[1:]:
            nums = re.findall(r"\d+\.\d+", cell)
            values.append((nums[0], nums[1] if len(nums) > 1 else None) if nums else (None, None))
        rows.append((parts[0].strip(), values))
    for method in methods:
        label = LABELS[method]
        values = table_values(ENTRIES, {t: s for (m,t),s in completed.items() if m == method})
        index = next((i for i,(name,_) in enumerate(rows) if name == label), None)
        if index is None:
            index = next(i for i,(name,_) in enumerate(rows) if name.startswith("ECHO"))
            rows.insert(index, (label, values))
        else:
            rows[index] = label, values
    ranks = [sorted({float(v[i][0]) for _,v in rows if v[i][0] is not None}, reverse=True)[:2]
             for i in range(10)]
    def cell(value, index):
        mean, sd = value
        if mean is None:
            return "--"
        if float(mean) == ranks[index][0]:
            mean = (r"\mathbf{" if sd else r"\textbf{") + mean + "}"
        elif len(ranks[index]) > 1 and float(mean) == ranks[index][1]:
            mean = r"\underline{" + mean + "}"
        return "$" + mean + r"^{\pm " + sd + "}$" if sd else mean
    body, ours = [], False
    for label, values in rows:
        if label.startswith("ECHO") and not ours:
            body.append(r"\multicolumn{11}{l}{\cellcolor[HTML]{FEF1F1}\textbf{\textit{Ours}}} \\")
            ours = True
        body.append(label + "\n" + "\n".join("    & " + cell(v,i) for i,v in enumerate(values)) + r" \\")
    text = text[:start] + "\n\n".join(body) + "\n\n" + text[end:]
    note = (r"$^{\dagger}$BAR-static, PSN, and MineEvolve are shared-controller, frozen-evaluation adaptations "
            "using STEVE-1 and the common GUI executor, not end-to-end reproductions of the original systems. "
            "Empty cells denote unfinished or adapter-incompatible 32-episode evaluations. "
            "New evaluation cases use the original deterministic seed/start "
            "recipe; the historical raw world snapshots were unavailable on this host. "
            "New planners use gpt-6-luna (max), so planning backbones are not matched to historical "
            "GPT-5.6 runs. BAR-static uses no development rollouts; PSN uses four paired cases "
            "before and after one repair pass. MineEvolve uses the same four-plus-four development "
            "budget, freezing task-local skill/remedy memories and repair candidates before evaluation; "
            "it does not reproduce online knowledge induction or cross-task accumulation. "
            "BAR-static cannot express the mixed-source lantern and powered-rail tasks in this "
            "adapter; their missing cells are not zero-success measurements.")
    text = text.replace("task initializations, and interaction budgets", "task initializations, and test-time interaction budgets")
    if r"$^{\dagger}$BAR-static" in text:
        start_note = text.index(r"$^{\dagger}$BAR-static")
        end_note = text.index("}\n\\label", start_note)
        text = text[:start_note] + note + text[end_note:]
    else:
        text = text.replace("results, respectively.}", "results, respectively. " + note + "}")
    path.write_text(text)


def report(args):
    completed, counts = {}, []
    for method in args.methods:
        for entry in ENTRIES:
            path = args.output / method / entry["task"] / "evaluation" / "summary.json"
            if not path.is_file():
                continue
            s = json.loads(path.read_text())
            counts.append({"method":method, "task":entry["task"], "tier":entry["tier"],
                           "successes":s["successes"], "episodes":s["episodes"],
                           "success_rate_percent":100*s["success_rate"]})
            if s["episodes"] == 32:
                completed[method,entry["task"]] = s
    with (args.output / "task_results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=("method","task","tier","successes","episodes","success_rate_percent"))
        writer.writeheader(); writer.writerows(counts)
    summary = {"completed_32_episode_task_method_pairs":len(completed),
               "requested_task_method_pairs":len(args.tasks)*len(args.methods),
               "methods":{m:table_values(ENTRIES,{t:s for (method,t),s in completed.items() if method==m})
                          for m in args.methods}}
    write_json(args.output / "summary.json", summary)
    if args.episodes == 32 and not args.compile_only:
        update_table(args.table, completed, args.methods)


def run_task(task, method, job_index, executor, args):
    directory = args.output / method / task
    ask = planner(task, method, args)
    frozen = directory / "frozen.json"
    if frozen.is_file():
        artifact = json.loads(frozen.read_text())
    elif method == "bar_static_frozen":
        from .recent_bar import compile_bar
        artifact = compile_validated(task, method, args, lambda ask:
            compile_bar(task, task_context(task), ask,
                        initial_inventory=common_inventory(task), goal=target(task)))
        validate_goal(task, method, artifact)
        write_json(frozen, artifact)
    else:
        if method == "psn_frozen":
            from .recent_psn import initial_psn, update_psn, accept_refactor
            initial_builder = lambda ask: initial_psn(task, task_context(task), ask)
            update_builder = lambda artifact, rows, ask: update_psn(artifact, rows, ask, seed=SEED_START[task])
        else:
            from .recent_mineevolve import initial_mineevolve, update_mineevolve, accept_mineevolve
            initial_builder = lambda ask: initial_mineevolve(task, task_context(task), ask, goal=target(task))
            update_builder = update_mineevolve
            accept_refactor = accept_mineevolve
        initial = directory / "initial.json"
        if initial.is_file():
            artifact = json.loads(initial.read_text())
        else:
            artifact = compile_validated(task, method, args, initial_builder)
            validate_goal(task, method, artifact)
            write_json(initial, artifact)
        validate_goal(task, method, artifact)
        if args.compile_only:
            return
        old_rows = evaluate(task,method,artifact,"development","development_initial",job_index,executor,args)
        candidate_path = directory / "candidate.json"
        if candidate_path.is_file():
            candidate = json.loads(candidate_path.read_text())
        else:
            candidate = compile_validated(task, method, args, lambda ask:
                update_builder(artifact,old_rows,ask))
            validate_goal(task, method, candidate)
            write_json(candidate_path,candidate)
        validate_goal(task, method, candidate)
        new_rows = evaluate(task,method,candidate,"development","development_candidate",job_index,executor,args)
        artifact = accept_refactor(artifact,candidate,old_rows,new_rows)
        write_json(frozen,artifact)
    validate_goal(task, method, artifact)
    if args.compile_only:
        return
    evaluate(task,method,artifact,"evaluation","evaluation",job_index,executor,args)
    with REPORT_LOCK:
        report(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS_ROOT/"recent_baselines_20261029")
    parser.add_argument("--table", type=Path, default=EXPERIMENT_ROOT/"paper/table/minecraft_main_table_u00_u25.tex")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(PAPER_TASKS)+[t for t in ALL_TASKS if t not in PAPER_TASKS])
    parser.add_argument("--workers", type=int, choices=range(1,17), default=16)
    parser.add_argument("--task-workers", type=int, choices=range(1,5), default=2)
    parser.add_argument("--episodes", type=int, choices=range(1,33), default=32)
    parser.add_argument("--development-episodes", type=int, default=4)
    parser.add_argument("--actor-count", type=int, default=2)
    parser.add_argument("--actor-device", default="cuda:0,cuda:1")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--port-base", type=int, default=62000)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--reasoning-effort", default="max")
    parser.add_argument("--proxy", default="http://127.0.0.1:7891")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        report(args); return
    write_json(args.output/"setting.json", {**vars(args),"output":str(args.output),"table":str(args.table),
        "evaluation_seed_offset":3_000_000,"development_seed_offset":9_000_000,
        "case_source":"reconstructed from original rl_bottleneck deterministic case recipe; old raw snapshots unavailable",
        "online_llm_calls":0,"adaptations":True,"cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES")})
    started=time.monotonic()
    runtime=actor_args(args)
    runtime.rollout_vpt_actor_batch_size=16
    jobs=[(task,method) for task in args.tasks for method in args.methods]
    errors = []
    with nullcontext(None) if args.compile_only else rollout_executor(runtime,args.workers) as executor:
        with ThreadPoolExecutor(max_workers=args.task_workers) as pool:
            futures={pool.submit(run_task,t,m,i,executor,args):(t,m) for i,(t,m) in enumerate(jobs)}
            for future in as_completed(futures):
                task,method=futures[future]
                try:
                    future.result()
                except Exception:
                    errors.append({"task":task,"method":method,"error":traceback.format_exc()})
                    write_json(args.output/"errors.json", errors)
                    print(json.dumps({"task_failed":task,"method":method,"error":errors[-1]["error"]}),flush=True)
                    continue
                print(json.dumps({"task_complete":task,"method":method,"elapsed_seconds":round(time.monotonic()-started)}),flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} task/method jobs failed; details in {args.output / 'errors.json'}")
    write_json(args.output/"errors.json", [])
    print(json.dumps({"all_complete":True,"tasks":len(jobs),"compile_only":args.compile_only}),flush=True)


if __name__ == "__main__":
    main()
