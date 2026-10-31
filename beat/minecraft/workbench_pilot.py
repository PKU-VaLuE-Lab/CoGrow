"""Three training-free BEAT development rounds; no held-out evaluation or online LLM."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import as_completed
from copy import deepcopy
from pathlib import Path

from beat.minecraft.backend.rollout.episode_runtime import rollout_executor
from beat.tree.model import build_tree_index

from .methods import COUNT_RULE, CodexPlanner, canonical_item
from .agent import single_leaf
from .runner import DEFAULT_JAR, DEFAULT_STEVE, actor_args, run_episode


OUTPUT = "runs/minecraft"
VARIANTS = {"empty": {}, "planks": {"oak_planks": 4}, "log": {"oak_log": 1}, "chest": {}}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def pilot_case(seed: int, variant: str) -> dict:
    return {"benchmark": "optimus_shared", "setting_profile": "optimus_shared",
            "task_name": "crafting_table", "task_id": "crafting_table",
            "task_type": "wood", "group": "wood", "target_item": "crafting_table",
            "target_count": 1, "cond_scale": 6.0, "max_steps": 2000,
            "world_seed": int(seed), "config_seed": int(seed),
            "preferred_spawn_biome": "plains",
            "workbench_mixed": True, "start_variant": variant,
            "initial_inventory": dict(VARIANTS[variant]),
            "instruction": "obtain one crafting table"}


def revise(spec: dict, rows: list[dict], planner: CodexPlanner, round_index: int) -> dict:
    evidence = [{key: row[key] for key in
                 ("seed", "spec_id", "success", "steps", "initial_inventory", "events",
                  "final_inventory", "failure_reason", "retries", "repairs")}
                for row in rows]
    answer = planner.ask(
        "You organize BEAT's reusable Minecraft skills. Goal: obtain one crafting_table in inventory. "
        "This is a training-free development pilot with frozen STEVE-1 and GUI scripts. "
        "Total episode horizon is 2000 frames, including scripts. No online planner runs in episodes. "
        "Four equally common starts: empty inventory; four oak_planks; one oak_log; empty inventory "
        "with a reachable single chest directly in front containing a crafting_table in its first slot. "
        "Prefer checking a nearby chest before spending time gathering/crafting. All starts have the same "
        "initial camera direction. You do NOT observe screenshots, scenario IDs, seeds, chest contents, "
        "or world coordinates at execution: routing may read only actual inventory. "
        "The inspection tool itself tries a real GUI interaction; it does not know the scenario label. "
        "Shared task/recipe knowledge: 1 log crafts 4 planks; 4 planks craft 1 crafting_table "
        "in the player 2x2 grid, without an existing workbench. Any wood species is valid. "
        "Shared skills: mine logs with STEVE prompt 'chop down the tree' (or a short single-behavior "
        "alternative); craft planks; craft crafting_table; inspect_chest with item=crafting_table,count=1. "
        "inspect_chest is a GUI script: try opening the block in reach under the crosshair, take the "
        "first container slot if a GUI opens, close the GUI; otherwise finish cheaply with a no-container "
        "event. It completes even if no item is obtained. Then use inventory to decide what remains. "
        "Crafting scripts report exact missing materials. Existing producer leaves can be used to repair "
        "missing materials. Repeated identical mining leaves reset STEVE state and are not useful splits. "
        + COUNT_RULE +
        "Use seqand, xor, phase nodes. Each seqand/xor needs node_id,name,description,children. "
        "XOR uses selector={type:'minestudio_condition',condition:{type:'inventory_count_at_least',"
        "items:['logs'],count:1}}; true selects child 0, false child 1. Generic inventory keys logs/planks "
        "are available. Conditions may compose inventory tests with all/any (conditions list) or not "
        "(condition). Do not route using task_field, scenario labels or Python code. "
        "Each phase leaf needs node_id,phase,executor. For mine use executor={type:'rl'}; for scripts "
        "use executor={type:'script',skill:kind,arguments:{item:item,count:count}}. Phase names must be "
        "unique across the whole tree, including separate branches. phases must follow tree leaf order. "
        "Each phase has name,kind,item,count,prompt,timeout_steps. Kind is mine|craft|inspect_chest. "
        "Allowed items: logs, planks, crafting_table. GUI leaf text is descriptive, not a STEVE command. "
        "Leaf timeouts are per attempt, not portions whose sum must equal 2000. Keep the tree compact. "
        "Preserve working routes; an unchanged spec is allowed. "
        "If the tree structure is unchanged, return tree=null instead of copying its nested JSON. "
        "Infer improvements from successes AND failures of the exact spec_id in the evidence, "
        "not just one unlucky world. "
        "No held-out validation/test is used. Do not read files, call tools, or access the network. "
        f"Current spec: {json.dumps(spec)}. Development feedback: {json.dumps(evidence)}. "
        'Return only {"phases":[...],"tree":{...},"reason":"what changed and why"}.'
    )
    updated = deepcopy(spec)
    updated.update(phases=answer["phases"], tree=answer["tree"] if answer["tree"] is not None else spec["tree"], max_steps=2000,
                   curriculum_id=f"workbench_mixed_r{round_index}",
                   change_reason=answer["reason"])
    for phase in updated["phases"]:
        phase["item"] = canonical_item(phase["item"])
        assert phase["kind"] in {"mine", "craft", "inspect_chest"}
        assert phase["item"] in {"logs", "planks", "crafting_table"}
        assert int(phase["count"]) > 0
        phase["timeout_steps"] = min(2000, max(120, int(phase["timeout_steps"])))
    index = build_tree_index(updated)
    assert list(index.leaf_order) == [phase["name"] for phase in updated["phases"]]
    def inventory_only(condition: dict) -> None:
        kind = condition["type"]
        assert kind in {"inventory_count_at_least", "all", "any", "not"}
        if kind in {"all", "any"}:
            for child in condition["conditions"]:
                inventory_only(child)
        elif kind == "not":
            inventory_only(condition["condition"])
    for node in index.nodes.values():
        if node["type"] == "xor":
            assert node["selector"]["type"] == "minestudio_condition"
            inventory_only(node["selector"]["condition"])
    return updated


def summarize(output: Path, completed: list[dict], specs: list[dict]) -> None:
    lines = ["# 工作台混合起点：BEAT 快速开发实验", "",
             "冻结 STEVE-1；2000 帧/episode；仅开发反馈修订，无 PPO、无独立验证/测试。",
             "四种起点均衡；箱内已有工作台，因此成功定义是获得物品，不全是从零合成。",
             "Codex 不接收图片；episode 内大模型调用为 0。不同轮复用同一组开发世界，不能据此声明泛化提升。", "",
             "| 轮次 | 起点 | 成功/完成 | 平均步数（含失败） |", "|---|---|---:|---:|"]
    for round_index in sorted({row["round"] for row in completed}):
        for variant in (*VARIANTS, "all"):
            rows = [row for row in completed if row["round"] == round_index
                    and (variant == "all" or row["case"]["start_variant"] == variant)]
            if rows:
                lines.append(f"| r{round_index} | {variant} | {sum(r['success'] for r in rows)}/{len(rows)} "
                             f"| {sum(r['steps'] for r in rows) / len(rows):.1f} |")
    for spec in specs:
        lines.extend(["", f"## {spec['curriculum_id']}", "", spec["change_reason"], "", "```text"])
        phase_by_name = {phase["name"]: phase for phase in spec["phases"]}
        def render(node: dict, depth: int = 0):
            if node["type"] == "phase":
                p = phase_by_name[node["phase"]]
                lines.append("  " * depth + f"{p['name']}: {p['kind']} {p['item']} x{p['count']} "
                             f"[timeout={p['timeout_steps']}; {p['prompt']}]")
            else:
                selector = f" {json.dumps(node['selector']['condition'])}" if node["type"] == "xor" else ""
                lines.append("  " * depth + node["type"] + selector)
                for child in node["children"]:
                    render(child, depth + 1)
        render(spec["tree"])
        lines.append("```")
    (output / "progress.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seeds-per-variant", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--actor-device", default="cuda:0")
    parser.add_argument("--steve", default=DEFAULT_STEVE)
    parser.add_argument("--jar", default=DEFAULT_JAR)
    parser.add_argument("--proxy", default="")
    parser.add_argument("--port-base", type=int, default=38000)
    args = parser.parse_args()
    assert 1 <= args.workers <= 32
    os.environ["MINESTUDIO_MAX_RESETTING_ENV_COUNT"] = "8"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "setting.json", {**vars(args), "variants": VARIANTS, "max_steps": 2000,
               "setup_settle_frames": 10, "online_planner": False,
               "codex_images": False, "evaluation": "development_only"})
    planner = CodexPlanner(output / "revisions", limit=args.rounds, proxy=args.proxy)
    spec = single_leaf("crafting_table", 2000)
    completed, specs, rows = [], [], []
    with rollout_executor(actor_args(args), args.workers) as executor:
        for round_index in range(args.rounds):
            path = output / f"spec_r{round_index}.json"
            if path.is_file():
                spec = json.loads(path.read_text())
                planner.calls = round_index + 1
            else:
                spec = revise(spec, rows, planner, round_index)
                write_json(path, spec)
            specs.append(spec)
            summarize(output, completed, specs)
            futures, rows = {}, []
            for seed_index in range(args.seeds_per_variant):
                seed = 81001 + seed_index
                for variant_index, variant in enumerate(VARIANTS):
                    case = pilot_case(seed, variant)
                    episode_dir = output / f"round_{round_index}" / f"{variant}_{seed}"
                    result_path = episode_dir / "result.json"
                    if result_path.is_file():
                        rows.append(json.loads(result_path.read_text()))
                        continue
                    payload = {"method": "beat", "task": "crafting_table", "case": case,
                        "episode_index": seed_index * 4 + variant_index, "beat_spec": spec,
                        "output": str(episode_dir), "jar": args.jar, "proxy": args.proxy,
                        "development": True, "save_feedback_frame": False, "structured_only": True,
                        "port_base": args.port_base, "port_pool_size": args.workers * 3,
                        "workers": args.workers}
                    futures[executor.submit(run_episode, payload)] = (seed, variant)
            for future in as_completed(futures):
                row = future.result()
                assert row["codex_calls"] == 0
                rows.append(row)
                partial = completed + [{**r, "round": round_index} for r in rows]
                summarize(output, partial, specs)
                print(json.dumps({"round": round_index, "seed": row["seed"],
                    "variant": row["case"]["start_variant"], "success": row["success"],
                    "steps": row["steps"], "finished": len(rows)}, ensure_ascii=False), flush=True)
            completed.extend({**row, "round": round_index} for row in rows)
            summarize(output, completed, specs)
            write_json(output / f"round_{round_index}_summary.json", {
                "successes": sum(row["success"] for row in rows), "episodes": len(rows),
                "codex_calls_total": planner.calls, "spec_id": spec["curriculum_id"]})
    print("All development rounds completed; see progress.md", flush=True)


if __name__ == "__main__":
    main()
