"""Summarize matched fresh-world weak-prior online BEAT evaluations."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.holdout import EPISODES, WORLD_SEEDS, validate_result, validate_world_seeds

ONLINE = ROOT / "runs/beat_online_weak_prior_20261019"
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
BASELINES = ("beat", "ppo", "pqn", "sac", "grpo", "weak_prior", "strong_prior", "arm_fm", "skillrl", "voyager")
DISPLAY = {"beat": "BEAT fixed", "beat_prior_engineered": "BEAT prior engineered",
           "online": "BEAT online", "fixed": "BEAT weak fixed",
           "previous_online": "BEAT previous online"}

def read_results(directory, world_seeds=WORLD_SEEDS):
    rows = {}
    for path in directory.rglob("*.json"):
        try:
            result = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if "worlds" not in result or "successes" not in result:
            continue
        validate_result(result, world_seeds)
        container = path.parent.parent.name
        method = (container if container in {"online", "fixed", "beat_prior_engineered", "previous_online"}
                  else result["method"])
        key = method, result["task"], int(result["holdout_index"])
        if key in rows:
            raise ValueError(f"duplicate evaluation key: {key}")
        if path.parent.name != result["task"]:
            raise ValueError(f"task metadata mismatch: {path}")
        expected_seed = int(result["holdout_index"])+(2 if method == "beat_prior_engineered" else 0)
        if result["training_seed"] != expected_seed:
            raise ValueError(f"unexpected training seed: {path}")
        rows[key] = result
    return rows


def training_rows(root=ONLINE):
    curves = {}
    for arm in ("online", "fixed"):
        for task in TASKS:
            for seed in (0, 1):
                manifest_path = root / arm / task / f"s{seed}" / "manifest.json"
                if not manifest_path.exists():
                    manifest_path = root / arm / task / f"s{seed}" / "best_manifest.json"
                if not manifest_path.exists():
                    continue
                manifest = json.loads(manifest_path.read_text())
                history = manifest.get("root_goal_history", [])
                curves[arm, task, seed] = [(int(r["total_frames"]), float(r["success_rate"]))
                                           for r in history]
    return curves


def paired_test(left, right):
    for key in ("world_seed", "episodes", "task", "max_steps"):
        if left[key] != right[key]:
            raise ValueError(f"paired evaluations differ in {key}")
    first = sorted(left["worlds"], key=lambda w: w["episode_index"])
    second = sorted(right["worlds"], key=lambda w: w["episode_index"])
    if [w["episode_index"] for w in first] != [w["episode_index"] for w in second]:
        raise ValueError("paired evaluations must use identical world indices")
    a = np.asarray([w["success"] for w in first], dtype=bool)
    b = np.asarray([w["success"] for w in second], dtype=bool)
    if len(a) != len(b):
        raise ValueError("paired evaluations must use identical episode counts")
    wins = int(np.sum(a & ~b))
    losses = int(np.sum(~a & b))
    return wins, losses, float(binomtest(wins, wins + losses, 0.5).pvalue) if wins+losses else 1.0


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order)-rank)*pvalues[index]))
        adjusted[index] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, default=ONLINE / "final_tests")
    parser.add_argument("--output", type=Path, default=ONLINE / "report")
    parser.add_argument("--training-root", type=Path, default=ONLINE)
    parser.add_argument("--world-seeds", nargs=2, type=int, default=WORLD_SEEDS)
    parser.add_argument("--previous-online-root", type=Path)
    args = parser.parse_args()
    world_seeds = validate_world_seeds(args.world_seeds)
    previous_online_root = args.previous_online_root.resolve() if args.previous_online_root is not None else None
    if previous_online_root == args.training_root.resolve():
        parser.error("Previous online reference must be a distinct study")
    comparators = (*BASELINES, "beat_prior_engineered", "fixed",
                   *(("previous_online",) if previous_online_root is not None else ()))
    methods = [*comparators, "online"]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_results(args.evaluations, world_seeds)
    if previous_online_root is None and any(key[0] == "previous_online" for key in rows):
        raise ValueError("Previous online results require --previous-online-root; they cannot be silently excluded")
    for (method, task, index), result in rows.items():
        if method == "previous_online":
            selected = previous_online_root / "online" / task / f"s{index}" / "best_manifest.json"
            declared = result.get("best_manifest")
            if not isinstance(declared, str) or not declared or Path(declared).resolve() != selected.resolve():
                raise ValueError("Previous online result does not match the declared selected policy")
    curves = training_rows(args.training_root)

    frame_rows = []
    for (arm, task, seed), points in curves.items():
        for frames, rate in points:
            frame_rows.append(dict(arm=arm, task=task, seed=seed, total_frames=frames,
                                   success_rate=rate))
    with (args.output / "learning_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("arm", "task", "seed", "total_frames", "success_rate"))
        writer.writeheader(); writer.writerows(frame_rows)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    colors = {"online": "#0072B2", "fixed": "#777777"}
    for ax, task in zip(axes.flat, TASKS):
        for arm in ("fixed", "online"):
            series = [curves[arm, task, seed] for seed in (0, 1) if (arm, task, seed) in curves]
            if not series:
                continue
            grid = np.array(sorted({x for points in series for x, _ in points}), dtype=float)
            aligned = np.asarray([np.interp(grid, [x for x,_ in points], [y for _,y in points])
                                  for points in series])
            mean = aligned.mean(axis=0)
            sd = aligned.std(axis=0, ddof=1) if len(series)>1 else np.zeros_like(mean)
            ax.plot(grid/1e6, mean, color=colors[arm], label=DISPLAY[arm])
            ax.fill_between(grid/1e6, np.maximum(0,mean-sd), np.minimum(1,mean+sd),
                            color=colors[arm], alpha=0.14)
        ax.set_title(task.replace("_", " ").title())
        ax.grid(alpha=0.25); ax.set_ylim(0,1)
    for ax in axes[-1,:]: ax.set_xlabel("Training frames (millions)")
    for ax in axes[:,0]: ax.set_ylabel("Fresh root development success")
    axes[0,0].legend(loc="best")
    fig.suptitle("Weak prior: online BEAT vs same-start fixed control (mean ± seed SD)")
    fig.tight_layout()
    fig.savefig(args.output / "learning_curves.png", dpi=180)
    plt.close(fig)

    summary = []
    for task in TASKS:
        for method in methods:
            rates = [rows[(method,task,h)]["success_rate"] for h in (0,1)
                     if (method,task,h) in rows]
            if rates:
                summary.append(dict(method=method, task=task, holdouts=len(rates),
                    mean_success_rate=float(np.mean(rates)),
                    seed_holdout_sd=float(np.std(rates,ddof=1)) if len(rates)>1 else 0.0,
                    successes=sum(rows[(method,task,h)]["successes"] for h in (0,1) if (method,task,h) in rows),
                    episodes=sum(rows[(method,task,h)]["episodes"] for h in (0,1) if (method,task,h) in rows)))
    with (args.output / "final_success_rates.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys() if summary else
            ("method","task","holdouts","mean_success_rate","seed_holdout_sd","successes","episodes"))
        writer.writeheader(); writer.writerows(summary)

    comparisons=[]
    for task in TASKS:
        online=[rows.get(("online",task,h)) for h in (0,1)]
        if not all(online): continue
        for method in comparators:
            other=[rows.get((method,task,h)) for h in (0,1)]
            if not all(other): continue
            per=[paired_test(online[h],other[h]) for h in (0,1)]
            comparisons.append(dict(task=task, online_vs=method,
                online_successes=sum(x["successes"] for x in online),
                comparator_successes=sum(x["successes"] for x in other),
                worlds=len(online[0]["worlds"])+len(online[1]["worlds"]),
                online_world_wins=sum(x[0] for x in per), online_world_losses=sum(x[1] for x in per),
                exact_p=binomtest(sum(x[0] for x in per),sum(x[0]+x[1] for x in per),0.5).pvalue
                if sum(x[0]+x[1] for x in per) else 1.0))
    if comparisons:
        adjusted=holm(np.asarray([x["exact_p"] for x in comparisons]))
        for row,p in zip(comparisons,adjusted): row["holm_adjusted_p"]=float(p)
    with (args.output / "paired_comparisons.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=comparisons[0].keys() if comparisons else
            ("task","online_vs","online_successes","comparator_successes","worlds",
             "online_world_wins","online_world_losses","exact_p","holm_adjusted_p"))
        writer.writeheader(); writer.writerows(comparisons)

    # Plot every paper method beside both weak-start controls and the earlier
    # hand-selected BEAT reference so the SOTA comparison is directly visible.
    fig, axes=plt.subplots(2,2,figsize=(17,10),sharey=True)
    methods_to_plot=methods
    labels={"online":"BEAT online","fixed":"BEAT weak fixed",
            "beat":"Original BEAT","beat_prior_engineered":"Earlier BEAT",
            "previous_online":"Previous online BEAT"}
    palette={"online":"#0072B2","fixed":"#999999","beat":"#D55E00",
             "beat_prior_engineered":"#009E73","previous_online":"#CC79A7"}
    for ax,task in zip(axes.flat,TASKS):
        present=[]; means=[]; errs=[]; cols=[]
        task_summary={r["method"]:r for r in summary if r["task"]==task}
        for index,method in enumerate(methods_to_plot):
            if method not in task_summary: continue
            present.append(method); item=task_summary[method]
            means.append(item["mean_success_rate"]*100)
            errs.append(item["seed_holdout_sd"]*100/np.sqrt(max(1,item["holdouts"])))
            cols.append(palette.get(method,plt.cm.tab20(index % 20)))
        positions=np.arange(len(present))
        ax.bar(positions,means,yerr=errs,color=cols,capsize=3)
        ax.set_xticks(positions,[labels.get(m,m) for m in present],rotation=55,ha="right",fontsize=8)
        ax.set_title(task.replace("_"," ").title()); ax.grid(axis="y",alpha=0.25)
        ax.set_ylim(0,100)
        for x,y in zip(positions,means): ax.text(x,y+1.2,f"{y:.1f}%",ha="center",fontsize=8)
    for ax in axes[:,0]: ax.set_ylabel("Final success on 2 × 1024 fresh worlds (%)")
    fig.suptitle("Full Craftax: weak-start online BEAT and fixed-method references")
    fig.tight_layout()
    fig.savefig(args.output / "final_success_rates.png",dpi=180)
    plt.close(fig)

    complete = all((method,task,h) in rows for method in methods
                   for task in TASKS for h in (0,1))
    training_complete = True
    training_inputs = [(args.training_root, arm) for arm in ("online", "fixed")]
    if previous_online_root is not None:
        training_inputs.append((previous_online_root, "online"))
    for training_root, arm in training_inputs:
        for task in TASKS:
            for seed in (0, 1):
                path = training_root / arm / task / f"s{seed}" / "manifest.json"
                if not path.exists():
                    training_complete = False
                    continue
                manifest = json.loads(path.read_text())
                training_complete &= (manifest["status"] == "total_budget_exhausted"
                                      and manifest["total_frames"] == 799_997_952
                                      and manifest.get("continuation_is_exact", False))
    complete &= training_complete
    beats_every_comparator = {
        task: bool(complete and all(next((r["mean_success_rate"] for r in summary if r["task"]==task and r["method"]=="online"),-1)
                  > next((r["mean_success_rate"] for r in summary if r["task"]==task and r["method"]==m),2)
                  for m in comparators))
        for task in TASKS}
    report={"complete":complete,"evaluations":len(rows),"expected_evaluations":len(methods)*len(TASKS)*2,
        "training_complete_without_weight_only_restarts":training_complete,
        "tasks":TASKS,"world_seeds":list(world_seeds),"episodes_per_policy":1024,
        "learning_runs":len(curves),"comparisons":len(comparisons),
        "comparison_methods":list(comparators),
        "previous_online_root":str(previous_online_root) if previous_online_root is not None else None,
        "scope":"Matched four-task Full Craftax comparison in this repository; paired tests condition on the two selected policies, not population-level training-seed uncertainty.",
        "online_beats_every_comparator_by_task":beats_every_comparator,
        "online_beats_every_fixed_method_by_task":beats_every_comparator}
    (args.output/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__": main()
