"""Run one paper experiment with fixed algorithm settings."""
from __future__ import annotations

import argparse
import ast
import importlib
import json
import subprocess
import sys
from pathlib import Path

from cogrow import ASSETS, ROOT
from .parameters import PPO
from .native_parameters import PARAMETERS

TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
METHODS = ("cogrow", "ppo", "pqn", "sac", "grpo", "weak_prior", "strong_prior", "arm_fm", "skillrl", "voyager")


def native_command(method, seed, output):
    algorithm = "ppo" if method == "weak_prior" else method
    script = ROOT / "third_party/craftax_baselines" / f"{algorithm}.py"
    values = dict(PARAMETERS[algorithm], SEED=seed, OUTPUT_DIR=str(output), USE_WANDB=False)
    if method == "weak_prior":
        values["WEAK_PRIOR_SPEC"] = str(ASSETS / "craftax/weak_prior.json")
    arguments = []
    for node in ast.walk(ast.parse(script.read_text())):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        flag = node.args[0].value
        key = flag.lstrip("-").upper()
        if key not in values:
            continue
        value = values[key]
        action = next((ast.unparse(k.value) for k in node.keywords if k.arg == "action"), "")
        if "BooleanOptionalAction" in action:
            arguments.append(flag if value else "--no-" + flag[2:])
        elif action in ("'store_true'", '"store_true"'):
            if value:
                arguments.append(flag)
        elif action in ("'store_false'", '"store_false"'):
            if not value:
                arguments.append(flag)
        else:
            arguments.extend((flag, str(value)))
    return [sys.executable, str(script), *arguments]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-manifest")
    parser.add_argument("--initial-spec", type=Path)
    parser.add_argument("--planner-prior", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.method in ("ppo", "sac", "grpo", "weak_prior"):
        # Native-reward learners report all four tasks from one shared policy.
        subprocess.run(native_command(args.method, args.seed, output), check=True)
        return
    if args.method == "pqn":
        from .pqn import run
        run(args.seed, output)
        return
    output.mkdir(parents=True, exist_ok=True)
    config = dict(PPO, seed=args.seed, add_native_reward=args.task != "collect_diamond")
    if args.method in ("arm_fm", "skillrl", "voyager"):
        config["add_native_reward"] = True
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    spec = ASSETS / "craftax" / ("strong_prior" if args.method == "strong_prior" else "initial") / f"{args.task}.json"
    if args.initial_spec:
        spec = args.initial_spec.resolve()
    common = ["--config", str(config_path), "--skills", str(spec), "--output-dir", str(output)]
    if args.resume_manifest:
        common.extend(("--resume-manifest", args.resume_manifest))
    if args.method in ("cogrow", "strong_prior"):
        module = importlib.import_module("cogrow.craftax.adaptive" if args.method == "cogrow" else "cogrow.craftax.train")
        if args.method == "cogrow":
            prior = args.planner_prior or ASSETS / "craftax/priors" / f"{args.task}.md"
            common.extend(("--planner-prior", str(prior)))
        module.run(module.build_parser().parse_args(common))
        return
    directory = output / "inputs"
    generator = importlib.import_module(f"cogrow.craftax.baselines.{args.method}.generate")
    if args.method == "arm_fm":
        machine = directory / "machine.json"
        if not machine.exists():
            generator.main(["--task", args.task, "--output", str(machine), "--generation-dir", str(directory / "planner")])
        module = importlib.import_module("cogrow.craftax.baselines.arm_fm.train")
        module.main(["--task", args.task, "--config", str(config_path), "--machine", str(machine), "--output-dir", str(output)])
    else:
        paths = generator.prepare(args.task, output)
        module = importlib.import_module(f"cogrow.craftax.baselines.{args.method}.train")
        common[common.index("--skills") + 1] = paths["spec" if args.method == "skillrl" else "skills"]
        option = "--skill-bank" if args.method == "skillrl" else "--library"
        artifact = paths["bank" if args.method == "skillrl" else "library"]
        module.main([*common, "--task", args.task, option, artifact, "--planner-prior", paths["prior"]])


if __name__ == "__main__":
    main()
