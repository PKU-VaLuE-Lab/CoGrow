"""Train and independently evaluate one released Full Craftax baseline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.parameters import PPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--codex-model", default="gpt-6.1-sol")
    parser.add_argument("--codex-reasoning-effort", default="xhigh")
    parser.add_argument("--total-frames", type=int, default=800_000_000)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    def run(module, arguments, filename):
        with (output / filename).open("w") as log:
            subprocess.run([sys.executable, "-u", "-m", module, *map(str, arguments)],
                           cwd=ROOT, stdout=log, stderr=log, check=True)
    if args.method in ("ppo", "pqn", "sac", "grpo", "weak_prior"):
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
        if args.total_frames != 800_000_000 and args.method in ("ppo", "pqn", "weak_prior"):
            run("beat.craftax.selected_native", ["--method", args.method, "--seed", args.seed,
                "--output", output, "--total-frames", args.total_frames], "train.log")
            return
        run("beat.craftax.native_experiment", ["--method", args.method, "--seed", args.seed,
            "--output", output], "train.log")
        return
    config = dict(PPO, seed=args.seed, total_frames=args.total_frames,
                  add_native_reward=args.method != "strong_prior" or args.task != "collect_diamond")
    config_path = output / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    planner = ["--codex-model", args.codex_model,
               "--codex-reasoning-effort", args.codex_reasoning_effort,
               "--codex-proxy", os.environ.get("HTTPS_PROXY", "")]
    if args.method == "strong_prior":
        spec = ROOT / "assets/craftax/strong_prior" / f"{args.task}.json"
        run("beat.craftax.train", ["--config", config_path, "--skills", spec,
            "--output-dir", output], "train.log")
    elif args.method == "arm_fm":
        machine = output / "inputs/machine.json"
        run("beat.craftax.baselines.arm_fm.generate", ["--task", args.task,
            "--output", machine, "--generation-dir", output / "inputs/planner", *planner], "generate.log")
        run("beat.craftax.baselines.arm_fm.train", ["--task", args.task,
            "--config", config_path, "--machine", machine, "--output-dir", output], "train.log")
    else:
        import importlib
        generator = importlib.import_module(f"beat.craftax.baselines.{args.method}.generate")
        paths = generator.prepare(args.task, output)
        spec = paths["bank" if args.method == "skillrl" else "library"]
        run(f"beat.craftax.baselines.{args.method}.train", ["--task", args.task,
            "--config", config_path, "--skills", paths["spec" if args.method == "skillrl" else "skills"],
            "--output-dir", output, "--skill-bank" if args.method == "skillrl" else "--library",
            spec, "--planner-prior", paths["prior"], *planner], "train.log")
    test_seed = 80_000_000 + args.seed * 10_000
    if args.method == "arm_fm":
        best = json.loads((output / "best_manifest.json").read_text())
        run("beat.craftax.baselines.arm_fm.evaluate", ["--checkpoint", best["latest_checkpoint"],
            "--machine", machine, "--config", config_path, "--task", args.task,
            "--episodes", 256, "--seed", test_seed, "--output", output / "test.json"], "evaluate.log")
    else:
        run("beat.craftax.evaluate", ["--manifest", output / "best_manifest.json",
            "--seed", test_seed, "--output", output / "test.json"], "evaluate.log")


if __name__ == "__main__":
    main()
