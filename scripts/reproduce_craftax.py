"""Run the four Full Craftax BEAT tasks with seeds 0 and 1 on GPUs 0--7."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.craftax.parameters import PPO
from beat.craftax.run import TASKS


def run_one(output, task, seed, gpu, settings, skills, prior):
    directory = output / task / f"s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(settings, seed=seed, add_native_reward=task != "collect_diamond")
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    prefix = ["taskset", "-c", f"{gpu * 16}-{gpu * 16 + 15}", sys.executable, "-u"]
    command = prefix + ["-m", "beat.craftax.adaptive", "--config", str(config_path),
        "--skills", str(skills),
        "--output-dir", str(directory), "--planner-prior", str(prior),
        "--codex-model", "gpt-5.6-sol", "--codex-reasoning-effort", "xhigh",
        "--codex-proxy", os.environ.get("HTTPS_PROXY", "")]
    with (directory / "train.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log)
        print(f"START task={task} seed={seed} gpu={gpu} pid={process.pid}", flush=True)
        code = process.wait()
    if code == 0:
        command = prefix + ["-m", "beat.craftax.evaluate", "--manifest",
            str(directory / "best_manifest.json"), "--seed", str(80_000_000 + seed * 10_000),
            "--output", str(directory / "test.json")]
        with (directory / "evaluate.log").open("w") as log:
            code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=log).returncode
    print(f"FINISH task={task} seed={seed} exit_code={code}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    jobs = [(task, seed, gpu) for gpu, (task, seed) in
            enumerate((task, seed) for task in TASKS for seed in (0, 1))]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(run_one, output, task, seed, gpu, PPO,
            ROOT / "assets/craftax/initial" / f"{task}.json",
            ROOT / "assets/craftax/priors" / f"{task}.md") for task, seed, gpu in jobs]
        codes = [future.result() for future in futures]
    subprocess.run([sys.executable, str(ROOT / "scripts/report_craftax.py"),
                    "--output", str(output)], check=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
