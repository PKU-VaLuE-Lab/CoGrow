"""Queue all remaining paper methods after existing runs release each GPU."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "beat").symlink_to(args.primary.resolve(), target_is_directory=True)
    jobs = [(method, task, seed) for method in ("strong_prior", "arm_fm", "skillrl", "voyager")
            for task in TASKS for seed in (0, 1)]
    jobs += [(method, "shared", seed) for method in ("ppo", "pqn", "sac", "grpo", "weak_prior")
             for seed in (0, 1)]
    (output / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n")
    pending = Queue()
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        source = args.primary if gpu < 4 else args.pilot
        task, seed = TASKS[gpu // 2], gpu % 2
        marker = f"FINISH task={task} seed={seed} exit_code=0"
        print(f"WAIT gpu={gpu} source={source} task={task} seed={seed}", flush=True)
        while marker not in (source / "launch.log").read_text():
            time.sleep(30)
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
                   XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
        codes = []
        while True:
            try:
                method, task, seed = pending.get_nowait()
            except Empty:
                return codes
            directory = output / method / task / f"s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            command = ["taskset", "-c", f"{gpu * 16}-{gpu * 16 + 15}", sys.executable, "-u",
                       str(ROOT / "scripts/craftax_baseline_job.py"), "--method", method,
                       "--task", task, "--seed", str(seed), "--output", str(directory)]
            with (directory / "job.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log)
                print(f"START method={method} task={task} seed={seed} gpu={gpu} pid={process.pid}", flush=True)
                code = process.wait()
            print(f"FINISH method={method} task={task} seed={seed} gpu={gpu} exit_code={code}", flush=True)
            codes.append(code)
            if code:
                return codes
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, gpu) for gpu in range(8)]
        codes = [code for future in futures for code in future.result()]
    subprocess.run([sys.executable, str(ROOT / "scripts/report_craftax_all.py"),
                    "--output", str(output)], check=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
