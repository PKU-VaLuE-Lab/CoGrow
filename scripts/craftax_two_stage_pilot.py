"""Queue four 300M-step two-stage BEAT pilots after the matching formal runs finish."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from reproduce_craftax import ROOT, PPO, run_one

TASKS = ("unlock_gnomish_ladder", "enter_gnomish_mines")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    primary, output = args.primary.resolve(), args.output.resolve()
    settings = dict(PPO, total_frames=300_000_000)
    priors = output / "priors"
    priors.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        original = (ROOT / "assets/craftax/priors" / f"{task}.md").read_text()
        original = original.replace("BEAT starts from one broad leaf covering the complete route",
                                    "This pilot starts from the archived two-stage preparation-and-goal specification")
        original = ("Exploratory pilot: start from the supplied two-stage preparation-and-goal input, "
                    "with a 300M-transition total budget. Retain the existing learner and final goal.\n\n" + original)
        (priors / f"{task}.md").write_text(original)
        for seed in (0, 1):
            directory = output / task / f"s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "config.json").write_text(json.dumps(
                dict(settings, seed=seed, add_native_reward=True), indent=2) + "\n")
    (output / "protocol.txt").write_text(
        "Exploratory two-stage BEAT pilot; separate from the 800M single-leaf reproduction.\n"
        "Tasks: UnlockGnomishLadder and EnterGnomishMines; seeds 0 and 1.\n"
        "300M transitions from random initialization, archived strong_prior inputs.\n"
        "BEAT remains adaptive; this is not the fixed strong-prior PPO baseline.\n"
        "The existing second-stage frontier reset probability is 0.9.\n"
        "The input also supplies preparation shaping; this is not an isolated reset ablation.\n"
        "PPO settings and native-plus-spec rewards are otherwise unchanged.\n"
        "The learning-rate schedule decays over this shorter 300M budget.\n"
        "Select on 256 development worlds; final test uses 256 independent worlds per seed.\n"
        "The paper reference has an 800M budget and a different initialization.\n")

    def queued(task, seed, gpu):
        marker = f"FINISH task={task} seed={seed} exit_code=0"
        print(f"WAIT task={task} seed={seed} gpu={gpu}", flush=True)
        while marker not in (primary / "launch.log").read_text():
            time.sleep(30)
        return run_one(output, task, seed, gpu, settings,
                       ROOT / "assets/craftax/strong_prior" / f"{task}.json",
                       priors / f"{task}.md")

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(queued, task, seed, 4 + 2 * index + seed)
                   for index, task in enumerate(TASKS) for seed in (0, 1)]
        codes = [future.result() for future in futures]
    subprocess.run([sys.executable, str(ROOT / "scripts/report_craftax.py"),
                    "--output", str(output), "--label", "Two-stage BEAT pilot"], check=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
