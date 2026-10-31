#!/usr/bin/env python3
"""Bounded CPU queue for lightweight native robotics studies.

Run this foreground process in a user systemd unit with KillMode=control-group.
It owns and waits every trainer process, including its training/evaluation
simulators. Defaults use at most 15 for robosuite or nine for RoboCasa.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beat.robotics.selection import CANCELLED_EXIT_CODE, cancel_unselected, selected_seeds

TASKS = ("Lift", "Door")
ROBOCASA_TASKS = ("CloseDrawer", "OpenDrawer")
METHODS = ("beat", "fixed", "ppo", "sac")
ENVIRONMENT = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "MUJOCO_GL": "egl",
               "PATH": str(Path.home() / ".local/bin") + ":" + os.environ.get("PATH", "/usr/bin:/bin")}
PROTOCOL = """Lightweight robosuite continuous-control transfer

Native robosuite 1.5.2 Panda Lift and Door, OSC_POSE, state observations, 20 Hz.
This is neither a RoboCasa reproduction nor a BEHAVIOR-1K result. All methods
use the same native task/reset distribution and native success predicate.

Methods: online BEAT, fixed BEAT with its unchanged one-leaf native-dense start,
PPO with native sparse reward, and SAC with native dense reward. Seeds 0, 1, 2.
Each run receives 524288 training interactions, four training environments and
one evaluation environment. At most three concurrent jobs => 15 simulators.
CPU only; OMP/MKL/OpenBLAS threads are limited to one. No initial designed phase
sequence; BEAT may adapt using training and development evidence. The shared
PPO policy uses 128-wide layers and at most three phase heads; SAC uses a
128-by-128 actor/critic. This small budget/architecture is not the full Craftax
budget. Episode horizon is 300 control steps versus robosuite's native default
1000; all methods terminate an episode early on native success. The planner is
gpt-6-luna with reasoning effort max, replacing final Craftax's sol/xhigh.
Discrete-action PQN has not been transferred to continuous actions.
Training interaction budgets are matched, not optimizer-update counts. SAC uses
train_freq=1, gradient_steps=-1 (one gradient update per new transition),
learning_starts=10000, batch_size=256 and replay buffer capacity 100000. PPO
uses 256 steps per environment per rollout, four epochs and batch_size=256.

As in the final Craftax evaluation protocol: three independent training seeds;
stochastic-policy development evaluation; checkpoint chosen by highest raw
development success with the earliest checkpoint retained on ties; independent
fresh-reset final test seeds and no test feedback to planning. Development uses
32 episodes every 32768 training steps; final test uses 256 episodes per seed.
Evaluation interactions are additional to the training budget and are recorded
in events.jsonl/final_test.json as environment_steps. Development reset seeds
are 70000000+10000*training_seed; fresh test seeds are 120000000+10000*training_seed.
Every episode increments the evaluation seed by its episode index.

Any entry replay/focus scheduling must be read from the run's final settings
and planner decisions. If enabled, entries are actual reached simulator states,
used only during training; final evaluation always uses native fresh resets.
Root and first-leaf training also always use fresh native resets. Only later
phases may replay naturally reached entries, retaining the elapsed episode clock.
The lightweight focus queue graduates using measured training condition success
(at least 8 episodes and rate >= 0.3) or a training allocation of budget/8, then
returns to root. This differs from Craftax's conditional development evaluation;
it must not be described as the identical conditional-evaluation protocol.

Curves use only development frames measured in all three seeds, with sample
standard deviation (ddof=1); no interpolation, missing-seed substitution, or
invented zero. Final tables aggregate fresh-test success across all three seeds
only. Incomplete groups display --. These are native success rates, not shaped
reward or intermediate-phase completion. No claim of SOTA follows from the
protocol alone. Run settings and event logs record the actual implemented controls.
"""


def robocasa_protocol(args):
    seeds = ", ".join(map(str, args.seeds))
    seed_description = (f"one training seed ({seeds})" if len(args.seeds) == 1 else
                        f"{len(args.seeds)} independent training seeds ({seeds})")
    curve_description = ("single-seed measured development success; no across-seed SD"
                         if len(args.seeds) == 1 else
                         "matched measured frames across selected seeds, mean +/- sample SD")
    return f"""RoboCasa 1.0.1 lightweight state-based RL transfer

Tasks: CloseDrawer and OpenDrawer, native PandaOmron / OSC_POSE with all 12
action dimensions retained. One predeclared kitchen layout/style (1,1), native
objaverse-only object registry (including task distractors), no generative
textures, native hard resets and native success predicates; registry horizons (450 and
750 control steps). No cameras, demonstrations, pretrained policies or scripted
actions. The installed sources and runtime versions are recorded separately.
This is a fixed-scene privileged-state task subset, not the official visual
RoboCasa365 leaderboard or a multi-scene generalization result.

All methods receive identical proprioception, drawer/handle/joint measurements
and reach/grasp/goal features. The original task reward is sparse success.
BEAT starts with one native_goal leaf: native weight 1, reach/goal potential
weights 0.5 each, grasp and phase bonus zero, shaping scale 1. This common
geometry prior is designed before training, not learned online. It specifies
no ordered phase curriculum. Fixed PPO and SAC receive exactly this same fixed
prior; sparse PPO receives only native task reward. All task success reports
use the unmodified native predicate, never potential or phase completion.

Methods: online BEAT, PPO + fixed prior, PPO native sparse, SAC + fixed prior.
Seeds {seeds}; {args.total_steps} training interactions each. Each trainer owns
{args.num_envs} training simulators and one evaluation simulator; at most
{args.jobs} trainers / {args.jobs * (args.num_envs + 1)} simulators. CPU only,
one BLAS/Torch thread per process. PPO arms share seed/initialization/128-wide
three-head capacity, n_steps=256 per environment, batch=256, epochs=4,
lr=2e-4, gamma=.99, GAE=.8, entropy=.01, clip=.2. SAC uses 128x128,
lr=3e-4, gamma=.99, replay=100000, learning_starts=10000, batch=256,
train_freq=1 and gradient_steps=-1 (one update per new transition).

Online planner: Luna max, asynchronous, first review at budget/16, maximum
12 calls, minimum interval 3.75% of budget measured from application, last call
start at 87.5% of budget. It sees only current-run training/development and
original task facts/source. It can revise bounded potential/phase rewards,
split/merge at most three sequential heads, adjust declared learning controls
and request fresh-reset training focus. No simulator-entry replay is enabled:
full RoboCasa fixture/controller snapshot replay has not been validated.
Focus graduates after >=8 training episodes with >=.3 completion or budget/8.
This differs from Craftax's conditional-development graduation and replay.

Evaluation scope: {seed_description}. Final Craftax evaluation principles retained:
fixed fresh-reset stochastic development cohorts, best raw development success
with earliest tie selection, saved matching policy/curriculum/config, and fresh
held-out final episodes without test feedback. Development: 32 episodes every
32768 training interactions, seed base70000000+10000*training_seed. Final: 256
episodes per seed, base120000000+10000*training_seed. Evaluation interactions
are additional and recorded separately. No return-best or test-based selection.
Training budget/network size/task interface are lightweight adaptations, not
the full Craftax hyperparameters or discrete-action baseline implementations.

Curves: {curve_description}.
No interpolation or substitution of missing seeds. Final success tables require
all selected seeds. PNG/PDF and CSV/LaTeX reports regenerate as jobs finish.
No SOTA or online-control advantage is assumed before seeing these comparisons.
"""


def command(args, task, method, seed):
    cmd = [str(args.python), "-m", "beat.robotics.train", "--benchmark", args.benchmark, "--task", task,
            "--method", method, "--seed", str(seed), "--output",
            str(args.study / method / task / f"s{seed}"), "--total-steps", str(args.total_steps),
            "--num-envs", str(args.num_envs), "--eval-interval", "32768",
            "--dev-episodes", "32", "--final-episodes", "256",
            "--dev-seed-base", "70000000", "--final-seed-base", "120000000", "--model", args.model,
            "--proxy", args.proxy]
    return cmd


def signal_group(process, sig):
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def reap_orphans():
    # PR_SET_CHILD_SUBREAPER makes any orphaned simulator workers our children.
    # Direct trainers have already been waited before calling this function.
    deadline = time.monotonic() + 10
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid:
            continue
        if time.monotonic() >= deadline:
            raise RuntimeError("owned descendants did not exit; systemd must finish cgroup cleanup")
        time.sleep(.1)


def reap_adopted(active):
    """Reap exited orphan workers without stealing active trainers' statuses."""
    trainers = {process.pid for process, _, _ in active}
    children = Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
    for value in children:
        pid = int(value)
        if pid not in trainers:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass


def report(args):
    result = subprocess.run([str(args.python), str(ROOT / "scripts/report_robotics_light.py"),
                             "--study", str(args.study), "--benchmark", args.benchmark],
                            cwd=ROOT, env={**os.environ, **ENVIRONMENT},
                            check=False)
    if result.returncode:
        print(f"Report failed with exit code {result.returncode}", flush=True)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("robosuite", "robocasa"), default="robosuite")
    parser.add_argument("--study", "--output", dest="study", type=Path,
                        default=None)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--num-envs", type=int, choices=(1, 2, 4))
    parser.add_argument("--total-steps", type=int, default=524288)
    parser.add_argument("--tasks", nargs="+", choices=TASKS + ROBOCASA_TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=None)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--proxy", default="http://127.0.0.1:7891")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    allowed_tasks = ROBOCASA_TASKS if args.benchmark == "robocasa" else TASKS
    args.tasks = args.tasks or list(allowed_tasks)
    if any(task not in allowed_tasks for task in args.tasks):
        parser.error("tasks must belong to the selected benchmark")
    args.num_envs = args.num_envs or (2 if args.benchmark == "robocasa" else 4)
    if args.total_steps <= 0 or args.total_steps % (256 * args.num_envs):
        parser.error("training budget must be a positive whole number of PPO rollouts")
    args.study = args.study or ROOT / "runs" / ("robocasa_light_20261031"
                     if args.benchmark == "robocasa" else "robotics_light_20261031")
    args.python = args.python or ROOT / (".venv-robocasa/bin/python"
                     if args.benchmark == "robocasa" else ".venv-robotics/bin/python")
    args.study, args.python = args.study.resolve(), args.python.absolute()
    configured_seeds = selected_seeds(args.study)
    if (args.seeds is not None and (args.study / "selection.json").exists()
            and tuple(dict.fromkeys(args.seeds)) != configured_seeds):
        parser.error("--seeds conflicts with study/selection.json; use a new study directory")
    args.seeds = list(dict.fromkeys(args.seeds if args.seeds is not None else configured_seeds))
    jobs = [(task, method, seed) for seed in dict.fromkeys(args.seeds)
            for task in dict.fromkeys(args.tasks) for method in dict.fromkeys(args.methods)]
    if args.dry_run:
        print(json.dumps(dict(environment=ENVIRONMENT, max_jobs=args.jobs,
                              max_simulators=args.jobs * (args.num_envs + 1), jobs=len(jobs))))
        for job in jobs:
            print(shlex.join(command(args, *job)))
        return 0
    if not args.python.is_file():
        parser.error(f"missing Python executable: {args.python}")
    args.study.mkdir(parents=True, exist_ok=True)
    with (args.study / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another queue owns this study")
        return run(args, jobs)


def run(args, jobs):
    # Linux-only study host. This protects orphan cleanup even on trainer errors.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot enable child subreaper")
    pending, results = [], []
    for task, method, seed in jobs:
        output = args.study / method / task / f"s{seed}"
        if output.exists():
            manifest = output / "manifest.json"
            if (manifest.exists() and json.loads(manifest.read_text()).get("status") == "complete"
                    and (output / "final_test.json").exists()):
                results.append(dict(task=task, method=method, seed=seed, status="already_complete"))
                continue
            raise RuntimeError(f"existing incomplete output requires review; refusing overwrite: {output}")
        pending.append((task, method, seed))
    logs = args.study / "logs"
    logs.mkdir(exist_ok=True)
    selection_path = args.study / "selection.json"
    if not selection_path.exists():
        selection_path.write_text(json.dumps(dict(seeds=args.seeds,
            original_seeds=args.seeds, reason="launch selection"), indent=2) + "\n")
    (args.study / "protocol.txt").write_text(robocasa_protocol(args) if args.benchmark == "robocasa" else PROTOCOL)
    active, owned = [], []
    stopping = False
    failed_early = False
    report_ok = True

    def request_stop(signum, _frame):
        nonlocal stopping
        stopping = True
        print(f"Received signal {signum}; stopping owned trainers", flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def status(state):
        snapshot = dict(status=state, benchmark=args.benchmark, max_jobs=args.jobs,
                        max_simulators=args.jobs * (args.num_envs + 1),
                        selected_seeds=list(selected_seeds(args.study, args.seeds)),
                        pending=len(pending), running=[dict(task=j[0], method=j[1], seed=j[2], pid=p.pid)
                                                     for p, j, _ in active], results=results)
        temporary = args.study / ".queue_status.tmp"
        temporary.write_text(json.dumps(snapshot, indent=2) + "\n")
        temporary.replace(args.study / "queue_status.json")

    try:
        report_ok &= report(args)
        while (pending or active) and not stopping:
            # Changes to the selection affect queued jobs only. Active trainers
            # finish normally; excluded jobs are never given a simulator.
            selected = selected_seeds(args.study, args.seeds)
            for task, method, seed in list(pending):
                if seed not in selected:
                    cancelled = argparse.Namespace(benchmark=args.benchmark, task=task,
                        method=method, seed=seed,
                        output=args.study / method / task / f"s{seed}")
                    cancel_unselected(cancelled)
                    pending.remove((task, method, seed))
                    results.append(dict(task=task, method=method, seed=seed,
                                        status="cancelled_by_user"))
                    status("running")
            while pending and len(active) < args.jobs and not stopping:
                job = pending.pop(0)
                task, method, seed = job
                (args.study / method / task).mkdir(parents=True, exist_ok=True)
                log = (logs / f"{method}_{task}_s{seed}.log").open("a")
                try:
                    process = subprocess.Popen(command(args, *job), cwd=ROOT,
                        env={**os.environ, **ENVIRONMENT}, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
                except BaseException:
                    log.close()
                    raise
                active.append((process, job, log))
                owned.append(process)
                print(f"Started {method}/{task}/s{seed}, pid={process.pid}", flush=True)
                status("running")
            finished = False
            for entry in list(active):
                process, job, log = entry
                if process.poll() is None:
                    continue
                code = process.wait()
                log.close()
                active.remove(entry)
                # Normal trainer close joins its workers. If it crashed, stop
                # only this trainer's remaining process group before reuse.
                signal_group(process, signal.SIGTERM)
                signal_group(process, signal.SIGKILL)
                task, method, seed = job
                output = args.study / method / task / f"s{seed}"
                manifest_path = output / "manifest.json"
                complete = (code == 0 and manifest_path.exists()
                            and json.loads(manifest_path.read_text()).get("status") == "complete"
                            and (output / "final_test.json").exists())
                cancellation = args.study / "cancellations" / f"{method}_{task}_s{seed}.json"
                cancelled = code == CANCELLED_EXIT_CODE and cancellation.exists()
                results.append(dict(task=task, method=method, seed=seed, returncode=code,
                    status="complete" if complete else "cancelled_by_user" if cancelled else "failed"))
                print(f"Finished {method}/{task}/s{seed}: {results[-1]['status']} (exit {code})", flush=True)
                finished = True
                report_ok &= report(args)
            if finished:
                status("running")
            reap_adopted(active)
            if active and not stopping:
                time.sleep(1)
    except BaseException:
        failed_early = True
        raise
    finally:
        for process, _, _ in active:
            signal_group(process, signal.SIGTERM)
        for process, job, log in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                signal_group(process, signal.SIGKILL)
                process.wait()
            finally:
                signal_group(process, signal.SIGKILL)
                log.close()
            results.append(dict(task=job[0], method=job[1], seed=job[2], status="stopped",
                                returncode=process.returncode))
        active.clear()
        for process in owned:
            process.wait()
        reap_orphans()
        status("failed" if failed_early else "stopped" if stopping else "finished")
    report_ok &= report(args)
    return 130 if stopping else int(not report_ok or any(r["status"] == "failed" for r in results))


if __name__ == "__main__":
    sys.exit(main())
