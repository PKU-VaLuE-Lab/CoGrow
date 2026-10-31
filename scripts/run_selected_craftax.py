"""Run only missing trajectories from a selected-study jobs.json."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--report-interval", type=float, default=900)
    parser.add_argument("--report-timeout", type=float, default=600)
    args = parser.parse_args()
    study = args.study.resolve()
    lock = (study / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_file = study / "job_status.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    # A live manager must own all child handles; never duplicate a live old job.
    for name, entry in state.items():
        if entry["status"] == "running":
            try:
                os.kill(entry["pid"], 0)
            except ProcessLookupError:
                entry.update(status="interrupted")
            else:
                raise RuntimeError(f"Existing live job must finish first: {name}")
    active = {}
    last_report = 0
    report_process = None
    report_log = None
    report_started = 0
    (study / "supervisor_pid.txt").write_text(str(os.getpid()) + "\n")
    while True:
        jobs = json.loads((study / "jobs.json").read_text())
        for gpu, (job, process, log, stage) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            entry = state[job["id"]]
            if code:
                entry.update(status="failed", returncode=code, finished=time.time())
                del active[gpu]
            elif stage + 1 < len(job["commands"]):
                active[gpu] = launch(job, gpu, stage + 1, state)
            else:
                entry.update(status="complete", returncode=0, finished=time.time())
                del active[gpu]
            write(state_file, state)
        waiting = [job for job in jobs if job.get("ready", False)
                   and job["id"] not in state]
        for gpu in args.gpus:
            if gpu in active or not waiting:
                continue
            job = waiting.pop(0)
            active[gpu] = launch(job, gpu, 0, state)
            write(state_file, state)
        now = time.time()
        if report_process is not None:
            code = report_process.poll()
            if code is None and now - report_started > args.report_timeout:
                report_process.terminate()
            elif code is not None:
                report_log.close()
                write(study / "report_status.json", {
                    "returncode": code, "updated_at": now,
                    "started_at": report_started, "status": "complete" if code == 0 else "failed",
                })
                report_process = None
                report_log = None
        unfinished = [job for job in jobs
                      if state.get(job["id"], {}).get("status") not in ("complete", "failed", "interrupted")]
        if report_process is None and (now - last_report >= args.report_interval
                                       or (not active and not unfinished)):
            report = Path(__file__).with_name("report_selected_craftax.py")
            if report.exists():
                env = os.environ.copy()
                env.pop("LD_LIBRARY_PATH", None)
                env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
                report_log = (study / "report.log").open("a")
                report_process = subprocess.Popen(
                    [sys.executable, str(report), "--study", str(study)],
                    env=env, stdout=report_log, stderr=subprocess.STDOUT)
                report_started = now
                write(study / "report_status.json", {
                    "pid": report_process.pid, "updated_at": now,
                    "started_at": now, "status": "running",
                })
            last_report = now
        summary = {
            "pid": os.getpid(), "updated_at": now, "total_jobs": len(jobs),
            "complete": sum(x["status"] == "complete" for x in state.values()),
            "failed": sum(x["status"] in ("failed", "interrupted") for x in state.values()),
            "running": len(active), "waiting": len(unfinished) - len(active),
            "status": "running" if active or unfinished else "finished",
        }
        write(study / "study_status.json", summary)
        if not active and not unfinished:
            if report_process is not None:
                try:
                    code = report_process.wait(timeout=args.report_timeout)
                except subprocess.TimeoutExpired:
                    report_process.terminate()
                    code = None
                report_log.close()
                write(study / "report_status.json", {
                    "returncode": code, "updated_at": time.time(),
                    "status": "complete" if code == 0 else "failed",
                })
            return int(summary["failed"] > 0)
        time.sleep(10)


def launch(job, gpu, stage, state):
    directory = Path(job["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda,cpu",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    command = ["taskset", "-c", f"{gpu*16}-{gpu*16+15}", *job["commands"][stage]]
    log = (directory / f"stage_{stage}.log").open("a")
    process = subprocess.Popen(command, cwd=job["cwd"], env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    state[job["id"]] = {
        "status": "running", "pid": process.pid, "gpu": gpu,
        "stage": stage, "started": time.time(), "directory": str(directory),
    }
    print(json.dumps({"event": "started", "job": job["id"], "gpu": gpu,
                      "stage": stage, "pid": process.pid}), flush=True)
    return job, process, log, stage


if __name__ == "__main__":
    raise SystemExit(main())
