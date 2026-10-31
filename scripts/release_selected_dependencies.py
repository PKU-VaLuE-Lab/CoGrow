"""Make continuation jobs eligible only after their existing prefix jobs finish."""
import argparse
import fcntl
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    lock = (args.study / "dependencies.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = args.study / "jobs.json"
    while True:
        jobs = json.loads(path.read_text())
        state = json.loads((args.study / "job_status.json").read_text())
        pending = [j for j in jobs if j.get("after") and not j["ready"]]
        changed = False
        for job in pending:
            if all(state.get(parent, {}).get("status") == "complete" for parent in job["after"]):
                job["ready"] = True
                changed = True
                print(json.dumps(dict(event="continuation_released", job=job["id"])), flush=True)
        if changed:
            temp = path.with_suffix(".dependencies.tmp")
            temp.write_text(json.dumps(jobs, indent=2) + "\n")
            temp.replace(path)
        if not pending:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
