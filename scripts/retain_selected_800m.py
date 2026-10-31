"""Prepare an auditable 800M report without using any extension checkpoints."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
CAP = 800_000_000


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    source = args.study.resolve()
    output = source / "retained_800M"
    output.mkdir(exist_ok=True)
    old_index = json.loads((source / "run_index.json").read_text())
    protocol = json.loads((source / "protocol.json").read_text())
    index, selections = [], []
    for old in old_index:
        method, task, seed = old["method"], old["task"], old["seed"]
        run = Path(old["original_run"])
        history_path = run / "evaluation_history.jsonl"
        if history_path.is_file():
            history = [json.loads(line) for line in history_path.read_text().splitlines()]
            history = [row for row in history if row.get("task") == task]
        else:
            history = json.loads((run / "manifest.json").read_text())["root_goal_history"]
        history = sorted((row for row in history
                          if row.get("frames", row.get("total_frames", 0)) <= CAP),
                         key=lambda row: row.get("frames", row.get("total_frames", 0)))
        best = max(history, key=lambda row: row["successes"] / row["episodes"])
        frame = best.get("frames", best.get("total_frames"))
        destination = output / "final_tests" / method / task / f"s{seed}.json"
        entry = dict(old, run=str(run), original_run=str(run), extension_runs=[],
                     target_frames=CAP, final_test=str(destination),
                     source_training_budget=CAP if old.get("extension_runs") else 1_000_000_000)
        index.append(entry)
        selection = dict(method=method, task=task, seed=seed, run=str(run),
                         frames=frame, development_successes=best["successes"],
                         development_episodes=best["episodes"], final_test=str(destination),
                         status="pending", source_training_budget=entry["source_training_budget"])
        for key in ("original_final_test", "final_test"):
            previous_path = Path(old[key])
            if not previous_path.is_file():
                continue
            previous = json.loads(previous_path.read_text())
            if previous["checkpoint_frames"] > CAP:
                continue
            assert previous["checkpoint_frames"] == frame
            assert previous["task"] == task and previous["training_seed"] == seed
            assert previous["episodes"] == 1024
            assert previous["world_seed"] == 110_000_000 + seed * 10_000
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(previous_path, destination)
            selection.update(status="reused", reused_result=str(previous_path),
                             checkpoint=previous["checkpoint"])
            break
        if selection["status"] == "pending":
            paths = [run / "checkpoints" / f"{frame:012d}.msgpack"]
            if method == "scalar":
                location = json.loads((run / "recovery_location.json").read_text()) \
                    if (run / "recovery_location.json").exists() else {}
                if location.get("local_checkpoint_directory"):
                    paths.append(Path(location["local_checkpoint_directory"]) / f"{frame:012d}.msgpack")
            checkpoint = next((path for path in paths if path.is_file()), None)
            if checkpoint is None:
                selection.update(status="unavailable_checkpoint",
                                 reason="The best development checkpoint at or before 800M was overwritten; its evaluation history is retained.")
            else:
                selection["checkpoint"] = str(checkpoint)
                if str(checkpoint).startswith("/scratch/"):
                    from run_selected_scalar import archive_file
                    retained = output / "selected_checkpoints" / method / task / f"s{seed}" / checkpoint.name
                    if not retained.exists():
                        archive_file(checkpoint, retained)
                    selection.update(checkpoint=str(retained), source_checkpoint=str(checkpoint))
        selections.append(selection)
    protocol.update(
        reporting_mode="retained_prefix", total_frames_per_trajectory=CAP,
        plot_maximum_environment_steps=CAP, source_study=str(source),
        budget_change="User retained the original <=800M results; 800M-to-1B extensions are excluded from the primary report.",
        checkpoint_selection="Max raw development success at <=800M, earliest on ties; held-out scores are never used for selection.",
        continuation_status="All extension data are excluded. The existing schedules of runs originally planned for 1B are retained when taking their <=800M prefix.",
        figure_budget_note="Only evaluations and selected checkpoints at ≤800M are included; 800M → 1B extensions are excluded.\n"
            "Original LR schedules retained: SCALAR/PPO-RNN and new ARM/Voyager runs planned for 1B use their ≤800M prefixes.",
        missing_final_tests=[{k: r[k] for k in ("method", "task", "seed", "frames", "reason")}
                             for r in selections if r["status"] == "unavailable_checkpoint"])
    jobs = []
    for row in selections:
        if row["status"] != "pending":
            continue
        method, seed = row["method"], row["seed"]
        task = "shared" if method == "ppo_rnn" else row["task"]
        name = f"{method}/{task}/s{seed}"
        if any(job["id"] == name for job in jobs):
            continue
        assert method in ("scalar", "ppo_rnn")
        command = [sys.executable, "-u", str(ROOT / "scripts/evaluate_retained_prefix.py"),
                   "--study", str(output), "--method", method, "--seed", str(seed), "--task", task]
        jobs.append(dict(id=name, method=method, task=task, seed=seed, ready=True,
                         directory=str(output / "evaluation_jobs" / name),
                         cwd=str(ROOT), commands=[command]))
    write(output / "run_index.json", index)
    write(output / "protocol.json", protocol)
    write(output / "selection.json", selections)
    write(output / "jobs.json", jobs)
    write(source / "primary_result.json", dict(
        updated_at=datetime.now(timezone.utc).isoformat(), reporting_budget=CAP,
        report_directory=str(output),
        png=str(output / "learning_curves_selected_800M.png"),
        previous_1B_report=str(source / "archived_1B_20261023"),
        reason="User retained 800M results after identifying the continuation discontinuity."))
    print(json.dumps(dict(output=str(output), selections=dict(Counter(r["status"] for r in selections)),
                          new_evaluation_jobs=len(jobs), training_jobs=0)), flush=True)


if __name__ == "__main__":
    main()
