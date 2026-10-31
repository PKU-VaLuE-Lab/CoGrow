"""Check completed reference training and frozen development selections.

This reads researcher-side records only. It does not evaluate held-out worlds
or provide reference scores to the online planner.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
METHODS = ("beat", "ppo", "pqn", "sac", "grpo", "weak_prior", "strong_prior", "arm_fm", "skillrl", "voyager")
NATIVE = {"ppo", "pqn", "sac", "grpo", "weak_prior"}


def audit(references, engineered):
    cache = {}

    def read(path):
        if path not in cache:
            contents = path.read_text()
            cache[path] = ([json.loads(line) for line in contents.splitlines() if line.strip()]
                           if path.suffix == ".jsonl" else json.loads(contents))
        return cache[path]

    with (references / "per_seed_results.csv").open(newline="") as stream:
        recorded = list(csv.DictReader(stream))
    keys = [(r["method"], r["task"], int(r["seed"])) for r in recorded]
    expected = {(m, t, s) for m in METHODS for t in TASKS for s in (0, 1)}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Reference matrix has missing, duplicate, or unexpected policies")
    rows = []

    def add(method, task, seed, run, recorded_row=None):
        native = method in NATIVE
        # The retained PQN trainer has no completed.json. Its final development
        # evaluations and matching full-budget checkpoint record completion.
        training_path = run / ("evaluation_history.jsonl" if method == "pqn"
                               else "completed.json" if native else "manifest.json")
        training = read(training_path)
        selection_path = run / task / "best.json" if native else run / "best_manifest.json"
        selection = read(selection_path)
        if method == "pqn":
            task_evaluations = [r for r in training if r["task"] == task]
            last = max(task_evaluations, key=lambda r: r["frames"])
            frames = last["frames"]
            finished = frames == 800_000_000 and Path(last["checkpoint"]).is_file()
        else:
            frames = training["env_steps"] if native else training["total_frames"]
            finished = native or training["status"] == "total_budget_exhausted"
        selected_frames = selection["frames"] if native else selection["total_frames"]
        checkpoint = Path(selection["checkpoint"] if native else selection["latest_checkpoint"])
        checks = dict(
            full_training_budget=frames == (800_000_000 if method == "pqn" else 799_997_952),
            training_finished=finished,
            selection_within_budget=0 <= selected_frames <= frames,
            selected_checkpoint_exists=checkpoint.is_file(),
        )
        if recorded_row is not None:
            checks["csv_training_matches_source"] = frames == int(recorded_row["training_frames"])
            checks["csv_selection_matches_source"] = selected_frames == int(recorded_row["selected_frames"])
        if method == "arm_fm":
            checks["reward_machine_present"] = (run / "inputs/reward_machine.json").is_file()
        rows.append(dict(method=method, task=task, training_seed=seed,
            training_record=str(training_path), selection_record=str(selection_path),
            checkpoint=str(checkpoint), training_frames=frames, selected_frames=selected_frames,
            checks=checks, consistent=all(checks.values())))

    for row in recorded:
        method, task, seed = row["method"], row["task"], int(row["seed"])
        run = references / method / ("shared" if method in NATIVE else task) / f"s{seed}"
        add(method, task, seed, run, row)
    recipes = read(engineered / "selected_recipes.json")
    for task in TASKS:
        for seed in (2, 3):
            add("beat_prior_engineered", task, seed, engineered / recipes[task] / task / f"s{seed}")
    return dict(generated_at=datetime.now(timezone.utc).isoformat(),
        audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policies=len(rows), unique_training_runs=len({r["training_record"] for r in rows}),
        complete=len(rows) == 88 and all(r["consistent"] for r in rows), runs=rows,
        scope="Training-budget and selected-file consistency only. This does not establish reference implementation correctness, checkpoint contents, or final-test performance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=ROOT / "runs/full_craftax_all_methods_2seed_20261016")
    parser.add_argument("--engineered", type=Path, default=ROOT / "runs/beat_improvement_20261018/confirmation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.references, args.engineered)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: result[k] for k in ("policies", "unique_training_runs", "complete")}), flush=True)
    for row in result["runs"]:
        if not row["consistent"]:
            print(json.dumps(row), flush=True)
    if not result["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
