"""Export the retained 800M results with explicit missing-test counts."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean, stdev


def write_csv(path, rows, fields=None):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w") as file:
        writer = csv.DictWriter(file, fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    index = json.loads((study / "run_index.json").read_text())
    selections = json.loads((study / "selection.json").read_text())
    selection_map = {(r["method"], r["task"], r["seed"]): r for r in selections}
    protocol = json.loads((study / "protocol.json").read_text())
    assert protocol["total_frames_per_trajectory"] == 800_000_000
    per_seed, groups, missing = [], defaultdict(dict), []
    for entry in index:
        method, task, seed = entry["method"], entry["task"], entry["seed"]
        path = Path(entry["final_test"])
        selection = selection_map[method, task, seed]
        if not path.exists():
            missing.append(dict(method=method, task=task, seed=seed,
                                selected_frames=selection["frames"],
                                reason=selection.get("reason", "evaluation_pending")))
            continue
        result = json.loads(path.read_text())
        assert result["task"] == task and result["training_seed"] == seed
        assert result["world_seed"] == 110_000_000 + seed * 10_000
        assert result["episodes"] == len(result["worlds"]) == 1024
        assert {w["episode_index"] for w in result["worlds"]} == set(range(1024))
        assert sum(w["success"] for w in result["worlds"]) == result["successes"]
        assert result["success_rate"] == result["successes"] / 1024
        assert result["checkpoint_frames"] == selection["frames"] <= 800_000_000
        assert Path(result["checkpoint"]).is_file()
        row = dict(method=method, task=task, seed=seed, episodes=1024,
                   successes=result["successes"], success_percent=100 * result["success_rate"],
                   checkpoint_frames=result["checkpoint_frames"],
                   source_training_budget=entry["source_training_budget"],
                   result_file=str(path))
        per_seed.append(row)
        groups[method, task][seed] = row["success_percent"]
    aggregates = []
    for method in protocol["methods"]:
        for task in protocol["tasks"]:
            values = groups[method, task]
            rates = list(values.values())
            aggregates.append(dict(method=method, task=task, n_seeds=len(rates),
                                   complete_three_seeds=len(rates) == 3,
                                   available_seed_mean_percent=mean(rates) if rates else None,
                                   sample_sd_percent=stdev(rates) if len(rates) >= 2 else None,
                                   seed_0_percent=values.get(0), seed_1_percent=values.get(1),
                                   seed_2_percent=values.get(2)))
    with (study / "learning_curves.csv").open() as file:
        curves = list(csv.DictReader(file))
    keys = {(r["method"], r["task"], int(r["seed"])) for r in curves}
    assert len(keys) == 96
    assert max(int(r["frames"]) for r in curves) <= 800_000_000
    source = Path(protocol["source_study"]) / "archived_1B_20261023" / "learning_curves.csv"
    with source.open() as file:
        original = {(r["method"], r["task"], r["seed"], r["frames"]): r
                    for r in csv.DictReader(file) if int(r["frames"]) <= 800_000_000}
    replacements = protocol.get("rerun_replacements", [])
    replaced_keys = {(r["method"], r["task"], int(r["seed"])) for r in replacements}
    assert len(replaced_keys) == len(replacements)
    unchanged = [r for r in curves if (r["method"], r["task"], int(r["seed"])) not in replaced_keys]
    assert len(unchanged) == sum((m, t, int(s)) not in replaced_keys for m, t, s, f in original)
    assert len({(r["method"], r["task"], r["seed"], r["frames"]) for r in curves}) == len(curves)
    for row in curves:
        if (row["method"], row["task"], int(row["seed"])) in replaced_keys:
            continue
        assert row == original[row["method"], row["task"], row["seed"], row["frames"]]
    for replacement in replacements:
        key = replacement["method"], replacement["task"], int(replacement["seed"])
        entry = next(e for e in index if (e["method"], e["task"], e["seed"]) == key)
        assert entry["run"] == entry["original_run"] == replacement["run"]
        assert not entry["extension_runs"] and not entry["reused"]
        manifest = json.loads((Path(entry["run"]) / "manifest.json").read_text())
        points = {}
        for row in manifest["root_goal_history"]:
            assert row["total_frames"] <= 800_000_000
            points.setdefault(row["total_frames"], (row["successes"], row["episodes"]))
        observed = [r for r in curves if (r["method"], r["task"], int(r["seed"])) == key]
        assert len(observed) == len(points)
        previous_frame, smooth = None, None
        for row, (frame, (hits, episodes)) in zip(observed, sorted(points.items())):
            assert int(row["frames"]) == frame and int(row["successes"]) == hits
            assert int(row["episodes"]) == episodes
            rate = 100 * hits / episodes
            smooth = rate if smooth is None else smooth + (1 - 2 ** (-(frame - previous_frame) / 20_000_000)) * (rate - smooth)
            assert math.isclose(float(row["success_percent"]), rate, abs_tol=1e-12)
            assert math.isclose(float(row["ewma_percent"]), smooth, abs_tol=1e-12)
            previous_frame = frame
    write_csv(study / "final_test_per_seed_800M.csv", per_seed)
    write_csv(study / "final_test_summary_800M.csv", aggregates)
    write_csv(study / "missing_final_tests_800M.csv", missing,
              fields=["method", "task", "seed", "selected_frames", "reason"])
    summary = dict(updated_at=datetime.now(timezone.utc).isoformat(), reporting_budget=800_000_000,
                   curve_task_seeds=96, heldout_tests_complete=len(per_seed),
                   heldout_tests_expected=96, missing_tests=missing,
                   validation=("Unchanged curves exactly match the original <=800M data; "
                               "documented replacement curves match their new training histories. "
                               "No extension points, post-budget selections, or held-out-based checkpoint selection."),
                   replacement_task_seeds=len(replaced_keys),
                   retained_curve_rows=len(curves), original_lr_schedules_retained=True,
                   summaries=aggregates)
    path = study / "final_test_summary_800M.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(path)
    print(json.dumps({k: v for k, v in summary.items() if k != "summaries"}, indent=2))


if __name__ == "__main__":
    main()
