"""Training-only diagnostic summaries for online microwave-door decisions."""

import csv
import json
from statistics import median


def hinge_windows(directory, step):
    windows = [[], []]
    width = 32768
    for file in directory.glob("episodes_*.csv"):
        with file.with_name("revisions_" + file.name).open() as stream:
            revisions = {r["steps"]: int(r["revision"]) for r in csv.DictReader(stream)}
        with file.open() as stream:
            for row in csv.DictReader(stream):
                age = step - int(row["steps"])
                if 0 <= age < 2 * width:
                    row["revision"] = revisions[row["steps"]]
                    windows[age // width].append(row)
    results = []
    for index, rows in enumerate(windows):
        peaks = [json.loads(row["peak"]) for row in rows]
        goals = [peak["goal"] for peak in peaks]
        grouped = {}
        for revision in sorted({r["revision"] for r in rows}):
            subset = [r for r in rows if r["revision"] == revision]
            pairs = [(json.loads(r["peak"])["goal"], float(r["training_return"])) for r in subset]
            moved = [value for goal, value in pairs if goal >= 0.10]
            closed = [value for goal, value in pairs if goal < 0.02]
            grouped[revision] = dict(
                completed=len(subset),
                native=sum(int(r["success"]) for r in subset),
                opened_10pct=len(moved),
                opened_50pct=sum(g >= 0.5 for g, v in pairs),
                below_2pct=len(closed),
                mean_return_opened_10pct=sum(moved) / len(moved) if moved else None,
                mean_return_below_2pct=sum(closed) / len(closed) if closed else None,
                fraction_pairs_opened_earned_more=(
                    sum((a > b) + 0.5 * (a == b) for a in moved for b in closed) / (len(moved) * len(closed))
                    if moved and closed
                    else None
                ),
            )
        results.append(
            dict(
                end_step=step - index * width,
                completed=len(rows),
                by_active_revision=grouped,
                native_successes=sum(int(row["success"]) for row in rows),
                peak_opening_median=median(goals) if goals else None,
                opening_exposures={
                    str(threshold): sum(x >= threshold for x in goals)
                    for threshold in (0.02, 0.10, 0.50, 0.90)
                },
                handle_contact_episodes=sum(p["contact"] > 0 for p in peaks),
                definition="All completed training episodes, including any active training focus. Use fresh-root census separately. Windows can cross a revision boundary.",
            )
        )
    return results


def guidance(task):
    return (
        "Use the two recent completed-episode hinge windows: does substantial opening become more frequent, "
        "and is opening converted into fresh-root success? The native threshold is 0.90. Grasp and fingerpad "
        "contact are optional and the native task allows other ways of moving the door. Positive progress and "
        "continued discovery of larger openings justify retaining a productive policy. At zero competence, "
        "unsuccessful approach alone cannot distinguish excessive noise from a learned mean directed back to the handle. "
        "Compare the frequency of actual partial door openings, not a single maximum. Avoid rewarding long residence "
        "at a closed handle. Check whether return is already larger on substantial openings than on closed-door "
        "episodes within the same effective reward revision. That comparison is descriptive, not a policy gradient. "
        "Use both counts and the trend in hinge motion. Sparse successes by themselves do not diagnose an "
        "incorrect balance of goal and reach rewards. Identify which observable transition a proposed change "
        "would improve and which evidence would reject it. "
        "A split is available when distinct stages predict different effective behavior; prefer native hinge motion "
        "as an observable handoff over a mandatory grasp. Give a specific short validation interval and reversal "
        "criterion for any intervention. When its stated physical prediction fails, revisit or restore the changed "
        "control before stacking another change in the same direction. Use only the present run for decisions."
    )
