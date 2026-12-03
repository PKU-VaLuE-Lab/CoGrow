"""Training-only measurements for microwave handoff and policy-update decisions."""

import csv
import math
from statistics import mean, median

GATES = {
    "near_10cm": ("reach", 1 - math.tanh(1), False),
    "near_5cm": ("reach", 1 - math.tanh(0.5), False),
    "one_pad": ("contact", 0.5, False),
    "opening_002": ("goal", 0.02, False),
    "opening_010": ("goal", 0.10, False),
    "opening_050": ("goal", 0.50, False),
}
WIDTH = 32768


def gate_report(directory, frame):
    windows = [{}, {}]
    for file in directory.glob("revisions_episodes_*.csv"):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                age = frame - int(row["steps"])
                if row["focus"] == "root" and 0 <= age < 2 * WIDTH:
                    windows[age // WIDTH].setdefault(row["revision"], []).append(row)
    report = []
    for index, window in enumerate(windows):
        grouped = {}
        for revision, rows in window.items():
            total_native = sum(int(r["native"]) for r in rows)
            gates = {}
            for name in GATES:
                hit = [r for r in rows if r[name] != "" and int(r[name]) < int(r["length"])]
                half_after = sum(
                    r["opening_050"] != "" and int(r["opening_050"]) >= int(r[name]) for r in hit
                )
                completed_after = sum(int(r["native"]) for r in hit)
                gates[name] = dict(
                    at_reset=sum(r[name] == "0" for r in rows),
                    preterminal_hits=len(hit),
                    reached_half_at_or_after_hit=half_after,
                    native_after_hit=completed_after,
                    native_without_preterminal_hit=total_native - completed_after,
                    median_remaining_steps=median(int(r["length"]) - int(r[name]) for r in hit)
                    if hit
                    else None,
                )
            grouped[revision] = dict(completed=len(rows), native=total_native, gates=gates)
        report.append(dict(end=frame - index * WIDTH, effective_revisions=grouped))
    return dict(
        windows=report,
        scope="Fresh-root completed episodes only, by active episode reward. First hits include reset and exclude terminal-only hits. Order uses first threshold crossings.",
    )


def update_report(history, frame):
    result = []
    for i in [0, 1]:
        end = frame - i * WIDTH
        group = [r for r in history if end - WIDTH < r["frame"] <= end]
        means = {
            k: mean(r[k] for r in group if math.isfinite(r[k]))
            for k in ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "std")
            if any(math.isfinite(r[k]) for r in group)
        }
        result.append(dict(end=end, rollout_updates=len(group), mean=means))
    return dict(
        windows=result,
        scope="SB3 native PPO logs collected immediately after each 1024-step update. approx_kl is the last epoch estimate; clip_fraction is averaged by SB3. Compare against earlier windows of this same run.",
    )
