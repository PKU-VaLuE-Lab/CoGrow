"""Give online CoGrow exposure and genuine change in knob angle by starting difficulty."""

import csv
import json
import math
from statistics import median


GATES = {
    "near_10cm": ("reach", 1 - math.tanh(1.0), False),
    "near_5cm": ("reach", 1 - math.tanh(0.5), False),
    "one_pad": ("contact", 0.5, False),
    "whole_hand": ("hand_contact", 1.0, False),
    "grasp": ("grasp", 1.0, False),
    "absolute_goal_080": ("goal", 0.8, False),
    "off_gain_002": ("goal", 0.02, True),
    "off_gain_010": ("goal", 0.10, True),
}


def gate_report(directory, step):
    rows = []
    for file in sorted(directory.glob("revisions_episodes_*.csv")):
        with file.open() as stream:
            rows.extend(
                r
                for r in csv.DictReader(stream)
                if r["focus"] == "root" and step - 65536 < int(r["steps"]) <= step
            )
    groups = {}
    for revision in sorted({r["revision"] for r in rows}):
        subset = [r for r in rows if r["revision"] == revision]
        gates = {}
        for gate in GATES:
            exposed = [r for r in subset if r[gate] != "" and int(r[gate]) < int(r["length"])]
            native_after = sum(int(r["native"]) for r in exposed)
            gates[gate] = dict(
                at_reset=sum(r[gate] == "0" for r in subset),
                before_end=len(exposed),
                median_steps_remaining=median(int(r["length"]) - int(r[gate]) for r in exposed)
                if exposed
                else None,
                later_or_same_first_gain_010=sum(
                    r["off_gain_010"] != "" and int(r["off_gain_010"]) >= int(r[gate]) for r in exposed
                ),
                native_after_exposure=native_after,
                native_without_preterminal_exposure=sum(int(r["native"]) for r in subset) - native_after,
            )
        groups[revision] = dict(
            completed=len(subset), native=sum(int(r["native"]) for r in subset), gates=gates
        )
    return dict(
        end=step,
        by_revision=groups,
        definition="Fresh root completions only. No frontier replay. Before-end counts include reset hits and exclude terminal-only hits. OFF gains above the reset value are diagnostic comparisons; existing curriculum conditions use the listed native metrics.",
    )


def angle_windows(directory, step):
    width = 65536
    groups = {}
    near_threshold = 1 - math.tanh(1.0)
    for p in directory.glob("episodes_*.csv"):
        with p.with_name("revisions_" + p.name).open() as stream:
            revision = {r["steps"]: int(r["revision"]) for r in csv.DictReader(stream)}
        with p.open() as stream:
            for row in csv.DictReader(stream):
                age = step - int(row["steps"])
                if not 0 <= age < 2 * width:
                    continue
                start = json.loads(row["start"])
                initial = start["goal"]
                peak = json.loads(row["peak"])
                band = min(2, int(initial * 3))
                key = f"window_{age // width}_revision_{revision[row['steps']]}_initial_goal_third_{band}"
                counts = groups.setdefault(
                    key,
                    dict(
                        completed=0,
                        native=0,
                        contact=0,
                        gain_010=0,
                        gain_030=0,
                        near=0,
                        near_at_reset=0,
                        headroom_010=0,
                        net_away_010=0,
                    ),
                )
                change = peak["goal"] - initial
                counts["completed"] += 1
                # reach = 1 - tanh(10 * distance); the 0.10 m boundary is 1 - tanh(1).
                counts["near"] += int(peak["reach"] > near_threshold)
                counts["near_at_reset"] += int(start["reach"] > near_threshold)
                counts["headroom_010"] += int(initial <= 0.90)
                counts["net_away_010"] += int(json.loads(row["end"])["goal"] - initial <= -0.10)
                counts["native"] += int(row["success"])
                counts["contact"] += int(peak["contact"] > 0)
                counts["gain_010"] += int(change >= 0.1)
                counts["gain_030"] += int(change >= 0.3)
    return dict(
        width=width,
        bins=groups,
        definition="0 is the latest window or most difficult initial goal third. All completed training episodes. Consult fresh-root census and development separately.",
    )


def guidance(task):
    return (
        "Actual knob progress must move toward reachable OFF. Compare completed-episode native success and "
        "increments above each episode reset goal within starting difficulty thirds. A high initial score or "
        "contact by itself does not establish effective knob turning. Consider whether continued alignment/approach "
        "shaping in an already near policy interferes with rotation. If conditional rotation stalls, online "
        "changes to phase-specific reward, handoff and exploration are available. Require evidence for the handoff "
        "and state a short validation interval and a physical reversal signal. Preserve useful approach learning. "
        "Inspect candidate handoff coverage before the terminal step, remaining exposure, and which native successes "
        "would bypass the proposed gate. Compare hand_contact and fingerpad contact as separate signals. "
        "Check how often each is followed by actual OFF motion; stationary touch can also earn occupancy. "
        "Select hand contact as a reward or handoff only when its own conditional evidence supports that change. "
        "Use only your current training rollouts. "
        "Substantial improving knob-angle excursions justify further training even if a small dev cohort is flat."
    )
