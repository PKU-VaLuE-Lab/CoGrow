"""Summarize actual native turning-action advantages and completed PPO updates for the planner."""

from collections import deque
import math
import numpy as np

WINDOW = 65536


def transition(start, before, after, revision, phase):
    change = after["goal"] - before["goal"]
    band = min(2, int(3 * start))
    hand = before["hand_contact"] or after["hand_contact"]
    near = max(before["reach"], after["reach"]) >= 1.0 - math.tanh(1.0)
    contact = 2 if hand else 1 if near else 0
    motion = 1 if change > 0.001 else -1 if change < -0.001 else 0
    return revision, phase, band, contact, motion


class TurningCredit:
    def __init__(self):
        self.pending = []
        self.episode_number = None
        self.rollouts = deque(maxlen=130)
        self.updates = deque(maxlen=130)

    def observe(self, infos, starts):
        if self.episode_number is None:
            self.episode_number = np.zeros(len(infos), dtype=np.int64)
        self.episode_number += np.asarray(starts, dtype=np.int64)
        ids = self.episode_number * len(infos) + np.arange(len(infos))
        self.pending.append(([info["turn_credit_trace"] for info in infos], ids))

    def finish(self, buf, frame):
        values, ids = map(np.asarray, zip(*self.pending))
        self.pending = []
        assert buf.full and values.shape[:2] == buf.advantages.shape == ids.shape
        a = buf.advantages
        normalized = (a - a.mean()) / (a.std() + 1e-8)
        groups = {}
        flat = values.reshape(-1, 5)
        for row in np.unique(flat, axis=0):
            mask = np.all(flat == row, axis=1).reshape(a.shape)
            groups[tuple(map(int, row))] = (
                int(mask.sum()),
                float(normalized[mask].sum()),
                set(map(int, ids[mask])),
            )
        assert sum(v[0] for v in groups.values()) == a.size
        self.rollouts.append((int(frame), groups))

    def record_update(self, model, frame):
        if not frame or self.updates and self.updates[-1]["end"] == frame:
            return
        vals = model.logger.name_to_value
        keys = ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "std")
        if any("train/" + k not in vals for k in keys):
            return
        self.updates.append(dict(end=int(frame), **{k: float(vals["train/" + k]) for k in keys}))

    def report(self, frame):
        windows = []
        for end in (frame, max(0, frame - WINDOW)):
            if not end:
                continue
            groups = {}
            count = 0
            for t, items in self.rollouts:
                if not end - WINDOW < t <= end:
                    continue
                count += 1
                for key, (n, total, ids) in items.items():
                    v = groups.setdefault(key, [0, 0.0, set()])
                    v[0] += n
                    v[1] += total
                    v[2].update(ids)
            rows = []
            for (rev, phase, band, contact, motion), (n, total, ids) in sorted(groups.items()):
                # Far/no-contact stationarity dominates the batch. The planner already has approach coverage.
                if contact == 0 and motion == 0:
                    continue
                rows.append(
                    dict(
                        revision=rev,
                        phase=phase,
                        start=("hard", "middle", "easy")[band],
                        contact=("far", "near_only", "whole_hand")[contact],
                        direction={-1: "away", 0: "stationary", 1: "toward"}[motion],
                        actions=n,
                        episodes=len(ids),
                        mean_advantage=round(total / n, 5),
                    )
                )
            updates = [x for x in self.updates if end - WINDOW < x["end"] <= end]
            avg = (
                {
                    k: round(sum(v[k] for v in updates) / len(updates), 7)
                    for k in ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "std")
                }
                if updates
                else {}
            )
            windows.append(
                dict(
                    end=end,
                    rollouts=count,
                    completed_updates=len(updates),
                    last_completed_update=updates[-1]["end"] if updates else None,
                    ppo_mean=avg,
                    turning_actions=rows,
                )
            )
        return dict(
            windows=windows,
            definition="Actual PPO rollout-standardized advantage of native knob motion; OFF gain or loss >.001 per action. Whole-hand means contact at either action boundary. Starts are thirds of reset OFF proximity. Episodes may contribute to several rows. PPO clip_fraction describes clipping of the policy ratio during optimization; action-space clipping is a separate simulator diagnostic. PPO reports only already completed updates.",
        )


GUIDANCE = (
    " Read native_turning_action_credit with gate counts and native successes. Distinguish too few useful contact actions from "
    "an active reward that credits the wrong direction or an update that loses useful behavior. Consider keeping a working "
    "reward when the observed correct turn already has favorable advantage. PPO ratio clipping and environment action clipping "
    "measure different events. A high approximate KL on its own does not establish that a lower learning rate will help. "
    "When evaluating a change, compare native OFF outcomes, retained gains, wrong-way endpoints and starting difficulty. "
    "Use only this run. All existing reward, decomposition, head inheritance and learner controls remain available."
)
