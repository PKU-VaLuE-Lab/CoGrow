"""Episode and checkpoint helpers shared by the nine-task variants."""

import csv
import json
import os
from uuid import uuid4

import gymnasium as gym
import numpy as np


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    with tmp.open("x") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def native_stove(base):
    class WrappedStove(base):
        def _measure(self):
            m = super()._measure()
            self.old_goal = {k: m[k] for k in ("goal", "task_progress")}
            native = self._native
            joint = native.stove.naming_prefix + "knob_" + str(native.knob) + "_joint"
            theta = native.sim.data.get_joint_qpos(joint)
            distance = abs(np.arctan2(np.sin(theta), np.cos(theta)))
            if self.task == "TurnOnStove":
                m["goal"] = float(min(distance / 0.35, 1))
            else:
                m["goal"] = float(1 - max(0.0, distance - 0.35) / (np.pi - 0.35))
            m["task_progress"] = 0.4 * m["reach_long"] + 0.6 * m["goal"]
            return m

        def _state_vector(self):
            # The loaded policy still sees its original observation encoding.
            metrics = self._metrics
            self._metrics = dict(metrics, **self.old_goal)
            try:
                return super()._state_vector()
            finally:
                self._metrics = metrics

        def get_prior(self):
            p = super().get_prior()
            p["metric_facts"]["goal"] = (
                "Using shortest angular distance d to OFF modulo 2*pi, "
                "goal_on=min(d/0.35,1); goal_off=1-max(0,d-0.35)/(pi-0.35). "
                "Policy inputs still use the legacy joint representation. Historical goal statistics used a different scale."
            )
            return p

    return WrappedStove


class Record(gym.Wrapper):
    """An episode contributes only after a genuine termination or time limit."""

    def __init__(self, env, file, start, workers):
        super().__init__(env)
        self.stream = file.open("x", buffering=1)
        self.writer = csv.writer(self.stream)
        self.writer.writerow(["steps", "length", "success", "training_return", "start", "peak", "end"])
        self.steps = start
        self.stride = workers

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.length = 0
        self.total = 0.0
        self.start = dict(info.get("metrics") or getattr(self.env.unwrapped, "metrics", {}))
        self.peak = dict(self.start)
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        self.steps += self.stride
        self.length += 1
        self.total += reward
        m = info["metrics"]
        for k, v in m.items():
            self.peak[k] = max(self.peak.get(k, v), v)
        if done or truncated:
            self.writer.writerow(
                (
                    self.steps,
                    self.length,
                    int(info["is_success"]),
                    self.total,
                    json.dumps(self.start),
                    json.dumps(self.peak),
                    json.dumps(m),
                )
            )
        return obs, reward, done, truncated, info

    def close(self):
        self.stream.close()
        return super().close()
