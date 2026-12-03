"""Physical progress to the reachable OFF interval for the bounded native knob."""

import math

from cogrow.robocasa.stove_off_environment import StoveOffEnv


def reachable_goal(theta, lo, hi):
    # The selected fixture has one accessible OFF interval centered at zero.
    # Native success itself remains the simulator's separate burner predicate.
    if not (-0.35 <= lo < 0.35 < hi < 2 * math.pi - 0.35):
        raise ValueError(f"Unexpected joint limits for the selected stove fixture: {lo}, {hi}")
    gap = max(0.0, abs(theta) - 0.35)
    return max(0.0, 1.0 - gap / (hi - 0.35))


class ReachableStoveOff(StoveOffEnv):
    def _measure(self):
        metrics = super()._measure()
        self.actor_metrics = {k: metrics[k] for k in ("goal", "task_progress")}
        native = self._native
        model = native.sim.model
        name = native.stove.naming_prefix + "knob_" + str(native.knob) + "_joint"
        joint = model.joint_name2id(name)
        if not model.jnt_limited[joint]:
            raise ValueError("Expected the selected stove knob to be limited")
        lo, hi = map(float, model.jnt_range[joint])
        theta = float(native.sim.data.get_joint_qpos(name))
        metrics["goal"] = reachable_goal(theta, lo, hi)
        metrics["task_progress"] = 0.4 * metrics["reach_long"] + 0.6 * metrics["goal"]
        selected_geoms = self._handle_geometry()[0]
        gripper = native.robots[0].gripper["right"]
        metrics["hand_contact"] = float(native.check_contact(gripper, selected_geoms))
        return metrics

    def _state_vector(self):
        metrics = self._metrics
        self._metrics = dict(metrics, **self.actor_metrics)
        try:
            return super()._state_vector()
        finally:
            self._metrics = metrics

    def get_prior(self):
        prior = super().get_prior()
        prior["metric_facts"]["goal"] = (
            "The limited native knob spans [0,3.66519] rad. OFF is reachable below 0.35 rad. "
            "goal = clip(1-max(abs(q)-0.35,0)/(joint_upper-0.35),0,1), increasing as the knob "
            "turns toward reachable OFF. The alternate wrapped OFF interval is outside the joint range. "
            "Native success uses the original burner predicate. The actor keeps the legacy observation."
        )
        prior["metric_facts"]["hand_contact"] = (
            "Binary native geometric contact at the sampled action boundary between any collision surface "
            "of the controlled right gripper (palm, fingers or pads) and a collision geometry attached to "
            "the selected knob. It excludes robot arm, other knobs and other fixtures. "
            "The separate contact metric remains the fraction of two fingerpad groups touching that knob."
        )
        return prior
