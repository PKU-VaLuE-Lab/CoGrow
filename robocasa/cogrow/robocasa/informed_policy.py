"""Fixed unit scaling and task-relative features from the SAME 88-D input.

No extra simulator sensor or action controller is introduced. This preprocessing
is also used by the matched fixed-prior and SAC controls in informed studies.
"""
import math
import torch

from cogrow_core.algorithms.ppo.sb3_policy import HeadActorCriticPolicy, StateOnlyExtractor


def base_rotation(quaternion):
    """Native observation quaternions use xyzw."""
    q = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(-1, 3, 3)


def geometric_state(state):
    if state.shape[-1] != 88:
        raise ValueError("Informed preprocessing requires the audited native 88-D state schema")
    raw = state.float()
    x = raw.clone()
    x[..., :7] /= torch.pi
    x[..., 21:28] /= 10.0  # joint velocities, rad/s
    x[..., 28:35] /= 100.0  # joint accelerations, rad/s^2
    x[..., 46:48] /= .04  # Panda finger travel, m
    x[..., 48:50] /= .2
    rotation = base_rotation(raw[..., 53:57])
    base = raw[..., 50:53]
    # Express redundant world positions in the action's mobile-base frame.
    # EEF position becomes the handle displacement; fixture and handle retain
    # their base-relative locations. The original base position remains scaled.
    x[..., 35:38] = torch.bmm((raw[..., 75:78] - raw[..., 35:38]).unsqueeze(1), rotation).squeeze(1)
    for start in (68, 75):
        x[..., start:start+3] = torch.bmm((raw[..., start:start+3] - base).unsqueeze(1), rotation).squeeze(1)
    x[..., 50:53] /= 5.0
    return x.clamp(-10, 10)


class InformedExtractor(StateOnlyExtractor):
    def forward(self, observations):
        return geometric_state(observations["state"])


class InformedHeadPolicy(HeadActorCriticPolicy):
    """Original head capacity and distribution, with deterministic preprocessing."""
    def _prepared(self, obs):
        return {**obs, "state": geometric_state(obs["state"])}

    def get_distribution(self, obs):
        return super().get_distribution(self._prepared(obs))

    def predict_values(self, obs):
        return super().predict_values(self._prepared(obs))

    # Parent forward/evaluate_actions call the two methods above, so features
    # are transformed exactly once, for both rollout and PPO optimization.


@torch.no_grad()
def apply_exploration_controls(policy, curriculum, changes):
    """Global resets followed by phase overrides; retain all untouched weights/moments."""
    from .informed_planner import ACTION_GROUPS
    names = [leaf['name'] for leaf in curriculum['leaves']]
    overrides = changes.get('phase_action_stds', {})
    if set(overrides) - set(names):
        raise ValueError('Cannot apply stds to an absent policy head')
    operations = []
    for group, (start, end) in ACTION_GROUPS.items():
        if 'std_'+group in changes:
            operations.append((slice(None), start, end, changes['std_'+group]))
    for name, groups in overrides.items():
        for group, value in groups.items():
            start, end = ACTION_GROUPS[group]
            operations.append((names.index(name), start, end, value))
    state = policy.optimizer.state.get(policy.log_std, {})
    for row, start, end, value in operations:
        policy.log_std[row, start:end].fill_(math.log(value))
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state:
                state[key][row, start:end].zero_()
