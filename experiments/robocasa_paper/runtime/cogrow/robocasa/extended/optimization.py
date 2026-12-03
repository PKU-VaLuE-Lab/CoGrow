"""Explicit November 11 development candidates, shared across matched PPO arms.

Only features, reward specifications, and learner initialization change. Native
actions, dynamics, fresh resets, termination and success remain untouched.
"""
import numpy as np
import torch
from .informed_policy import InformedHeadPolicy, geometric_state, base_rotation


def add_task_metrics(env, metrics, geometry):
    """Versioned bounded shaping library; neither metric is native success."""
    goal = float(metrics['goal'])
    if env.task in ('CloseDrawer', 'OpenDrawer', 'OpenMicrowave', 'CloseMicrowave', 'TurnOnSinkFaucet', 'TurnOnStove', 'TurnOffStove'):
        retreat = 0.0
        progress = .4 * metrics['reach_long'] + .6 * goal
    else:
        # Native appliance success checks distance from the EEF site. Use the
        # nearest native target button, including every coffee start button.
        native = env._native
        eef = np.asarray(native.sim.data.site_xpos[native.robots[0].eef_site_id['right']])
        distances = [np.linalg.norm(eef-native.sim.data.geom_xpos[native.sim.model.geom_name2id(n)])
                     for n in env._handle_geometry()[0]]
        retreat = goal * float(np.clip(min(distances) / .15, 0., 1.))
        progress = (1.-goal) * .5 * metrics['reach_long'] + goal * .5 + .5 * retreat
    return {**metrics, 'retreat': float(retreat), 'task_progress': float(np.clip(progress, 0., 1.))}


def compact_geometry(state):
    """Relative geometry without redundant world pose or noisy accelerations.

Uses a deterministic subset/re-expression of the same 88 recorded numbers.
Output stays 88-D (zero padded), preserving the exact head/network capacity.
"""
    raw = state.float()
    transformed = geometric_state(raw)
    rotation = base_rotation(raw[..., 53:57])
    target_rot = raw[..., 78:84].reshape(-1, 3, 2)
    target_rot = torch.bmm(rotation.transpose(1, 2), target_rot).reshape(-1, 6)
    pieces = [raw[..., 7:21], raw[..., 21:28]/10., transformed[..., 35:38],
              raw[..., 46:48]/.04, raw[..., 48:50]/.2,
              raw[..., 57:68], transformed[..., 75:78], target_rot, raw[..., 84:88]]
    features = torch.cat(pieces, -1).clamp(-5, 5)
    out = torch.zeros_like(raw)
    out[..., :features.shape[-1]] = features
    return out


class CompactGeometryHeadPolicy(InformedHeadPolicy):
    def _prepared(self, obs):
        return {**obs, 'state': compact_geometry(obs['state'])}


def enrich_prior(prior, experiment):
    prior = dict(prior)
    prior['optimization_protocol'] = experiment
    # Door and stove runs used separate descriptions of the same geometry signals.
    fixture_family = 'drawer/door' if prior.get('task') in {'OpenDrawer', 'OpenMicrowave', 'CloseMicrowave'} else 'drawer/door/faucet'
    prior['geometry_library'] = dict(prior.get('geometry_library', {}),
        retreat=f'Native target goal times clip(min EEF-to-all-target-button distances / 0.15 m, 0, 1); zero for {fixture_family} manipulation.',
        task_progress=f'Buttons: (1-goal)*0.5*reach_long + 0.5*goal + 0.5*retreat. {fixture_family.capitalize()}: 0.4*reach_long+0.6*goal. These bounded scores are shaping only.',
        reward_only='All nine metrics are reward/planner telemetry; actor uses the declared common preprocessing of the original 88-D state.')
    prior['reward_rule'] = ('native_weight*native_reward + dense_reward_scale*(Phi_after-Phi_before) + dense_metric_weight*Phi_after + phase_bonus; terminal Phi is the measured physical value. This is a declared progress reward, not potential-based policy-invariant shaping.'
        if experiment['config'].get('shaping_rule') == 'progress' else 'Original discounted potential shaping with zero terminal potential, plus declared occupancy/phase terms.')
    prior['input_preprocessing'] = experiment.get('observation', 'informed')
    return prior
