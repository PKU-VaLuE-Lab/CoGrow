"""Existing microwave facts with explicit shared-trunk SAC control semantics."""
from copy import deepcopy

from cogrow.robotics.planner import _number
from . import adaptive_planner, informed_planner, microwave_frontier_planner

TASKS = microwave_frontier_planner.TASKS
METRICS = microwave_frontier_planner.METRICS
initial_curriculum = microwave_frontier_planner.initial_curriculum
validate_curriculum = microwave_frontier_planner.validate_curriculum
CONTROL_KEYS = (adaptive_planner.CONTROL_KEYS - {'gae_lambda','entropy_coef'}) | {'sac_target_entropy'}


def _contract():
    result = microwave_frontier_planner.CONTRACT
    replacements = {
        'Allowed controls: learning_rate (0,1), entropy_coef [0,1], gamma (0,1),\ngae_lambda [0,1], dense_reward_scale [0,10], dense_metric_weight [0,1],':
            'Allowed controls: learning_rate (0,1), gamma (0,1),\nsac_target_entropy [-24,-1], dense_reward_scale [0,10], dense_metric_weight [0,1],',
        'reset the corresponding Gaussian standard deviations across all active heads at\napplication time, then PPO continues learning them. No action is fixed or masked,\nno action mean is scripted. Changing entropy also changes their later drift.':
            'reset the corresponding PRE-TANH Gaussian standard deviations at application\ntime, then SAC continues learning their state-dependent outputs. Each selected\nlog-std output row is zeroed and its bias set to log(std). Native actions remain\ntanh-squashed samples in [-1,1]; latent std is not physical action std. No action\nis fixed or masked and no action mean is scripted. The entropy target affects\nthe learned temperature and later exploration.',
        'Learning-rate changes rebuild Adam; head\ntransfer preserves the corresponding weights/moments. Shared weights are retained.':
            'Learning-rate changes retain Adam moments and apply to actor, critic and\nentropy optimizers. Head transfer copies the small actor/critic output layers,\ncritic targets and their corresponding Adam moments. Shared hidden layers are retained.',
        'Network capacity and all\ninitial parameters are unchanged.':
            'Network capacity is fixed within this variant. The initial active SAC\nhead matches the original SAC construction; extra output layers are inert copies.\nTotal parameters including targets are 156500 versus 149276 for the SAC baseline.',
        'Both are one-time updates and PPO continues learning the scales afterwards.':
            'Both are one-time updates and SAC continues learning the latent scales afterwards.',
        'distance and native contact along with the per-head action scales before deciding':
            'distance and native contact along with observed latent-scale summaries before deciding',
        'Configuration phase_action_stds records the last requested\noverrides, not the current learned scales; those are supplied separately.':
            'Configuration phase_action_stds records the last requested overrides.\nlearner_evidence reports state-dependent latent std summaries observed on actual\npolicy-driven training actions, not a constant per-head physical action scale.',
    }
    for old,new in replacements.items():
        if result.count(old) != 1:
            raise RuntimeError('Review the SAC contract after the upstream interface changes: '+old[:50])
        result = result.replace(old,new)
    return result + '''

Shared-trunk CoGrow-SAC learner v1: the native task prior, observed state and metric
library are unchanged. The learner starts like the original SAC baseline: two
128-unit hidden layers, automatic entropy temperature, target entropy -12,
learning rate 3e-4, gamma .99, 100000-transition replay capacity, first 10000
transitions sampled uniformly, batch 256 and one gradient update per transition.
Small actor and twin-critic output layers route by the existing phase ID;
no additional environment observations are introduced. GAE and the PPO entropy
coefficient are not controls here. sac_target_entropy changes the target of the
automatic temperature optimizer, without resetting its learned temperature.

Off-policy replay must match the active training objective. Changes to phase
structure, reward, metric calibration, gamma or actual training focus clear the
SAC transition replay buffer. This is separate from the native phase-entry banks.
The learner then collects 1024 new transitions before resuming gradients; those
transitions count toward the same total budget. Policy weights are retained and
actions continue from the policy, rather than restarting uniform exploration.
Pure learning-rate, entropy-target, action-scale or entry-sampling-probability
changes retain valid transition replay if reward/phase/focus semantics match.
keep_training preserves both learned parameters and valid replay. Inspect the
reported replay resets, valid samples and native outcomes before revising again.
Control application and focus handoffs occur at 512-transition boundaries;
the original development cadence, call cap and total interaction budget apply.
No baseline weights, diagnostic trajectories or independent-test outcomes enter
this controller. Judge progress by fresh-root native development success.
'''


CONTRACT = _contract()


def validate_controls(changes, *, replay_supported=True):
    if not isinstance(changes,dict) or set(changes)-CONTROL_KEYS:
        raise ValueError('Unsupported SAC control')
    adaptive_planner.validate_controls({k:v for k,v in changes.items() if k!='sac_target_entropy'},
                                       replay_supported=replay_supported)
    if 'sac_target_entropy' in changes:
        value = changes['sac_target_entropy']
        if not _number(value) or not -24 <= value <= -1:
            raise ValueError('SAC target entropy must be finite and in [-24,-1]')


def apply_decision(curriculum,decision,*,replay_supported=True):
    validate_curriculum(curriculum)
    changes = decision.get('config_changes',{})
    validate_controls(changes,replay_supported=replay_supported)
    projected = deepcopy(decision)
    if 'config_changes' in projected:
        projected['config_changes'] = {k:v for k,v in changes.items() if k!='sac_target_entropy'}
    updated,sources,checked = adaptive_planner.apply_decision(curriculum,projected,
                                                            replay_supported=replay_supported)
    if 'sac_target_entropy' in changes:
        checked['sac_target_entropy'] = changes['sac_target_entropy']
    return updated,sources,checked


def ask_decision(*args,**kwargs):
    return informed_planner.ask_decision(*args,**kwargs,contract=CONTRACT,
        control_validator=validate_controls,decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
