"""Frontier-v4: phase-specific exploration without new task priors or rewards."""
from copy import deepcopy

from cogrow.robotics.planner import _number
from . import frontier_planner, informed_planner
from .informed_planner import TASKS, METRICS, ACTION_GROUPS, initial_curriculum, validate_curriculum

CONTROL_KEYS = {*frontier_planner.CONTROL_KEYS, 'phase_action_stds'}
PHASE_EXPLORATION_CONTRACT = '''

Adaptive interface v4 exposes the policy's already separate phase-head Gaussian
scales. A revise decision may include config_changes.phase_action_stds, a map
from NEW curriculum leaf names to action-group stds. Example schema only:
{"LEAF_NAME":{"translation":0.1,"rotation":0.1}}. Allowed group names are
translation, rotation, gripper, base, torso, mode; each std is in [.03,1.5].
Choose values from this run's evidence, not from this schema example. No stage
or phase-specific std is prescribed at initialization. Network capacity and all
initial parameters are unchanged. The existing std_GROUP controls apply to all
heads first; explicit phase entries then override only the named head/groups.
Both are one-time updates and PPO continues learning the scales afterwards.
Only changed Adam moment slices are cleared; no action means are fixed/masked.

Phase-conditioned evidence can reveal different exploration needs after a
handoff. More phase exposure alone does not mean the entered state is maintained
or that the downstream skill is learned. Inspect actual distance, joint-limit
telemetry and native contact along with the per-head action scales before deciding
whether a phase-specific intervention is justified. Gripper/mode sign semantics
still apply: shrinking zero-centred noise does not create a hold command.
Frontier bank summaries also show remaining episode steps; replay never renews
the native horizon. Configuration phase_action_stds records the last requested
overrides, not the current learned scales; those are supplied separately.
'''
CONTRACT = frontier_planner.FRONTIER_CONTRACT + PHASE_EXPLORATION_CONTRACT


def validate_controls(changes, *, replay_supported=True):
    if not isinstance(changes, dict):
        raise ValueError('Controls must be a dictionary')
    frontier_planner.validate_controls({k:v for k,v in changes.items() if k != 'phase_action_stds'},
                                      replay_supported=replay_supported)
    overrides = changes.get('phase_action_stds', {})
    if not isinstance(overrides, dict) or len(overrides) > 3:
        raise ValueError('At most three named phase std overrides are supported')
    for name, groups in overrides.items():
        if not isinstance(name, str) or not name or not isinstance(groups, dict) or not groups:
            raise ValueError('Phase std overrides require leaf names and nonempty group dictionaries')
        if set(groups) - set(ACTION_GROUPS):
            raise ValueError('Unknown phase action group')
        if any(not _number(value) or not .03 <= value <= 1.5 for value in groups.values()):
            raise ValueError('Phase action stds must be finite numbers in [.03,1.5]')


def apply_decision(curriculum, decision, *, replay_supported=True):
    d = deepcopy(decision)
    changes = d.get('config_changes', {})
    validate_controls(changes, replay_supported=replay_supported)
    if 'config_changes' in d:
        d['config_changes'] = {k:v for k,v in changes.items() if k != 'phase_action_stds'}
    updated, sources, checked = frontier_planner.apply_decision(curriculum, d,
                                                               replay_supported=replay_supported)
    if 'phase_action_stds' in changes:
        if set(changes['phase_action_stds']) - {leaf['name'] for leaf in updated['leaves']}:
            raise ValueError('Phase std overrides must name leaves in the revised curriculum')
        checked['phase_action_stds'] = deepcopy(changes['phase_action_stds'])
    return updated, sources, checked


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=CONTRACT,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
