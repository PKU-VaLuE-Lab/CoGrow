"""Frontier-v4: phase-specific exploration without new task priors or rewards."""
from copy import deepcopy

from cogrow_core.planning.prompts import read_prompt
from cogrow.robotics.planner import _number
from . import frontier_planner, informed_planner
from .informed_planner import TASKS, METRICS, ACTION_GROUPS, initial_curriculum, validate_curriculum

CONTROL_KEYS = {*frontier_planner.CONTROL_KEYS, 'phase_action_stds'}
PHASE_EXPLORATION_CONTRACT = read_prompt("robocasa/phase_exploration.txt")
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
