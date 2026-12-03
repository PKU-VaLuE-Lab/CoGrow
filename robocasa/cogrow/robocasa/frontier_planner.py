"""Mechanics-v2 controls plus explicitly declared, measured entry replay."""
from copy import deepcopy

from cogrow.robotics.planner import _number
from . import informed_planner
from .informed_planner import TASKS, METRICS, ACTION_GROUPS, initial_curriculum, validate_curriculum
from .mechanics_planner import MECHANICS_CONTRACT

CONTROL_KEYS = {*informed_planner.CONTROL_KEYS, 'frontier_reset_probability'}


def with_frontier_replay(contract):
    """Add replay controls to a task's existing native facts, without new phases."""
    result = contract
    replacements = {
        'Return one JSON decision. Native success, resets, physical dynamics, 12-D action,':
            'Return one JSON decision. Native success, physical dynamics, 12-D action,',
        'No policy weights or successful entries are supplied. No state replay is allowed.':
            'No policy weights or successful entries are supplied. Only this learner\'s own reached phase entries may be replayed for conditional training.',
        '''Focus_names defaults to ["root"]. Optional non-root leaf focuses still start
from fresh native resets and must physically execute their prerequisites; no
teleports or stored successful states. They end when their named leaf completes''':
            '''Focus_names defaults to ["root"]. Root and first-leaf focus always start
from fresh native resets. Non-first-leaf focus may use this worker's actually
reached phase entries with frontier_reset_probability in [0,1], initially 0.
An empty bank falls back to fresh resets. Original elapsed time is retained,
so continuation has only the original remaining horizon. No states may be
invented or imported. Focus episodes end when their named leaf completes''',
    }
    for old, new in replacements.items():
        if result.count(old) != 1:
            raise RuntimeError('Mechanics contract changed; review frontier semantics')
        result = result.replace(old, new)
    return result + '''

Frontier interface v3 is a training-sampling method extension. You may set
frontier_reset_probability in [0,1] through config_changes when evidence supports
conditional training. Each worker retains at most four real phase-entry states.
training_frontier_banks reports availability by phase; phase statistics distinguish
exposure and frontier_episode gives the fraction of replay-episode transitions.
Reward-only/focus changes preserve compatible banks; renamed phases, changed
completion predicates or their geometric calibration invalidate affected entries.
No predefined stages are supplied. Root/final evaluation never uses these banks.
Conditional successes cannot establish root competence; judge root development
success before claiming transfer. No diagnostic trajectories enter this interface.
'''


def _contract():
    old = 'controls, success predicate, budgets and learned policy are unchanged from v1.'
    new = 'non-replay controls, success predicate, budgets and learned policy are unchanged from v1.'
    if MECHANICS_CONTRACT.count(old) != 1:
        raise RuntimeError('Mechanics contract changed; review frontier semantics')
    return with_frontier_replay(MECHANICS_CONTRACT.replace(old, new))


FRONTIER_CONTRACT = _contract()


def validate_controls(changes, *, replay_supported=True):
    if not isinstance(changes, dict):
        raise ValueError('Controls must be a dictionary')
    informed_planner.validate_controls({k:v for k,v in changes.items() if k != 'frontier_reset_probability'})
    probability = changes.get('frontier_reset_probability', 0.)
    if not _number(probability) or not 0 <= probability <= 1 or (not replay_supported and probability != 0):
        raise ValueError('Frontier probability requires replay support and a finite value in [0,1]')


def apply_decision(curriculum, decision, *, replay_supported=True):
    d = deepcopy(decision)
    changes = d.get('config_changes', {})
    validate_controls(changes, replay_supported=replay_supported)
    if 'config_changes' in d:
        d['config_changes'] = {k:v for k,v in changes.items() if k != 'frontier_reset_probability'}
    updated, sources, checked = informed_planner.apply_decision(curriculum, d)
    if 'frontier_reset_probability' in changes:
        checked['frontier_reset_probability'] = changes['frontier_reset_probability']
    return updated, sources, checked


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=FRONTIER_CONTRACT,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
