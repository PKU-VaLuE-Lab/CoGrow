"""Unprescribed online curriculum for two new native appliance tasks."""
from . import informed_planner, adaptive_planner, frontier_planner

TASKS = ('TurnOffMicrowave', 'StartCoffeeMachine')
METRICS = informed_planner.METRICS
CONTROL_KEYS = adaptive_planner.CONTROL_KEYS
validate_controls = adaptive_planner.validate_controls

CONTRACT = informed_planner.CONTRACT.replace(
    'native RoboCasa OpenDrawer/CloseDrawer', 'native RoboCasa appliance-button tasks'
).replace(
    'The immutable success predicate is the native all-joints >=.95 (open) or <=.05\n'
    '(close) test. Geometric scores, phase completion, and contact are NOT success.',
    'The immutable success predicate is provided in environment_prior.native_success_source.\n'
    'TurnOffMicrowave requires native OFF and retreat from the stop button.\n'
    'StartCoffeeMachine requires native ON and retreat from all native start buttons.\n'
    'The native microwave can also turn off when its door opens; do not change this rule.\n'
    'Goal is target on/off progress only, excluding retreat. Contact is not task success.'
).replace('handle', 'button')
CONTRACT += '\nFixture-forward geometry is an auxiliary direction, not a guaranteed surface normal. Inspect the actual task facts and current-run evidence; no phase sequence is supplied.\n'
CONTRACT = frontier_planner.with_frontier_replay(CONTRACT)
CONTRACT += adaptive_planner.PHASE_EXPLORATION_CONTRACT


def initial_curriculum(task):
    if task not in TASKS:
        raise ValueError('Unsupported button task')
    return informed_planner.initial_curriculum(task)


def validate_curriculum(curriculum, **kwargs):
    if curriculum.get('task') not in TASKS:
        raise ValueError('Unsupported button task')
    return informed_planner.validate_curriculum(curriculum, **kwargs)


def apply_decision(curriculum, decision, **kwargs):
    validate_curriculum(curriculum)
    return adaptive_planner.apply_decision(curriculum, decision, **kwargs)


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=CONTRACT,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
