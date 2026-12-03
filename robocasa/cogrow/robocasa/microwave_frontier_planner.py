"""Existing microwave facts plus own-entry replay and per-head exploration."""
from . import adaptive_planner, frontier_planner, informed_planner, microwave_planner

TASKS = microwave_planner.TASKS
METRICS = microwave_planner.METRICS
CONTROL_KEYS = adaptive_planner.CONTROL_KEYS
initial_curriculum = microwave_planner.initial_curriculum
validate_curriculum = microwave_planner.validate_curriculum
validate_controls = adaptive_planner.validate_controls

CONTRACT = frontier_planner.with_frontier_replay(microwave_planner.CONTRACT)
CONTRACT += adaptive_planner.PHASE_EXPLORATION_CONTRACT.replace(
    'distance, joint-limit\ntelemetry and native contact', 'distance and native contact')


def apply_decision(curriculum, decision, **kwargs):
    validate_curriculum(curriculum)
    return adaptive_planner.apply_decision(curriculum, decision, **kwargs)


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=CONTRACT,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
