"""A concise, measurable controller contract for the new shared-prior study."""
from cogrow_core.planning.prompts import read_prompt
from .optimization_prompts import (
    ACTIVE_REFINEMENT, CENSUS_REFINEMENT, REWARD_CALIBRATION, select_contract,
)
from . import informed_planner, adaptive_planner
from .informed_planner import METRICS, initial_curriculum, validate_curriculum
from .adaptive_planner import CONTROL_KEYS, validate_controls, apply_decision

TASKS = ('CloseDrawer', 'TurnOnMicrowave', 'TurnOffMicrowave', 'StartCoffeeMachine', 'OpenDrawer', 'OpenMicrowave', 'CloseMicrowave')

CONTRACT = read_prompt("robocasa/optimization/paper.txt")


def ask_decision(*args, **kwargs):
    evidence=args[2] if len(args)>2 else kwargs['evidence']
    contract = select_contract(evidence, CONTRACT, calibration=REWARD_CALIBRATION)
    return informed_planner.ask_decision(*args, **kwargs, contract=contract,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
