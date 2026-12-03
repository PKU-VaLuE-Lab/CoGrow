"""A concise, measurable controller contract for the new shared-prior study."""
from cogrow_core.planning.prompts import read_prompt
from .optimization_prompts import (
    ACTIVE_REFINEMENT, CENSUS_REFINEMENT, REWARD_CALIBRATION, select_contract,
)
from . import informed_planner, adaptive_planner
from .informed_planner import METRICS, initial_curriculum, validate_curriculum
from .adaptive_planner import CONTROL_KEYS, validate_controls, apply_decision

TASKS = ('CloseDrawer', 'TurnOnMicrowave', 'TurnOffMicrowave', 'StartCoffeeMachine', 'OpenDrawer', 'OpenMicrowave', 'CloseMicrowave', 'TurnOnSinkFaucet', 'TurnOnStove', 'TurnOffStove')

CONTRACT = read_prompt("robocasa/optimization/paper.txt")


def ask_decision(*args, **kwargs):
    evidence=args[2] if len(args)>2 else kwargs['evidence']
    contract = select_contract(evidence, CONTRACT, calibration=REWARD_CALIBRATION)
    from copy import deepcopy
    from .reward_arithmetic_feedback import build_reward_arithmetic, CONTRACT as ARITHMETIC_CONTRACT
    curriculum = args[0] if args else kwargs['curriculum']
    config = args[1] if len(args)>1 else kwargs['config']
    evidence = deepcopy(evidence)
    evidence['deterministic_reward_arithmetic'] = build_reward_arithmetic(curriculum, config, evidence)
    if len(args)>2:
        args = (*args[:2], evidence, *args[3:])
    else:
        kwargs = {**kwargs, 'evidence': evidence}
    contract += ARITHMETIC_CONTRACT
    if curriculum['task'] == 'TurnOnStove':
        contract += read_prompt("robocasa/optimization/stove_on.txt")

    if curriculum['task'] == 'TurnOnSinkFaucet':
        contract += read_prompt("robocasa/optimization/faucet.txt")

    contract += read_prompt("robocasa/optimization/conservative.txt")

    if curriculum['task'] == 'TurnOffStove':
        contract += read_prompt("robocasa/optimization/stove_off.txt")

    return informed_planner.ask_decision(*args, **kwargs, contract=contract,
        control_validator=validate_controls, decision_validator=apply_decision,
        control_keys=CONTROL_KEYS)
