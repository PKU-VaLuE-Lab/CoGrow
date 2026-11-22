"""The informed controller with native microwave facts, without a preset curriculum."""
from . import informed_planner as informed

TASKS = ("TurnOnMicrowave",)
METRICS = informed.METRICS
CONTROL_KEYS = informed.CONTROL_KEYS
validate_controls = informed.validate_controls

CONTRACT = informed.CONTRACT.replace(
    "native RoboCasa OpenDrawer/CloseDrawer", "native RoboCasa TurnOnMicrowave"
).replace(
    "The immutable success predicate is the native all-joints >=.95 (open) or <=.05\n"
    "(close) test. Geometric scores, phase completion, and contact are NOT success.",
    "The immutable native success predicate requires the microwave to be on AND\n"
    "the native end-effector site to be more than 0.15 m from the start button.\n"
    "The native fixture turns on upon gripper/start-button contact while its door\n"
    "is not open. Stop-button contact or an open door can turn it off. The goal\n"
    "metric is only the on/off state, not complete task success. Grasping is not\n"
    "required by the native predicate. These are task facts, not a prescribed\n"
    "phase order; derive any curriculum and reward changes from this run."
).replace("handle", "button")
CONTRACT += """\nMicrowave-specific metric definitions replace any drawer interpretation:
reach uses grip-site/button distance; grasp is the native two-finger contact test
against that button; goal is the native turned_on boolean. reach_long and front
use the declared metric distance scale. align compares gripper local +z with the
inward button-face normal, without a handle-long-axis term. contact is the same
any-gripper/start-button contact tested by the native fixture. Contact and on/off
are privileged reward/planner measurements shared by all methods. New metrics
do not enlarge the 88-D actor input. The original observed target-state scalar
is now microwave on/off, replacing drawer opening fraction. Native success uses
the native eef site; telemetry separately reports its distance and the grip-site
distance. Neither a contact flag nor goal=1 replaces native success.
"""


def initial_curriculum(task):
    if task not in TASKS:
        raise ValueError("Unsupported microwave task")
    return informed.initial_curriculum(task)


def validate_curriculum(curriculum, **kwargs):
    if curriculum.get("task") not in TASKS:
        raise ValueError("Unsupported microwave task")
    return informed.validate_curriculum(curriculum, **kwargs)


def apply_decision(curriculum, decision, **kwargs):
    validate_curriculum(curriculum)
    return informed.apply_decision(curriculum, decision, **kwargs)


def ask_decision(curriculum, config, evidence, memory, output_dir, **kwargs):
    validate_curriculum(curriculum)
    return informed.ask_decision(curriculum, config, evidence, memory, output_dir,
                                 contract=CONTRACT, decision_validator=apply_decision, **kwargs)
