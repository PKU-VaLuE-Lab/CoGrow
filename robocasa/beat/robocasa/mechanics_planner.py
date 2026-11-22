"""Informed controls with additional native facts; no prescribed task sequence."""
from .informed_planner import (
    TASKS, METRICS, ACTION_GROUPS, CONTROL_KEYS, CONTRACT,
    initial_curriculum, validate_curriculum, validate_controls, apply_decision,
)
from . import informed_planner


MECHANICS_CONTRACT = CONTRACT + """

Mechanics interface v2 adds native joint/actuator parameters and controller
source, joint-limit/finger/mode telemetry, and phase-conditioned metric means.
No diagnostic trajectories, successful poses, action sequences, demonstrations,
new policy observations or new reward features are supplied. The initial prior,
controls, success predicate, budgets and learned policy are unchanged from v1.

Use the native mechanics to interpret measured failures. A Cartesian proximity
or alignment score alone does not show a pose can be maintained without a joint
limit or collision. Gripper and mode commands are sign-based; reducing their
Gaussian std around a zero mean does not create a hold command. Joint margins
and phase-conditioned measurements can distinguish lack of downstream exposure
from a failure after a handoff. Any task stages must still be chosen from this
run's evidence; the interface prescribes no sequence or controller.

For an unchanged leaf potential, discounted shaping telescopes:
sum_t gamma^t*(gamma*Phi[t+1]-Phi[t]) = -Phi[0]+gamma^T*Phi[T].
Thus changing a potential's scale does not itself change the optimal task reward;
approximate value learning, truncation and sparse discovery still matter. Inspect
the measured learning response. Available phase bonuses or occupancy rewards
can change subgoal incentives, but occupancy can reward waiting and is not policy
invariant. Prefer interventions with measurable predictions over assuming that
larger shaped returns establish useful behavior. Native success remains final.
"""


def ask_decision(*args, **kwargs):
    return informed_planner.ask_decision(*args, **kwargs, contract=MECHANICS_CONTRACT)
