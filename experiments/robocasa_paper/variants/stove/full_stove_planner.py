"""Online structural CoGrow for the limited-knob stove, using the original validators."""

from copy import deepcopy

from cogrow.robocasa.informed_planner import METRICS as METRICS
from cogrow.robocasa import informed_planner, optimization_planner
from cogrow.robocasa.adaptive_planner import CONTROL_KEYS, apply_decision, validate_controls
from cogrow.robocasa.reward_arithmetic_feedback import (
    CONTRACT as ARITHMETIC_CONTRACT,
    build_reward_arithmetic,
)


def contract():
    base = optimization_planner.CONTRACT
    base = base.replace(
        "At most 12 reviews; respect the remaining\nbudget.",
        "Use the current review_schedule call cap, intervals and remaining budget.",
    )
    base = base.replace(
        "changing learning_rate rebuilds Adam.", "changing learning_rate preserves Adam history."
    )
    base = base.replace(
        "Lower movement noise near contact;", "Use measured execution evidence to assess action noise;"
    )
    base = base.replace("The nine bounded metrics", "The ten bounded metrics").replace(
        "contact, retreat, task_progress. The last two are defined in environment_prior.",
        "contact, retreat, task_progress, hand_contact. Definitions are supplied in environment_prior.",
    )
    base = base.replace("ONE_OF_NINE_METRICS", "ONE_OF_TEN_METRICS").replace(
        "all nine metric keys", "all ten metric keys"
    )
    census = optimization_planner.CENSUS_REFINEMENT.replace(
        "Maintain the proven root head and change one small, measured control at a time.",
        "The run starts from scratch. Keep or revise the structural routing from its observed physical evidence.",
    )
    return (
        base
        + census
        + ARITHMETIC_CONTRACT
        + """

Native TurnOffStove uses the selected knob, its bounded joint and the original burner predicate.
The supplied goal metric increases toward the physically reachable OFF interval; its reset value
varies across episodes. Read the signed and reset-relative motion, contact and completed-episode
counts alongside fresh-root native outcomes. An absolute angle-progress threshold can already
hold at reset. A useful handoff identifies an attained physical state in this run.
All one-to-three-leaf curricula accepted by the structural validator are available.
hand_contact and contact are different optional reward and handoff metrics. hand_contact is the
binary contact of any part of the robot gripper with the selected knob. contact measures fingerpads.
An observed touch is not proof of torque, correct turning direction or sustained OFF progress.
When evidence supports distinct approach and turning behavior, the planner can split the current
head, adjust per-phase rewards, and later merge or revise them. A single head remains an option.
Justify each change using this run's own evidence and predict its effect on motion toward OFF.
Approach or fingerpad contact alone does not establish useful turning. Check whether proposed
handoffs are reached at reset, reached during training, and followed by the native outcome.
This task has no replay bank. Use the actual supplied review schedule and native reset protocol.
"""
    )


def ask_decision(curriculum, config, evidence, *args, **kwargs):
    assert curriculum["task"] == "TurnOffStove"
    evidence = deepcopy(evidence)
    evidence["deterministic_reward_arithmetic"] = build_reward_arithmetic(curriculum, config, evidence)
    return informed_planner.ask_decision(
        curriculum,
        config,
        evidence,
        *args,
        **kwargs,
        contract=contract(),
        control_validator=validate_controls,
        decision_validator=apply_decision,
        control_keys=CONTROL_KEYS,
    )
