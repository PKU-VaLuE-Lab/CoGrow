"""The original structural validators with a from-scratch microwave census contract."""

from cogrow.robocasa.informed_planner import METRICS as METRICS
from cogrow.robocasa import informed_planner, optimization_planner
from cogrow.robocasa.adaptive_planner import CONTROL_KEYS, apply_decision, validate_controls


def contract():
    source = optimization_planner.CONTRACT + optimization_planner.CENSUS_REFINEMENT
    edits = {
        "At most 12 reviews; respect the remaining\nbudget.": "Use the current review_schedule and remaining budget.",
        "changing learning_rate rebuilds Adam.": "changing learning_rate preserves Adam moments and counters.",
        "Lower movement noise near contact;": "Use measured behavior to assess movement noise;",
        "Maintain the proven root head and change one small, measured control at a time.": "All one-to-three-leaf structures accepted by the validator are available. Choose a change from current-run evidence and retain mastered behavior.",
    }
    for previous, replacement in edits.items():
        assert source.count(previous) == 1, previous
        source = source.replace(previous, replacement)
    return (
        source
        + """
For this door, distinguish approach, initiating hinge motion and continuing from a partial opening
to half open and to native success. Read effective reward revisions and fresh-root handoff timing,
remaining control time, and native successes with and without each gate. A touch is optional.
Use completed_ppo_updates with early and late physical conversion. Strong exploration or a large
mean-policy update have different observable consequences. Inspect recent action std, clip fraction
and estimated KL together with native outcomes before attributing a decline to learning rate.
An update statistic in isolation gives no optimum. A one-head reward change, phase-specific shaping,
split or learner-only change are available when supported. Pick a concrete physical prediction and
an attainable review step; compare against fresh data from this run before repeating a failed change.
"""
    )


def ask_decision(curriculum, config, evidence, *args, **kwargs):
    assert curriculum["task"] == "OpenMicrowave"
    assert evidence["environment_prior"]["optimization_protocol"]["planner_prompt_variant"] == "census"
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
