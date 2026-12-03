"""Expose conversion diagnostics once this learner has observed repeated full and partial openings."""

from cogrow.robocasa.informed_planner import METRICS as METRICS
from cogrow.robocasa import optimization_planner
import open_planner
from cogrow.robocasa.adaptive_planner import apply_decision


def support(report):
    groups = report["windows"][0]["effective_revisions"]
    return {
        revision: dict(
            preterminal_half_open=data["gates"]["opening_050"]["preterminal_hits"], native=data["native"]
        )
        for revision, data in groups.items()
    }


def attach(evidence, report, history, frame, first_frame):
    from conversion import update_report

    counts = support(report)
    if first_frame is None and any(
        v["preterminal_half_open"] >= 8 and v["native"] >= 4 for v in counts.values()
    ):
        first_frame = frame
    evidence["hinge_conversion_evidence_status"] = dict(
        active=first_frame is not None,
        first_active_frame=first_frame,
        latest_fresh_root_by_revision=counts,
        availability="Additional recent conversion and learner summaries start after eight preterminal half-openings and four native successes within one reward revision in the latest window. All validated optimizer, reward and structural controls are available throughout.",
    )
    if first_frame is not None:
        evidence["fresh_root_handoffs"] = report
        evidence["completed_ppo_updates"] = update_report(history, frame)
    return first_frame


def ask_decision(curriculum, config, evidence, *args, **kwargs):
    assert optimization_planner.apply_decision is open_planner.apply_decision is apply_decision
    planner = (
        open_planner if evidence["hinge_conversion_evidence_status"]["active"] else optimization_planner
    )
    return planner.ask_decision(curriculum, config, evidence, *args, **kwargs)
