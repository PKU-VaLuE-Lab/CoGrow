"""Environment-independent checks and review timing for online CoGrow."""
from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path


def validate_controls(changes, allowed):
    unknown = set(changes) - set(allowed)
    if unknown:
        raise ValueError(f"unsupported config changes: {sorted(unknown)}")
    for key, value in changes.items():
        if key in ("add_native_reward", "replay_internal_skill_entries"):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            continue
        if key == "model_architecture":
            if value not in ("first_layer_shared", "gru_memory"):
                raise ValueError("unsupported architecture")
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{key} must be finite and numeric")
        if key in ("gamma", "learning_rate"):
            valid = 0 < value < 1
        elif key in ("gae_lambda", "frontier_reset_probability"):
            valid = 0 <= value <= 1
        else:
            valid = value >= 0
        if not valid:
            raise ValueError(f"invalid {key}: {value}")


def review_delay(decision, default, minimum, maximum):
    value = decision.get("review_after_frames", default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("review_after_frames must be a positive integer")
    return max(minimum, min(maximum, value))


def recover_review_context(context):
    """Recover a legacy call's focus from its original evidence, never live state."""
    if "focus_node_ids" in context:
        return context
    try:
        evidence = json.loads((Path(context["directory"]) / "evidence/statistics.json").read_text())
        source_focus = evidence.get("focus_node_ids")
    except (OSError, ValueError):
        source_focus = None
    return dict(context, focus_node_ids=source_focus)


def apply_current_review(decision, context, revision, focus_node_ids, apply_decision):
    """Apply a reply only while its curriculum and training focus still match.

    Automatic graduation does not increment the curriculum revision. A reply
    from before graduation must not move training back to its earlier focus.
    Rejected replies remain recorded; callers request fresh evidence under the
    existing call budget, without applying their changes or decision memory.
    """
    source_focus = context.get("focus_node_ids")
    current_focus = list(focus_node_ids)
    if context.get("revision") != revision:
        reason = "curriculum_changed"
    elif source_focus is None:
        reason = "missing_focus_context"
    elif list(source_focus) != current_focus:
        reason = "focus_changed"
    else:
        apply_decision(decision)
        return None
    return dict(reason=reason, source_revision=context.get("revision"),
                current_revision=revision,
                source_focus_node_ids=None if source_focus is None else list(source_focus),
                current_focus_node_ids=current_focus)


def progress_summary(history, since):
    """Describe fixed-world learning progress without treating repeats as trials."""
    before = [r for r in history if r["total_frames"] <= since][-3:]
    after = [r for r in history if r["total_frames"] > since]
    recent = after[-3:]
    mean = lambda rows: sum(r["success_rate"] for r in rows) / len(rows) if rows else None
    baseline, current = mean(before), mean(recent)
    return dict(intervention_frame=since, baseline_mean=baseline,
                recent_mean=current, evaluations_since=len(after),
                best_since=max((r["success_rate"] for r in after), default=None),
                change=None if baseline is None or current is None else current-baseline,
                note="Descriptive only: repeated fixed development worlds, no independent-trial confidence claim.")


def previous_decision_summary(events, history, total_frames):
    """Report when the latest accepted experiment began, including keep decisions.

    Derive this from recorded events so full-state recovery preserves the same
    timing without a new mutable counter. Failed, stale, and pending reviews
    must not replace the latest accepted decision or supply its evidence frame.
    """
    source_frame = None
    accepted = None
    for event in events:
        kind = event["event"]
        if kind == "planner_started":
            source_frame = event.get("frame")
        elif kind in ("planner_revision_applied", "planner_kept_training"):
            decision = event["decision"]
            accepted = dict(action=decision["action"], evidence_frame=source_frame,
                            applied_frame=event["total_frames"],
                            requested_review_after_frames=decision.get("review_after_frames"))
            source_frame = None
        elif kind in ("planner_error", "planner_stale"):
            source_frame = None
    if accepted is None:
        return None
    return dict(accepted, frames_since_application=total_frames-accepted["applied_frame"],
                root_progress_since_application=progress_summary(history, accepted["applied_frame"]))
