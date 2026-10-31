"""Audit weak-start provenance and the actual online decision history.

This is an analysis tool. It never supplies evidence to the planner and does
not turn development progress into a SOTA claim.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
GOALS = {
    "collect_diamond": dict(type="inventory_at_least", field="diamond", target=1),
    "enter_dungeon": dict(type="player_level_at_least", level=1),
    "unlock_gnomish_ladder": dict(type="all", conditions=[
        dict(type="player_level_equals", level=1),
        dict(type="current_level_kills_at_least", kills=8)]),
    "enter_gnomish_mines": dict(type="player_level_at_least", level=2),
}
EVIDENCE_FILES = {
    "statistics.json", "curriculum.json", "original_prior.md", "interface.txt",
    "environment/game_logic.py", "environment/constants.py", "environment/craftax_state.py",
}
OBSERVATION_CONTRACT_ASSET = "assets/craftax/observation_contract.txt"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_contract_checks(directory, provenance):
    """Select the evidence contract from launch provenance, including legacy runs."""
    expected_files = EVIDENCE_FILES.copy()
    observation_matches = True
    if OBSERVATION_CONTRACT_ASSET in provenance["sha256"]:
        expected_files.add("observation_contract.txt")
        observation = directory / "observation_contract.txt"
        observation_matches = (observation.is_file() and digest(observation)
                               == provenance["sha256"][OBSERVATION_CONTRACT_ASSET])
    files = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    return dict(evidence_whitelist=files == expected_files,
                observation_contract_matches_provenance=observation_matches)


def applied_configuration(initial, events):
    expected = dict(initial)
    for event in events:
        if event["event"] == "planner_revision_applied":
            expected.update(event["decision"].get("config_changes", {}))
    return expected


def development_window(history, frame, end=None):
    before = [r for r in history if r["total_frames"] <= frame][-3:]
    after = [r for r in history if r["total_frames"] > frame
             and (end is None or r["total_frames"] < end)][:3]
    mean = lambda rows: sum(r["success_rate"] for r in rows)/len(rows) if rows else None
    return dict(before_mean=mean(before), after_mean=mean(after),
                before_evaluations=len(before), after_evaluations=len(after))


def audit_run(study, arm, task, seed):
    run = study / arm / task / f"s{seed}"
    if not (run / "manifest.json").exists():
        return dict(arm=arm, task=task, seed=seed, status="pending"), []
    manifest = read(run / "manifest.json")
    provenance = read(run / "provenance.json")
    original = manifest["initial_config"]
    controller = manifest["controller"]
    spec_path = Path(manifest["skills"])
    prior_path = Path(manifest["planner_prior"])
    spec = read(spec_path)
    checks = dict(
        single_original_leaf=len(spec["skills"]) == 1,
        original_spec_unchanged=digest(spec_path) == provenance["sha256"][f"assets/craftax/initial/{task}.json"],
        original_prior_unchanged=digest(prior_path) == provenance["sha256"][f"assets/craftax/priors/{task}.md"],
        initial_goal_correct=spec["skills"][-1]["success_condition"] == GOALS[task],
        final_goal_unchanged=manifest["curriculum"]["final_goal_condition"] == GOALS[task],
        random_initial_policy=original.get("initial_checkpoint", "") == "",
        original_mlp_start=original["model_architecture"] == "first_layer_shared",
        no_reference_targets=controller.get("performance_target") is None,
        full_state_continuation=manifest.get("continuation_is_exact", False),
    )
    if arm == "online":
        checks["requested_model"] = controller["model"] == "gpt-6.1-sol"
        checks["requested_effort"] = controller["reasoning_effort"] == "xhigh"
    else:
        checks["no_planner_in_fixed_arm"] = controller["model"] == ""
    env_hashes = read(study / "environment.json")["environment_sha256"]
    events = manifest["codex_events"]
    expected_config = applied_configuration(original, events)
    actual_config = manifest["config_values"]
    config_mismatches = {key: dict(expected=expected_config.get(key), actual=actual_config.get(key))
                         for key in expected_config.keys() | actual_config.keys()
                         if expected_config.get(key) != actual_config.get(key)}
    checks["applied_configuration_matches_decisions"] = not config_mismatches
    pending = None
    decisions = []
    call_checks = []
    errors = []
    discarded_reviews = []
    source_focus = current_focus = None
    focus_advances = []
    for event in events:
        if event["event"] == "planner_started":
            pending = event
            directory = Path(event["directory"]) / "evidence"
            statistics = read(directory / "statistics.json")
            source_focus = list(statistics["focus_node_ids"])
            current_focus = list(source_focus)
            focus_advances = []
            call_checks.append(dict(
                frame=event["frame"],
                **evidence_contract_checks(directory, provenance),
                original_prior=digest(directory / "original_prior.md") == digest(prior_path),
                original_interface=digest(directory / "interface.txt") == provenance["sha256"]["assets/craftax/online_interface.txt"],
                original_goal_at_review=read(directory / "curriculum.json")["final_goal_condition"] == GOALS[task],
                original_environment=all(digest(directory / "environment" / name) == expected
                                         for name, expected in env_hashes.items()),
                own_past_evidence=(statistics["total_frames"] == event["frame"]
                    and all(row["total_frames"] <= event["frame"]
                            for key in ("root_evaluations", "focus_evaluations") for row in statistics[key])),
                captured_focus_matches_evidence=("focus_node_ids" not in event
                    or event["focus_node_ids"] == source_focus),
            ))
        elif event["event"] == "focus_advanced" and pending:
            focus_advances.append({key: event[key] for key in
                                   ("total_frames", "previous", "current", "conditional_rate")})
            if current_focus and event["current"] in current_focus:
                current_focus = current_focus[current_focus.index(event["current"]):]
            else:
                current_focus = [event["current"]]
        elif event["event"] in ("planner_revision_applied", "planner_kept_training"):
            decision = event["decision"]
            response = Path(pending["directory"]) / "decision.json" if pending else None
            matches = bool(response and response.exists() and read(response) == decision)
            decisions.append(dict(
                arm=arm, task=task, seed=seed, applied_frame=event["total_frames"],
                evidence_frame=pending["frame"] if pending else None,
                action=decision["action"], matches_saved_planner_response=matches,
                source_focus_node_ids=source_focus if pending else None,
                focus_before_apply=current_focus if pending else None,
                focus_changed_during_review=bool(pending and source_focus != current_focus),
                focus_advances_during_review=list(focus_advances),
                config_changes=decision.get("config_changes", {}),
                skill_names=[s["name"] for s in decision.get("skills", [])],
                hypothesis=decision.get("experiment", {}).get("hypothesis", ""),
                predicted_effect=decision.get("experiment", {}).get("predicted_effect", ""),
                reason=decision.get("reason", ""),
                immutable_goal=("final_goal_condition" not in decision
                                or decision["final_goal_condition"] == GOALS[task]),
            ))
            pending = None
        elif event["event"] == "planner_error":
            errors.append(dict(frame=event["total_frames"], error=event["error"]))
            pending = None
        elif event["event"] == "planner_stale":
            discarded_reviews.append(event)
            pending = None
    for index, decision in enumerate(decisions):
        end = decisions[index+1]["applied_frame"] if index+1 < len(decisions) else None
        decision.update(development_window(manifest["root_goal_history"], decision["applied_frame"], end))
    checks["call_budget_respected"] = len(call_checks) <= controller["max_calls"]
    checks["all_decisions_match_saved_responses"] = all(d["matches_saved_planner_response"] for d in decisions)
    checks["all_decisions_preserve_goal"] = all(d["immutable_goal"] for d in decisions)
    checks["all_evidence_checks"] = all(all(v for k, v in c.items() if k != "frame") for c in call_checks)
    if arm == "fixed":
        checks["no_fixed_revisions"] = not decisions and not call_checks
    row = dict(arm=arm, task=task, seed=seed, status=manifest["status"],
        total_frames=manifest["total_frames"], checks=checks, integrity_consistent=all(checks.values()),
        calls=len(call_checks), revisions=sum(d["action"] == "revise_curriculum" for d in decisions),
        keep_decisions=sum(d["action"] == "keep_training" for d in decisions),
        errors=errors, pending_review=bool(pending), call_checks=call_checks,
        discarded_reviews=discarded_reviews,
        decisions_after_focus_change=sum(d["focus_changed_during_review"] for d in decisions),
        config_mismatches=config_mismatches)
    return row, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, decisions, pairs = [], [], []
    for seed in (0, 1):
        for task in TASKS:
            configs = []
            for arm in ("online", "fixed"):
                row, ledger = audit_run(args.study, arm, task, seed)
                rows.append(row); decisions.extend(ledger)
                path = args.study / arm / task / f"s{seed}" / "manifest.json"
                if path.exists(): configs.append(read(path)["initial_config"])
            pairs.append(dict(task=task, seed=seed, complete=len(configs) == 2,
                              identical_initial_config=len(configs) == 2 and configs[0] == configs[1]))
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(generated_at=datetime.now(timezone.utc).isoformat(),
        audit_script_sha256=digest(Path(__file__)),
        runs=rows, initial_pairs=pairs, decisions=decisions,
        decisions_after_focus_change=sum(d["focus_changed_during_review"] for d in decisions),
        trace_audit_complete=all(row["status"] == "total_budget_exhausted"
            and row.get("integrity_consistent", False) for row in rows)
            and all(pair["identical_initial_config"] for pair in pairs),
        note="Trace integrity and descriptive repeated-world development trends only. Replies applied after automatic focus changes are separately flagged; source/configuration consistency does not establish that a reply was timely. Ranking and independent-test evidence are separate; this audit does not establish SOTA.")
    (args.output / "audit.json").write_text(json.dumps(report, indent=2)+"\n")
    columns = ("task", "seed", "evidence_frame", "applied_frame", "action", "config_changes",
               "skill_names", "before_mean", "after_mean", "before_evaluations", "after_evaluations",
               "hypothesis", "predicted_effect", "matches_saved_planner_response",
               "focus_changed_during_review", "source_focus_node_ids", "focus_before_apply")
    with (args.output / "decision_ledger.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in decisions:
            writer.writerow({key: json.dumps(row[key], ensure_ascii=False) if isinstance(row[key], (dict, list))
                              else row[key] for key in columns})
    print(json.dumps(dict(available_runs=sum(r["status"] != "pending" for r in rows),
                         decisions=len(decisions),
                         decisions_after_focus_change=report["decisions_after_focus_change"],
                         trace_audit_complete=report["trace_audit_complete"])), flush=True)


if __name__ == "__main__":
    main()
