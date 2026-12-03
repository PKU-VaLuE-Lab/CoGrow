#!/usr/bin/env python3
"""Run a live, guarded Voyager-style typed-library Craftax adaptation.

The visible method semantics are append-only: an LLM can add one new typed
library record after a measured 50M boundary, and cannot revise any record or
the immutable terminal goal.  The existing adaptive trainer supplies the
necessary phase-head expansion internally; its tree mutation is constrained
to insert the new card before an unchanged retained card.  This is an
implementation detail, never an exposed Voyager library split/rewrite.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping


from cogrow.craftax import adaptive as adaptive_train  # noqa: E402
from cogrow.craftax.tree import compile_tree_runtime, index_tree  # noqa: E402
from cogrow.craftax.baselines.voyager.skill_library import (  # noqa: E402
    PROPOSAL_FORMAT,
    SkillLibraryError,
    append_proposal,
    load_json,
    materialize_phase_snapshot,
    retrieve,
    validate_library,
    write_json_atomic,
)
from cogrow.craftax.baselines.task_registry import task, task_names  # noqa: E402


METHOD_LABEL = "voyager-craftax"


class AdapterContractError(ValueError):
    """Raised when an implementation transaction violates library semantics."""


class PlannerContext:
    def __init__(
        self,
        *,
        task_name: str,
        library_path: Path,
        output_dir: Path,
        runtime_options: Mapping[str, float | int],
    ) -> None:
        self.task_name = task_name
        self.library_path = library_path
        self.output_dir = output_dir
        self.runtime_options = dict(runtime_options)
        self.boundary_frames = 0
        self.actual_frames = 0
        self.active_target = ""
        self.retrieved_ids: list[str] = []
        self.evidence: Mapping[str, Any] = {}
        self.call_dir: Path | None = None


def _conditional_rate(evidence: Mapping[str, Any]) -> float | None:
    rows = evidence.get("recent_stage_evaluations", ())
    if not isinstance(rows, list):
        return None
    for row in reversed(rows):
        if isinstance(row, Mapping):
            required = row.get("conditional_action_required_episodes")
            if isinstance(required, bool) or not isinstance(required, int) or required <= 0:
                # The base trainer encodes an all-entry-satisfied subset as
                # rate 1.0; it is not evidence that a new action-required
                # boundary is healthy enough to append a public skill.
                return None
            value = row.get("conditional_action_required_success_rate")
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _validate_inputs(task_name: str, skills_path: Path, library_path: Path, config_path: Path) -> dict[str, Any]:
    facts = task(task_name)
    skills_document = json.loads(skills_path.read_text(encoding="utf-8"))
    skills = skills_document.get("skills")
    if not isinstance(skills, list) or not skills:
        raise AdapterContractError("initial snapshot has no skills")
    if skills[-1].get("success_condition") != facts["goal"]:
        raise AdapterContractError("snapshot terminal predicate differs from benchmark goal")
    library = validate_library(load_json(library_path))
    if library.get("task") != task_name or library.get("immutable_final_goal") != facts["goal"]:
        raise AdapterContractError("Voyager library task/terminal predicate mismatch")
    expected_skills = materialize_phase_snapshot(
        library, library["initial_skill_ids"],
    )["skills"]
    if skills != expected_skills:
        raise AdapterContractError(
            "initial skills must exactly equal the committed Voyager library snapshot"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    compile_tree_runtime(
        {**adaptive_train.make_initial_curriculum(skills), "final_goal_condition": facts["goal"]},
        radius=int(config["nearest_offset_radius"]),
        dense_reward_scale=float(config["dense_reward_scale"]),
        health_penalty_scale=float(config["health_penalty_scale"]),
    )
    return {
        "task": task_name,
        "skills": [str(skill["name"]) for skill in skills],
        "library_records": len(library["records"]),
        "goal": facts["goal"],
        "dsl_compile": "passed",
    }


def _planner_prompt(
    *,
    context: PlannerContext,
    curriculum: Mapping[str, Any],
    active_stage_node_id: str,
    evidence: Mapping[str, Any],
    max_skills: int,
) -> str:
    index = index_tree(curriculum["tree"])
    active = index.descendant_phases(active_stage_node_id)
    if not active:
        raise AdapterContractError("active Voyager subtree has no leaf")
    context.active_target = str(active[-1])
    context.boundary_frames = int(evidence.get("boundary_frames", 0))
    context.actual_frames = int(evidence.get("actual_total_frames", 0))
    context.evidence = evidence
    library = validate_library(load_json(context.library_path))
    query = json.dumps({"task": context.task_name, "target": context.active_target, "evidence": evidence}, sort_keys=True)
    records = retrieve(library, query, limit=6)
    context.retrieved_ids = [str(record["id"]) for record in records]
    current = next(skill for skill in curriculum["skills"] if skill["name"] == context.active_target)
    facts = task(context.task_name)
    return f"""You are the constrained Voyager-Craftax typed skill-library planner.

This is a Craftax adaptation, not an action-programming agent.  The actor and
critic see only the fixed symbolic Craftax observation and typed phase id; no
language, generated code, new observation or environment edit is permitted.

Task: {facts['title']}
Task statement: {facts['description']}
Immutable final goal: {json.dumps(facts['goal'], sort_keys=True)}
Current active retained card: {json.dumps(current, sort_keys=True)}
Current total cards: {len(index.leaf_order)} / {max_skills}
Conditional validation gate for any append: at least 0.30.  Latest measured
rate: {_conditional_rate(evidence)!r}.  If it is below 0.30 or unavailable,
choose no_append.

Retrieved append-only typed records (at most six):
{json.dumps(records, indent=2, sort_keys=True)}

Recent read-only evidence:
{json.dumps(evidence, indent=2, sort_keys=True)}

Return exactly one JSON object without Markdown:

{{
  "format": "voyager_craftax_skill_proposal_v1",
  "action": "no_append",
  "reason": "short evidence-based explanation",
  "memory": "short durable evidence-based conclusion"
}}

or, only when the numeric 0.30 gate passes and one genuinely reusable typed
control boundary is supported:

{{
  "format": "voyager_craftax_skill_proposal_v1",
  "action": "append_skill",
  "reason": "short evidence-based explanation",
  "memory": "short durable evidence-based conclusion",
  "skill": {{
    "id": "new_unique_lowercase_identifier",
    "kind": "phase_policy_v1",
    "description": "concise typed capability",
    "tags": ["lowercase", "identifiers"],
    "trainer_skill": {{
      "name": "new_unique_lowercase_identifier",
      "success_condition": {{"type": "supported_condition"}},
      "reward": {{"progress": {{"type": "supported_progress", "target": 1}}, "dense_blocks": [], "dense_items": [], "achievements": []}}
    }},
    "terminal": false,
    "provenance": {{"source": "llm_proposal"}}
  }}
}}

Allowed condition leaves: inventory_at_least(field,target),
tool_tier_at_least(tool,tier), player_level_at_least(level),
player_level_equals(level), player_health_at_least(health),
player_food_at_least(value), player_drink_at_least(value),
player_energy_at_least(value), current_floor_has_diamond,
current_level_kills_at_least(kills), down_ladder_within(distance),
down_ladder_unlocked, and nested nonempty all/any.  Allowed reward progress:
inventory(field,target), tool(field,target), player_level(target),
current_level_kills(target); dense_items only LADDER_DOWN.

The library operation is append-only: never ask to alter/delete/rename/reorder
any record, alter native reward or final goal, make a terminal addition, split
or roll back the public library.  At most one new non-terminal record is
permitted at this 50M boundary.
"""


def install_adapter(args: argparse.Namespace) -> PlannerContext:
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    context = PlannerContext(
        task_name=args.task,
        library_path=Path(args.library).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        runtime_options={
            "radius": int(config["nearest_offset_radius"]),
            "dense_reward_scale": float(config["dense_reward_scale"]),
            "health_penalty_scale": float(config["health_penalty_scale"]),
        },
    )
    original_apply = adaptive_train.apply_split
    original_call = adaptive_train.run_codex_json
    original_write = adaptive_train._write_manifest

    def voyager_prompt(**kwargs: Any) -> str:
        return _planner_prompt(
            context=context,
            curriculum=kwargs["curriculum"],
            active_stage_node_id=str(kwargs["active_stage_node_id"]),
            evidence=kwargs["evidence"],
            max_skills=int(kwargs["max_skills"]),
        )

    def voyager_call(*call_args: Any, **call_kwargs: Any) -> dict[str, Any]:
        proposal = original_call(*call_args, **call_kwargs)
        if not isinstance(proposal, Mapping) or proposal.get("format") != PROPOSAL_FORMAT:
            raise AdapterContractError("Codex did not return the Voyager proposal schema")
        action = str(proposal.get("action", ""))
        gate = _conditional_rate(context.evidence)
        if action == "append_skill" and (gate is None or gate < 0.30):
            proposal = {
                "format": PROPOSAL_FORMAT,
                "action": "no_append",
                "reason": "append rejected: current conditional validation is below the 0.30 gate",
                "memory": str(proposal.get("memory", "")),
            }
            action = "no_append"
        library = validate_library(load_json(context.library_path))
        # Pure validation before returning a transaction to the PPO controller.
        if action == "append_skill":
            if len(library["records"]) >= int(args.max_skills):
                raise AdapterContractError("Voyager library already reached its card cap")
            append_proposal(
                library, proposal,
                boundary_frames=context.boundary_frames,
                actual_frames=context.actual_frames,
                retrieved_skill_ids=context.retrieved_ids,
            )
            skill = deepcopy(dict(proposal["skill"]["trainer_skill"]))
            if proposal["skill"].get("id") != skill.get("name"):
                raise AdapterContractError(
                    "Voyager public skill id must equal its typed trainer_skill.name"
                )
            # The actual retained card is recovered in guarded_apply, where the
            # current curriculum is authoritative.  Carry only the validated
            # public proposal across the asynchronous boundary.
            return {
                "action": "split_phase",
                "target_phase": context.active_target,
                "composition": "seqand",
                "children": [skill, {"name": "__voyager_retained_placeholder__", "success_condition": {}, "reward": {}}],
                "reason": str(proposal["reason"]),
                "memory": str(proposal.get("memory", "")),
                "_voyager_proposal": deepcopy(dict(proposal)),
            }
        if action != "no_append":
            raise AdapterContractError(f"unsupported Voyager action: {action}")
        return {
            "action": "keep_training",
            "reason": str(proposal["reason"]),
            "memory": str(proposal.get("memory", "")),
            "_voyager_proposal": deepcopy(dict(proposal)),
        }

    def guarded_apply(curriculum: Mapping[str, Any], decision: Mapping[str, Any]):
        proposal = decision.get("_voyager_proposal")
        if not isinstance(proposal, Mapping) or proposal.get("action") != "append_skill":
            raise AdapterContractError("missing append-only Voyager proposal")
        proposed_skill = proposal.get("skill")
        if (
            not isinstance(proposed_skill, Mapping)
            or not isinstance(proposed_skill.get("trainer_skill"), Mapping)
            or proposed_skill.get("id") != proposed_skill["trainer_skill"].get("name")
        ):
            raise AdapterContractError(
                "Voyager public skill id must equal its typed trainer_skill.name"
            )
        target = str(decision.get("target_phase", ""))
        current = next((skill for skill in curriculum["skills"] if skill["name"] == target), None)
        if not isinstance(current, Mapping):
            raise AdapterContractError("Voyager target is no longer a current card")
        translated = deepcopy(dict(decision))
        translated["children"] = [
            deepcopy(dict(proposed_skill["trainer_skill"])),
            deepcopy(dict(current)),
        ]
        candidate, sources = original_apply(curriculum, translated)
        if candidate.get("final_goal_condition") != task(context.task_name)["goal"]:
            raise AdapterContractError("transaction changed immutable benchmark goal")
        if len(candidate["skills"]) > int(args.max_skills):
            raise AdapterContractError("transaction exceeds Voyager card cap")
        compile_tree_runtime(candidate, **context.runtime_options)
        library = validate_library(load_json(context.library_path))
        updated = append_proposal(
            library, proposal,
            boundary_frames=context.boundary_frames,
            actual_frames=context.actual_frames,
            retrieved_skill_ids=context.retrieved_ids,
        )
        write_json_atomic(context.library_path, updated)
        return candidate, sources

    def audited_write(path: Path, manifest: Mapping[str, Any]) -> None:
        payload = deepcopy(dict(manifest))
        if path.name == "manifest.json":
            payload["method_adaptation"] = {
                "label": METHOD_LABEL,
                "upstream_status": "Craftax adaptation; not a direct upstream reproduction",
                "public_library_semantics": "append-only typed records; no split/rewrite/rollback",
                "phase_head_implementation": "guarded insertion before unchanged card",
                "conditional_validation_gate": 0.30,
                "planner_text_to_policy": False,
                "library": str(context.library_path),
                "planner_interval_frames": int(args.codex_interval_frames),
                "max_cards": int(args.max_skills),
            }
        original_write(path, payload)

    adaptive_train.build_codex_prompt = voyager_prompt
    adaptive_train.run_codex_json = voyager_call
    adaptive_train.apply_split = guarded_apply
    adaptive_train._write_manifest = audited_write
    return context


def build_parser() -> argparse.ArgumentParser:
    parser = adaptive_train.build_parser()
    parser.description = __doc__
    parser.add_argument("--task", choices=task_names(), required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.set_defaults(
        max_skills=8,
        codex_interval_frames=50_000_000,
        codex_model="gpt-5.6-sol",
        codex_reasoning_effort="high",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if int(args.codex_interval_frames) != 50_000_000:
        raise SystemExit("Voyager-Craftax requires --codex-interval-frames 50000000")
    if int(args.max_skills) != 8:
        raise SystemExit("Voyager-Craftax requires --max-skills 8")
    try:
        summary = _validate_inputs(
            args.task, Path(args.skills).resolve(), Path(args.library).resolve(), Path(args.config).resolve(),
        )
    except (AdapterContractError, SkillLibraryError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Voyager-Craftax preflight failed: {type(error).__name__}: {error}")
    print(json.dumps({"event": "voyager_craftax_preflight", **summary}, sort_keys=True), flush=True)
    if args.check_only:
        return 0
    install_adapter(args)
    adaptive_train.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
