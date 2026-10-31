#!/usr/bin/env python3
"""Run the typed SkillRL-Craftax adaptation on the existing PPO substrate.

This is explicitly an adaptation, not a claim that the upstream SkillRL code
directly supports Craftax.  It reuses the accepted symbolic Full Craftax PPO
implementation and turns a language SkillBank into guarded typed curriculum
transactions.  The actor/critic never receive planner text.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping


from beat.craftax import adaptive as adaptive_train  # noqa: E402
from beat.craftax.tree import compile_tree_runtime, index_tree  # noqa: E402
from beat.craftax.baselines.skillrl.skill_bank import (  # noqa: E402
    SkillBankError,
    append_event,
    bootstrap_skills,
    load_bank,
    retrieved_entries,
    validate_memory,
)
from beat.craftax.baselines.task_registry import task, task_names  # noqa: E402


METHOD_LABEL = "skillrl-craftax"


class AdapterContractError(ValueError):
    """A proposed tree change is outside the constrained SkillRL adapter."""


class PlannerContext:
    def __init__(
        self,
        *,
        task_name: str,
        bank_path: Path,
        output_dir: Path,
        runtime_options: Mapping[str, float | int],
    ) -> None:
        self.task_name = task_name
        self.bank_path = bank_path
        self.output_dir = output_dir
        self.runtime_options = dict(runtime_options)
        self.boundary_frames = 0
        self.actual_frames = 0
        self.retrieved_ids: list[str] = []


def _phase_by_name(curriculum: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(skill for skill in curriculum["skills"] if skill["name"] == name)


def _check_inputs(
    *, task_name: str, skills_path: Path, bank_path: Path, config_path: Path,
) -> dict[str, Any]:
    facts = task(task_name)
    document = json.loads(skills_path.read_text(encoding="utf-8"))
    skills = document.get("skills")
    if not isinstance(skills, list) or not skills:
        raise AdapterContractError("initial skills document has no skills")
    if skills[-1].get("success_condition") != facts["goal"]:
        raise AdapterContractError("initial terminal condition differs from benchmark goal")
    bank = load_bank(bank_path)
    if bank.get("task") != task_name or bank.get("immutable_final_goal") != facts["goal"]:
        raise AdapterContractError("SkillBank task/immutable goal mismatch")
    if skills != bootstrap_skills(bank):
        raise AdapterContractError(
            "initial skills must exactly equal the committed SkillBank bootstrap snapshot"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Compile with the unmodified implementation: this catches unsupported DSL
    # fields before an expensive learner occupies a GPU.
    compile_tree_runtime(
        {**adaptive_train.make_initial_curriculum(skills), "final_goal_condition": facts["goal"]},
        radius=int(config["nearest_offset_radius"]),
        dense_reward_scale=float(config["dense_reward_scale"]),
        health_penalty_scale=float(config["health_penalty_scale"]),
    )
    return {
        "task": task_name,
        "skills": [str(skill["name"]) for skill in skills],
        "bank_entries": [str(entry["id"]) for entry in bank["entries"]],
        "goal": facts["goal"],
        "dsl_compile": "passed",
    }


def _guarded_split(
    original_apply: Any,
    context: PlannerContext,
    curriculum: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[int, ...]]:
    """Allow a bounded append-only typed boundary, never a prose program.

    The second child exactly preserves the selected card's predicate and reward;
    therefore the transaction can only insert one new typed card before it.  It
    cannot rewrite a learned card, change the final goal, or make an XOR route.
    """
    if str(decision.get("composition", "")).lower() != "seqand":
        raise AdapterContractError("SkillRL adapter accepts only sequential typed cards")
    target = str(decision.get("target_phase", ""))
    tree_index = index_tree(curriculum["tree"])
    if target not in tree_index.leaf_node_by_phase:
        raise AdapterContractError("proposal target is not a current card")
    children = decision.get("children")
    if not isinstance(children, list) or len(children) != 2:
        raise AdapterContractError("a SkillRL transaction must contain exactly two cards")
    if any(not isinstance(child, Mapping) for child in children):
        raise AdapterContractError("SkillRL cards must be JSON objects")
    previous = _phase_by_name(curriculum, target)
    suffix = children[1]
    if dict(suffix) != dict(previous):
        raise AdapterContractError(
            "the retained SkillRL card must exactly preserve its name, predicate, and reward"
        )
    if children[0].get("success_condition") == previous["success_condition"]:
        raise AdapterContractError("new SkillRL card duplicates the retained card")
    # The common runtime owns detailed DSL validation.  Do it before writing a
    # bank event, then atomically record the one actual appended card.
    candidate, source_indices = original_apply(curriculum, decision)
    facts = task(context.task_name)
    if candidate.get("final_goal_condition") != facts["goal"]:
        raise AdapterContractError("proposal changed immutable benchmark goal")
    if len(candidate["skills"]) > 8:
        raise AdapterContractError("SkillRL-Craftax has an eight-card maximum")
    compile_tree_runtime(candidate, **context.runtime_options)
    append_event(
        context.bank_path,
        boundary_frames=context.boundary_frames,
        actual_frames=context.actual_frames,
        action="split_phase",
        decision=decision,
        retrieved_ids=context.retrieved_ids,
        added_skills=(children[0],),
    )
    return candidate, source_indices


def install_adapter(args: argparse.Namespace) -> PlannerContext:
    """Monkey-patch only this Python process's isolated trainer module."""
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    context = PlannerContext(
        task_name=args.task,
        bank_path=Path(args.skill_bank).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        runtime_options={
            "radius": int(config["nearest_offset_radius"]),
            "dense_reward_scale": float(config["dense_reward_scale"]),
            "health_penalty_scale": float(config["health_penalty_scale"]),
        },
    )
    original_prompt = adaptive_train.build_codex_prompt
    original_apply = adaptive_train.apply_split
    original_call = adaptive_train.run_codex_json
    original_write = adaptive_train._write_manifest

    def skillrl_prompt(**kwargs: Any) -> str:
        evidence = kwargs["evidence"]
        context.boundary_frames = int(evidence.get("boundary_frames", 0))
        context.actual_frames = int(evidence.get("actual_total_frames", 0))
        bank = load_bank(context.bank_path)
        retrieved = retrieved_entries(bank, limit=6)
        context.retrieved_ids = [str(entry["id"]) for entry in retrieved]
        base = original_prompt(**kwargs)
        facts = task(context.task_name)
        retrieval = [
            {
                "id": entry["id"],
                "added_at_frames": entry["added_at_frames"],
                "trainer_skill": entry["trainer_skill"],
            }
            for entry in retrieved
        ]
        return base + "\n\n" + f"""You are the SkillRL-Craftax planner adapter, not a free-form action agent.

Benchmark task: {facts['title']}
Task statement: {facts['description']}
Immutable final predicate: {json.dumps(facts['goal'], sort_keys=True)}

The policy sees only the fixed symbolic Craftax observation and typed phase id.
Never supply action programs, source code, text embeddings, a new observation,
or an environment change.  Your only possible effect is a typed BEAT DSL
boundary already accepted by the runtime.

Deterministically retrieved SkillBank records (at most six):
{json.dumps(retrieval, indent=2, sort_keys=True)}

Use numeric success/failure evidence to distill concise general skills,
task-specific lessons and mistakes.  Store those in the response's `memory`
field as a compact JSON *string* with exactly these top-level keys:
`general_skills`, `task_skills`, and `mistakes`.  Each list must contain short
facts tied to measured evidence, not an action script.

Additional hard constraints override any looser wording above:
1. A `split_phase` is an append-only SkillBank transaction: use `seqand`, put
   one NEW typed card in children[0], and make children[1] exactly preserve the
   selected card's name, success_condition, and reward.  Do not use xor.
2. Add at most one card in this controller call (therefore within the adapter's
   three-card-per-update cap), and never exceed eight cards total.
3. Prefer `keep_training` if a new boundary is not supported by evidence.  Do
   not manufacture a completion condition merely to obtain a dense reward.
4. Preserve the exact immutable final predicate shown above.
"""

    def guarded_apply(curriculum: Mapping[str, Any], decision: Mapping[str, Any]):
        return _guarded_split(original_apply, context, curriculum, decision)

    def audited_call(*call_args: Any, **call_kwargs: Any) -> dict[str, Any]:
        decision = original_call(*call_args, **call_kwargs)
        if not isinstance(decision, Mapping):
            raise AdapterContractError("SkillRL planner did not return an object")
        action = str(decision.get("action", ""))
        if action not in {"keep_training", "split_phase"}:
            raise AdapterContractError(f"unsupported SkillRL planner action: {action}")
        # The asynchronous Codex worker must not mutate the bank.  In
        # particular, a stale/review-rejected proposal cannot leave a no-op
        # event or append behind.  Canonicalize the only durable text before
        # the trainer sees it; actual persistence happens after guarded_apply.
        normalized = deepcopy(dict(decision))
        normalized["memory"] = validate_memory(normalized.get("memory"))
        return normalized

    def audited_write(path: Path, manifest: Mapping[str, Any]) -> None:
        payload = deepcopy(dict(manifest))
        if path.name == "manifest.json":
            payload["method_adaptation"] = {
                "label": METHOD_LABEL,
                "upstream_status": "Craftax adaptation; not a direct upstream reproduction",
                "planner_text_to_policy": False,
                "skill_bank": str(context.bank_path),
                "max_cards": 8,
                "planner_interval_frames": int(args.codex_interval_frames),
            }
        original_write(path, payload)

    adaptive_train.build_codex_prompt = skillrl_prompt
    adaptive_train.apply_split = guarded_apply
    adaptive_train.run_codex_json = audited_call
    adaptive_train._write_manifest = audited_write
    return context


def build_parser() -> argparse.ArgumentParser:
    parser = adaptive_train.build_parser()
    parser.description = __doc__
    parser.add_argument("--task", choices=task_names(), required=True)
    parser.add_argument("--skill-bank", required=True)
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
        raise SystemExit("SkillRL-Craftax requires --codex-interval-frames 50000000")
    if int(args.max_skills) != 8:
        raise SystemExit("SkillRL-Craftax requires --max-skills 8")
    try:
        summary = _check_inputs(
            task_name=args.task,
            skills_path=Path(args.skills).resolve(),
            bank_path=Path(args.skill_bank).resolve(),
            config_path=Path(args.config).resolve(),
        )
    except (AdapterContractError, SkillBankError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"SkillRL-Craftax preflight failed: {type(error).__name__}: {error}")
    print(json.dumps({"event": "skillrl_craftax_preflight", **summary}, sort_keys=True), flush=True)
    if args.check_only:
        return 0
    install_adapter(args)
    adaptive_train.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
