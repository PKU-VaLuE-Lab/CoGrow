#!/usr/bin/env python3
"""Materialize an isolated typed SkillRL bootstrap for one Full Craftax task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


from beat.craftax.baselines.skillrl.skill_bank import make_bank, write_bank  # noqa: E402
from beat.craftax.baselines.task_registry import phase_spec, task, task_names  # noqa: E402


def prepare(task_name: str, output_dir: Path) -> dict[str, str]:
    """Create run-local inputs once; refuse silently replacing an experiment."""
    facts = task(task_name)
    inputs = output_dir / "inputs"
    spec_path = inputs / "initial_skills.json"
    bank_path = inputs / "skill_bank.json"
    prior_path = inputs / "planner_prior.md"
    marker_path = inputs / "bootstrap.json"
    targets = (spec_path, bank_path, prior_path, marker_path)
    if any(path.exists() for path in targets):
        if all(path.exists() for path in targets):
            return {"spec": str(spec_path), "bank": str(bank_path), "prior": str(prior_path)}
        raise FileExistsError(f"partial SkillRL bootstrap under {inputs}; refusing overwrite")
    skills_document = phase_spec(
        task_name,
        source="SkillRL-Craftax typed bootstrap cards; fixed before seed-0 training",
    )
    skills = skills_document["skills"]
    bank = make_bank(task=task_name, final_goal=facts["goal"], skills=skills)
    inputs.mkdir(parents=True, exist_ok=False)
    spec_path.write_text(json.dumps(skills_document, indent=2) + "\n", encoding="utf-8")
    write_bank(bank_path, bank)
    prior_path.write_text(
        "\n".join((
            "SkillRL-Craftax planner prior (typed-only adaptation).",
            f"Task: {facts['title']}.",
            facts["description"],
            "The final goal is immutable and must not be strengthened or weakened:",
            json.dumps(facts["goal"], sort_keys=True),
            "A planner may retrieve at most six prior typed cards and turn measured",
            "success/failure evidence into a bounded seqand split.  It must not emit",
            "an action program, add text to the policy observation, or alter PPO/native reward.",
        )) + "\n",
        encoding="utf-8",
    )
    marker_path.write_text(json.dumps({
        "method": "skillrl-craftax",
        "task": task_name,
        "immutable_final_goal": facts["goal"],
        "bootstrap_skill_ids": [skill["name"] for skill in skills],
        "policy_text_interface": "none",
    }, indent=2) + "\n", encoding="utf-8")
    return {"spec": str(spec_path), "bank": str(bank_path), "prior": str(prior_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=task_names(), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.task, args.output_dir.resolve()), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
