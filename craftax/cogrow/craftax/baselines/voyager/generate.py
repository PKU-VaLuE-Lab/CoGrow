#!/usr/bin/env python3
"""Create one run-local append-only Voyager library for a Full Craftax task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


from cogrow.craftax.baselines.voyager.skill_library import make_library, materialize_phase_snapshot, write_json_atomic  # noqa: E402
from cogrow.craftax.baselines.task_registry import broad_initial_skills, task, task_names  # noqa: E402


def _identifier(value: str, index: int) -> str:
    normalized = re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")
    if not normalized or not normalized[0].isalpha():
        normalized = f"skill_{index:02d}"
    return f"bootstrap_{index:02d}_{normalized}"[:80]


def _tags(name: str) -> list[str]:
    values = ["bootstrap"] + [part for part in name.split("_") if len(part) >= 3]
    return list(dict.fromkeys(value[:79] for value in values))


def prepare(task_name: str, output_dir: Path) -> dict[str, str]:
    facts = task(task_name)
    library_path = output_dir / "skill_library.json"
    inputs = output_dir / "inputs"
    snapshot_path = inputs / "initial_skills.json"
    prior_path = inputs / "planner_prior.md"
    bootstrap_path = inputs / "bootstrap.json"
    expected = (library_path, snapshot_path, prior_path, bootstrap_path)
    if any(path.exists() for path in expected):
        if all(path.exists() for path in expected):
            return {"library": str(library_path), "skills": str(snapshot_path), "prior": str(prior_path)}
        raise FileExistsError(f"partial Voyager bootstrap under {output_dir}; refusing overwrite")
    skills = broad_initial_skills(task_name)
    records = []
    for index, skill in enumerate(skills):
        records.append({
            "id": _identifier(str(skill["name"]), index),
            "kind": "phase_policy_v1",
            "created_at_frames": 0,
            "description": f"Fixed typed bootstrap card: {skill['name']}.",
            "tags": _tags(str(skill["name"])),
            "trainer_skill": skill,
            "terminal": index == len(skills) - 1,
            "provenance": {"source": "typed_bootstrap"},
        })
    library = make_library(
        task=task_name,
        immutable_final_goal=facts["goal"],
        records=records,
        initial_skill_ids=[record["id"] for record in records],
    )
    inputs.mkdir(parents=True, exist_ok=False)
    write_json_atomic(library_path, library)
    write_json_atomic(snapshot_path, materialize_phase_snapshot(library, library["initial_skill_ids"]))
    prior_path.write_text(
        "\n".join((
            "Voyager-Craftax typed-library prior.",
            f"Task: {facts['title']}.",
            facts["description"],
            "The terminal predicate is immutable:",
            json.dumps(facts["goal"], sort_keys=True),
            "The library may append one non-terminal typed card every 50M frames",
            "only after the current conditional validation is at least 0.30.",
            "It may not split/rewrite/delete/reorder existing library records,",
            "roll back, alter native reward, or pass language to the policy.",
        )) + "\n",
        encoding="utf-8",
    )
    write_json_atomic(bootstrap_path, {
        "method": "voyager-craftax",
        "task": task_name,
        "immutable_final_goal": facts["goal"],
        "library": str(library_path),
        "initial_skill_ids": library["initial_skill_ids"],
        "planner_interval_frames": 50_000_000,
        "policy_text_interface": "none",
    })
    return {"library": str(library_path), "skills": str(snapshot_path), "prior": str(prior_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=task_names(), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.task, args.output_dir.resolve()), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
