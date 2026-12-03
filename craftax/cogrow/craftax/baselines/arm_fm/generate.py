#!/usr/bin/env python3
"""One-shot Codex generation and freezing of a fixed Full Craftax ARM-FM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cogrow.craftax.baselines.arm_fm.machine import FORMAT, FORMAT_VERSION, freeze_machine, validate_machine
from cogrow.craftax.baselines.arm_fm.task_registry import TASKS, task_definition


DIRECTORY = Path(__file__).resolve().parent
from cogrow import ROOT as REPO_ROOT

from cogrow.planner import run_codex_json  # noqa: E402


_CAUSAL_BLUEPRINTS = {
    "collect_diamond": (
        "Use a compact causal chain, preferably five broad states: (1) wood pickaxe with TREE + CRAFTING_TABLE / wood achievements, "
        "(2) stone pickaxe with STONE + CRAFTING_TABLE / stone-pickaxe achievement, (3) iron pickaxe with COAL/IRON/FURNACE signals, "
        "(4) reach a diamond-bearing area with DIAMOND and descent shaping as appropriate, then (5) the exact diamond terminal. "
        "Do not emit a bare tool-crafting state with all shaping empty."
    ),
    "enter_dungeon": (
        "Use one direct complete-task state unless measured decomposition is essential: its exact final condition is level >= 1, "
        "and its reward must retain LADDER_DOWN approach shaping plus an ENTER_DUNGEON signal."
    ),
    "unlock_gnomish_ladder": (
        "Prefer three broad causal states: (1) prepare a stone sword, combining wood, wood-pickaxe, stone and sword work into one "
        "causally complete state with TREE/STONE/CRAFTING_TABLE and relevant achievements; (2) enter floor 1 with ladder/ENTER_DUNGEON shaping; "
        "(3) the exact floor-1 eight-kill terminal with current-level-kills progress and Orc achievement signals. "
        "Never put a standalone stone state before wood pickaxe."
    ),
    "enter_gnomish_mines": (
        "Prefer five broad causal states: (1) causally complete stone-sword preparation with wood/pickaxe/stone prerequisites and their direct shaping; "
        "(2) enter floor 1; (3) clear eight floor-1 hostiles with Orc signals; (4) stand on the unlocked floor-1 down ladder, whose condition is "
        "all(level == 1, down_ladder_unlocked, down_ladder_within(distance == 0)) and whose reward includes LADDER_DOWN; "
        "(5) exact level >= 2 terminal descent with LADDER_DOWN and ENTER_GNOMISH_MINES. Never use a bare ladder-distance state."
    ),
}


def build_prompt(task: str) -> str:
    definition = task_definition(task)
    return (
        (DIRECTORY / "prompts" / "generate_reward_machine.md").read_text(
            encoding="utf-8"
        )
        + "\n\nRequested task:\n"
        + f"- id: {task}\n- description: {definition['description']}\n"
        + "- exact immutable terminal condition:\n"
        + json.dumps(definition["terminal_condition"], indent=2, sort_keys=True)
        + "\n- strongly preferred causal blueprint (use broad states rather than invalid fine-grained states):\n"
        + _CAUSAL_BLUEPRINTS[task]
        + "\n"
    )


def generate(args: argparse.Namespace) -> Path:
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing machine: {output}")
    generation_dir = Path(args.generation_dir).resolve()
    if generation_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing generation artifacts: {generation_dir}"
        )
    generation_dir.mkdir(parents=True)
    prompt = build_prompt(args.task)
    (generation_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    result = run_codex_json(
        prompt,
        repo_root=REPO_ROOT,
        output_dir=generation_dir / "codex",
        model=args.codex_model,
        reasoning_effort=args.codex_reasoning_effort,
        proxy=args.codex_proxy,
        timeout_seconds=args.codex_timeout_seconds,
        session_dir=generation_dir / "codex_session",
    )
    (generation_dir / "raw_response.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not isinstance(result, dict):
        raise ValueError("Codex response must be a JSON object")
    # The task identity and immutable condition are supplied by the harness,
    # rather than trusted from a generative response.
    result["format"] = FORMAT
    result["format_version"] = FORMAT_VERSION
    result["task"] = args.task
    result["terminal_condition"] = task_definition(args.task)["terminal_condition"]
    validate_machine(result, expected_task=args.task, require_embeddings=False)
    frozen = freeze_machine(result, args.embedding_dimension)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "event": "arm_fm_machine_generated",
                "task": args.task,
                "machine": str(output),
                "state_count": len(frozen["states"]),
                "embedding_method": frozen["frozen_text_embedding"]["method"],
                "embedding_dimension": args.embedding_dimension,
            }
        ),
        flush=True,
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--output", required=True,
                        help="New frozen machine JSON; existing files are never replaced")
    parser.add_argument("--generation-dir", required=True,
                        help="Directory for prompt, raw response and Codex artifacts")
    parser.add_argument("--embedding-dimension", type=int, default=64)
    parser.add_argument("--codex-model", default="gpt-5.6-sol")
    parser.add_argument("--codex-reasoning-effort", default="high")
    parser.add_argument("--codex-proxy", default="")
    parser.add_argument("--codex-timeout-seconds", type=int, default=3600)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    generate(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
