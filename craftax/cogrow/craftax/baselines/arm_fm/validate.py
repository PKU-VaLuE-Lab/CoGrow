#!/usr/bin/env python3
"""Perform the small static check required before queuing an ARM-FM run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from cogrow.craftax.baselines.arm_fm.embedding import state_embedding_matrix
from cogrow.craftax.baselines.arm_fm.machine import load_machine


def run(args: argparse.Namespace) -> dict[str, object]:
    machine = load_machine(Path(args.machine).resolve(), expected_task=args.task or None)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    embedding = machine["frozen_text_embedding"]
    if int(config.get("arm_fm_embedding_dimension", -1)) != int(embedding["dimension"]):
        raise ValueError("config and machine embedding dimensions differ")
    if not bool(config.get("add_native_reward", False)):
        raise ValueError("ARM-FM config must keep native reward additive")
    result = {
        "event": "arm_fm_static_validation_passed",
        "task": machine["task"],
        "state_count": len(machine["states"]),
        "state_ids": [state["id"] for state in machine["states"]],
        "embedding_dimension": len(state_embedding_matrix(machine)[0]),
        "native_reward": True,
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
