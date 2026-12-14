"""Simulator-independent inputs and the adapter interface for paper experiments."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENTS = ("minecraft", "craftax", "robocasa", "language_table")


def route(environment):
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment: {environment}")
    return import_module(f"cogrow_core.routing.{environment}")


@dataclass(frozen=True)
class Experiment:
    """Resolved once for both stages, including the checkpoint handoff."""
    env: str
    task: str
    method: str
    seed: int
    train_dir: Path
    eval_dir: Path
    episodes: int


@dataclass(frozen=True)
class Command:
    """Arguments for one Python process in its simulator's working directory."""
    cwd: Path
    argv: list


def evaluate_policy(job):
    """RoboCasa and Language Table share the saved-policy evaluation interface."""
    return [Command(ROOT, [
        "-m", f"cogrow_core.evaluation.{job.env}", "--task", job.task, "--method", job.method,
        "--seed", job.seed, "--checkpoint", job.train_dir, "--output", job.eval_dir,
        "--episodes", job.episodes,
    ])]
