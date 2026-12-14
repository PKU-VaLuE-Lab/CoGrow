"""Checkpoint evaluators for the unified experiment launcher."""
import argparse
import json
from math import isclose
from pathlib import Path


def checkpoint_args(description, tasks, methods):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", choices=tasks, required=True)
    parser.add_argument("--method", choices=methods, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="index of the held-out seed block")
    parser.add_argument("--episodes", type=int, default=64)
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1:
        parser.error("--seed must be nonnegative and --episodes must be positive")
    if (args.output / "evaluation.json").exists():
        parser.error(f"{args.output / 'evaluation.json'} already exists")
    return args


def save_result(path, *, env, task, method, seed, checkpoint, episodes, successes,
                success_rate, **metrics):
    """Write the same episode counts and rate for every simulator, retaining its diagnostics."""
    if episodes < 1 or not 0 <= successes <= episodes or not isclose(successes / episodes, success_rate, abs_tol=1e-6):
        raise ValueError(f"Inconsistent evaluation counts for {env}/{task}")
    result = dict(env=env, task=task, method=method, seed=seed,
                  checkpoint=str(checkpoint) if checkpoint is not None else None,
                  episodes=episodes, successes=successes, success_rate=success_rate, **metrics)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"{env}/{task} ({method}): {successes}/{episodes} successful episodes ({success_rate:.2%}). Wrote {path}")
    return result
