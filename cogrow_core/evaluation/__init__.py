"""Checkpoint evaluators for the unified experiment launcher."""
import argparse
import json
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


def save_result(args, checkpoint, scores):
    result = dict(task=args.task, method=args.method, seed=args.seed, checkpoint=str(checkpoint),
                  **scores)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "evaluation.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"{scores['successes']}/{scores['episodes']} successful episodes. Wrote {path}")
