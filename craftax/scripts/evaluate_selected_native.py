"""Evaluate a native learner's selected checkpoints once per distinct checkpoint."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    import jax
    import numpy as np
    from flax import serialization
    from cogrow.craftax.native_experiment import make_evaluator, TASKS

    doc = json.loads((args.run / ("config.json" if args.method == "pqn"
                                  else "run_manifest.json")).read_text())
    config = doc if args.method == "pqn" else doc["config"]
    evaluator = make_evaluator(args.method, config, episodes=1024, max_steps=100_000)
    world_seed = 110_000_000 + 10_000 * args.seed
    selected = {task: json.loads((args.run / task / "best.json").read_text())
                for task in TASKS}
    for checkpoint in dict.fromkeys(row["checkpoint"] for row in selected.values()):
        pending = [task for task in TASKS if selected[task]["checkpoint"] == checkpoint
                   and not (args.output / task / f"s{args.seed}.json").exists()]
        if not pending:
            continue
        payload = serialization.msgpack_restore(Path(checkpoint).read_bytes())
        variables = (dict(params=payload["params"], batch_stats=payload["batch_stats"])
                     if args.method == "pqn" else payload["params"])
        success, lengths = jax.device_get(evaluator(variables, world_seed))
        for task in pending:
            i = TASKS.index(task)
            hits, steps = success[:, i].astype(bool), lengths[:, i].astype(np.int32)
            out = args.output / task / f"s{args.seed}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            result = dict(
                method=args.method, task=task, training_seed=args.seed,
                world_seed=world_seed, holdout_index=args.seed, episodes=1024,
                successes=int(hits.sum()), success_rate=float(hits.mean()),
                mean_steps=float(steps.mean()), max_steps=100_000,
                checkpoint=checkpoint, checkpoint_frames=int(payload["steps"]),
                worlds=[dict(episode_index=j, success=bool(hit), steps=int(n))
                        for j, (hit, n) in enumerate(zip(hits, steps))])
            with out.open("x") as f:
                json.dump(result, f, indent=2)
            print(json.dumps({k: v for k, v in result.items() if k != "worlds"}), flush=True)


if __name__ == "__main__":
    main()
