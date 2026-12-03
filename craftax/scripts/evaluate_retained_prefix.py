"""Evaluate already-selected prefix checkpoints without training or reselection."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--method", choices=("scalar", "ppo_rnn"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    selected = [r for r in json.loads((args.study / "selection.json").read_text())
                if r["method"] == args.method and r["seed"] == args.seed
                and (args.task == "shared" or r["task"] == args.task)
                and r["status"] == "pending" and not Path(r["final_test"]).exists()]
    if not selected:
        return
    if args.method == "scalar":
        from prepare_scalar_runtime import prepare
        runtime = prepare()
        sys.path[:0] = [str(runtime / "Craftax"), str(runtime)]
        from run_selected_scalar import evaluator
    else:
        sys.path.insert(0, str(ROOT))
        from cogrow.craftax.selected_native import make_evaluator
        from cogrow.craftax.native_experiment import TASKS
    import jax
    from flax import serialization
    config = json.loads((Path(selected[0]["run"]) / "config.json").read_text())
    evaluate = (evaluator(config, args.task, episodes=1024) if args.method == "scalar"
                else make_evaluator(args.method, config, episodes=1024, max_steps=100_000))
    world_seed = 110_000_000 + args.seed * 10_000
    for checkpoint in dict.fromkeys(r["checkpoint"] for r in selected):
        rows = [r for r in selected if r["checkpoint"] == checkpoint]
        payload = serialization.msgpack_restore(Path(checkpoint).read_bytes())
        frame = int(payload["steps"])
        assert frame <= 800_000_000 and all(r["frames"] == frame for r in rows)
        success, lengths = jax.device_get(evaluate(payload["params"], world_seed))
        for row in rows:
            if args.method == "scalar":
                hits, steps = success.astype(bool), lengths.astype(int)
            else:
                i = TASKS.index(row["task"])
                hits, steps = success[:, i].astype(bool), lengths[:, i].astype(int)
            result = dict(method=args.method, task=row["task"], training_seed=args.seed,
                          world_seed=world_seed, holdout_index=args.seed, episodes=1024,
                          successes=int(hits.sum()), success_rate=float(hits.mean()),
                          mean_steps=float(steps.mean()), max_steps=100_000,
                          checkpoint=checkpoint, checkpoint_frames=frame,
                          reporting_budget=800_000_000,
                          worlds=[dict(episode_index=i, success=bool(hit), steps=int(n))
                                  for i, (hit, n) in enumerate(zip(hits, steps))])
            path = Path(row["final_test"])
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x") as output:
                output.write(json.dumps(result, indent=2) + "\n")
            print(json.dumps({k: v for k, v in result.items() if k != "worlds"}), flush=True)


if __name__ == "__main__":
    main()
