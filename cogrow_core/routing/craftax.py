"""Route Full Craftax runs. Native baselines share one policy across the four goals
and select the evaluation checkpoint for each goal from its development results.
"""
import sys

from cogrow_core.routing import ROOT

TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")
METHODS = ("cogrow", "fixed", "ppo", "pqn", "ppo_rnn", "weak_prior")
ARMS = {"cogrow": "online", "fixed": "fixed"}
SHARED_TRAINING = tuple(method for method in METHODS if method not in ARMS)


def build(args):
    domain = ROOT / "craftax"
    if args.action == "train":
        if args.method in ARMS:
            argv = ["scripts/run_craftax_online.py", "--tasks", args.task, "--arms", ARMS[args.method],
                    "--seeds", str(args.seed), "--gpus", "0", "--review-policy", "adaptive",
                    "--max-calls", "12", "--review-interval", "50000000", "--minimum-post-review",
                    "100000000", "--allow-architecture-change", "--output", str(args.output)]
        else:
            argv = ["-m", "cogrow.craftax.selected_native", "--method", args.method, "--seed",
                    str(args.seed), "--total-frames", "800000000", "--output", str(args.output)]
        return [(domain, [sys.executable, *argv])]
    selected = args.checkpoint
    if args.method in ARMS:
        if selected.suffix != ".json":
            if not (selected / "best_manifest.json").is_file():
                selected = selected / ARMS[args.method] / args.task / f"s{args.seed}"
            selected = selected / "best_manifest.json"
        source = ["--best-manifest", str(selected)]
    else:
        source = ["--native-run", str(selected)]
    return [(domain, [sys.executable, "scripts/evaluate_craftax_frozen.py", "--method", args.method,
                      "--task", args.task, *source, "--world-seed", str(110_000_000 + 10_000 * args.seed),
                      "--episodes", str(args.episodes or 1024), "--output", str(args.output / "evaluation.json")])]
