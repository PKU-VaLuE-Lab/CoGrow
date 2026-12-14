"""Run a CoGrow experiment. By default, train and evaluate in sequence."""
import argparse
from pathlib import Path
import sys

from cogrow_core.routing import ENVIRONMENTS, route
from cogrow_core.runner import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Example: python run.py --env robocasa --task OpenDrawer --dry-run",
    )
    parser.add_argument("action", nargs="?", choices=("train", "evaluate", "list", "results"),
                        help="optionally select a single stage, list tasks, or summarize paper results")
    parser.add_argument("--env", choices=ENVIRONMENTS, help="simulator to run")
    parser.add_argument("--task", help="task identifier from 'list' (default: first task)")
    parser.add_argument("--method", default="cogrow", help="method from 'list' (default: cogrow)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="run directory, or exact stage directory in single-stage mode")
    parser.add_argument("--checkpoint", type=Path, help="existing training run for 'evaluate'")
    parser.add_argument("--episodes", type=int, help="number of evaluation episodes")
    parser.add_argument("--dry-run", action="store_true", help="preview the commands without starting a simulator")
    arguments = list(sys.argv[1:] if argv is None else argv)
    boundary = arguments.index("--") if "--" in arguments else len(arguments)
    args = parser.parse_args(arguments[:boundary])
    extra = arguments[boundary + 1:]

    if args.action in ("list", "results"):
        names = (args.env,) if args.env else ENVIRONMENTS
        if args.task or args.output or args.checkpoint or args.episodes is not None or extra or args.seed or args.method != "cogrow":
            parser.error(f"{args.action} takes only an optional --env")
        if args.action == "results":
            from cogrow_core.evaluation.results import print_results
            print_results(names)
        else:
            for name in names:
                adapter = route(name)
                methods = [m + (" (evaluate only)" if m in getattr(adapter, "EVAL_ONLY", ()) else "")
                           for m in adapter.METHODS]
                print(f"{name} [default: {adapter.TASKS[0]}]\n  Methods: {', '.join(methods)}"
                      f"\n  Tasks: {', '.join(adapter.TASKS)}")
        return 0
    if args.env is None:
        parser.error("choose an environment with --env, or run 'python run.py list'")
    try:
        return run_experiment(args, extra)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
