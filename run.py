"""Train or evaluate CoGrow in one of the four paper environments."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import shlex
import subprocess
import sys

from cogrow_core.routing import ROOT


ENVIRONMENTS = ("minecraft", "craftax", "robocasa", "language_table")


def route(environment):
    return import_module(f"cogrow_core.routing.{environment}")


def environment_python(environment):
    variable = f"COGROW_PYTHON_{environment.upper()}"
    if os.environ.get(variable):
        interpreter = (ROOT / os.environ[variable]).resolve()
        if not interpreter.is_file():
            raise ValueError(f"{variable} points to a missing interpreter: {interpreter}")
        return str(interpreter)
    env = ROOT / ".venvs" / environment
    if env.is_dir():
        interpreter = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not interpreter.is_file():
            raise ValueError(f"missing Python in {env}; check the virtual environment or set {variable}")
        return str(interpreter)
    return sys.executable


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("train", "evaluate", "list"))
    parser.add_argument("--env", choices=ENVIRONMENTS, help="paper environment")
    parser.add_argument("--task", help="task identifier from 'list' (default: first task)")
    parser.add_argument("--method", default="cogrow")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="output directory, relative to the repository root")
    parser.add_argument("--checkpoint", type=Path, help="evaluation input (default: the matching training run)")
    parser.add_argument("--episodes", type=int, help="evaluation episode count")
    parser.add_argument("--dry-run", action="store_true", help="print the native commands without executing them")
    arguments = list(sys.argv[1:] if argv is None else argv)
    boundary = arguments.index("--") if "--" in arguments else len(arguments)
    args = parser.parse_args(arguments[:boundary])
    args.extra = arguments[boundary + 1:]
    if args.action == "list":
        for name in (args.env,) if args.env else ENVIRONMENTS:
            adapter = route(name)
            print(f"{name} ({', '.join(adapter.METHODS)}): {', '.join(adapter.TASKS)}")
        return 0
    if args.env is None:
        parser.error("choose an environment with --env")
    adapter = route(args.env)
    args.task = args.task or next(iter(adapter.TASKS))
    if args.task not in adapter.TASKS:
        parser.error(f"unknown task for {args.env}: {args.task}; see 'list --env {args.env}'")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.action == "train" and args.checkpoint:
        parser.error("--checkpoint selects a trained run for evaluate")
    if args.episodes is not None and (args.action != "evaluate" or args.episodes < 1):
        parser.error("--episodes requires evaluate and a positive count")
    if args.method not in adapter.METHODS:
        parser.error(f"{args.env} supports these methods: {', '.join(adapter.METHODS)}")
    args.explicit_checkpoint = args.checkpoint is not None
    runs = ROOT / "runs" / args.env
    method_seed = Path(args.method) / f"seed-{args.seed}"
    group = "all-goals" if args.method in getattr(adapter, "SHARED_TRAINING", ()) else args.task
    training_run = runs / group / method_seed / "train"
    default_output = training_run if args.action == "train" else runs / args.task / method_seed / "evaluate"
    args.output = (ROOT / args.output if args.output else default_output).resolve()
    if args.checkpoint:
        args.checkpoint = (ROOT / args.checkpoint).resolve()
    elif args.action == "evaluate":
        args.checkpoint = training_run
    if args.checkpoint and args.output == args.checkpoint:
        parser.error("choose separate output and checkpoint paths")
    try:
        commands = adapter.build(args)
        interpreter = environment_python(args.env)
    except ValueError as exc:
        parser.error(str(exc))
    if args.extra and len(commands) != 1:
        parser.error("use the native commands shown by --dry-run to customize a multi-stage recipe")
    for cwd, command in commands:
        bound = {str(part) for part in command if str(part).startswith("--")}
        if any(option.split("=", 1)[0] in bound for option in args.extra):
            parser.error("a native option after -- conflicts with the selected recipe")
        command = [interpreter, *(str(part) for part in (*command[1:], *args.extra))]
        if args.dry_run:
            display = []
            for arg in command:
                path = Path(arg)
                if arg == sys.executable:
                    display.append("python")
                elif path.is_absolute() and path.is_relative_to(ROOT):
                    display.append(Path(os.path.relpath(path, cwd)).as_posix())
                elif path.suffix == ".py" and not path.is_absolute():
                    display.append(path.as_posix())
                else:
                    display.append(arg)
            print(f"(cd {shlex.quote(cwd.relative_to(ROOT).as_posix())} && {shlex.join(display)})")
        else:
            status = subprocess.run(command, cwd=cwd).returncode
            if status:
                return status if status > 0 else 128 - status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
