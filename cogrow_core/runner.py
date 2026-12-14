"""Shared plan, paths and process execution for all four environments."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .routing import ROOT, Experiment, route


def environment_python(environment):
    variable = f"COGROW_PYTHON_{environment.upper()}"
    env = ROOT / ".venvs" / environment
    if os.environ.get(variable):
        # Resolving a virtualenv's symlink would bypass its site-packages.
        interpreter = ROOT / Path(os.environ[variable]).expanduser()
    elif env.is_dir():
        interpreter = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    else:
        return sys.executable
    if not interpreter.is_file():
        raise ValueError(f"missing interpreter: {interpreter}. Check the virtual environment or set {variable}")
    return str(interpreter)


def plan(args):
    """Build every stage before starting training. Adapters only translate a resolved job."""
    adapter = route(args.env)
    task = args.task or adapter.TASKS[0]
    if task not in adapter.TASKS:
        raise ValueError(f"unknown task for {args.env}: {task}. See 'list --env {args.env}'")
    if args.method not in adapter.METHODS:
        raise ValueError(f"{args.env} supports these methods: {', '.join(adapter.METHODS)}")
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if args.checkpoint and args.action != "evaluate":
        raise ValueError("use 'evaluate --checkpoint' to evaluate an existing run")
    if args.episodes is not None and (args.action == "train" or args.episodes < 1):
        raise ValueError("--episodes requires an evaluation stage and a positive count")
    if args.method in getattr(adapter, "EVAL_ONLY", ()) and (args.action != "evaluate" or args.checkpoint):
        raise ValueError(f"{args.method} requires 'evaluate' with the pretrained assets and no --checkpoint")

    root = ROOT / "runs" / args.env
    group = "all-goals" if args.method in getattr(adapter, "SHARED_TRAINING", ()) else task
    train_seed = getattr(adapter, "TRAINING_SEED", args.seed)
    train_dir = root / group / args.method / f"seed-{train_seed}" / "train"
    eval_dir = root / task / args.method / f"seed-{args.seed}" / "evaluate"
    if args.output:
        output = (ROOT / args.output).resolve()
        if args.action is None:
            train_dir, eval_dir = output / "train", output / "evaluate"
        elif args.action == "train":
            train_dir = output
        else:
            eval_dir = output
    if args.checkpoint:
        train_dir = (ROOT / args.checkpoint).resolve()
    if train_dir == eval_dir:
        raise ValueError("choose separate training and evaluation directories")

    job = Experiment(args.env, task, args.method, args.seed, train_dir, eval_dir,
                     args.episodes or adapter.EPISODES)
    commands = []
    if args.action != "evaluate":
        commands.extend(adapter.train(job))
    if args.action != "train":
        commands.extend(adapter.evaluate(job))
    return job, commands


def preview(cwd, argv):
    """Render a reproducible, repository-relative shell command."""
    display = []
    for arg in argv:
        path = Path(arg)
        if arg == sys.executable:
            display.append("python")
        elif path.is_absolute() and (path == ROOT or ROOT in path.parents):
            display.append(Path(os.path.relpath(path, cwd)).as_posix())
        elif path.suffix == ".py" and not path.is_absolute():
            display.append(path.as_posix())
        else:
            display.append(arg)
    return f"(cd {shlex.quote(cwd.relative_to(ROOT).as_posix())} && {shlex.join(display)})"


def run_experiment(args, extra=()):
    job, commands = plan(args)
    interpreter = environment_python(job.env)
    if extra:
        if len(commands) != 1:
            raise ValueError("native options after -- require a single command")
        bound = {str(part) for part in commands[0].argv if str(part).startswith("--")}
        if any(option.split("=", 1)[0] in bound for option in extra):
            raise ValueError("a native option after -- conflicts with the selected recipe")
    result = job.eval_dir / "evaluation.json"
    if not args.dry_run and args.action != "train" and result.exists():
        raise ValueError(f"{result} already exists. Choose another --output")
    for command in commands:
        argv = [interpreter, *map(str, command.argv), *extra]
        if args.dry_run:
            print(preview(command.cwd, argv))
            continue
        status = subprocess.run(argv, cwd=command.cwd).returncode
        if status:
            return status if status > 0 else 128 - status
    return 0
