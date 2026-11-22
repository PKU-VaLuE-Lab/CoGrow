"""Study-level seed selection, including cancellation before simulator startup."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path


CANCELLED_EXIT_CODE = 20


def selected_seeds(study, default=(0, 1, 2)):
    path = Path(study) / "selection.json"
    if not path.exists():
        return tuple(default)
    seeds = json.loads(path.read_text())["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed not in (0, 1, 2) for seed in seeds)):
        raise ValueError(f"invalid seed selection: {path}")
    return tuple(dict.fromkeys(seeds))


def cancel_unselected(args):
    """Return True for a cancelled invocation, without creating a run directory.

    A running trainer never polls this file. Scope reductions preserve its
    progress and take effect only when a queued trainer starts.
    """
    output = args.output.resolve()
    if len(output.parents) < 3:
        return False
    study = output.parents[2]
    if not (study / "selection.json").exists():
        return False
    if (output.name != f"s{args.seed}" or output.parent.name != args.task
            or output.parent.parent.name != args.method):
        raise ValueError("study selection requires output study/method/task/sN")
    seeds = selected_seeds(study)
    if args.seed in seeds:
        return False
    record = dict(status="cancelled_by_user", benchmark=args.benchmark,
                  task=args.task, method=args.method, seed=args.seed,
                  selected_seeds=list(seeds), frames=0, environment_created=False,
                  reason="seed excluded by study/selection.json",
                  timestamp=datetime.now(timezone.utc).isoformat(),
                  returncode=CANCELLED_EXIT_CODE)
    directory = study / "cancellations"
    directory.mkdir(exist_ok=True)
    destination = directory / f"{args.method}_{args.task}_s{args.seed}.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(destination)
    print(json.dumps(record), flush=True)
    return True
