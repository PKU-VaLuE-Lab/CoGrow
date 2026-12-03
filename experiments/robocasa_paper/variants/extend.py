"""Continue a paper RoboCasa run from the original 196,608-step boundary."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paper_runtime import TASKS, activate

TWO_STAGE = {"OpenDrawer", "TurnOnStove"}
FRESH = {("OpenMicrowave", "cogrow"), ("TurnOffStove", "cogrow"), ("TurnOffStove", "ppo-prior")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--method", choices=("cogrow", "ppo", "ppo-prior", "pqn-ac"), required=True)
    p.add_argument("--parent", required=True, type=Path, help="initial 196,608-step run directory")
    p.add_argument("--previous", type=Path, help="completed 393,216-step intermediate CoGrow extension")
    p.add_argument("--output", required=True, type=Path, help="new extension run directory")
    p.add_argument("--model", default="gpt-6-astra", help="planner model for CoGrow")
    args = p.parse_args()
    if (args.task, args.method) in FRESH:
        p.error("this paper cell starts from zero with variants/run.py")
    two_stage = args.task in TWO_STAGE and args.method == "cogrow"
    if args.previous and not two_stage:
        p.error("--previous is used for the second OpenDrawer or TurnOnStove CoGrow extension")
    if args.output.exists():
        p.error("--output must be a new directory")
    loaded = args.previous or args.parent
    checkpoint = loaded / ("last.pt" if args.method == "pqn-ac" else "last.zip")
    if not checkpoint.is_file():
        p.error(f"missing parent checkpoint {checkpoint}")
    if args.method == "cogrow":
        for f in [
            args.parent / "settings.json",
            *[loaded / name for name in ("last_settings.json", "events.jsonl", "manifest.json")],
        ]:
            if not f.is_file():
                p.error(f"missing parent file {f}")
    activate(args.task)
    from resume_training import extend

    extend(args, two_stage)


if __name__ == "__main__":
    main()
