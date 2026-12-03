"""Route the state-observation tabletop study."""
import sys

from cogrow_core.routing import ROOT

TASKS = ("block_to_absolute", "block_to_block", "block_to_reloc", "separate_blocks")
METHODS = ("cogrow", "ppo", "sac")


def build(args):
    common = ["--task", args.task, "--method", args.method, "--seed", str(args.seed)]
    if args.action == "train":
        return [(ROOT / "language_table", [sys.executable, "-m", "cogrow.language_table.train",
                                           *common, "--output-dir", str(args.output)])]
    return [(ROOT, [sys.executable, "-m", "cogrow_core.evaluation.language_table", *common,
                    "--checkpoint", str(args.checkpoint), "--output", str(args.output),
                    "--episodes", str(args.episodes or 64)])]
