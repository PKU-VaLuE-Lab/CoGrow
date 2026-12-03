"""Route Minecraft experiments to the trained phase pool or the frozen baseline."""
import sys

from . import ROOT

DOMAIN = ROOT / "minecraft"
TASKS = ("bucket", *(p.stem for p in sorted((DOMAIN / "assets/minecraft/specs").glob("*.json"))
                     if p.stem != "bucket"))
METHODS = ("cogrow", "frozen", "point")


def build(args):
    if args.method != "cogrow":
        if args.action != "evaluate" or args.explicit_checkpoint:
            raise ValueError("frozen and point evaluate the pretrained controller from the Minecraft assets")
        command = [sys.executable, "-m", "cogrow.minecraft.run", "--tasks", args.task,
                   "--method", "cogrow" if args.method == "frozen" else "point",
                   "--seed-offset", str(1_000_000 + args.seed), "--episodes", str(args.episodes or 32),
                   "--output", args.output]
        return [(DOMAIN, command)]
    command = [sys.executable, "-m", "Minecraft.rl_bottleneck", "--output", args.output, "--seed", str(args.seed)]
    if args.action == "train":
        if args.checkpoint:
            raise ValueError("Minecraft resumes from its --output directory; set COGROW_MINECRAFT_INITIAL_CHECKPOINT for the initial policy")
        command += ["--suite-task", args.task]
    else:
        command += ["--task", args.task, "--test-from", args.checkpoint, "--test-episodes", str(args.episodes or 32)]
    return [(DOMAIN / "runtime", command)]
