"""Minecraft PPO phase pools and pretrained-controller comparisons."""
from . import ROOT, Command

DOMAIN = ROOT / "minecraft"
SIMPLE = (
    "crafting_table", "red_wool", "torch", "lever", "pumpkin_pie",
    "painting", "bread", "bucket", "iron_nugget", "red_carpet",
)
MEDIUM = (
    "white_bed", "redstone_torch", "item_frame_combat12", "book_field_routes8",
    "shield_tree_routes8", "white_bed_combat8", "cartography_table_field8",
    "tripwire_hook_tree8", "loom_combat8", "white_banner_combat8",
)
HARD = (
    "lantern", "bookshelf_combat12", "piston_routing", "lead_combat8",
    "powered_rail_routing", "bow_tree_combat8", "fishing_rod_tree_combat8",
    "jukebox_tree_routes8", "dispenser_combat16", "crossbow_combat16",
)
ALL_TASKS = SIMPLE + MEDIUM + HARD
PAPER_COLUMNS = {
    "bucket", "iron_nugget", "shield_tree_routes8", "tripwire_hook_tree8",
    "jukebox_tree_routes8", "crossbow_combat16", "bread", "white_bed", "lantern",
}
SEED_START = {
    "crafting_table": 81001,
    "red_wool": 82001, "torch": 82001, "lever": 82001,
    "white_bed": 83001, "bread": 84001, "red_carpet": 85001,
    "bucket": 86001, "painting": 87001, "pumpkin_pie": 89001,
    "iron_nugget": 90001, "lantern": 93001,
    "redstone_torch": 102001, "item_frame_combat12": 102001,
    "shield_tree_routes8": 103001, "powered_rail_routing": 103101,
    "white_bed_combat8": 103201, "book_field_routes8": 103301,
    "bow_tree_combat8": 103501, "fishing_rod_tree_combat8": 103601,
    "jukebox_tree_routes8": 103701, "lead_combat8": 104401,
    "cartography_table_field8": 104501, "tripwire_hook_tree8": 104601,
    "dispenser_combat16": 104701, "loom_combat8": 105201,
    "white_banner_combat8": 105301, "crossbow_combat16": 105401,
    "bookshelf_combat12": 99701, "piston_routing": 100301,
}

# Keep the paper order and seed schedule for native multi-task runs.
TASKS = ("bucket", *(task for task in ALL_TASKS if task != "bucket"))
EVAL_ONLY = ("frozen", "point")
METHODS = ("cogrow", *EVAL_ONLY)
EPISODES = 32


def _phase_pool(job, directory, *options):
    return Command(DOMAIN / "runtime", [
        "-m", "Minecraft.rl_bottleneck", "--output", directory, "--seed", job.seed, *options,
    ])


def train(job):
    return [_phase_pool(job, job.train_dir, "--suite-task", job.task)]


def evaluate(job):
    if job.method in EVAL_ONLY:
        return [Command(DOMAIN, [
            "-m", "cogrow.minecraft.run", "--tasks", job.task,
            "--method", "cogrow" if job.method == "frozen" else "point",
            "--seed-offset", 1_000_000 + job.seed, "--episodes", job.episodes, "--output", job.eval_dir,
        ])]
    return [_phase_pool(job, job.eval_dir, "--task", job.task, "--test-from", job.train_dir,
                        "--test-episodes", job.episodes)]
