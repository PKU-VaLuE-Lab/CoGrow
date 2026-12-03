"""Initial states and seed handling for the crafting-table benchmark."""
import json
from pathlib import Path


VARIANTS = {"empty": {}, "planks": {"oak_planks": 4}, "log": {"oak_log": 1}, "chest": {}}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def pilot_case(seed: int, variant: str) -> dict:
    return {"benchmark": "optimus_shared", "setting_profile": "optimus_shared",
            "task_name": "crafting_table", "task_id": "crafting_table",
            "task_type": "wood", "group": "wood", "target_item": "crafting_table",
            "target_count": 1, "cond_scale": 6.0, "max_steps": 2000,
            "world_seed": int(seed), "config_seed": int(seed),
            "preferred_spawn_biome": "plains",
            "workbench_mixed": True, "start_variant": variant,
            "initial_inventory": dict(VARIANTS[variant]),
            "instruction": "obtain one crafting table"}
