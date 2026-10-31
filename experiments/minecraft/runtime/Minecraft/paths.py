"""Locations for the relocated October Minecraft experiments."""

import os
from pathlib import Path

RUNTIME_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = RUNTIME_ROOT.parent
BEAT_ROOT = EXPERIMENT_ROOT.parents[1]
RUNS_ROOT = BEAT_ROOT / "runs/minecraft_october"
JARVIS_ASSETS = Path(os.environ.get("JARVIS1_ASSETS", RUNTIME_ROOT / "assets/jarvis1"))
RL_ROOT = Path(os.environ.get("BEAT_MINECRAFT_RL_ROOT", RUNS_ROOT / "minecraft_tree_bottleneck_fullbptt_20261001"))
INITIAL_CHECKPOINT = Path(os.environ.get("BEAT_MINECRAFT_INITIAL_CHECKPOINT", BEAT_ROOT / "assets/models/minecraft_initial/initial_official_native_value.pt"))
