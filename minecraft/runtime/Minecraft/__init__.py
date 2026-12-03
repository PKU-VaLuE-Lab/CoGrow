"""Shared MineStudio comparison of hierarchical Minecraft agents."""
import sys
from pathlib import Path

# Standalone domain commands also import the shared repository package.
_repository = str(Path(__file__).resolve().parents[3])
if _repository not in sys.path:
    sys.path.append(_repository)
