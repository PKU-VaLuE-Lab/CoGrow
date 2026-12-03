"""Tree/PPO self-evolution orchestration with explicit baselines."""
import sys
from pathlib import Path

# Standalone domain commands also import the shared repository package.
_repository = str(Path(__file__).resolve().parents[3])
if _repository not in sys.path:
    sys.path.append(_repository)
