"""CoGrow: Collaborative Planner-Controller Evolution through Closed-Loop Execution."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# Standalone domain commands also import the shared repository package.
_repository = str(Path(__file__).resolve().parents[2])
if _repository not in sys.path:
    sys.path.append(_repository)
