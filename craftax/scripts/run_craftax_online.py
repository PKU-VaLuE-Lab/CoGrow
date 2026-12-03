"""Standalone entry for the Craftax online training scheduler."""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from cogrow_core.training import craftax

if __name__ == "__main__":
    craftax.main()
else:
    sys.modules[__name__] = craftax
