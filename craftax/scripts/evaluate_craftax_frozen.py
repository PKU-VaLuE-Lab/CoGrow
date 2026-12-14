"""Compatibility entry for the shared Craftax evaluator."""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
from cogrow_core.evaluation.craftax import evaluate_manifest, evaluate_native, main

if __name__ == "__main__":
    main()
