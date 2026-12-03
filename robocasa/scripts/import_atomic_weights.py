"""Import the optional four-task RoboCasa weights into the release layout."""

import argparse
import filecmp
import json
import os
import shutil
import tempfile
from pathlib import Path


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def import_weights(source, destination=WEIGHTS):
    records = json.loads((destination / "index.json").read_text(encoding="utf-8"))
    copies = []
    for record in records:
        name = Path(record["checkpoint"]).name
        run = record["run_id"]
        src = source / run / name
        if not src.is_file() and run.endswith("_cogrow"):
            src = source / (run.removesuffix("_cogrow") + "_beat") / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = destination / run / name
        if dst.exists():
            if not filecmp.cmp(src, dst, shallow=False):
                raise FileExistsError(f"Different checkpoint already exists at {dst}")
        else:
            copies.append((src, dst))

    for src, dst in copies:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            shutil.copyfile(src, staging)
            try:
                os.link(staging, dst)
            except FileExistsError:
                if not filecmp.cmp(staging, dst, shallow=False):
                    raise
        finally:
            staging.unlink(missing_ok=True)
    return len(copies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted four-task robocasa/weights directory")
    print(f"Imported {import_weights(parser.parse_args().source)} checkpoints into {WEIGHTS}")
