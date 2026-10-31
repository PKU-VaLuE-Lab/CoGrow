"""Atomic periodic checkpoints for long JAX training scans."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from flax import serialization


class PeriodicCheckpointWriter:
    def __init__(self, output_dir: str, algorithm: str):
        self.root = Path(output_dir).resolve() / "periodic_checkpoints"
        self.root.mkdir(parents=True, exist_ok=True)
        self.algorithm = algorithm

    def save(self, env_steps: Any, bundle: Any) -> None:
        step = int(np.asarray(env_steps))
        filename = f"step_{step:012d}.msgpack"
        destination = self.root / filename
        temporary = self.root / f".{filename}.tmp-{os.getpid()}"
        payload = serialization.to_bytes(bundle)
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)

        metadata = {
            "algorithm": self.algorithm,
            "env_steps": step,
            "checkpoint": filename,
        }
        latest_tmp = self.root / f".latest.json.tmp-{os.getpid()}"
        with latest_tmp.open("w") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(latest_tmp, self.root / "latest.json")


def resolve_checkpoint(path: str) -> Path:
    candidate = Path(path).expanduser().resolve()
    if candidate.is_file() and candidate.name == "latest.json":
        metadata = json.loads(candidate.read_text())
        return candidate.parent / metadata["checkpoint"]
    if candidate.is_dir():
        latest = candidate / "latest.json"
        if not latest.is_file():
            latest = candidate / "periodic_checkpoints" / "latest.json"
        if not latest.is_file():
            raise FileNotFoundError(f"No latest.json under {candidate}")
        metadata = json.loads(latest.read_text())
        return latest.parent / metadata["checkpoint"]
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(candidate)


def restore_checkpoint(path: str, template: Any) -> tuple[Any, Path]:
    checkpoint = resolve_checkpoint(path)
    return serialization.from_bytes(template, checkpoint.read_bytes()), checkpoint
