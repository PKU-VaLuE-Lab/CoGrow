"""OpenHA benchmark-suite definitions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict


_SUITE_DIR = Path(__file__).with_name("suites")


def load_suite(name: str) -> Dict[str, Any]:
    path = _SUITE_DIR / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data["tasks"]
    canonical = json.dumps(tasks, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {**data, "tasks": list(tasks), "suite_hash": hashlib.sha256(canonical).hexdigest()}
