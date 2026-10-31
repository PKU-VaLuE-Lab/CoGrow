"""Persistence helpers for the self-evolution loop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Mapping


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def progress(event: str, **fields: Any) -> None:
    details = " ".join(
        f"{key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str)}"
        for key, value in fields.items()
    )
    print(f"[self-evolution {timestamp()}] {event}{' ' + details if details else ''}", flush=True)


def write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(data), indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def load_state(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_version(state_dir: Path, spec: Mapping[str, Any], ordinal: int) -> Path:
    path = state_dir / "versions" / f"{ordinal:03d}_{spec['curriculum_id']}.json"
    write_json(path, spec)
    return path


def completed_result(state: Mapping[str, Any], state_path: Path) -> Dict[str, Any]:
    return {
        "status": "complete",
        "state_path": str(state_path),
        "round_count": len(state["rounds"]),
        "current_spec_path": state["current_spec_path"],
        "final_test_summary": state["final_test_summary"],
    }
