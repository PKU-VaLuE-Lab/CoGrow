"""Curriculum loading and the small projections used by the pipeline."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping


def evaluation_behavior_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    data = deepcopy(dict(spec))
    for key in (
        "curriculum_id",
        "parent_version",
        "created_by",
        "change_reason",
        "split_constraints",
    ):
        data.pop(key, None)
    return data


def load_spec(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
