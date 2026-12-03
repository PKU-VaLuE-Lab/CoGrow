"""Shared recipe tags and controller prompts from the released JARVIS assets."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from cogrow import ROOT
from typing import Any


JARVIS_ASSETS = Path(
    os.environ.get(
        "JARVIS1_ASSETS",
        str(ROOT / "third_party/jarvis1/jarvis/assets"),
    )
)


@lru_cache(maxsize=1)
def _skills() -> dict[str, Any]:
    return json.loads((JARVIS_ASSETS / "skill.json").read_text())


@lru_cache(maxsize=1)
def _tags() -> dict[str, tuple[str, ...]]:
    raw = json.loads((JARVIS_ASSETS / "tag_items.json").read_text())
    return {
        str(tag).replace("minecraft:", ""): tuple(
            str(item).replace("minecraft:", "") for item in items
        )
        for tag, items in raw.items()
    }


def _patterns(item: str) -> list[str]:
    item = str(item).replace("minecraft:", "")
    if item in _tags():
        return list(_tags()[item])
    if item == "logs":
        return ["*_log", "*_wood", "*_stem", "*_hyphae"]
    if item == "planks":
        return ["*_planks"]
    return [item]


def _prompt(item: str) -> str:
    candidates = [
        str(row["text"])
        for row in _skills().get(str(item), ())
        if str(row.get("type")) == "mine"
    ]
    if candidates:
        return max(candidates, key=len)
    if str(item).endswith("_log"):
        return f"chop down a {str(item)[:-4].replace('_', ' ')} tree"
    return f"find and collect {str(item).replace('_', ' ')}"
