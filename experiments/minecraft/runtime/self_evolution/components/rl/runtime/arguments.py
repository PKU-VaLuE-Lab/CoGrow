"""Shared command-line value parsers."""

from __future__ import annotations

def boolean_argument(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    return {"true": True, "false": False}[normalized]
