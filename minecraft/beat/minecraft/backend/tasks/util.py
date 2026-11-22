"""Small data types and observation helpers shared by curriculum tasks."""

from __future__ import annotations

from typing import Any, Mapping, Optional


def clean_name(name: Any) -> str:
    return str(name or "").split(":")[-1].lower()


def float_or_none(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def distance(record: Mapping[str, Any]) -> Optional[float]:
    for key in ("nearest_distance", "hit_distance", "distance", "target_distance"):
        value = float_or_none(record.get(key))
        if value is not None:
            return value
    direction = record.get("direction") or record.get("relative_position")
    if not isinstance(direction, Mapping):
        return None
    xyz = [float_or_none(direction.get(axis)) for axis in ("x", "y", "z")]
    if any(value is None for value in xyz):
        xyz = [float_or_none(direction.get(axis)) for axis in ("dx", "dy", "dz")]
    return None if any(value is None for value in xyz) else sum(float(value) ** 2 for value in xyz) ** 0.5


def angle_error(record: Mapping[str, Any]) -> Optional[float]:
    direct = float_or_none(record.get("angle_error") or record.get("target_angle_error"))
    if direct is not None:
        return abs(direct)
    detail = record.get("angle_error_detail") or record.get("view_angle_error")
    if isinstance(detail, Mapping):
        combined = float_or_none(detail.get("combined_error"))
        if combined is not None:
            return abs(combined)
        yaw = abs(float_or_none(detail.get("yaw_error")) or 0.0)
        pitch = abs(float_or_none(detail.get("pitch_error")) or 0.0)
        return max(yaw, pitch)
    center = float_or_none(record.get("center_angle_error"))
    return None if center is None else abs(center)
