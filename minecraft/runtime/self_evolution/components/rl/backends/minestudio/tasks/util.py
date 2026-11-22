"""Small data types and observation helpers shared by curriculum tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    goal: str
    train_head: str
    phase: Optional[str] = None
    parent_task_id: Optional[str] = None
    description: str = ""
    length: Optional[int] = None
    entry: str = ""
    success: str = ""
    reward: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskFamilySpec:
    task_id: str
    goal: str
    variants: Tuple[TaskSpec, ...]
    description: str = ""

    @property
    def train_heads(self) -> Tuple[str, ...]:
        return tuple(variant.train_head for variant in self.variants)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "train_heads": list(self.train_heads)}


@dataclass(frozen=True)
class TaskPlan:
    task_name: str
    family: TaskFamilySpec
    phases: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "family": self.family.to_dict(),
            "phases": list(self.phases),
        }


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


def action_has_attack(action: Mapping[str, Any]) -> bool:
    return bool(action.get("attack")) or bool(int(action.get("buttons", 0) or 0) & 4)


def _action_scalar(value: Any) -> int | None:
    """Convert one sampled discrete action label to an integer, if possible."""

    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "reshape"):
            value = value.reshape(-1)[0]
        elif isinstance(value, (tuple, list)):
            value = value[0] if value else 0
        return int(value)
    except (IndexError, TypeError, ValueError):
        return None


def action_has_forward(action: Mapping[str, Any]) -> bool:
    """Whether a sampled VPT action holds Minecraft's forward/W control.

    Rollout actions use VPT's joint ``buttons`` category, rather than a bit
    mask.  Decode that category through MineStudio's canonical mapping so a
    reward based on W is defined over the exact action sent to Minecraft.
    A direct ``forward`` field is also accepted for simple test doubles.
    """

    if "forward" in action:
        value = action["forward"]
        try:
            return bool(value.any()) if hasattr(value, "any") else bool(value)
        except (TypeError, ValueError):
            return False
    button_index = _action_scalar(action.get("buttons"))
    if button_index is None:
        return False
    try:
        from minestudio.utils.vpt_lib.action_mapping import CameraHierarchicalMapping

        combination = CameraHierarchicalMapping.BUTTONS_IDX_TO_COMBINATION.get(
            button_index
        )
    except (ImportError, AttributeError):
        return False
    # The second group is the mutually exclusive forward/backward group.
    return bool(
        isinstance(combination, tuple)
        and len(combination) >= 2
        and combination[1] == "forward"
    )
