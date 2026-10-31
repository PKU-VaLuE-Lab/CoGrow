"""Compile dynamic curriculum data into the generic train/eval adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Tuple, TYPE_CHECKING

from ..components.spec_modes import executable_phase_order, phase_paths, resolve_spec_mode
from ..components.spec_modes.tree.model import (
    build_tree_index,
    tree_timeout_steps,
)

if TYPE_CHECKING:
    from ..components.tasks.base import TaskAdapter


@dataclass(frozen=True)
class CompiledTask:
    curriculum_id: str
    spec_mode: str
    train_task_name: str
    final_goal: Dict[str, Any]
    benchmark: Dict[str, Any]
    max_episode_steps: int
    phases: Tuple[str, ...]
    rl_phases: Tuple[str, ...]
    script_phases: Tuple[str, ...]
    phase_paths: Dict[str, Tuple[str, ...]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compile_spec(
    spec: Mapping[str, Any],
    *,
    task_adapter: "TaskAdapter",
) -> CompiledTask:
    task_adapter.validate_spec(spec)
    spec_mode = resolve_spec_mode(spec)
    phases = executable_phase_order(spec)
    phase_by_name = {str(phase["name"]): phase for phase in spec["phases"]}
    goal = dict(spec["final_goal"])
    benchmark = dict(spec["benchmark"]) if "benchmark" in spec else {}
    script_phases: Tuple[str, ...] = ()
    if spec_mode == "tree":
        tree_index = build_tree_index(spec)
        script_phases = tuple(
            phase
            for phase in phases
            if tree_index.node(
                tree_index.leaf_node_by_phase[phase]
            )["executor"]["type"] == "script"
        )
    rl_phases = tuple(phase for phase in phases if phase not in script_phases)
    return CompiledTask(
        curriculum_id=str(spec["curriculum_id"]),
        spec_mode=spec_mode,
        train_task_name=task_adapter.train_task_name,
        final_goal=goal,
        benchmark=benchmark,
        max_episode_steps=(
            int(benchmark["validation_max_steps"])
            if benchmark
            else (
                tree_timeout_steps(spec)
                if spec_mode == "tree"
                else sum(
                    int(phase_by_name[phase]["timeout_steps"])
                    for phase in phases
                )
            )
        ),
        phases=phases,
        rl_phases=rl_phases,
        script_phases=script_phases,
        phase_paths=phase_paths(spec),
    )
