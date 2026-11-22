"""Task-suite adapters shared by PPO rollout and evaluation."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping, Sequence


BENCHMARK_INFO_KEYS = ("benchmark_case", "benchmark_success", "task_instruction")


def benchmark_config(runtime_config: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(runtime_config, Mapping):
        return {}
    value = runtime_config.get("__benchmark__")
    return dict(value) if isinstance(value, Mapping) else {}


def select_benchmark_case(
    config: Mapping[str, Any] | None,
    *,
    episode_index: int,
    episode_seed: int,
    inherited_case: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Choose a deterministic suite case, preserving it across phase checkpoints."""

    config = dict(config or {})
    if not config:
        return {}
    name = str(config.get("name") or "")
    suite = str(config.get("suite") or "")

    inherited = dict(inherited_case or {})
    if inherited:
        return inherited
    if name == "jarvis1":
        from .jarvis1 import select_case

        return select_case(
            config,
            episode_index=episode_index,
            episode_seed=episode_seed,
        )
    if name == "controlled_sheep":
        from .controlled_sheep import select_case

        return select_case(config, episode_seed=episode_seed)
    if name == "hold_forward":
        from .hold_forward import select_case

        return select_case(config, episode_seed=episode_seed)

    from .openha import load_suite

    suite_data = load_suite(suite)
    tasks = list(suite_data["tasks"])

    task_index = int(episode_index) % len(tasks)
    task_name = str(tasks[task_index])
    payload = f"{suite}:{task_index}:{int(episode_seed)}".encode()
    config_seed = (
        int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        & 0x7FFFFFFF
    ) or 1
    return {
        "benchmark": name,
        "suite": suite,
        "suite_hash": str(suite_data["suite_hash"]),
        "task_index": task_index,
        "task_name": task_name,
        "task_type": task_name.split(":", 1)[0],
        "episode_seed": int(episode_seed),
        "config_seed": config_seed,
        "difficulty": str(config["difficulty"]),
        "instruction_source": str(config["instruction_source"]),
        "cond_scale": float(config["cond_scale"]),
    }


def initialize_benchmark_episode(
    *,
    args: Any,
    checkpoint_data: Mapping[str, Any],
    case: Mapping[str, Any],
) -> tuple[Any, Dict[str, Any], Dict[str, Any]]:
    if case["benchmark"] in {"jarvis1", "optimus_shared"}:
        from .jarvis1.environment import initialize_episode
    elif case["benchmark"] == "controlled_sheep":
        from .controlled_sheep import initialize_episode
    elif case["benchmark"] == "hold_forward":
        from .hold_forward import initialize_episode
    else:
        from .openha.environment import initialize_episode

    return initialize_episode(
        args=args,
        checkpoint_data=checkpoint_data,
        case=case,
    )


def inherited_benchmark_case(start_entry: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(start_entry, Mapping):
        return {}
    metadata = start_entry.get("metadata")
    if not isinstance(metadata, Mapping):
        return {}
    case = metadata.get("benchmark_case")
    return dict(case) if isinstance(case, Mapping) else {}


def merge_benchmark_info(info: Dict[str, Any], env_info: Any) -> Dict[str, Any]:
    if not isinstance(env_info, Mapping):
        return info
    for key in BENCHMARK_INFO_KEYS:
        if key in env_info:
            info[key] = env_info[key]
    return info


def summarize_benchmark_results(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    type_groups: Dict[str, Dict[str, int]] = {}
    task_groups: Dict[str, Dict[str, int]] = {}
    for row in results:
        case = row.get("benchmark_case")
        if not isinstance(case, Mapping) or not case.get("task_name"):
            continue
        for groups, key in (
            (type_groups, str(case.get("task_type") or "unknown")),
            (task_groups, str(case["task_name"])),
        ):
            group = groups.setdefault(key, {"episodes": 0, "successes": 0})
            group["episodes"] += 1
            group["successes"] += int(bool(row.get("success")))

    def rates(groups: Mapping[str, Mapping[str, int]]) -> Dict[str, Dict[str, Any]]:
        return {
            key: {
                **dict(counts),
                "success_rate": counts["successes"] / max(1, counts["episodes"]),
            }
            for key, counts in sorted(groups.items())
        }

    return {"by_task_type": rates(type_groups), "by_task": rates(task_groups)}
