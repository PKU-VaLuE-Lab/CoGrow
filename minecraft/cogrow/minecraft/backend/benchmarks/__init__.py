"""Shared task initialization and measured success metadata."""
from collections.abc import Mapping

def initialize_benchmark_episode(*, args, case):
    from .jarvis1.environment import initialize_episode
    return initialize_episode(args=args, case=case)

def merge_benchmark_info(info, env_info):
    if isinstance(env_info, Mapping):
        for key in ("benchmark_case", "benchmark_success", "task_instruction"):
            if key in env_info:
                info[key] = env_info[key]
    return info
