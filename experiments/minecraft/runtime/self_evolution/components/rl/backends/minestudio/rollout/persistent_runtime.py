"""Loop-scoped rollout runtime with stable CUDA ownership.

PyTorch CUDA caches belong to processes and disappear when those processes
exit.  This runtime therefore keeps one actor/worker executor alive while a
self-evolution loop alternates between training, validation, and later rounds.
The runtime is deliberately sequential: one controller submits one job at a
time, while the same CUDA-owning actor processes serve every job.
"""

from __future__ import annotations

import json
import signal
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

from .episode_runtime import central_vpt_actor_devices, rollout_executor


@dataclass(frozen=True)
class _RuntimeIdentity:
    actor_count: int
    actor_devices: Tuple[str, ...]
    policy_backend: str
    model_path: str
    weights_path: str
    steve1_model_path: str
    actor_batch_size: int
    actor_max_wait_seconds: float
    torch_threads: int
    mp_start_method: str


def _asset_path(value: Any) -> str:
    raw = str(value or "")
    if not raw:
        return ""
    return str(Path(raw).resolve())


def _model_reference(value: Any) -> str:
    raw = str(value or "")
    if not raw:
        return ""
    path = Path(raw)
    if not path.is_absolute():
        return raw
    return str(path.resolve())


class PersistentRolloutRuntime:
    """Own one rollout executor and its CUDA actors until the loop finishes."""

    def __init__(self, *, min_worker_capacity: int = 0) -> None:
        self._stack = ExitStack()
        self._executor: Optional[Any] = None
        self._identity: Optional[_RuntimeIdentity] = None
        self._actor_devices: Tuple[str, ...] = ()
        self._min_worker_capacity = int(min_worker_capacity)
        self._max_workers = 0
        self._closed = False

    @property
    def actor_devices(self) -> Tuple[str, ...]:
        return self._actor_devices

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def prepare_args(self, args: Any) -> None:
        """Pin this command to the loop's original centralized actor devices."""

        actor_count = int(args.rollout_vpt_actor_count)
        if actor_count <= 0:
            return

        if not self._actor_devices:
            selected = list(getattr(args, "_reserved_rollout_vpt_actor_devices", []) or [])
            if not selected:
                selected = central_vpt_actor_devices(args, actor_count)
            self._actor_devices = tuple(str(device) for device in selected)
        args._reserved_rollout_vpt_actor_devices = list(self._actor_devices)

    def _command_identity(self, args: Any) -> _RuntimeIdentity:
        return _RuntimeIdentity(
            actor_count=int(args.rollout_vpt_actor_count),
            actor_devices=self._actor_devices,
            policy_backend=str(args.policy_backend),
            model_path=_asset_path(args.vpt_model_path),
            weights_path=_asset_path(args.vpt_weights_path),
            steve1_model_path=_model_reference(args.steve1_model_path),
            actor_batch_size=int(args.rollout_vpt_actor_batch_size),
            actor_max_wait_seconds=float(
                args.rollout_vpt_actor_max_wait_seconds
            ),
            torch_threads=int(args.torch_threads),
            mp_start_method=str(args.mp_start_method),
        )

    def get_executor(self, args: Any, max_workers: int) -> Any:
        """Create the executor once, then return it for every later command."""

        self.prepare_args(args)
        requested_workers = int(max_workers)
        identity = self._command_identity(args)
        if self._executor is not None:
            print(
                json.dumps(
                    {
                        "persistent_gpu_runtime": {
                            "event": "reused",
                            "actor_devices": list(self._actor_devices),
                            "worker_capacity": self._max_workers,
                            "requested_workers": requested_workers,
                        }
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return self._executor

        executor_capacity = max(requested_workers, self._min_worker_capacity)
        self._executor = self._stack.enter_context(rollout_executor(args, executor_capacity))
        self._identity = identity
        self._max_workers = executor_capacity
        print(
            json.dumps(
                {
                    "persistent_gpu_runtime": {
                            "event": "created",
                            "actor_devices": list(self._actor_devices),
                            "worker_capacity": self._max_workers,
                            "requested_workers": requested_workers,
                    }
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return self._executor

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        previous_handlers = {
            signum: signal.signal(signum, signal.SIG_IGN)
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        }
        try:
            if force and self._executor is not None:
                # A failed rollout may leave ProcessPoolExecutor's manager
                # waiting forever for jobs whose workers have disappeared.
                # Stop those workers before ExitStack enters shutdown(wait=True).
                processes = list((getattr(self._executor, "_processes", None) or {}).values())
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    process.join(timeout=2)
                    if process.is_alive():
                        process.kill()
                self._executor.shutdown(wait=False, cancel_futures=True)
            self._stack.close()
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    def __enter__(self) -> "PersistentRolloutRuntime":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(force=exc_type is not None)
