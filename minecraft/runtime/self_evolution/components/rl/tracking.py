"""Backend-neutral SwanLab lifecycle for every RL trainer."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .runtime.arguments import boolean_argument
from .base import TrackingRun


def settings_from_environment(*, project: str, run_name: str, output: Path) -> TrackingRun:
    """Keep local training independent of SwanLab unless the user opts in."""
    mode = os.environ.get("COGROW_SWANLAB_MODE", "disabled").strip().lower()
    if mode not in {"disabled", "online", "offline", "local"}:
        raise ValueError("COGROW_SWANLAB_MODE must be disabled, online, offline or local")
    return TrackingRun(
        enabled=mode != "disabled", mode=mode, project=project, run_name=run_name,
        receipt_path=str(output / "swanlab_receipt.json"), log_dir=str(output / "swanlog"),
        run_id="", namespace="", api_key_env="",
    )


def add_tracking_arguments(
    parser: argparse.ArgumentParser,
    *,
    required: bool = True,
) -> None:
    parser.add_argument(
        "--swanlab",
        required=required,
        default=False,
        type=boolean_argument,
    )
    parser.add_argument("--swanlab-project", required=required, default="")
    parser.add_argument("--swanlab-run-name", required=required, default="")
    parser.add_argument("--swanlab-run-id", required=required, default="")
    parser.add_argument("--swanlab-run-receipt", required=required, default="")
    parser.add_argument("--swanlab-log-dir", required=required, default="")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "local", "offline", "disabled"),
        required=required,
        default="disabled",
    )
    parser.add_argument("--swanlab-namespace", required=required, default="")
    parser.add_argument("--swanlab-api-key-env", required=required, default="")


def settings_from_args(args: argparse.Namespace) -> TrackingRun:
    return TrackingRun(
        enabled=bool(args.swanlab),
        project=str(args.swanlab_project),
        run_name=str(args.swanlab_run_name),
        run_id=str(args.swanlab_run_id),
        receipt_path=str(args.swanlab_run_receipt),
        log_dir=str(args.swanlab_log_dir),
        mode=str(args.swanlab_mode),
        namespace=str(args.swanlab_namespace).strip("/"),
        api_key_env=str(args.swanlab_api_key_env),
    )


def read_tracking_receipt(
    path: str | Path,
) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_receipt(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _numeric(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


class SwanLabTracker:
    """One process-local handle that can resume a shared cloud run."""

    def __init__(
        self,
        *,
        module: Any | None,
        run: Any | None,
        settings: TrackingRun,
    ) -> None:
        self._module = module
        self._run = run
        self.settings = settings

    @property
    def enabled(self) -> bool:
        return self._run is not None

    def log(
        self,
        metrics: Mapping[str, Any],
        *,
        prefix: str = "",
        step: int | None = None,
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        if self._run is None:
            return
        payload: dict[str, float] = {}
        sections = [
            section.strip("/")
            for section in (self.settings.namespace, prefix)
            if section.strip("/")
        ]
        path_prefix = "/".join(sections)
        selected = (
            (
                (target, metrics.get(source))
                for source, target in aliases.items()
            )
            if aliases is not None
            else metrics.items()
        )
        for key, value in selected:
            number = _numeric(value)
            if number is not None:
                name = str(key).strip("/")
                payload[
                    f"{path_prefix}/{name}" if path_prefix else name
                ] = number
        if payload:
            self._run.log(payload, step=step)

    def finish(self) -> None:
        if self._module is not None and self._run is not None:
            self._module.finish()
            self._run = None


def initialize_tracking(
    settings: TrackingRun,
    *,
    config: Mapping[str, Any],
) -> SwanLabTracker:
    """Create or resume the run recorded by the shared receipt."""

    if not settings.enabled:
        return SwanLabTracker(module=None, run=None, settings=settings)
    receipt_path = Path(settings.receipt_path).expanduser().resolve()
    receipt = read_tracking_receipt(receipt_path)
    receipt_run_id = str(receipt["run_id"]) if receipt else ""
    run_id = (
        (settings.run_id or receipt_run_id)
        if settings.mode == "online"
        else ""
    )

    import swanlab

    run_config = {
        "tracking_metric_schema": "rl_training_v1",
        **dict(config),
    }
    run = swanlab.get_run()
    if run is not None:
        run.config.update(run_config)
    else:
        if settings.mode == "online":
            if settings.api_key_env:
                swanlab.login(api_key=os.environ[settings.api_key_env])
            else:
                # This is an explicit authentication mode: SwanLab reads the
                # credential written by `swanlab login` and raises if it is absent
                # or invalid. It never changes the configured tracking mode.
                swanlab.login()
        kwargs: dict[str, Any] = {
            "project": settings.project,
            "name": settings.run_name,
            "config": run_config,
            "log_dir": str(Path(settings.log_dir).expanduser().resolve()),
            "mode": settings.mode,
        }
        if run_id:
            kwargs.update({"id": run_id, "resume": "allow"})
        run = swanlab.init(**kwargs)
    resolved_run_id = str(run.id) if settings.mode == "online" else ""
    experiment_url = str(run.public.cloud.experiment_url) if settings.mode == "online" else ""
    _write_receipt(
        receipt_path,
        {
            "schema_version": 1,
            "project": settings.project,
            "mode": settings.mode,
            "run_name": settings.run_name,
            "run_id": resolved_run_id,
            "requested_run_id": settings.run_id,
            "experiment_url": experiment_url,
        },
    )
    print(
        json.dumps(
            {
                "event": "swanlab_run_ready",
                "project": settings.project,
                "run_id": resolved_run_id,
                "run_name": settings.run_name,
                "experiment_url": experiment_url,
                "namespace": settings.namespace,
                "receipt": str(receipt_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return SwanLabTracker(module=swanlab, run=run, settings=settings)
