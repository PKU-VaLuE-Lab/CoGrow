"""RoboCasa planner calls with optional dispatch and scene images."""
import os
from pathlib import Path
from typing import Any, Dict

from cogrow_core.planning.client import run_codex_json as run_local


def run_codex_json(
    prompt: str,
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    model: str,
    reasoning_effort: str,
    proxy: str,
    timeout_seconds: int,
    session_dir: str | Path | None = None,
    isolated_evidence_only: bool = False,
    allow_extra_closing_brace: bool = False,
) -> Dict[str, Any]:
    settings = dict(
        repo_root=repo_root, output_dir=output_dir, model=model,
        reasoning_effort=reasoning_effort, proxy=proxy, timeout_seconds=timeout_seconds,
        session_dir=session_dir, isolated_evidence_only=isolated_evidence_only,
        allow_extra_closing_brace=allow_extra_closing_brace,
    )
    dispatch = os.environ.get("COGROW_PLANNER_DISPATCH_DIR")
    if dispatch and isolated_evidence_only:
        from cogrow.robotics.planner_dispatch import submit

        settings.update(repo_root=str(repo_root), output_dir=str(output_dir), session_dir=None)
        return submit(Path(dispatch), prompt, **settings)
    return run_local(prompt, attach_initial_scene=True, **settings)
