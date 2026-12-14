"""Process command value object shared by pluggable execution components."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Union


@dataclass(frozen=True)
class CommandPlan:
    argv: tuple[str, ...]
    cwd: str

    def to_dict(self) -> Dict[str, Any]:
        return {"argv": list(self.argv), "cwd": self.cwd, "shell": shlex.join(self.argv)}


CommandRunner = Callable[[CommandPlan, Union[str, Path]], int]


def run_command(plan: CommandPlan, log_dir: str | Path) -> int:
    """Execute a plan while streaming and recording merged process output."""

    Path(log_dir).mkdir(parents=True, exist_ok=True)
    stdout_path = Path(log_dir) / "stdout.log"
    stderr_path = Path(log_dir) / "stderr.log"
    stderr_path.write_text(
        "stderr is merged into stdout.log for live streaming\n",
        encoding="utf-8",
    )
    with stdout_path.open("w", encoding="utf-8") as stdout:
        process = subprocess.Popen(
            plan.argv,
            cwd=plan.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            stdout.write(line)
            stdout.flush()
        returncode = int(process.wait())
        subprocess.CompletedProcess(plan.argv, returncode).check_returncode()
        return returncode
