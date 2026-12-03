"""CoGrow planner calls with the original isolated evidence protocol."""
from __future__ import annotations
import json
import os
import signal
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict


def _codex_subprocess_env(
    proxy: str = "", *, isolated_evidence_only: bool = False
) -> Dict[str, str]:
    child_env = (
        {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TERM": "dumb"}
        if isolated_evidence_only
        else os.environ.copy()
    )
    proxy = str(proxy or "").strip()
    for proxy_name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        if proxy:
            child_env[proxy_name] = proxy
        else:
            child_env.pop(proxy_name, None)
    return child_env


def _thread_id_from_events(path: Path) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("type") == "thread.started":
            return str(event["thread_id"])
    return ""


def _run_codex_once(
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
) -> str:
    output_dir = Path(output_dir)
    if isolated_evidence_only:
        if session_dir is not None:
            raise ValueError("Evidence-only planner calls cannot resume a session")
        session_dir = output_dir / "codex_session"
        # A new output directory is required for every evidence-only decision.
        (session_dir / "home").mkdir(parents=True, exist_ok=False)
    source_root = Path(repo_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = output_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "codex_stdout.log"
    stderr_path = output_dir / "codex_stderr.log"
    events_path = output_dir / "codex_events.jsonl"
    model = str(model).strip()
    reasoning_effort = str(reasoning_effort).strip()
    codex_binary = Path(shutil.which("codex")).resolve()
    code_mode_host = codex_binary.with_name("codex-code-mode-host")
    auth_path = Path.home() / ".codex" / "auth.json"
    binary_fd = os.open(codex_binary, os.O_RDONLY)
    code_mode_host_fd = os.open(code_mode_host, os.O_RDONLY)
    auth_fd = os.open(auth_path, os.O_RDONLY)
    persistent = session_dir is not None
    session_fd = -1
    result_fd = -1
    evidence_fd = -1
    run_output_dir = Path()
    session_id = ""
    session_path = Path()
    last_message_path = Path()
    if persistent:
        session_dir = Path(session_dir)
        run_output_dir = session_dir.parent.resolve()
        session_home = session_dir / "home"
        session_home.mkdir(parents=True, exist_ok=True)
        session_path = session_dir / "session.json"
        if not isolated_evidence_only and session_path.is_file():
            session_id = str(
                json.loads(session_path.read_text(encoding="utf-8"))[
                    "thread_id"
                ]
            )
        elif not isolated_evidence_only and events_path.is_file():
            session_id = _thread_id_from_events(events_path)
            if session_id:
                session_path.write_text(
                    json.dumps({"thread_id": session_id}, indent=2) + "\n",
                    encoding="utf-8",
                )
        result_dir = output_dir / "codex_result"
        result_dir.mkdir(parents=True, exist_ok=True)
        last_message_path = result_dir / "last_message.txt"
        if last_message_path.is_file():
            last_message_path.unlink()
        session_fd = os.open(session_home, os.O_RDONLY | os.O_DIRECTORY)
        result_fd = os.open(result_dir, os.O_RDONLY | os.O_DIRECTORY)
    isolated_workspace = "/tmp/codex-workspace"
    isolated_home = "/tmp/codex-home"
    if isolated_evidence_only:
        evidence_fd = os.open(evidence_dir, os.O_RDONLY | os.O_DIRECTORY)
        # Start from an empty root: no research directories or original HOME.
        # A private PID namespace also removes host /proc/<pid>/root access.
        root_mounts = ["--unshare-pid", "--die-with-parent"]
        for system_path in (
            "/usr", "/bin", "/lib", "/lib64", "/etc/ssl",
            "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf",
        ):
            root_mounts.extend(["--ro-bind", system_path, system_path])
        root_mounts.extend(["--proc", "/proc", "--dev", "/dev"])
        evidence_mount = ["--ro-bind-fd", str(evidence_fd)]
    else:
        root_mounts = [
            "--ro-bind", "/", "/", "--proc", "/proc",
            "--dev-bind", "/dev", "/dev",
        ]
        evidence_mount = ["--ro-bind", str(evidence_dir)]
    command = [
        "bwrap",
        *root_mounts,
        "--tmpfs",
        "/tmp",
        "--dir",
        isolated_workspace,
        *evidence_mount,
        f"{isolated_workspace}/evidence",
        "--dir",
        isolated_home,
        "--dir",
        f"{isolated_home}/.codex",
        *(
            [
                "--bind-fd",
                str(session_fd),
                f"{isolated_home}/.codex",
                "--dir",
                f"{isolated_workspace}/codex_output",
                "--bind-fd",
                str(result_fd),
                f"{isolated_workspace}/codex_output",
            ]
            if persistent
            else []
        ),
        "--ro-bind-fd",
        str(binary_fd),
        f"{isolated_home}/codex",
        "--ro-bind-fd",
        str(code_mode_host_fd),
        f"{isolated_home}/codex-code-mode-host",
        "--ro-bind-fd",
        str(auth_fd),
        f"{isolated_home}/.codex/auth.json",
        *(
            [] if isolated_evidence_only else [
                "--setenv",
                "COGROW_SOURCE_ROOT",
                str(source_root),
                "--setenv",
                "COGROW_RUN_OUTPUT",
                str(run_output_dir),
            ]
            if persistent
            else [
                "--tmpfs",
                str(source_root),
                "--tmpfs",
                str(output_dir.parent.parent.resolve()),
            ]
        ),
        "--setenv",
        "HOME",
        isolated_home,
        "--setenv",
        "CODEX_HOME",
        f"{isolated_home}/.codex",
        "--chdir",
        isolated_workspace,
        f"{isolated_home}/codex",
        "exec",
        *( ["resume"] if session_id else [] ),
        *(["--image", f"{isolated_workspace}/evidence/initial_scene.png"]
          if isolated_evidence_only and (evidence_dir / "initial_scene.png").is_file() else []),
        "--model",
        model,
        "--config",
        f"model_reasoning_effort={json.dumps(reasoning_effort)}",
        # Fresh decision homes must not re-download account plugins on every call.
        # These decisions use local evidence, not connected apps or plugin tools.
        "--config",
        "features.plugins=false",
        "--config",
        "features.remote_plugin=false",
        "--config",
        "features.apps=false",
        *(["--config", 'web_search="disabled"'] if isolated_evidence_only else []),
        *(
            [
                "--sandbox",
                "danger-full-access",
                "--cd",
                isolated_workspace,
            ]
            if not session_id
            else [
                "--dangerously-bypass-approvals-and-sandbox",
            ]
        ),
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        *(
            [
                "--json",
                "--output-last-message",
                f"{isolated_workspace}/codex_output/last_message.txt",
                *([session_id] if session_id else []),
            ]
            if persistent
            else ["--ephemeral"]
        ),
        "-",
    ]
    child_env = _codex_subprocess_env(
        proxy, isolated_evidence_only=isolated_evidence_only
    )
    started = time.monotonic()
    print(
        f"[self-evolution] codex_start output_dir={output_dir} "
        f"model={model} reasoning_effort={reasoning_effort} "
        f"session={session_id or ('new' if persistent else 'ephemeral')}",
        flush=True,
    )
    try:
        process_stdout_path = events_path if persistent else stdout_path
        with process_stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
                text=True,
                start_new_session=True,
                env=child_env,
                pass_fds=tuple(
                    fd
                    for fd in (
                        binary_fd,
                        code_mode_host_fd,
                        auth_fd,
                        session_fd,
                        result_fd,
                        evidence_fd,
                    )
                    if fd >= 0
                ),
            )
            try:
                process.communicate(input=prompt, timeout=int(timeout_seconds))
            except subprocess.TimeoutExpired:
                # bwrap can exit while its Codex child survives as an orphan.
                # The new session lets us terminate the whole invocation.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.communicate()
                raise
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        os.close(binary_fd)
        os.close(code_mode_host_fd)
        os.close(auth_fd)
        if session_fd >= 0:
            os.close(session_fd)
        if result_fd >= 0:
            os.close(result_fd)
        if evidence_fd >= 0:
            os.close(evidence_fd)
        if persistent and not session_id:
            session_id = _thread_id_from_events(events_path)
            if session_id:
                session_path.write_text(
                    json.dumps({"thread_id": session_id}, indent=2) + "\n",
                    encoding="utf-8",
                )
    if persistent:
        if not session_id:
            raise ValueError("Codex did not report a persistent thread ID")
        stdout_path.write_text(
            last_message_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    elapsed = int(time.monotonic() - started)
    print(f"[self-evolution] codex_finished elapsed_seconds={elapsed}", flush=True)
    return stdout_path.read_text(encoding="utf-8")


def _archive_local_call(local_dir: Path, output_dir: Path) -> None:
    """Archive public call artifacts, never the CLI authentication/cache files."""
    for name in (
        "codex_stdout.log", "codex_stderr.log", "codex_events.jsonl",
        "codex_result/last_message.txt", "codex_session/session.json",
    ):
        source = local_dir / name
        target = output_dir / name
        if not source.exists():
            if target.is_symlink():
                target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".local-archive")
        shutil.copy2(source, temporary, follow_symlinks=False)
        temporary.replace(target)
    sessions = local_dir / "codex_session/home/sessions"
    if sessions.is_dir():
        shutil.copytree(sessions, output_dir / "codex_session/home/sessions",
                        symlinks=True, dirs_exist_ok=True)


def _run_local_evidence_call(prompt: str, **kwargs: Any) -> str:
    """Keep frequent CLI writes off shared storage without changing its sandbox.

    Live log links preserve the existing completed-response recovery path if
    the learner dies. A failed archive retains the local directory and links;
    a successful archive replaces the links with ordinary durable files.
    """
    if kwargs.get("session_dir") is not None:
        raise ValueError("Evidence-only planner calls cannot resume a session")
    output_dir = Path(kwargs["output_dir"]).resolve()
    # Reserve the original call directory before doing anything local. Reusing
    # a decision directory must still fail, including after an interrupted call.
    (output_dir / "codex_session/home").mkdir(parents=True, exist_ok=False)
    local_dir = Path(tempfile.mkdtemp(prefix="cogrow-codex-", dir="/tmp"))
    metadata_path = output_dir / "local_io.json"
    metadata = dict(format_version=1, local_directory=str(local_dir),
                    caller_pid=os.getpid(), status="running")
    try:
        evidence = output_dir / "evidence"
        if evidence.exists():
            # Following an evidence symlink here could expose a host file that
            # the original empty-root sandbox could not read.
            shutil.copytree(evidence, local_dir / "evidence", symlinks=True)
        else:
            (local_dir / "evidence").mkdir()
        for name in ("codex_stdout.log", "codex_stderr.log", "codex_events.jsonl"):
            (local_dir / name).touch()
            (output_dir / name).symlink_to(local_dir / name)
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        local_kwargs = dict(kwargs, output_dir=local_dir)
        return _run_codex_once(prompt, **local_kwargs)
    finally:
        # This also runs on timeout or malformed model output. Never delete the
        # only copy of a completed reply when shared storage is unavailable.
        try:
            _archive_local_call(local_dir, output_dir)
            metadata["status"] = "archived"
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        except BaseException:
            print(f"[self-evolution] local_call_retained directory={local_dir}",
                  flush=True)
            raise
        else:
            shutil.rmtree(local_dir)


def _decode_json_reply(response: str, *, allow_extra_closing_brace: bool = False):
    """Decode one reply; optionally accept exactly one redundant final brace.

    Never repair missing content, select among multiple objects, or discard prose.
    Callers must still validate the decoded decision against their own contract.
    """
    text = response.strip()
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        if not allow_extra_closing_brace:
            raise
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f'Duplicate JSON key in malformed reply: {key}')
                result[key] = value
            return result
        value, end = json.JSONDecoder(object_pairs_hook=unique_object).raw_decode(text)
        suffix = text[end:].strip()
        if not isinstance(value, dict) or suffix != '}':
            raise ValueError('Reply is not one complete object plus one redundant closing brace')
        return value, dict(normalization='remove_one_redundant_trailing_closing_brace',
                           decoded_characters=end, response_characters=len(text), suffix=suffix)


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
    """Run a planner decision using files supplied in output_dir/evidence.

    Evidence-only calls require a new output_dir and no session_dir. They keep
    their events and result, but start with a fresh thread and expose only this
    evidence (at /tmp/codex-workspace/evidence) plus basic system tools. Their
    writable files use local /tmp during execution, then are archived here.
    """
    dispatch = os.environ.get('COGROW_PLANNER_DISPATCH_DIR')
    if dispatch and isolated_evidence_only:
        from cogrow.robotics.planner_dispatch import submit
        return submit(Path(dispatch),prompt,repo_root=str(repo_root),output_dir=str(output_dir),
            model=model,reasoning_effort=reasoning_effort,proxy=proxy,
            timeout_seconds=timeout_seconds,session_dir=None,isolated_evidence_only=True,
            allow_extra_closing_brace=allow_extra_closing_brace)
    run = _run_local_evidence_call if isolated_evidence_only else _run_codex_once
    response = run(
        prompt,
        repo_root=repo_root,
        output_dir=output_dir,
        model=model,
        reasoning_effort=reasoning_effort,
        proxy=proxy,
        timeout_seconds=timeout_seconds,
        session_dir=session_dir,
        isolated_evidence_only=isolated_evidence_only,
    )
    decision, normalization = _decode_json_reply(response, allow_extra_closing_brace=allow_extra_closing_brace)
    if normalization is not None:
        (Path(output_dir)/'decision_parse.json').write_text(json.dumps(normalization, indent=2)+'\n')
    return decision
