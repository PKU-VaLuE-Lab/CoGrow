"""Keep the recent-baseline job within 16 environments and reap its children."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time


REPO = Path(__file__).resolve().parents[1]


def user_minecraft_pids():
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.getuid() or (path / 'comm').read_text().strip() != 'java':
                continue
            command = (path / 'cmdline').read_bytes()
            if b'mcprec' in command or b'net.minecraft' in command:
                result.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def reap_orphans(owned):
    children = Path(f'/proc/self/task/{os.getpid()}/children').read_text().split()
    for child in map(int, children):
        if child not in owned:
            try:
                os.waitpid(child, os.WNOHANG)
            except ChildProcessError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=16)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compile-only', action='store_true')
    args, extra = parser.parse_known_args()
    relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                    if ':name=systemd:' in line)
    assert relative.endswith('/beat-minecraft-october.service'), relative
    group = Path('/sys/fs/cgroup/systemd') / relative.lstrip('/')
    # Linux PR_SET_CHILD_SUBREAPER: detached grandchildren are adopted here.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    owned = {}
    code = 1
    try:
        if not args.compile_only:
            existing = user_minecraft_pids()
            if len(existing) + args.workers > 16:
                raise RuntimeError(f'{len(existing)} existing Minecraft environments + {args.workers} workers exceeds 16')
            if not Path('/tmp/.X11-unix/X99').exists():
                xvfb = subprocess.Popen(['Xvfb', ':99', '-screen', '0', '1280x720x24', '-nolisten', 'tcp'])
                owned[xvfb.pid] = xvfb
                deadline = time.monotonic() + 10
                while not Path('/tmp/.X11-unix/X99').exists():
                    if xvfb.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError('Xvfb did not become ready')
                    time.sleep(.1)
        command = ['bash', str(REPO / 'Minecraft/run_recent_baselines.sh'),
                   '--workers', str(args.workers), '--output', str(args.output),
                   *(['--compile-only'] if args.compile_only else []), *extra]
        child = subprocess.Popen(command, cwd=REPO)
        owned[child.pid] = child
        with (args.output / 'resources.jsonl').open('a', buffering=1) as log:
            while child.poll() is None and not stopping:
                minecraft = user_minecraft_pids()
                log.write(json.dumps({'time': time.time(), 'supervisor_pid': os.getpid(),
                                      'evaluation_pid': child.pid, 'minecraft_instances': len(minecraft)}) + '\n')
                if len(minecraft) > 16:
                    raise RuntimeError('Live Minecraft environment count exceeds 16')
                reap_orphans(owned)
                time.sleep(2)
        code = child.wait() if not stopping else 143
    finally:
        # Restrict termination to this unit; other users' and other jobs'
        # processes are never selected by name or by a global process group.
        for sig, duration in ((signal.SIGTERM, 5), (signal.SIGKILL, 10)):
            pids = [int(pid) for pid in (group / 'cgroup.procs').read_text().split()
                    if int(pid) != os.getpid()]
            for pid in pids:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                for proc in owned.values():
                    proc.poll()
                reap_orphans(owned)
                if not Path(f'/proc/self/task/{os.getpid()}/children').read_text().strip():
                    break
                time.sleep(.1)
        for proc in owned.values():
            proc.wait(timeout=1)
        reap_orphans(owned)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
