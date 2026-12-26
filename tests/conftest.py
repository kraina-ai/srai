"""Global pytest configuration."""

import faulthandler
import os
import subprocess
import sys

import pytest


def _report_resource_tracker_pipe_holders() -> None:
    # Python 3.12.10+ waits at exit until the multiprocessing resource tracker gets EOF on its
    # pipe; list the processes that still hold that pipe open.
    from multiprocessing import resource_tracker

    tracker = resource_tracker._resource_tracker
    pid = getattr(tracker, "_pid", None)
    print(f"\n[rt-diag] tracker pid={pid} fd={getattr(tracker, '_fd', None)}", flush=True)
    if pid is None:
        return

    def lsof(*args: str) -> list[str]:
        return subprocess.run(
            ["lsof", "-nP", *args], capture_output=True, text=True, check=False, timeout=30
        ).stdout.splitlines()

    def pipe_ids(line: str) -> set[str]:
        return {t.lstrip("->") for t in line.split() if t.lstrip("->").startswith("0x")}

    tracker_lines = lsof("-p", str(pid))
    pipes = set().union(*(pipe_ids(line) for line in tracker_lines if " PIPE " in line))
    holders = sorted(
        {line.split()[1] for line in lsof() if " PIPE " in line and pipes & pipe_ids(line)}
    )
    print(f"[rt-diag] pipe holders: {holders}", flush=True)
    if holders:
        ps = subprocess.run(
            ["ps", "-o", "pid,ppid,lstart,command", "-p", ",".join(holders)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        print(ps.stdout, flush=True)


def pytest_unconfigure(config: pytest.Config) -> None:
    """In CI, dump all thread stacks and exit if the interpreter hangs after the tests finish."""
    # ponytail: diagnostic for the macOS CI job that hangs at exit, remove once the cause is fixed
    if not os.environ.get("CI"):
        return
    faulthandler.dump_traceback_later(120, exit=True)
    if sys.platform == "darwin":
        try:
            _report_resource_tracker_pipe_holders()
        except (OSError, subprocess.SubprocessError) as error:
            print(f"\n[rt-diag] pipe holder report skipped: {error}", flush=True)
