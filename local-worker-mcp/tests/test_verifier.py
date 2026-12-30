"""Tests for subprocess verifier: process-group reaping, pipe drain, and tail truncation."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from local_worker_mcp.verifier import (
    MAX_TAIL_CHARS,
    MAX_TAIL_LINES,
    extract_error_signature,
    run_verify_command,
    truncate_verifier_tail,
)


def test_verifier_timeout_reaps_grandchild_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "spawn_child.py"
    script.write_text(
        "import os, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    res = run_verify_command(
        f"{sys.executable} {script}",
        working_dir=tmp_path,
        timeout_sec=1,
    )
    assert res.status == "timed_out"
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())

    # Give kernel a brief moment to complete SIGKILL reap
    time.sleep(0.1)
    alive = True
    try:
        os.kill(child_pid, 0)
    except OSError:
        alive = False
    assert not alive, f"Grandchild pid {child_pid} survived timeout reap!"


def test_verifier_drains_large_output_without_deadlock_and_caps_tail(tmp_path: Path) -> None:
    script = tmp_path / "noisy.py"
    script.write_text(
        "import sys\n"
        "for i in range(400):\n"
        "    print(f'\\x1b[31mline_{i}: ' + 'x' * 80 + '\\x1b[0m')\n"
        "print('AssertionError: expected 42 got 0')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    res = run_verify_command(f"{sys.executable} {script}", working_dir=tmp_path, timeout_sec=10)
    assert res.status == "failed"
    assert res.exit_code == 1
    assert "\x1b[" not in res.output_tail
    assert len(res.output_tail.splitlines()) <= MAX_TAIL_LINES + 1
    assert len(res.output_tail) <= MAX_TAIL_CHARS + 32
    assert extract_error_signature(res.output_tail) == "AssertionError: expected 42 got 0"


def test_truncate_verifier_tail_caps_single_minified_line() -> None:
    huge = "A" * 10_000
    tail = truncate_verifier_tail(huge)
    assert len(tail) <= MAX_TAIL_CHARS + 32
    assert tail.startswith("... [tail truncated]\n")
