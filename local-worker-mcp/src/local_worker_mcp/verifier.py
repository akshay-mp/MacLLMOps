"""Deterministic subprocess verifier with process-group reaping and tail caps."""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ERROR_SIG_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_.]*(Error|Exception)|FAILED\s+\S+.*)$", re.MULTILINE
)

MAX_PIPE_BYTES = 12_000
MAX_TAIL_LINES = 60
MAX_TAIL_CHARS = 4_000


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of running a deterministic verification command."""

    exit_code: int | None
    status: str  # passed | failed | timed_out | terminated_by_signal | setup_error
    output_tail: str
    duration_sec: float


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences."""
    return _ANSI_RE.sub("", text)


def truncate_verifier_tail(raw_text: str) -> str:
    """Strip ANSI and clamp to min(last 60 lines, 4,000 chars)."""
    clean = strip_ansi(raw_text).replace("\r\n", "\n")
    lines = clean.splitlines()
    if len(lines) > MAX_TAIL_LINES:
        lines = lines[-MAX_TAIL_LINES:]
    tail = "\n".join(lines)
    if len(tail) > MAX_TAIL_CHARS:
        tail = "... [tail truncated]\n" + tail[-MAX_TAIL_CHARS:]
    return tail


def extract_error_signature(verify_output_tail: str) -> str:
    """Extract the primary error or pytest FAILED line from verifier output."""
    if not verify_output_tail:
        return ""
    matches = _ERROR_SIG_RE.findall(verify_output_tail)
    if matches:
        # Take the last error/FAILED line as the sharpest signal
        return matches[-1][0].strip()[:200]
    for line in reversed(verify_output_tail.splitlines()):
        stripped = line.strip()
        if stripped and not stripped.startswith(("=", "-", "_")):
            return stripped[:200]
    return ""


def _drain_pipe(stream: object, buffer: bytearray) -> None:
    read_fn = getattr(stream, "read", None)
    if read_fn is None:
        return
    try:
        while True:
            chunk = read_fn(2048)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > MAX_PIPE_BYTES * 2:
                # Keep bounded tail in memory to prevent pipe deadlock or OOM
                del buffer[:-MAX_PIPE_BYTES]
    except Exception:
        pass


def run_verify_command(
    cmd: str,
    *,
    working_dir: Path,
    timeout_sec: int = 60,
) -> VerifyResult:
    """Execute verify_cmd in its own session/process group with timeout reaping."""
    start = time.monotonic()
    try:
        argv = shlex.split(cmd)
    except ValueError as exc:
        return VerifyResult(
            exit_code=None,
            status="setup_error",
            output_tail=f"Invalid verify_cmd syntax: {exc}",
            duration_sec=time.monotonic() - start,
        )
    if not argv:
        return VerifyResult(
            exit_code=None,
            status="setup_error",
            output_tail="Empty verify_cmd",
            duration_sec=time.monotonic() - start,
        )

    buf = bytearray()
    proc: subprocess.Popen[bytes] | None = None
    reader: threading.Thread | None = None
    timed_out = False

    try:
        child_env = os.environ.copy()
        # Prevent same-second .pyc mtime/size collisions across Attempt 1 -> rollback -> Attempt 2
        child_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
        proc = subprocess.Popen(
            argv,
            cwd=str(working_dir),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        reader = threading.Thread(target=_drain_pipe, args=(proc.stdout, buf), daemon=True)
        reader.start()
        try:
            returncode = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            returncode = proc.wait(timeout=5)
    except FileNotFoundError as exc:
        return VerifyResult(
            exit_code=None,
            status="setup_error",
            output_tail=f"Executable not found: {exc}",
            duration_sec=time.monotonic() - start,
        )
    except OSError as exc:
        return VerifyResult(
            exit_code=None,
            status="setup_error",
            output_tail=f"Subprocess OS error: {exc}",
            duration_sec=time.monotonic() - start,
        )
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if reader is not None:
            reader.join(timeout=2.0)
        if proc is not None and proc.stdout is not None:
            proc.stdout.close()

    tail = truncate_verifier_tail(buf.decode("utf-8", errors="replace"))
    elapsed = round(time.monotonic() - start, 3)

    if timed_out:
        return VerifyResult(
            exit_code=returncode,
            status="timed_out",
            output_tail=tail,
            duration_sec=elapsed,
        )
    if returncode == 0:
        return VerifyResult(
            exit_code=0,
            status="passed",
            output_tail=tail,
            duration_sec=elapsed,
        )
    if returncode < 0:
        return VerifyResult(
            exit_code=returncode,
            status="terminated_by_signal",
            output_tail=tail,
            duration_sec=elapsed,
        )
    return VerifyResult(
        exit_code=returncode,
        status="failed",
        output_tail=tail,
        duration_sec=elapsed,
    )
