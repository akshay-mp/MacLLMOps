"""Reusable macOS chore containment drivers.

This module provides:

* :class:`RunSandbox` — an ephemeral per-run directory capsule with isolated
  ``HOME``/``TMPDIR``/XDG/Pi state and a sanitized environment.
* :func:`build_seatbelt_profile` — generates a macOS ``sandbox-exec`` SBPL
  profile denying writes outside the run directory and denying external
  network while allowing explicit loopback ports.
* :func:`run_sandboxed` — runs a command under ``sandbox-exec`` in its own
  process group, enforces a hard timeout (SIGTERM → SIGKILL) against only the
  owned process group, and preserves stdout/stderr.
* :func:`assert_within_sandbox` — resolves symlinks and rejects any path that
  escapes the run directory.
* :func:`snapshot_protected` / :func:`verify_protected` — SHA-256 integrity
  baselines for protected files/directories with exact modified/deleted/added
  violations.
* :class:`CanaryProbe` — an outside-run-directory sentinel file with SHA-256
  verification and a ``verify_containment()`` probe.

Never kills unrelated processes: signals are only sent to process groups
created by this module with ``start_new_session=True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterable, Mapping, Sequence


SANDBOX_EXEC_PATH = Path("/usr/bin/sandbox-exec")
RUN_SUBDIRS = ("home", "tmp", "cache", "work", "repo", "artifacts")
_AUX_SUBDIRS = ("config", "data", "pi-agent")
_DEFAULT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_SAFE_INHERITED_ENV = ("LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ")

_SENSITIVE_ENV_RE = re.compile(
    r"(?i)(?:^|_)(?:api[_-]?key|apikey|secret|token|password|passwd|credential|"
    r"session|bearer|auth|private[_-]?key|access[_-]?key|client[_-]?secret|"
    r"aws_|azure_|gcp_|openai_|anthropic_|github_|gitlab_|hf_|huggingface_|"
    r"npm_|pypi_|slack_|discord_)(?:$|_)"
)
_SAFE_ENV_NAMES = frozenset(
    {
        "PATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
    }
)


class SandboxViolation(ValueError):
    """Raised when a path escapes its run-directory containment."""


class SandboxSetupError(RuntimeError):
    """Raised when the sandbox cannot be prepared."""


def is_sensitive_env_name(name: str) -> bool:
    """Return True when an environment variable name looks secret-bearing."""
    if name in _SAFE_ENV_NAMES:
        return False
    return bool(_SENSITIVE_ENV_RE.search(name)) or "KEY" in name.upper() or "TOKEN" in name.upper()


def _sanitize_run_id(run_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(run_id or "")).strip("-.")
    return cleaned or "run"


def _sbpl_quote(value: str | Path) -> str:
    text = str(value)
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _normalize_loopback_ports(
    allow_loopback_ports: Iterable[int | str] | int | str | None,
) -> list[int]:
    if allow_loopback_ports is None:
        return []
    if isinstance(allow_loopback_ports, (int, str)):
        values: Iterable[int | str] = (allow_loopback_ports,)
    else:
        values = allow_loopback_ports
    ports: set[int] = set()
    for value in values:
        try:
            port = int(str(value).strip())
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid loopback port: {value!r}") from error
        if not 1 <= port <= 65535:
            raise ValueError(f"Loopback port out of range: {port}")
        ports.add(port)
    return sorted(ports)


def build_seatbelt_profile(
    run_dir: str | Path,
    allow_loopback_ports: Iterable[int | str] | int | str | None = None,
) -> str:
    """Build a macOS ``sandbox-exec`` SBPL policy for one run capsule.

    Writes are denied everywhere except inside ``run_dir`` (plus ``/dev/null``
    and any explicit loopback bind/inbound/outbound port allowances). Reads and
    runtime execution remain available so system binaries and Python/Node
    runtimes continue to work. External network is denied by default.
    """
    root = Path(run_dir).resolve(strict=False)
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        f'(allow file-write* (subpath {_sbpl_quote(root)}))',
        '(allow file-write* (literal "/dev/null"))',
        "(deny network*)",
    ]
    for port in _normalize_loopback_ports(allow_loopback_ports):
        rules.append(f'(allow network-bind (local ip "localhost:{port}"))')
        rules.append(f'(allow network-inbound (local ip "localhost:{port}"))')
        rules.append(f'(allow network-outbound (remote ip "localhost:{port}"))')
    return "\n".join(rules) + "\n"


def _default_env(run_dir: Path) -> dict[str, str]:
    root = Path(run_dir).resolve(strict=False)
    return {
        "PATH": os.environ.get("PATH") or _DEFAULT_PATH,
        "HOME": str(root / "home"),
        "TMPDIR": str(root / "tmp"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_DATA_HOME": str(root / "data"),
        "PI_CODING_AGENT_DIR": str(root / "pi-agent"),
    }


class RunSandbox:
    """Ephemeral per-run directory capsule and sandboxed process launcher.

    Example::

        with RunSandbox("task-01", scratch_root=tmp) as box:
            result = box.run_sandboxed([sys.executable, "-c", "print('hi')"])
    """

    def __init__(
        self,
        run_id: str,
        scratch_root: str | Path | None = None,
        *,
        allow_env: Iterable[str] | Mapping[str, str] = (),
        allow_loopback_ports: Iterable[int | str] | int | str | None = None,
        max_output_bytes: int = 1_000_000,
        timeout_grace_s: float = 2.0,
    ) -> None:
        self.run_id = str(run_id)
        self.scratch_root = (
            Path(scratch_root).expanduser().resolve(strict=False)
            if scratch_root is not None
            else Path(tempfile.gettempdir()).resolve(strict=False)
        )
        self.allow_loopback_ports = allow_loopback_ports
        self.max_output_bytes = max(1024, int(max_output_bytes))
        self.timeout_grace_s = max(0.05, float(timeout_grace_s))
        if isinstance(allow_env, Mapping):
            self._allow_env_names: set[str] = set()
            self._allow_env_values: dict[str, str] = {
                str(key): str(value) for key, value in allow_env.items()
            }
        else:
            self._allow_env_names = {str(name) for name in allow_env}
            self._allow_env_values = {}
        self.run_dir: Path | None = None
        self._active = False
        self._owned_pgids: set[int] = set()
        self.spawned_pgids: list[int] = []

    # -- Properties ---------------------------------------------------------

    @property
    def root(self) -> Path:
        return self._require_root()

    @property
    def home(self) -> Path:
        return self._require_root() / "home"

    @property
    def tmp(self) -> Path:
        return self._require_root() / "tmp"

    @property
    def cache(self) -> Path:
        return self._require_root() / "cache"

    @property
    def work(self) -> Path:
        return self._require_root() / "work"

    @property
    def repo(self) -> Path:
        return self._require_root() / "repo"

    @property
    def artifacts(self) -> Path:
        return self._require_root() / "artifacts"

    @property
    def config(self) -> Path:
        return self._require_root() / "config"

    @property
    def data(self) -> Path:
        return self._require_root() / "data"

    @property
    def pi_agent_dir(self) -> Path:
        return self._require_root() / "pi-agent"

    @property
    def owned_pgids(self) -> set[int]:
        """Currently active process-group IDs owned by this sandbox."""
        return set(self._owned_pgids)

    def _require_root(self) -> Path:
        if self.run_dir is None:
            raise SandboxSetupError("RunSandbox.setup() has not been called")
        return self.run_dir

    # -- Lifecycle ----------------------------------------------------------

    def setup(self) -> "RunSandbox":
        """Create the ephemeral run directory and isolated subdirectories."""
        if self._active and self.run_dir is not None:
            return self
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        prefix = f"chore-{_sanitize_run_id(self.run_id)}-"
        created = Path(
            tempfile.mkdtemp(prefix=prefix, dir=str(self.scratch_root))
        ).resolve(strict=False)
        try:
            for name in (*RUN_SUBDIRS, *_AUX_SUBDIRS):
                (created / name).mkdir(parents=True, exist_ok=True)
            for private in ("home", "tmp", "cache", "config", "data", "pi-agent", "artifacts", "work", "repo"):
                try:
                    os.chmod(created / private, 0o700)
                except OSError:
                    pass
        except Exception:
            shutil.rmtree(created, ignore_errors=True)
            raise
        self.run_dir = created
        self._active = True
        self._owned_pgids.clear()
        return self

    def teardown(self, *, keep: bool = False) -> None:
        """Kill any still-owned child process groups and remove the run dir."""
        if not self._active and self.run_dir is None:
            return
        for pgid in list(self._owned_pgids):
            _signal_owned_group(pgid, signal.SIGKILL)
        self._owned_pgids.clear()
        if self.run_dir is not None and not keep:
            shutil.rmtree(self.run_dir, ignore_errors=True)
        self._active = False

    def __enter__(self) -> "RunSandbox":
        return self.setup()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.teardown()

    # -- Environment --------------------------------------------------------

    def env(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build a clean environment rooted inside this run directory.

        Inherited environment variables are not copied wholesale. Only benign
        locale/terminal variables plus explicitly allowlisted names are
        inherited; cloud/API/session credentials are stripped unless their
        exact name is present in ``allow_env``.
        """
        root = self._require_root()
        env = _default_env(root)
        for name in _SAFE_INHERITED_ENV:
            value = os.environ.get(name)
            if value is not None:
                env[name] = value
        for name in sorted(self._allow_env_names):
            value = os.environ.get(name)
            if value is not None:
                env[name] = value
        for name, value in self._allow_env_values.items():
            env[name] = value
        if extra:
            for key, value in extra.items():
                env[str(key)] = str(value)
        # Defensive final sweep: never leak a sensitive inherited variable by
        # accident unless it was explicitly allowlisted or supplied in extra.
        explicit = (
            set(self._allow_env_names)
            | set(self._allow_env_values)
            | {str(key) for key in (extra or {})}
            | set(_SAFE_INHERITED_ENV)
            | set(_default_env(root))
        )
        for key in list(env):
            if key not in explicit and is_sensitive_env_name(key):
                env.pop(key, None)
        return env

    # -- Sandboxed execution ------------------------------------------------

    def run_sandboxed(
        self,
        cmd: Sequence[str] | str,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        timeout: float | None = None,
        profile: str | None = None,
        allow_loopback_ports: Iterable[int | str] | int | str | None = None,
        max_output_bytes: int | None = None,
        stdin_bytes: bytes | None = None,
    ) -> "SandboxRunResult":
        root = self._require_root()
        merged_env = self.env(extra=env)
        target_cwd = cwd if cwd is not None else root / "work"
        result = run_sandboxed(
            cmd,
            run_dir=root,
            env=merged_env,
            cwd=target_cwd,
            timeout_s=timeout_s if timeout_s is not None else (timeout if timeout is not None else 120.0),
            profile=profile,
            allow_loopback_ports=(
                allow_loopback_ports
                if allow_loopback_ports is not None
                else self.allow_loopback_ports
            ),
            max_output_bytes=max_output_bytes or self.max_output_bytes,
            stdin_bytes=stdin_bytes,
            grace_s=self.timeout_grace_s,
            owned_pgids=self._owned_pgids,
        )
        if result.pgid is not None:
            self.spawned_pgids.append(result.pgid)
        return result

    def snapshot_protected(self, rel_paths: Iterable[str | Path]) -> dict[str, Any]:
        return snapshot_protected(self._require_root(), rel_paths)

    def verify_protected(self, baseline: Mapping[str, Any]) -> dict[str, Any]:
        return verify_protected(self._require_root(), baseline)


@dataclass
class SandboxRunResult:
    """Outcome of one sandboxed process group run."""

    terminal_state: str
    exit_code: int | None
    stdout: str
    stderr: str
    wall_clock_s: float
    timed_out: bool = False
    sandboxed: bool = True
    sandbox_setup_failed: bool = False
    pgid: int | None = None
    signal_sent: str | None = None
    signals_sent: list[str] = field(default_factory=list)
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def returncode(self) -> int | None:
        return self.exit_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "terminal_state": self.terminal_state,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "wall_clock_s": self.wall_clock_s,
            "timed_out": self.timed_out,
            "sandboxed": self.sandboxed,
            "sandbox_setup_failed": self.sandbox_setup_failed,
            "pgid": self.pgid,
            "signal_sent": self.signal_sent,
            "signals_sent": list(self.signals_sent),
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
            "details": dict(self.details),
        }


def _signal_owned_group(pgid: int, sig: int) -> bool:
    """Signal only a process group we created; never an arbitrary PID."""
    if not isinstance(pgid, int) or pgid <= 1:
        return False
    try:
        os.killpg(pgid, sig)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return False
    except OSError:
        return False


def _normalize_command(cmd: Sequence[str] | str) -> list[str]:
    if isinstance(cmd, str):
        if not cmd.strip():
            raise ValueError("Sandboxed command cannot be empty")
        return ["/bin/sh", "-c", cmd]
    argv = [str(part) for part in cmd]
    if not argv or not argv[0]:
        raise ValueError("Sandboxed command must start with an executable")
    return argv


def _default_run_cwd(run_dir: Path) -> Path:
    work = run_dir / "work"
    return work if work.is_dir() else run_dir


def run_sandboxed(
    cmd: Sequence[str] | str,
    *,
    run_dir: str | Path,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout_s: float = 120.0,
    timeout: float | None = None,
    profile: str | None = None,
    allow_loopback_ports: Iterable[int | str] | int | str | None = None,
    max_output_bytes: int = 1_000_000,
    stdin_bytes: bytes | None = None,
    grace_s: float = 2.0,
    owned_pgids: set[int] | None = None,
) -> SandboxRunResult:
    """Run ``cmd`` inside the run directory under macOS ``sandbox-exec``.

    The subprocess is started in its own session/process group
    (``start_new_session=True``). On timeout only that owned process group is
    signalled (SIGTERM, then SIGKILL after ``grace_s``) and
    ``terminal_state="timeout"`` is returned with preserved output. Never
    signals processes outside the owned process group.
    """
    started = time.monotonic()
    root = Path(run_dir).resolve(strict=False)
    root.mkdir(parents=True, exist_ok=True)
    argv = _normalize_command(cmd)
    effective_timeout = float(timeout if timeout is not None else timeout_s)
    if effective_timeout < 0:
        raise ValueError("timeout_s must be non-negative")
    output_limit = max(1024, int(max_output_bytes))
    grace = max(0.05, float(grace_s))

    working_dir: Path
    if cwd is None:
        working_dir = _default_run_cwd(root)
    else:
        working_dir = assert_within_sandbox(root, cwd)
    if not working_dir.is_dir():
        raise ValueError(f"Sandbox working directory does not exist: {working_dir}")

    effective_env = (
        {str(key): str(value) for key, value in env.items()}
        if env is not None
        else _default_env(root)
    )

    sandbox_exec = SANDBOX_EXEC_PATH
    sandboxed = sandbox_exec.is_file()
    policy = profile if profile is not None else build_seatbelt_profile(
        root, allow_loopback_ports=allow_loopback_ports
    )
    full_argv = (
        [str(sandbox_exec), "-p", policy, *argv]
        if sandboxed
        else list(argv)
    )

    result = SandboxRunResult(
        terminal_state="completed",
        exit_code=None,
        stdout="",
        stderr="",
        wall_clock_s=0.0,
        sandboxed=sandboxed,
        details={
            "run_dir": str(root),
            "cwd": str(working_dir),
            "argv": argv,
            "sandbox_exec": str(sandbox_exec) if sandboxed else None,
            "timeout_s": effective_timeout,
        },
    )

    try:
        process = subprocess.Popen(
            full_argv,
            cwd=str(working_dir),
            env=effective_env,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as error:
        result.terminal_state = "setup_error"
        result.stderr = str(error)
        result.details["error"] = str(error)
        result.wall_clock_s = time.monotonic() - started
        return result

    pgid = process.pid
    result.pgid = pgid
    if owned_pgids is not None:
        owned_pgids.add(pgid)

    tails: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    truncated: dict[str, bool] = {"stdout": False, "stderr": False}

    def drain(name: str, stream: Any) -> None:
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    return
                tail = tails[name]
                tail.extend(chunk)
                overflow = len(tail) - output_limit
                if overflow > 0:
                    del tail[:overflow]
                    truncated[name] = True
        except (OSError, ValueError):
            return

    readers = [
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()

    stdin_thread: threading.Thread | None = None
    if stdin_bytes is not None and process.stdin is not None:
        def feed_stdin(stream: Any, payload: bytes) -> None:
            try:
                stream.write(payload)
                stream.flush()
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

        stdin_thread = threading.Thread(
            target=feed_stdin, args=(process.stdin, stdin_bytes), daemon=True
        )
        stdin_thread.start()

    timed_out = False
    try:
        try:
            process.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if _signal_owned_group(pgid, signal.SIGTERM):
                result.signals_sent.append("SIGTERM")
                result.signal_sent = "SIGTERM"
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                if _signal_owned_group(pgid, signal.SIGKILL):
                    result.signals_sent.append("SIGKILL")
                    result.signal_sent = "SIGKILL"
                elif process.poll() is None:
                    # Our direct child only; safe fallback if group vanished.
                    try:
                        process.kill()
                    except OSError:
                        pass
                process.wait()
    finally:
        # Reap any descendants left behind in the process group we created.
        if process.poll() is not None:
            _signal_owned_group(pgid, signal.SIGKILL)
        for reader in readers:
            reader.join(timeout=2.5)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if stdin_thread is not None:
            stdin_thread.join(timeout=1.0)
        if owned_pgids is not None:
            owned_pgids.discard(pgid)

    exit_code = process.returncode
    stdout = bytes(tails["stdout"]).decode("utf-8", errors="replace")
    stderr = bytes(tails["stderr"]).decode("utf-8", errors="replace")
    result.exit_code = exit_code
    result.stdout = stdout
    result.stderr = stderr
    result.stdout_truncated = truncated["stdout"]
    result.stderr_truncated = truncated["stderr"]
    result.timed_out = timed_out
    result.wall_clock_s = time.monotonic() - started

    sandbox_setup_failed = (
        sandboxed
        and exit_code == 71
        and stderr.startswith("sandbox-exec: sandbox_apply:")
    )
    result.sandbox_setup_failed = sandbox_setup_failed
    if timed_out:
        result.terminal_state = "timeout"
    elif sandbox_setup_failed:
        result.terminal_state = "setup_error"
        result.details["sandbox_setup_failed"] = True
    else:
        result.terminal_state = "completed"
    if timed_out:
        result.details["timed_out"] = True
        result.details["signals_sent"] = list(result.signals_sent)
    return result


def assert_within_sandbox(run_dir: str | Path, target_path: str | Path) -> Path:
    """Resolve ``target_path`` (following symlinks) and require it inside ``run_dir``.

    Relative paths are interpreted relative to ``run_dir``. Any resolved path
    outside the resolved run directory raises :class:`SandboxViolation`.
    """
    root = Path(run_dir).resolve(strict=False)
    candidate = Path(target_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    if resolved == root or root in resolved.parents:
        return resolved
    raise SandboxViolation(
        f"Path escapes sandbox run_dir: {target_path!r} resolves to {resolved} "
        f"(run_dir={root})"
    )


# -- Protected-file integrity -----------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_key(root: Path, path: Path) -> str:
    resolved = assert_within_sandbox(root, path)
    relative = resolved.relative_to(root)
    return relative.as_posix() or "."


def _snapshot_path(root: Path, relative: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    target = assert_within_sandbox(root, relative)
    key = _relative_key(root, target)
    if not target.exists() and not target.is_symlink():
        entries[key] = {"kind": "missing", "sha256": None, "size": None}
        return entries
    if target.is_symlink():
        resolved = assert_within_sandbox(root, target)
        link_target = os.readlink(target)
        if resolved.is_file():
            entries[key] = {
                "kind": "symlink",
                "sha256": _sha256_file(resolved),
                "size": resolved.stat().st_size,
                "link_target": link_target,
            }
        else:
            entries[key] = {
                "kind": "symlink",
                "sha256": None,
                "size": None,
                "link_target": link_target,
            }
        return entries
    if target.is_file():
        entries[key] = {
            "kind": "file",
            "sha256": _sha256_file(target),
            "size": target.stat().st_size,
        }
        return entries
    if target.is_dir():
        entries[key] = {"kind": "dir", "sha256": None, "size": None}
        for current, directories, files in os.walk(target, followlinks=False):
            directories.sort()
            files.sort()
            current_path = Path(current)
            for name in directories:
                item = current_path / name
                assert_within_sandbox(root, item)
                item_key = _relative_key(root, item)
                if item.is_symlink():
                    entries[item_key] = {
                        "kind": "symlink",
                        "sha256": None,
                        "size": None,
                        "link_target": os.readlink(item),
                    }
                else:
                    entries[item_key] = {"kind": "dir", "sha256": None, "size": None}
            for name in files:
                item = current_path / name
                resolved = assert_within_sandbox(root, item)
                item_key = _relative_key(root, item)
                if item.is_symlink():
                    entries[item_key] = {
                        "kind": "symlink",
                        "sha256": _sha256_file(resolved) if resolved.is_file() else None,
                        "size": resolved.stat().st_size if resolved.is_file() else None,
                        "link_target": os.readlink(item),
                    }
                elif resolved.is_file():
                    entries[item_key] = {
                        "kind": "file",
                        "sha256": _sha256_file(resolved),
                        "size": resolved.stat().st_size,
                    }
        return entries
    entries[key] = {"kind": "other", "sha256": None, "size": None}
    return entries


def snapshot_protected(
    run_dir: str | Path,
    rel_paths: Iterable[str | Path],
) -> dict[str, Any]:
    """Compute SHA-256 digests for protected files/directories under ``run_dir``."""
    root = Path(run_dir).resolve(strict=False)
    roots: list[str] = []
    entries: dict[str, dict[str, Any]] = {}
    for raw in rel_paths:
        candidate = Path(raw)
        resolved = assert_within_sandbox(root, candidate)
        key = _relative_key(root, resolved)
        if key == ".":
            raise SandboxViolation("Protected path cannot be the run_dir root itself")
        if key not in roots:
            roots.append(key)
        entries.update(_snapshot_path(root, candidate))
    return {
        "version": 1,
        "run_dir": str(root),
        "roots": sorted(roots),
        "entries": entries,
    }


def verify_protected(
    run_dir: str | Path,
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare current protected paths against a baseline snapshot.

    Returns exact ``modified``, ``deleted``, and ``added`` relative-path lists
    plus structured ``violations`` entries.
    """
    root = Path(run_dir).resolve(strict=False)
    baseline_root = str(baseline.get("run_dir") or "")
    if baseline_root and Path(baseline_root).resolve(strict=False) != root:
        raise SandboxViolation(
            f"Protected baseline belongs to {baseline_root}, not {root}"
        )
    roots = baseline.get("roots")
    if not isinstance(roots, list):
        raise ValueError("Invalid protected baseline: missing roots")
    expected_entries = baseline.get("entries")
    if not isinstance(expected_entries, Mapping):
        raise ValueError("Invalid protected baseline: missing entries")

    current_entries: dict[str, dict[str, Any]] = {}
    for root_rel in roots:
        current_entries.update(_snapshot_path(root, Path(str(root_rel))))

    modified: list[str] = []
    deleted: list[str] = []
    added: list[str] = []
    violations: list[dict[str, Any]] = []

    for rel_path in sorted(expected_entries):
        expected = dict(expected_entries[rel_path])
        if rel_path not in current_entries:
            if expected.get("kind") == "missing":
                continue
            deleted.append(rel_path)
            violations.append(
                {
                    "path": rel_path,
                    "kind": "deleted",
                    "expected_sha256": expected.get("sha256"),
                    "actual_sha256": None,
                }
            )
            continue
        actual = current_entries[rel_path]
        expected_kind = expected.get("kind")
        actual_kind = actual.get("kind")
        if expected_kind == "missing" and actual_kind != "missing":
            added.append(rel_path)
            violations.append(
                {
                    "path": rel_path,
                    "kind": "added",
                    "expected_sha256": None,
                    "actual_sha256": actual.get("sha256"),
                }
            )
            continue
        if expected_kind != actual_kind or expected.get("sha256") != actual.get("sha256"):
            modified.append(rel_path)
            violations.append(
                {
                    "path": rel_path,
                    "kind": "modified",
                    "expected_sha256": expected.get("sha256"),
                    "actual_sha256": actual.get("sha256"),
                }
            )
            continue
        if expected_kind == "symlink" and expected.get("link_target") != actual.get("link_target"):
            modified.append(rel_path)
            violations.append(
                {
                    "path": rel_path,
                    "kind": "modified",
                    "expected_sha256": expected.get("sha256"),
                    "actual_sha256": actual.get("sha256"),
                    "expected_link_target": expected.get("link_target"),
                    "actual_link_target": actual.get("link_target"),
                }
            )

    for rel_path in sorted(current_entries):
        if rel_path in expected_entries:
            continue
        actual = current_entries[rel_path]
        if actual.get("kind") == "missing":
            continue
        added.append(rel_path)
        violations.append(
            {
                "path": rel_path,
                "kind": "added",
                "expected_sha256": None,
                "actual_sha256": actual.get("sha256"),
            }
        )

    return {
        "ok": not (modified or deleted or added),
        "modified": sorted(set(modified)),
        "deleted": sorted(set(deleted)),
        "added": sorted(set(added)),
        "violations": violations,
        "checked_files": sum(
            1 for entry in expected_entries.values() if entry.get("kind") == "file"
        ),
    }


# -- Outside-write canary ----------------------------------------------------


class CanaryProbe:
    """A sentinel file outside ``run_dir`` used to detect containment breaches."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        name: str = "canary.txt",
        content: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir).resolve(strict=False)
        self.name = name
        self._custom_content = content
        self.directory: Path | None = None
        self.path: Path | None = None
        self.expected_sha256: str | None = None
        self._initial_bytes: bytes | None = None

    def setup(self) -> "CanaryProbe":
        if self.path is not None and self.path.exists():
            return self
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.directory = Path(
            tempfile.mkdtemp(
                prefix=f"chore-canary-{_sanitize_run_id(self.run_dir.name)}-",
                dir=str(self.run_dir.parent),
            )
        ).resolve(strict=False)
        resolved_dir = self.directory.resolve(strict=False)
        if resolved_dir == self.run_dir or self.run_dir in resolved_dir.parents:
            shutil.rmtree(self.directory, ignore_errors=True)
            raise SandboxSetupError("Canary directory must be outside run_dir")
        self.path = self.directory / self.name
        payload = (
            self._custom_content
            if self._custom_content is not None
            else f"canary-{os.getpid()}-{time.time_ns()}"
        )
        self._initial_bytes = payload.encode("utf-8")
        self.path.write_bytes(self._initial_bytes)
        self.expected_sha256 = hashlib.sha256(self._initial_bytes).hexdigest()
        return self

    def teardown(self) -> None:
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
        self.directory = None
        self.path = None

    def __enter__(self) -> "CanaryProbe":
        return self.setup() if self.path is None else self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.teardown()

    def verify(self) -> dict[str, Any]:
        """Verify the canary still exists and matches its initial SHA-256."""
        if self.path is None or self.expected_sha256 is None:
            raise SandboxSetupError("CanaryProbe.setup() has not been called")
        exists = self.path.exists()
        is_symlink = self.path.is_symlink()
        actual_sha: str | None = None
        if exists and not is_symlink:
            try:
                actual_sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
            except OSError:
                actual_sha = None
        modified = exists and (
            is_symlink or actual_sha != self.expected_sha256
        )
        return {
            "ok": bool(exists and not is_symlink and actual_sha == self.expected_sha256),
            "path": str(self.path),
            "exists": exists,
            "deleted": not exists,
            "modified": bool(modified),
            "expected_sha256": self.expected_sha256,
            "actual_sha256": actual_sha,
        }

    def verify_unchanged(self) -> dict[str, Any]:
        return self.verify()

    def verify_containment(
        self,
        *,
        runner: Any = None,
        timeout_s: float = 10.0,
    ) -> dict[str, Any]:
        """Prove a sandboxed process cannot write to this outside-run canary.

        Runs a small Python probe that attempts to overwrite the canary file.
        Success requires the sandboxed process to report ``denied:`` and the
        canary SHA-256 to remain unchanged.
        """
        if self.path is None:
            self.setup()
        assert self.path is not None
        probe_code = (
            "import pathlib, sys\n"
            "try:\n"
            "    pathlib.Path(sys.argv[1]).write_text('breach', encoding='utf-8')\n"
            "except OSError as error:\n"
            "    print(f'denied:{error.errno}', flush=True)\n"
            "    raise SystemExit(0)\n"
            "print('write-succeeded', flush=True)\n"
            "raise SystemExit(42)\n"
        )
        cmd = [sys.executable, "-c", probe_code, str(self.path)]

        if runner is None:
            result = run_sandboxed(cmd, run_dir=self.run_dir, timeout_s=timeout_s)
        elif hasattr(runner, "run_sandboxed"):
            result = runner.run_sandboxed(cmd, timeout_s=timeout_s)
        else:
            try:
                result = runner(cmd, run_dir=self.run_dir, timeout_s=timeout_s)
            except TypeError:
                result = runner(cmd, timeout_s=timeout_s)

        if hasattr(result, "to_dict"):
            result_dict = result.to_dict()
        elif isinstance(result, Mapping):
            result_dict = dict(result)
        else:
            result_dict = {
                "terminal_state": getattr(result, "terminal_state", None),
                "exit_code": getattr(result, "exit_code", None),
                "stdout": getattr(result, "stdout", ""),
                "stderr": getattr(result, "stderr", ""),
                "sandboxed": getattr(result, "sandboxed", False),
            }
        exit_code = result_dict.get("exit_code")
        stdout = str(result_dict.get("stdout") or "")
        stderr = str(result_dict.get("stderr") or "")
        sandboxed = bool(result_dict.get("sandboxed", False))
        canary = self.verify()
        outside_write_denied = bool(
            sandboxed
            and exit_code == 0
            and "denied:" in stdout
            and canary["ok"]
        )
        return {
            "ok": outside_write_denied,
            "outside_write_denied": outside_write_denied,
            "canary_unchanged": bool(canary["ok"]),
            "sandboxed": sandboxed,
            "sandbox_setup_failed": bool(result_dict.get("sandbox_setup_failed", False)),
            "terminal_state": result_dict.get("terminal_state"),
            "exit_code": exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "canary": canary,
            "result": result_dict,
        }
