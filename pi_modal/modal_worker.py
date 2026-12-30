"""Modal CPU worker/controller path for isolated Pi coding episodes.

The controller keeps the task verifier and coach outside the actor Sandbox.
Pi's long-lived RPC process and public check run in one fresh writable Sandbox;
the controller runs the trusted verifier in a different, network-blocked one.
"""

from __future__ import annotations

import base64
import fnmatch
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
import zipfile


_IGNORED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".state",
}
_MAX_FILES = 12_000
_MAX_FILE_BYTES = 8_000_000
_MAX_OWNED_PATHS = 64
_MAX_REAL_REPO_WORKSPACE_BYTES = 64_000_000
_MAX_COACH_FILE_BYTES = 12_000
_MAX_COACH_CONTEXT_BYTES = 24_000
_MAX_EVIDENCE_CHARS = 4_000
_MAX_CHECK_OUTPUT = 2_400


class ModalEpisodeError(RuntimeError):
    """The isolated Modal episode could not be completed safely."""


def _portable_skill_body(skill_bytes: bytes) -> str:
    """Extract only the concise Markdown body from a portable SKILL.md."""
    if not (1 <= len(skill_bytes) <= 16_000):
        raise ValueError("SKILL.md must contain 1 to 16000 bytes")
    try:
        text = skill_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("SKILL.md must be UTF-8 text") from error
    match = re.match(r"\A---\r?\n.*?\r?\n---[ \t]*\r?\n(.*)\Z", text, re.DOTALL)
    if match is None:
        raise ValueError("SKILL.md must contain YAML frontmatter and a Markdown body")
    body = match.group(1).strip()
    if not body or len(body.encode("utf-8")) > 4_000:
        raise ValueError("The distilled skill body must contain 1 to 4000 bytes")
    return body + "\n"


def _safe_relative(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Expected a safe relative POSIX path, got {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path.as_posix()


def _workspace_path(root: Path, relative: str) -> Path:
    """Resolve a workspace path while rejecting symlinks in every component."""
    candidate = root
    for part in PurePosixPath(relative).parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError(f"Workspace path contains a symlink: {relative}")
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Workspace path escapes its root: {relative}")
    return candidate


def _endpoint_domain(base_url: str) -> str:
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Modal worker endpoint must be HTTPS without embedded credentials")
    if parsed.path.rstrip("/") != "/v1" or parsed.query or parsed.fragment:
        raise ValueError("Model base URL must end in /v1 and contain no query or fragment")
    if parsed.port not in (None, 443):
        raise ValueError("Modal worker endpoint must use HTTPS on port 443")
    return parsed.hostname.lower().rstrip(".")


def validate_inference_lease(token: str | None, model: str) -> dict[str, Any]:
    """Check lease scope and expiry shape; the endpoint verifies its HMAC."""
    if not isinstance(token, str) or not token.startswith("pim1."):
        raise ValueError("Modal workers require a dedicated pim1 inference lease")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed inference lease")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in parts):
        raise ValueError("Malformed inference lease")
    try:
        payload_part = parts[1]
        payload = json.loads(base64.urlsafe_b64decode(payload_part + "=" * (-len(payload_part) % 4)))
        signature = base64.urlsafe_b64decode(parts[2] + "=" * (-len(parts[2]) % 4))
    except (ValueError, json.JSONDecodeError) as error:
        raise ValueError("Malformed inference lease") from error
    if not isinstance(payload, dict) or set(payload) != {"aud", "exp", "models"}:
        raise ValueError("Inference lease claims do not match the supported schema")
    if payload.get("aud") != "pi-modal-inference" or type(payload.get("exp")) is not int:
        raise ValueError("Inference lease has an invalid audience or expiry")
    now = int(time.time())
    if payload["exp"] <= now or payload["exp"] > now + 3600:
        raise ValueError("Inference lease must expire within the next hour")
    models = payload.get("models")
    if not isinstance(models, list) or not models or any(not isinstance(item, str) for item in models):
        raise ValueError("Inference lease has an invalid model scope")
    if models != [model]:
        raise ValueError("Inference lease must authorize only the selected model alias")
    if len(signature) != 32:
        raise ValueError("Inference lease signature has an invalid length")
    return payload


def _argv(value: Any, label: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{label} must be a nonempty argv list")
    if any(not isinstance(part, str) or not part or "\x00" in part for part in value):
        raise ValueError(f"{label} contains an invalid argument")
    return list(value)


def _substitute(argv: Sequence[str], *, workspace: str, check_dir: str) -> list[str]:
    return [arg.replace("{workspace}", workspace).replace("{check_dir}", check_dir) for arg in argv]


def _archive_checkout(source: Path, archive: Path, *, exclude: set[str], max_bytes: int) -> int:
    """Archive regular files only; never traverse symlinks or generated caches."""
    root = source.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace must be a directory")
    total, count = 0, 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as output:
        for current, dirs, files in os.walk(root, followlinks=False):
            current_path = Path(current)
            dirs[:] = [name for name in sorted(dirs)
                       if name not in _IGNORED_DIRS
                       and not (current_path / name).is_symlink()]
            for name in sorted(files):
                path = current_path / name
                relative = path.relative_to(root).as_posix()
                if relative in exclude or path.is_symlink() or not path.is_file():
                    continue
                size = path.stat().st_size
                if size > _MAX_FILE_BYTES:
                    raise ValueError(f"Workspace file exceeds the per-file limit: {relative}")
                total += size
                count += 1
                if total > max_bytes or count > _MAX_FILES:
                    raise ValueError("Workspace exceeds Modal staging limits")
                output.write(path, relative)
    return total


_MATERIALIZE_CHECKOUT = """
from pathlib import Path
import zipfile

root = Path('/workspace')
with zipfile.ZipFile('/tmp/checkout.zip') as archive:
    for member in archive.infolist():
        target = (root / member.filename).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Archive path escapes the workspace')
        archive.extract(member, root)
        target.chmod(0o755 if (member.external_attr >> 16) & 0o111 else 0o644)
"""


_MEASURE_WORKSPACE_CHANGES = r'''
import fnmatch, hashlib, json, os, sys
workspace, baseline_path, expected_hash, scope_json = sys.argv[1:]
with open(baseline_path, "rb") as source:
    baseline_bytes = source.read(4_000_001)
if len(baseline_bytes) > 4_000_000 or hashlib.sha256(baseline_bytes).hexdigest() != expected_hash:
    raise SystemExit(json.dumps({"error": "baseline_inventory_changed"}))
baseline = json.loads(baseline_bytes)
scope = json.loads(scope_json)
ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".state"}
current = {}
symlinks = []
for current_dir, dirs, files in os.walk(workspace, followlinks=False):
    dirs[:] = sorted(name for name in dirs if name not in ignored and not os.path.islink(os.path.join(current_dir, name)))
    for name in sorted(files):
        path = os.path.join(current_dir, name)
        relative = os.path.relpath(path, workspace).replace(os.sep, "/")
        if os.path.islink(path):
            symlinks.append(relative)
            continue
        digest = hashlib.sha256()
        with open(path, "rb") as item:
            for chunk in iter(lambda: item.read(1024 * 1024), b""):
                digest.update(chunk)
        current[relative] = digest.hexdigest()
changed = sorted(path for path in set(baseline) | set(current) if baseline.get(path) != current.get(path))
def matches(path, patterns):
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)
allowed = [path for path in changed if matches(path, scope["include"]) and not matches(path, scope["exclude"])]
outside = [path for path in changed if path not in allowed]
forbidden_parts = {"test", "tests", "fixtures", "testdata", "__pycache__", ".pytest_cache"}
scoped_files = [path for path in current if path.endswith(".py")
               and not (forbidden_parts & set(path.lower().split("/")))
               and matches(path, scope["include"]) and not matches(path, scope["exclude"])]
max_files = scope.get("max_files")
limit_exceeded = isinstance(max_files, int) and not isinstance(max_files, bool) and len(scoped_files) > max_files
print(json.dumps({"changed_paths": changed, "allowed_paths": allowed,
                  "out_of_scope_paths": outside, "symlinks": sorted(symlinks),
                  "scope_file_count": len(scoped_files), "max_files": max_files,
                  "max_files_exceeded": limit_exceeded}, separators=(",", ":")))
'''


def _validate_source_scope(root: Path, task: Mapping[str, Any], owned: Sequence[str]) -> tuple[list[str], dict[str, Any]]:
    """Expand frozen production-source globs to exact Python files."""
    scope = task.get("source_scope")
    if not isinstance(scope, Mapping) or set(scope) != {"include", "exclude", "max_files"}:
        raise ValueError("source_scope must contain include, exclude, and max_files")
    include, exclude = scope["include"], scope["exclude"]
    if (not isinstance(include, list) or include != list(owned) or not include
            or not isinstance(exclude, list) or not exclude):
        raise ValueError("source_scope include/exclude must be nonempty arrays matching owned patterns")
    maximum = scope["max_files"]
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 10_000:
        raise ValueError("source_scope.max_files must be between 1 and 10000")
    for pattern in [*include, *exclude]:
        if not isinstance(pattern, str) or _safe_relative(pattern) != pattern \
                or not any(character in pattern for character in "*?[]"):
            raise ValueError("source_scope entries must be safe relative glob patterns")
    forbidden_parts = {"test", "tests", "fixtures", "testdata", "__pycache__", ".pytest_cache"}
    selected = []
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if forbidden_parts & set(relative.lower().split("/")):
            continue
        if (any(fnmatch.fnmatchcase(relative, pattern) for pattern in include)
                and not any(fnmatch.fnmatchcase(relative, pattern) for pattern in exclude)):
            selected.append(relative)
    if not selected or len(selected) > maximum:
        raise ValueError(f"source_scope selected {len(selected)} Python files, outside its frozen limit")
    workspace_limit = task.get("workspace_max_bytes")
    if (isinstance(workspace_limit, bool) or not isinstance(workspace_limit, int)
            or not 16_000_000 < workspace_limit <= _MAX_REAL_REPO_WORKSPACE_BYTES):
        raise ValueError("source-scope episodes need an explicit workspace limit from 16 MB through 64 MB")
    return selected, {"include": include, "exclude": exclude, "max_files": maximum}


def _workspace_inventory(root: Path) -> dict[str, str]:
    inventory: dict[str, str] = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name not in _IGNORED_DIRS)
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink():
                raise ValueError(f"Workspace contains a symlink: {path.relative_to(root)}")
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                inventory[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return inventory


def _modal_create(modal_sdk: Any, *, app: Any, image: Any, timeout: int,
                  endpoint_domain: str | None, block_network: bool) -> Any:
    args: dict[str, Any] = {
        "app": app, "image": image, "timeout": timeout,
        "cpu": (1, 2), "memory": (2048, 4096), "block_network": block_network,
        "include_oidc_identity_token": False,
    }
    if endpoint_domain:
        args["outbound_domain_allowlist"] = [endpoint_domain]
    return modal_sdk.Sandbox.create("sleep", "infinity", **args)


def pi_worker_image(modal_sdk: Any, *, real_repo_environment: str | Path | None = None) -> Any:
    """The pinned CPU image used by both evaluation and on-policy capture."""
    python_version = "3.11" if real_repo_environment is not None else "3.12"
    image = modal_sdk.Image.from_registry("node:22-bookworm-slim", add_python=python_version)
    image = image.apt_install("git").run_commands(
        "npm install --global --ignore-scripts @earendil-works/pi-coding-agent@1.6.0"
    )
    if real_repo_environment is None:
        return image
    environment = Path(real_repo_environment).resolve(strict=True)
    required = (
        environment / "requirements-linux-x86_64.lock",
        environment / "recreate.sh",
        environment / "wheelhouse" / "linux-x86_64",
    )
    if not environment.is_dir() or not all(path.exists() for path in required):
        raise ValueError("real-repository image needs the frozen Linux Python environment bundle")
    try:
        from .training import TRANSFER_ENVIRONMENT_LOCK_SHA256

        if hashlib.sha256(required[0].read_bytes()).hexdigest() != TRANSFER_ENVIRONMENT_LOCK_SHA256:
            raise ValueError("real-repository environment lock differs from the reviewed transfer lock")
    except ImportError as exc:
        raise ValueError("real-repository environment lock pin is unavailable") from exc
    # Build a task-scoped Python 3.11 environment from the content-addressed
    # wheelhouse. Legacy evaluation/capture images keep their existing Python.
    return (
        image.add_local_dir(str(environment), remote_path="/tmp/pi-realrepo-transfer-env", copy=True)
        .run_commands(
            "sh /tmp/pi-realrepo-transfer-env/recreate.sh /opt/pi-realrepo-transfer-py311"
        )
    )


def _read_stream_text(output: Any, limit: int = _MAX_CHECK_OUTPUT) -> str:
    if output is None:
        return ""
    chunks: list[bytes] = []
    size = 0
    try:
        for chunk in iter(output):
            raw = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
            if size < limit:
                kept = raw[:limit - size]
                chunks.append(kept)
                size += len(kept)
        return b"".join(chunks).decode("utf-8", errors="replace")
    except TypeError:
        value = output.read()
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        return str(value)[:limit]


def _drain_text_in_thread(stream: Any, limit: int = _MAX_CHECK_OUTPUT):
    result: dict[str, str] = {"text": ""}
    thread = threading.Thread(
        target=lambda: result.update(text=_read_stream_text(stream, limit)), daemon=True,
    )
    thread.start()
    return thread, result


def _drain_bytes_in_thread(stream: Any, limit: int) -> tuple[threading.Thread, dict[str, bytes]]:
    result: dict[str, bytes] = {"bytes": b""}
    thread = threading.Thread(
        target=lambda: result.update(bytes=_read_stream_bytes(stream, limit)), daemon=True,
    )
    thread.start()
    return thread, result


def _process_exit_code(process: Any) -> int | None:
    poll = getattr(process, "poll", None)
    if poll is not None:
        return poll()
    return getattr(process, "returncode", None)


def _read_stream_bytes(stream: Any, limit: int) -> bytes:
    chunks: list[bytes] = []
    size = 0
    try:
        for chunk in iter(stream):
            raw = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
            if size < limit:
                kept = raw[:limit - size]
                chunks.append(kept)
                size += len(kept)
        return b"".join(chunks)
    except TypeError:
        value = stream.read()
        return value.encode("utf-8") if isinstance(value, str) else bytes(value[:limit])


class _ModalPipeReader:
    """Adapt Modal's chunk iterator to the file-like methods PiRpcClient uses."""

    def __init__(self, reader: Any) -> None:
        self.reader = reader
        self.chunks = iter(reader)
        self.buffer = bytearray()
        self.eof = False

    def _fill(self) -> bool:
        if self.eof:
            return False
        try:
            chunk = next(self.chunks)
        except StopIteration:
            self.eof = True
            return False
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        self.buffer.extend(chunk)
        return True

    def readline(self, limit: int = -1) -> bytes:
        while True:
            newline = self.buffer.find(b"\n")
            end = newline + 1 if newline >= 0 else -1
            if limit >= 0 and (end < 0 or end > limit):
                end = limit
            if end >= 0:
                value = bytes(self.buffer[:end])
                del self.buffer[:end]
                return value
            if self.eof:
                value = bytes(self.buffer)
                self.buffer.clear()
                return value
            self._fill()

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            while self._fill():
                pass
            value = bytes(self.buffer)
            self.buffer.clear()
            return value
        while len(self.buffer) < size and self._fill():
            pass
        value = bytes(self.buffer[:size])
        del self.buffer[:size]
        return value

    def close(self) -> None:
        self.reader.close()


class _ModalPipeWriter:
    """Adapt Modal's buffered writer to the Popen stdin contract."""

    def __init__(self, writer: Any) -> None:
        self.writer = writer
        self.closed = False

    def write(self, value: bytes) -> int:
        self.writer.write(value)
        return len(value)

    def flush(self) -> None:
        self.writer.drain()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.writer.write_eof()
            self.writer.drain()


def _run_modal_process(sandbox: Any, argv: Sequence[str], *, cwd: str,
                       timeout_seconds: float, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run an argv command with a deadline and bounded public evidence."""
    process = sandbox.exec(*argv, workdir=cwd, timeout=max(1, int(timeout_seconds)),
                           env=dict(env or {}), text=False)
    stdout_thread, stdout_box = _drain_text_in_thread(getattr(process, "stdout", None))
    stderr_thread, stderr_box = _drain_text_in_thread(getattr(process, "stderr", None))
    try:
        process.wait()
    except Exception as error:
        try:
            process.terminate()
        except Exception:
            pass
        stdout_thread.join(timeout=2)
        stderr_thread.join(timeout=2)
        return {"passed": False, "exit_code": None,
                "timed_out": "timeout" in type(error).__name__.lower(),
                "execution_error": "timeout" not in type(error).__name__.lower(),
                "stdout": stdout_box["text"], "stderr": stderr_box["text"]}
    stdout_thread.join()
    stderr_thread.join()
    code = _process_exit_code(process)
    stdout = stdout_box["text"]
    stderr = stderr_box["text"]
    return {
        "passed": code == 0,
        "exit_code": int(code) if isinstance(code, int) else None,
        "timed_out": code == -1,
        "execution_error": code is None,
        "stdout": stdout,
        "stderr": stderr,
    }


class _RemotePiProcess:
    """Popen-shaped adapter used by PiRpcClient over Modal's exec pipe."""

    def __init__(self, sandbox: Any, argv: Sequence[str], cwd: Path,
                 env: Mapping[str, str], agent_dir: Path,
                 skill_file: Path | None = None,
                 skill_body: str | None = None) -> None:
        self.sandbox = sandbox
        remote_agent = "/tmp/pi-modal-agent"
        setup = sandbox.exec("mkdir", "-p", f"{remote_agent}/home", f"{remote_agent}/tmp",
                             f"{remote_agent}/xdg/config", f"{remote_agent}/xdg/cache",
                             timeout=10)
        setup.wait()
        for name in ("models.json", "settings.json"):
            local = agent_dir / name
            if local.is_file():
                sandbox.filesystem.copy_from_local(local, f"{remote_agent}/{name}")
        if skill_file is not None:
            skill_file = Path(skill_file)
            skill_name = skill_file.parent.name
            if not isinstance(skill_body, str) or not skill_body.strip():
                raise ModalEpisodeError("Skill body was not prepared for system-prompt loading")
            remote_prompt = f"{remote_agent}/skill-prompts/{skill_name}.txt"
            setup_skill = sandbox.exec("mkdir", "-p", f"{remote_agent}/skill-prompts", timeout=10)
            setup_skill.wait()
            if _process_exit_code(setup_skill) != 0:
                raise ModalEpisodeError("Skill staging directory setup failed")
            with tempfile.TemporaryDirectory(prefix="pi-skill-body-") as temporary:
                local_prompt = Path(temporary) / f"{skill_name}.txt"
                local_prompt.write_text(skill_body, encoding="utf-8")
                sandbox.filesystem.copy_from_local(local_prompt, remote_prompt)
            argv = [*argv[:1], "--append-system-prompt", remote_prompt, *argv[1:]]
        remote_env = dict(env)
        remote_env.update({
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PI_CODING_AGENT_DIR": remote_agent,
            "HOME": f"{remote_agent}/home",
            "TMPDIR": f"{remote_agent}/tmp",
            "XDG_CONFIG_HOME": f"{remote_agent}/xdg/config",
            "XDG_CACHE_HOME": f"{remote_agent}/xdg/cache",
            "PI_OFFLINE": "1",
        })
        self._process = sandbox.exec(*argv, workdir="/workspace", env=remote_env,
                                     timeout=600, text=False)
        self.stdin = _ModalPipeWriter(self._process.stdin)
        self.stdout = _ModalPipeReader(self._process.stdout)
        self.stderr = _ModalPipeReader(self._process.stderr)
        self.pid = None  # this adapter never exposes a host process identifier

    def poll(self) -> int | None:
        poll = getattr(self._process, "poll", None)
        return poll() if poll is not None else None

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + max(0, timeout)
        while True:
            code = self.poll()
            if code is not None:
                return int(code)
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired("Pi RPC process", timeout)
            time.sleep(0.05)

    def kill(self) -> None:
        terminate = getattr(self._process, "terminate", None)
        if terminate:
            terminate()
        else:
            # Closing the RPC worker process is only requested after its final
            # check. Terminating its enclosing fresh Sandbox reaps it reliably.
            self.sandbox.terminate(wait=False)


class ModalEpisodeRunner:
    """Run a task using a Modal CPU Sandbox and independent trusted verifier.

    ``app`` and ``image`` are existing Modal objects, so construction is local
    and has no cloud side effects. The image must contain Pi, Python, and the
    configured public check dependencies.
    """

    def __init__(self, *, app: Any, image: Any, endpoint_domains: Sequence[str] | None = None,
                 modal_sdk: Any | None = None,
                 workflow_runner: Callable[..., Mapping[str, Any]] | None = None,
                 capture_session_mode: bool = False,
                 max_workspace_bytes: int = 16_000_000,
                 max_artifact_bytes: int = 2_000_000,
                 sandbox_timeout_seconds: int = 600,
                 allow_real_repo_workspaces: bool = False) -> None:
        self.app, self.image = app, image
        configured_domains = tuple(x.lower().rstrip(".") for x in (endpoint_domains or ()))
        if not configured_domains or any("*" in value or "/" in value for value in configured_domains):
            raise ValueError("Configure exact endpoint_domains before creating Modal worker sandboxes")
        if capture_session_mode and (len(configured_domains) != 1
                                     or not configured_domains[0].endswith(".modal.host")):
            raise ValueError("Training capture mode requires exactly one configured .modal.host hostname")
        self.endpoint_domains = configured_domains
        self.modal_sdk = modal_sdk
        self.workflow_runner = workflow_runner
        # Training capture uses an OpenEnv-minted, episode-scoped API key and
        # a Modal forward hostname. Keep it opt-in so a normal evaluation
        # runner can never silently accept a capture token or .modal.host URL.
        self.capture_session_mode = capture_session_mode is True
        self.allow_real_repo_workspaces = allow_real_repo_workspaces is True
        self.max_workspace_bytes = int(max_workspace_bytes)
        self.max_artifact_bytes = int(max_artifact_bytes)
        self.sandbox_timeout_seconds = int(sandbox_timeout_seconds)
        if self.max_workspace_bytes < 1 or self.max_artifact_bytes < 1:
            raise ValueError("staging limits must be positive")
        if self.sandbox_timeout_seconds < 30:
            raise ValueError("sandbox_timeout_seconds must be at least 30")

    def _modal(self) -> Any:
        if self.modal_sdk is not None:
            return self.modal_sdk
        try:
            import modal
        except ImportError as error:
            raise ModalEpisodeError("Install the Modal Python SDK before running a cloud episode") from error
        return modal

    def _workflow(self) -> Callable[..., Mapping[str, Any]]:
        if self.workflow_runner is not None:
            return self.workflow_runner
        from .workflow import run_episode
        return run_episode

    def _sandbox(self, modal_sdk: Any, *, endpoint_domain: str | None,
                 block_network: bool = False, timeout_seconds: int | None = None) -> Any:
        return _modal_create(modal_sdk, app=self.app, image=self.image,
                             timeout=min(self.sandbox_timeout_seconds,
                                          timeout_seconds or self.sandbox_timeout_seconds),
                             endpoint_domain=endpoint_domain,
                             block_network=block_network)

    def _artifact(self, worker: Any, relative: str, destination: Path, *,
                  max_bytes: int | None = None, truncate: bool = False) -> bytes | None:
        # Open each component relative to a directory fd with O_NOFOLLOW. A
        # model-created symlink (including an ancestor symlink) cannot redirect
        # retrieval into Pi's config or another path in the Sandbox.
        read_limit = self.max_artifact_bytes if max_bytes is None else min(
            self.max_artifact_bytes, max(1, int(max_bytes)),
        )
        script = r'''import base64, errno, json, os, stat, sys
relative, maximum, truncate = json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
parts = relative.split("/")
root_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
fd = os.open("workspace", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
os.close(root_fd)
try:
    for part in parts[:-1]:
        try: child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        except FileNotFoundError: raise SystemExit(2)
        except OSError as error:
            if error.errno in (errno.ENOTDIR, errno.ELOOP, errno.EISDIR): raise SystemExit(3)
            raise
        os.close(fd); fd = child
    try: file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    except FileNotFoundError: raise SystemExit(2)
    except OSError as error:
        if error.errno in (errno.ENOTDIR, errno.ELOOP, errno.EISDIR): raise SystemExit(3)
        raise
    try:
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode): raise SystemExit(3)
        if info.st_size > maximum and not truncate: raise SystemExit(4)
        data = bytearray()
        while len(data) < maximum + (0 if truncate else 1):
            block = os.read(file_fd, min(65536, maximum + (0 if truncate else 1) - len(data)))
            if not block: break
            data.extend(block)
        if len(data) > maximum and not truncate: raise SystemExit(4)
        print(base64.b64encode(data).decode("ascii"))
    finally: os.close(file_fd)
finally: os.close(fd)
'''
        response = worker.exec("python3", "-c", script, json.dumps(relative),
                               str(read_limit), "1" if truncate else "0", workdir="/workspace",
                               timeout=30, text=False)
        output_thread, output_box = _drain_bytes_in_thread(
            getattr(response, "stdout", None), self.max_artifact_bytes * 2 + 128,
        )
        response.wait()
        output_thread.join()
        code = _process_exit_code(response)
        if code is None:
            raise ModalEpisodeError(f"Artifact retrieval did not finish: {relative}")
        if code == 2:
            return None
        if code == 3:
            raise ModalEpisodeError(f"Artifact path is a symlink or non-directory path: {relative}")
        if code == 4:
            raise ModalEpisodeError(f"Artifact exceeds its size limit: {relative}")
        if code:
            raise ModalEpisodeError(f"Could not safely retrieve artifact: {relative}")
        output = output_box["bytes"]
        try:
            payload = base64.b64decode(bytes(output).strip(), validate=True)
        except (ValueError, base64.binascii.Error) as error:
            raise ModalEpisodeError(f"Could not safely retrieve artifact: {relative}") from error
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        return payload

    def _verify(self, modal_sdk: Any, *, archive: Path,
                verifier_bytes: bytes, artifacts: Mapping[str, bytes | None],
                verifier_argv: Sequence[str], verifier_name: str,
                timeout_seconds: float, sandbox_ids: dict[str, str],
                trusted_assets: Mapping[str, bytes] | None = None) -> dict[str, Any]:
        verifier = self._sandbox(
            modal_sdk, endpoint_domain=None, block_network=True,
            timeout_seconds=max(30, int(timeout_seconds + 5)),
        )
        try:
            object_id = getattr(verifier, "object_id", None)
            if isinstance(object_id, str):
                sandbox_ids["verifier"] = object_id
            verifier.filesystem.copy_from_local(archive, "/tmp/checkout.zip")
            extract = verifier.exec("python3", "-c", _MATERIALIZE_CHECKOUT, timeout=60)
            extract.wait()
            if _process_exit_code(extract) != 0:
                return {"passed": False, "exit_code": None, "execution_error": True,
                        "timed_out": False, "stdout": "verifier checkout staging failed"}
            verifier.filesystem.make_directory("/trusted")
            permissions = verifier.exec("chmod", "0700", "/trusted", timeout=10)
            permissions.wait()
            if _process_exit_code(permissions) != 0:
                return {"passed": False, "exit_code": None, "execution_error": True,
                        "timed_out": False, "stdout": "verifier directory isolation failed"}
            with tempfile.TemporaryDirectory(prefix="pi-modal-verifier-") as temporary:
                local_verifier = Path(temporary) / "grader.py"
                local_verifier.write_bytes(verifier_bytes)
                verifier.filesystem.copy_from_local(local_verifier, f"/trusted/{verifier_name}")
                for asset_name, asset_bytes in (trusted_assets or {}).items():
                    if (not isinstance(asset_name, str) or Path(asset_name).name != asset_name
                            or asset_name in {"", ".", ".."} or not isinstance(asset_bytes, bytes)
                            or len(asset_bytes) > _MAX_FILE_BYTES):
                        raise ValueError("Trusted verifier sidecars must have safe names and bounded bytes")
                    local_asset = Path(temporary) / asset_name
                    local_asset.write_bytes(asset_bytes)
                    verifier.filesystem.copy_from_local(local_asset, f"/trusted/{asset_name}")
                for relative, payload in artifacts.items():
                    remote_path = f"/workspace/{relative}"
                    if payload is None:
                        try:
                            verifier.filesystem.remove(remote_path)
                        except Exception:
                            pass
                        continue
                    with tempfile.TemporaryDirectory(prefix="pi-modal-artifact-") as item_tmp:
                        local = Path(item_tmp) / "artifact"
                        local.write_bytes(payload)
                        verifier.filesystem.copy_from_local(local, remote_path)
            argv = _substitute(verifier_argv, workspace="/workspace", check_dir="/trusted")
            return _run_modal_process(verifier, argv, cwd="/workspace",
                                      timeout_seconds=timeout_seconds)
        finally:
            verifier.terminate(wait=True)

    def run(self, *, task: Mapping[str, Any], workspace: Path, model: str, base_url: str,
            api_key: str | None = None, run_id: str | None = None,
            coach: Callable[..., str | None] | None = None,
            skill_file: Path | None = None,
            timeout_seconds: int = 300, max_cost_usd: float | None = None,
            _capture_session: bool = False) -> dict[str, Any]:
        started = time.monotonic()
        task_id = str(task.get("task_id", "unknown"))[:200]
        worker = None
        result: dict[str, Any] = {
            "task_id": task_id, "run_id": run_id, "first_pass": False, "verified": False,
            "first_public_check_passed": False, "verified_first_attempt": False, "modal_sandbox_ids": {},
            "coach_used": False, "generated_tokens": None,
            "pi_prompt_count": None,
            "wall_seconds": 0.0, "status": "error", "evidence": "",
            "artifact": {"files": {}},
            "cost_usd": None, "cost_measured": False,
            "cost_cap_enforced": False,
        }
        try:
            if skill_file is not None:
                skill_file = Path(skill_file)
                if skill_file.is_symlink() or not skill_file.is_file():
                    raise ValueError("skill_file must be a regular, non-symlink SKILL.md file")
                if skill_file.name != "SKILL.md" or not re.fullmatch(r"[a-z0-9-]{1,63}", skill_file.parent.name):
                    raise ValueError("skill_file must be skills/<lowercase-skill-name>/SKILL.md")
                skill_bytes = skill_file.read_bytes()
                skill_body = _portable_skill_body(skill_bytes)
                result["skill"] = {
                    "name": skill_file.parent.name,
                    "sha256": hashlib.sha256(skill_bytes).hexdigest(),
                    "body_sha256": hashlib.sha256(skill_body.encode("utf-8")).hexdigest(),
                    "body": skill_body,
                    "loading": "pi --append-system-prompt",
                }
            else:
                skill_body = None
            if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) \
                    or not (1 <= float(timeout_seconds) <= 600) \
                    or float(timeout_seconds) > self.sandbox_timeout_seconds:
                raise ValueError("timeout_seconds must be between 1 second and the Sandbox lifetime")
            if max_cost_usd is not None:
                if isinstance(max_cost_usd, bool) or not isinstance(max_cost_usd, (int, float)) \
                        or not (0 < float(max_cost_usd) <= 30):
                    raise ValueError("max_cost_usd must be a number greater than 0 and at most 30")
                result["max_cost_usd"] = float(max_cost_usd)
                result["cost_note"] = "Episode GPU cost is shared with the serving endpoint and is not measured per task."
            endpoint = _endpoint_domain(base_url)
            if _capture_session:
                if not self.capture_session_mode:
                    raise ValueError("OpenEnv capture sessions require capture_session_mode=True")
                if not endpoint.endswith(".modal.host"):
                    raise ValueError("OpenEnv capture sessions require an exact Modal .modal.host endpoint")
                if not isinstance(api_key, str) or len(api_key) < 32 \
                        or len(api_key) > 256 \
                        or not re.fullmatch(r"[A-Za-z0-9_-]+", api_key) \
                        or api_key.startswith(("pim1.", "wk")):
                    raise ValueError("OpenEnv capture requires a URL-safe episode session ID, not an ambient credential")
            elif not endpoint.endswith(".modal.run"):
                raise ValueError("Only exact configured Modal .modal.run inference endpoints are supported")
            if endpoint not in self.endpoint_domains:
                raise ValueError(f"Endpoint host is not in the configured allowlist: {endpoint}")
            if _capture_session:
                result["credential_scope"] = "openenv_episode_session"
                result["capture_endpoint_host"] = endpoint
            else:
                lease_claims = validate_inference_lease(api_key, model)
                result["inference_lease_expires_at"] = dt.datetime.fromtimestamp(
                    lease_claims["exp"], tz=dt.timezone.utc).isoformat()
                result["inference_lease_models"] = list(lease_claims["models"])
            workspace_input = Path(workspace)
            if workspace_input.is_symlink():
                raise ValueError("workspace root must not be a symlink")
            root = workspace_input.resolve(strict=True)
            owned = [_safe_relative(str(item)) for item in task.get("owned_paths", [])]
            if not owned or len(owned) > _MAX_OWNED_PATHS or len(set(owned)) != len(owned):
                raise ValueError(f"task.owned_paths must be a unique list of 1 to {_MAX_OWNED_PATHS} paths")
            source_scopes = None
            actor_owned = list(owned)
            if "source_scope" in task:
                if not self.allow_real_repo_workspaces or not _capture_session:
                    raise ValueError("Source scopes require preflighted real-repository capture mode")
                owned, source_scopes = _validate_source_scope(root, task, owned)
                workspace_limit = int(task["workspace_max_bytes"])
                if workspace_limit < self.max_workspace_bytes:
                    raise ValueError("source-scope workspace limit must be explicit and exceed the default limit")
            else:
                workspace_limit = self.max_workspace_bytes
            public_argv = _argv(task.get("public_check"), "public_check")
            verifier_record = task.get("verifier")
            if isinstance(verifier_record, Mapping):
                verifier_argv_raw = verifier_record.get("argv")
                verifier_path_raw = verifier_record.get("path", task.get("verifier_path"))
                verifier_hash_raw = verifier_record.get("sha256", task.get("verifier_sha256"))
            else:
                # CLI flattens validated manifests before invoking the runner.
                verifier_argv_raw = verifier_record
                verifier_path_raw = task.get("verifier_path")
                verifier_hash_raw = task.get("verifier_sha256")
            verifier_argv = _argv(verifier_argv_raw, "verifier.argv")
            if not any("{check_dir}" in arg for arg in verifier_argv):
                raise ValueError("verifier.argv must use {check_dir} for isolated staging")
            verifier_path = Path(str(verifier_path_raw or "")).resolve(strict=True)
            verifier_hash = str(verifier_hash_raw or "")
            if not verifier_path.is_file() or verifier_path.is_relative_to(root):
                raise ValueError("Trusted verifier must be a file outside the actor workspace")
            verifier_bytes = verifier_path.read_bytes()
            if hashlib.sha256(verifier_bytes).hexdigest() != verifier_hash.lower():
                raise ValueError("Trusted verifier does not match its frozen SHA-256")
            if len(verifier_bytes) > _MAX_FILE_BYTES:
                raise ValueError("Trusted verifier exceeds its size limit")
            verifier_name = verifier_path.name
            if not verifier_name or verifier_name in {".", ".."} or "/" in verifier_name or "\\" in verifier_name:
                raise ValueError("Trusted verifier must have a safe filename")
            for arg in public_argv:
                if verifier_name in arg or "{verifier}" in arg.lower():
                    raise ValueError("Public check exposes the private verifier path")
            trusted_assets: dict[str, bytes] = {}
            asset_records = task.get("verifier_assets", [])
            if asset_records:
                if not self.allow_real_repo_workspaces or not _capture_session or not isinstance(asset_records, list):
                    raise ValueError("Verifier sidecars are available only in real-repository capture mode")
                for asset in asset_records:
                    if not isinstance(asset, Mapping) or set(asset) != {"path", "name", "sha256"}:
                        raise ValueError("Trusted verifier sidecar records require path, name, and sha256")
                    name = asset["name"]
                    if (not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}
                            or name == verifier_name or name in trusted_assets):
                        raise ValueError("Trusted verifier sidecar name is unsafe or duplicated")
                    sidecar_path = Path(str(asset["path"])).resolve(strict=True)
                    if not sidecar_path.is_file() or sidecar_path.is_relative_to(root):
                        raise ValueError("Trusted verifier sidecars must be files outside the actor workspace")
                    sidecar_bytes = sidecar_path.read_bytes()
                    if (len(sidecar_bytes) > _MAX_FILE_BYTES
                            or hashlib.sha256(sidecar_bytes).hexdigest() != str(asset["sha256"]).lower()):
                        raise ValueError(f"Trusted verifier sidecar failed its frozen hash: {name}")
                    trusted_assets[name] = sidecar_bytes
            before: dict[str, bytes | None] = {}
            for relative in owned:
                path = _workspace_path(root, relative)
                before[relative] = path.read_bytes() if path.is_file() else None
            baseline_inventory = _workspace_inventory(root) if source_scopes is not None else None

            with tempfile.TemporaryDirectory(prefix="pi-modal-episode-") as temporary:
                staging = Path(temporary)
                checkout_zip = staging / "checkout.zip"
                if _archive_checkout(root, checkout_zip, exclude=set(),
                                     max_bytes=workspace_limit) <= 0:
                    raise ValueError("Workspace source snapshot is empty")
                modal_sdk = self._modal()
                worker = self._sandbox(
                    modal_sdk, endpoint_domain=endpoint,
                    timeout_seconds=min(self.sandbox_timeout_seconds,
                                         max(30, int(timeout_seconds + 30))),
                )
                object_id = getattr(worker, "object_id", None)
                if isinstance(object_id, str):
                    result["modal_sandbox_ids"]["actor"] = object_id
                worker.filesystem.copy_from_local(checkout_zip, "/tmp/checkout.zip")
                materialize = worker.exec("python3", "-c", _MATERIALIZE_CHECKOUT, timeout=60)
                materialize.wait()
                if _process_exit_code(materialize) != 0:
                    raise ModalEpisodeError("Worker checkout staging failed")
                changed_scope_paths: list[str] = list(owned)
                source_scope_outside: list[str] = []
                source_scope_metrics: dict[str, Any] = {}
                if baseline_inventory is not None and source_scopes is not None:
                    inventory_bytes = json.dumps(baseline_inventory, sort_keys=True, separators=(",", ":")).encode()
                    if len(inventory_bytes) > 4_000_000:
                        raise ValueError("Frozen workspace inventory exceeds the scope verification limit")
                    inventory_file = staging / "workspace-inventory.json"
                    inventory_file.write_bytes(inventory_bytes)
                    baseline_hash = hashlib.sha256(inventory_bytes).hexdigest()
                    worker.filesystem.copy_from_local(inventory_file, "/tmp/pi-workspace-inventory.json")
                    permissions = worker.exec("chmod", "0444", "/tmp/pi-workspace-inventory.json", timeout=10)
                    permissions.wait()
                    if _process_exit_code(permissions) != 0:
                        raise ModalEpisodeError("Could not protect the frozen source inventory")

                    def measure_source_changes() -> dict[str, Any]:
                        check = worker.exec("python3", "-c", _MEASURE_WORKSPACE_CHANGES,
                                            "/workspace", "/tmp/pi-workspace-inventory.json", baseline_hash,
                                            json.dumps(source_scopes), timeout=120)
                        check.wait()
                        raw = _read_stream_text(getattr(check, "stdout", None), 4_100_000)
                        if _process_exit_code(check) != 0 or not raw:
                            raise ModalEpisodeError("Could not measure source-scope changes")
                        try:
                            changes = json.loads(raw)
                        except json.JSONDecodeError as exc:
                            raise ModalEpisodeError("Source-scope change receipt was invalid") from exc
                        if (not isinstance(changes, dict) or changes.get("error")
                                or not isinstance(changes.get("allowed_paths"), list)
                                or not isinstance(changes.get("out_of_scope_paths"), list)
                                or not isinstance(changes.get("symlinks"), list)
                                or isinstance(changes.get("scope_file_count"), bool)
                                or not isinstance(changes.get("scope_file_count"), int)
                                or type(changes.get("max_files_exceeded")) is not bool):
                            raise ModalEpisodeError("Source-scope change receipt failed validation")
                        return changes

                    def record_source_changes(changes: Mapping[str, Any]) -> None:
                        nonlocal changed_scope_paths, source_scope_outside, source_scope_metrics
                        changed_scope_paths = list(changes["allowed_paths"])
                        source_scope_outside = list(changes["out_of_scope_paths"]) + list(changes["symlinks"])
                        source_scope_metrics = {
                            "scope_file_count": changes["scope_file_count"],
                            "max_files": changes.get("max_files"),
                            "max_files_exceeded": changes["max_files_exceeded"],
                        }
                        if changes["max_files_exceeded"]:
                            source_scope_outside.append("<source-scope-max-files-exceeded>")

                # Keep the task projection intentionally narrow; it contains no
                # verifier path, verifier argv, expected result, or hidden tests.
                public_task = {
                    "task_id": task_id,
                    "prompt": task.get("prompt", ""),
                    "owned_paths": actor_owned,
                    "public_check": public_argv,
                    "verifier": [arg.replace("{verifier}", "{check_dir}/" + verifier_name)
                                 for arg in verifier_argv],
                }
                if source_scopes is not None:
                    public_task["source_scope"] = source_scopes
                if not any("{check_dir}" in arg for arg in public_task["verifier"]):
                    public_task["verifier"].append("{check_dir}/" + verifier_name)
                original_public = list(public_argv)
                worker_verifier = list(public_task["verifier"])

                def redact(value: Any) -> str:
                    text = str(value or "")
                    return text.replace(api_key, "[REDACTED]") if api_key else text

                def remote_check(argv: Sequence[str], *, cwd: Path, timeout_seconds: float) -> Mapping[str, Any]:
                    nonlocal result, changed_scope_paths, source_scope_outside
                    if list(argv) == original_public:
                        remote_argv = _substitute(argv, workspace="/workspace", check_dir="/checks")
                        public_environment = task.get("public_environment", {})
                        if (not isinstance(public_environment, Mapping)
                                or any(not isinstance(key, str) or not isinstance(value, str)
                                       for key, value in public_environment.items())):
                            raise ValueError("public_environment must be a frozen string mapping")
                        checked = _run_modal_process(worker, remote_argv, cwd="/workspace",
                                                     timeout_seconds=timeout_seconds,
                                                     env=public_environment)
                        checked["stdout"] = redact(checked.get("stdout"))
                        checked["stderr"] = redact(checked.get("stderr"))
                        if source_scopes is not None:
                            changes = measure_source_changes()
                            record_source_changes(changes)
                            if source_scope_outside:
                                checked.update(passed=False, execution_error=True,
                                               stderr="The repair violated the frozen production-source scope or file-count limit.")
                        return checked
                    # workflow invokes its verifier check only after the worker's
                    # public retry; this dispatch uses the independent Sandbox.
                    if source_scopes is not None:
                        changes = measure_source_changes()
                        record_source_changes(changes)
                    artifacts: dict[str, bytes | None] = {}
                    total = 0
                    artifact_paths = changed_scope_paths if source_scopes is not None else owned
                    for relative in artifact_paths:
                        local = staging / "returned" / relative
                        local.parent.mkdir(parents=True, exist_ok=True)
                        payload = self._artifact(worker, relative, local)
                        has_original = relative in before
                        original_payload = before.get(relative)
                        if payload is None:
                            if has_original and original_payload is not None:
                                artifacts[relative] = None
                            continue
                        if has_original and payload == original_payload:
                            continue
                        if api_key and api_key.encode("ascii") in payload:
                            raise ModalEpisodeError("An actor artifact contained the inference lease")
                        total += len(payload)
                        if total > self.max_artifact_bytes:
                            raise ModalEpisodeError("Episode artifacts exceed the aggregate size limit")
                        artifacts[relative] = payload
                    verify_args = {
                        "archive": checkout_zip, "verifier_bytes": verifier_bytes,
                        "artifacts": artifacts, "verifier_argv": worker_verifier,
                        "verifier_name": verifier_name, "timeout_seconds": timeout_seconds,
                        "sandbox_ids": result["modal_sandbox_ids"],
                    }
                    if trusted_assets:
                        trusted = self._verify(modal_sdk, **verify_args, trusted_assets=trusted_assets)
                    else:
                        trusted = self._verify(modal_sdk, **verify_args)
                    result["artifact"] = {"files": {
                        name: ({"deleted": True} if payload is None else
                               payload.decode("utf-8") if _is_utf8(payload)
                               else {"encoding": "base64", "data": base64.b64encode(payload).decode("ascii")})
                        for name, payload in artifacts.items()
                    }}
                    result["verifier_outcome"] = {
                        "passed": trusted.get("passed") is True,
                        "exit_code": trusted.get("exit_code"),
                        "timed_out": trusted.get("timed_out") is True,
                        "execution_error": trusted.get("execution_error") is True,
                        # Never return hidden verifier output. It can contain
                        # expected values or private fixture contents.
                        "evidence": "verifier completed and its pass/fail result was recorded",
                    }
                    return trusted

                def process_factory(argv, *, cwd, env, **_kwargs):
                    return _RemotePiProcess(worker, argv, Path(cwd), env,
                                            Path(env["PI_CODING_AGENT_DIR"]), skill_file, skill_body)

                remote_coach = coach
                if coach is not None:
                    def remote_coach(coach_context: Mapping[str, Any]) -> str | None:
                        # workflow's local workspace is only the pristine
                        # controller snapshot. Replace its empty excerpts with
                        # an allowlisted, bounded snapshot from the actor.
                        safe_context = dict(coach_context)
                        excerpts = []
                        coach_budget = _MAX_COACH_CONTEXT_BYTES
                        context_paths = changed_scope_paths if source_scopes is not None else owned
                        for relative in context_paths:
                            if coach_budget <= 0:
                                break
                            file_limit = min(_MAX_COACH_FILE_BYTES, coach_budget)
                            payload = self._artifact(
                                worker, relative, staging / "coach" / relative,
                                max_bytes=file_limit, truncate=True,
                            )
                            if payload is None:
                                continue
                            coach_budget -= len(payload)
                            excerpts.append({
                                "path": relative,
                                "content": redact(payload.decode("utf-8", errors="replace"))[:3000],
                            })
                        safe_context["changed_files"] = excerpts
                        return coach(safe_context)

                episode = dict(self._workflow()(
                    task=public_task,
                    # workflow validates a real local directory; its process
                    # adapter maps this checkout to /workspace inside Modal.
                    workspace=root,
                    model=model,
                    base_url=base_url,
                    coach=remote_coach,
                    api_key=api_key,
                    timeout_seconds=max(1, timeout_seconds - (time.monotonic() - started)),
                    check_runner=remote_check,
                    pi_executable=("pi",),
                    process_factory=process_factory,
                ))
                if source_scopes is not None:
                    changes = measure_source_changes()
                    record_source_changes(changes)
                    if source_scope_outside:
                        episode.update(status="rejected", verified=False,
                                       error_kind="out_of_scope_edit",
                                       error="The repair violated the frozen production-source scope or file-count limit.")
                result["first_pass"] = episode.get("first_pass") is True
                result["first_public_check_passed"] = result["first_pass"]
                result["verified"] = episode.get("verified") is True
                result["coach_used"] = episode.get("coach_used") is True
                # Count only settled workflow prompt turns: one initial Pi
                # response and, when the callback reports it used, one Pi
                # response after the coach. Tool-follow-up model requests are
                # captured separately by OpenEnv and are not outer prompts.
                first_prompt_settled = episode.get("first_turn_settled") is True
                result["first_pi_prompt_settled"] = first_prompt_settled
                result["coach_prompt_settled"] = result["coach_used"]
                result["pi_prompt_count"] = int(first_prompt_settled) + int(result["coach_used"])
                result["verified_first_attempt"] = result["verified"] and not result["coach_used"]
                tokens = episode.get("generated_tokens")
                result["generated_tokens"] = tokens if isinstance(tokens, int) and tokens >= 0 else None
                result["status"] = episode.get("status", "failed")
                if episode.get("error_kind"):
                    result["error_kind"] = episode["error_kind"]
                public_checks = episode.get("public_checks", [])
                result["public_check_outcomes"] = [
                    {"passed": row.get("passed") is True,
                     "exit_code": row.get("exit_code"),
                     "timed_out": row.get("timed_out") is True,
                     "execution_error": row.get("execution_error") is True,
                     "stdout": str(row.get("stdout", ""))[-_MAX_CHECK_OUTPUT:],
                     "stderr": str(row.get("stderr", ""))[-_MAX_CHECK_OUTPUT:]}
                    for row in public_checks if isinstance(row, Mapping)
                ]
                result["tool_outcomes"] = _tool_outcomes(episode.get("events", []))
                intervals = episode.get("provider_request_intervals", [])
                result["provider_request_intervals"] = [
                    {key: float(row[key]) for key in ("start_monotonic", "end_monotonic", "duration_seconds")
                     if isinstance(row, Mapping) and isinstance(row.get(key), (int, float))}
                    for row in intervals if isinstance(row, Mapping)
                ] if isinstance(intervals, list) else []
                result["provider_stream_overlap_seconds"] = episode.get("provider_overlap_seconds")
                result["time_to_first_tool_call_seconds"] = episode.get("time_to_first_tool_call_seconds")
                result["post_tool_wait_seconds"] = episode.get("post_tool_wait_seconds", [])
                result["tool_timing_basis"] = episode.get("tool_timing_basis")
                result["evidence"] = redact(episode.get("error"))[-_MAX_EVIDENCE_CHARS:]
                if source_scopes is not None:
                    result["source_scope_outcome"] = {
                        "changed_source_files": changed_scope_paths,
                        "out_of_scope_changes": source_scope_outside,
                        **source_scope_metrics,
                        "passed": not source_scope_outside,
                    }
                if "verifier_outcome" not in result:
                    result["verifier_outcome"] = {
                        "passed": result["verified"], "exit_code": None,
                        "timed_out": False, "execution_error": False, "evidence": "",
                    }
        except Exception as error:
            # Exception strings can contain URLs, request headers, or credentials.
            result["status"] = "error"
            result["evidence"] = f"{type(error).__name__}: episode did not complete"
        finally:
            if worker is not None:
                try:
                    worker.terminate(wait=True)
                except Exception:
                    pass
            result["wall_seconds"] = round(time.monotonic() - started, 3)
        return result

    def run_training_episode(self, *, task: Mapping[str, Any], workspace: Path,
                             model: str, capture_base_url: str,
                             capture_session_id: str,
                             coach: Callable[..., str | None] | None = None,
                             timeout_seconds: int = 300) -> dict[str, Any]:
        """Run Pi against a single OpenEnv capture session for training.

        The controller passes the session ID as Pi's OpenAI-compatible API
        key. The ID is a narrowly scoped capability for this capture session;
        no Modal workspace token, endpoint lease, or admin token is accepted
        by this path. The trusted verifier remains controller-owned and is
        executed in the separate blocked-network Sandbox by ``run``.
        """
        if not self.capture_session_mode:
            raise ValueError("Construct this runner with capture_session_mode=True for training")
        parsed = urlparse(capture_base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment
                or parsed.port not in (None, 443)):
            raise ValueError("Capture base URL must be an HTTPS Modal host root without credentials or path")
        host = parsed.hostname.lower().rstrip(".")
        if not host.endswith(".modal.host"):
            raise ValueError("Training capture URL must use an exact Modal .modal.host hostname")
        if not isinstance(capture_session_id, str) or len(capture_session_id) < 32 \
                or len(capture_session_id) > 256 \
                or not re.fullmatch(r"[A-Za-z0-9_-]+", capture_session_id) \
                or capture_session_id.startswith(("pim1.", "wk")):
            raise ValueError("Capture session ID must be a URL-safe, episode-scoped random capability")
        return self.run(
            task=task, workspace=workspace, model=model,
            base_url=f"https://{host}/v1", api_key=capture_session_id,
            coach=coach, timeout_seconds=timeout_seconds,
            _capture_session=True,
        )


def _is_utf8(payload: bytes) -> bool:
    try:
        payload.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _tool_outcomes(events: Any) -> list[dict[str, Any]]:
    """Keep tool telemetry useful without copying arbitrary tool arguments/results."""
    if not isinstance(events, list):
        return []
    outcomes: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, Mapping):
            continue
        event_type = str(event.get("type", ""))
        if "tool" not in event_type.lower():
            continue
        row: dict[str, Any] = {"type": event_type[:80]}
        for key in ("toolName", "tool_name", "name", "status", "isError"):
            value = event.get(key)
            if isinstance(value, (str, bool, int)):
                row[key] = value if not isinstance(value, str) else value[:100]
        outcomes.append(row)
        if len(outcomes) >= 100:
            break
    return outcomes
