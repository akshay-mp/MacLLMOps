"""Shared security primitives for the macOS app bridge and connectors.

Pure standard library: secret redaction, strict loopback URL validation,
workspace boundary enforcement, constant-time bearer verification, and
0o600 append-only audit logging.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
from typing import Any
from urllib.parse import urlsplit


_AUDIT_LOCK = threading.Lock()
_AUDIT_MAX_BYTES = 512 * 1024
_AUDIT_KEEP_LINES = 500
_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}
_MAX_SECRET_LEN = 4096


def path_lock(path: Path) -> threading.RLock:
    """Return a reentrant process-local lock keyed by resolved file path."""
    key = Path(path).expanduser().resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock

_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})

_SECRET_PATTERNS = (
    # Authorization headers
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"',;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    # Common provider key prefixes
    (re.compile(r"\b(sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,})\b"), "[REDACTED]"),
    (re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "[REDACTED]"),
    (re.compile(r"\b(AIza[0-9A-Za-z_-]{20,})\b"), "[REDACTED]"),
    (re.compile(r"\b(xox[baprs]-[A-Za-z0-9-]{16,})\b"), "[REDACTED]"),
    # Generic key=value / JSON field assignments
    (
        re.compile(
            r"(?i)([\"']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"auth[_-]?token|client[_-]?secret|password|secret|token)[\"']?\s*[:=]\s*[\"']?)"
            r"([^\s\"',;}]{4,})"
        ),
        r"\1[REDACTED]",
    ),
)

_SENSITIVE_DIR_NAMES = frozenset({".ssh", ".aws", ".gnupg", ".kube", ".netrc"})
_FORBIDDEN_ROOTS = (
    Path("/"),
    Path("/System"),
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/etc"),
    Path("/private/etc"),
    Path("/Library"),
    Path("/var"),
)


def generate_token(num_bytes: int = 32) -> str:
    """Return a URL-safe CSPRNG token (default 256 bits)."""
    return secrets.token_urlsafe(num_bytes)


def verify_bearer(authorization_header: str | None, expected_token: str) -> bool:
    """Constant-time verification of an Authorization: Bearer <token> header."""
    if not authorization_header or not expected_token:
        return False
    if len(authorization_header) > _MAX_SECRET_LEN:
        return False
    parts = authorization_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    presented = parts[1].strip()
    if not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8"))


def redact_secrets(value: Any, extra_secrets: tuple[str, ...] = ()) -> str:
    """Scrub tokens, API keys, and explicit runtime secrets from text."""
    text = str(value)
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_structure(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact strings and sensitive-named dict values."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if re.search(
                r"(?i)(?:^|_|-)(?:(?:auth|access|refresh|api|session|bearer)[_-]?token|token|"
                r"secret|client_?secret|password|api_?key|apikey|private_?key|authorization|bearer)(?:$|_|-)",
                key_str,
            ) and not re.search(r"(?i)(?:budget|count|tokens|limit|used|rate|per_second)", key_str):
                result[key_str] = "[REDACTED]" if item else item
            else:
                result[key_str] = redact_structure(item, extra_secrets)
        return result
    if isinstance(value, list):
        return [redact_structure(item, extra_secrets) for item in value]
    return value


def is_loopback_host(host: str | None) -> bool:
    """True strictly for 127.0.0.1, ::1, localhost, or numeric loopback IP."""
    if not host:
        return False
    cleaned = host.strip().lower().strip("[]")
    if cleaned in _LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_loopback_url(url: str, *, allow_empty_path: bool = True) -> str:
    """Validate that a URL uses http/https and strictly targets loopback.

    Rejects credentials embedded in URLs, fragments, and non-loopback hosts.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a nonempty string")
    raw = url.strip()
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme {parts.scheme!r}; only http/https allowed")
    if parts.username is not None or parts.password is not None:
        raise ValueError("Credentials in URLs are not allowed")
    if parts.fragment:
        raise ValueError("URL fragments are not allowed")
    if not is_loopback_host(parts.hostname):
        raise ValueError(
            f"Non-loopback host {parts.hostname!r} refused; only 127.0.0.1, localhost, or ::1 allowed"
        )
    if parts.port is not None and not (1 <= parts.port <= 65535):
        raise ValueError(f"Invalid port: {parts.port}")
    if not allow_empty_path and not parts.path:
        raise ValueError("URL path is required")
    return raw.rstrip("/") if parts.path in {"", "/"} else raw


def validate_host_header(host_header: str | None, bound_port: int) -> bool:
    """Anti-DNS-rebinding check for Host headers on the loopback bridge."""
    if not host_header:
        return False
    allowed = {
        f"127.0.0.1:{bound_port}",
        f"localhost:{bound_port}",
        f"[::1]:{bound_port}",
    }
    return host_header.strip().lower() in allowed


def validate_origin_header(origin_header: str | None) -> bool:
    """Anti-CSRF check: absent (native URLSession) or strictly loopback origin."""
    if origin_header is None or origin_header == "":
        return True
    try:
        parts = urlsplit(origin_header.strip())
    except ValueError:
        return False
    if parts.scheme not in {"http", "https"}:
        return False
    return is_loopback_host(parts.hostname)


def validate_workspace_path(path: str | Path, *, state_dir: Path | None = None) -> Path:
    """Validate that a user-selected project workspace is safe and non-system.

    Rejects missing paths, files, symlinks at the target itself, system roots,
    sensitive credential directories (~/.ssh, ~/.aws, etc.), and overlap with
    the harness state directory.
    """
    raw = Path(path).expanduser()
    if not raw.exists():
        raise ValueError(f"Workspace path does not exist: {raw}")
    if raw.is_symlink():
        raise ValueError(f"Workspace path cannot be a symlink: {raw}")
    resolved = raw.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"Workspace path must be a directory: {resolved}")
    for forbidden in _FORBIDDEN_ROOTS:
        if resolved == forbidden:
            raise ValueError(f"System directory cannot be used as a workspace: {resolved}")
    home = Path.home().resolve()
    if resolved == home:
        raise ValueError("Home directory root cannot be used directly as a workspace; choose a project folder")
    for part in resolved.parts:
        if part in _SENSITIVE_DIR_NAMES:
            raise ValueError(f"Sensitive directory ({part}) cannot be used as a workspace")
    if state_dir is not None:
        state_resolved = Path(state_dir).expanduser().resolve()
        if resolved == state_resolved or resolved.is_relative_to(state_resolved) or state_resolved.is_relative_to(resolved):
            raise ValueError("Workspace directory and harness state directory must be separate")
    return resolved


def ensure_private_dir(path: Path) -> Path:
    """Create a directory with mode 0o700 and tighten permissions if owned."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def write_atomic_json(
    path: Path,
    value: Any,
    *,
    chmod_parent: bool = False,
    file_mode: int = 0o644,
) -> None:
    """Atomically write JSON without colliding across concurrent threads.

    Set ``chmod_parent=True`` only for harness-owned private directories, never
    for user project directories.
    """
    if chmod_parent:
        ensure_private_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, file_mode)
        os.replace(tmp, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_private_json(path: Path, value: Any) -> None:
    """Atomically write JSON with 0o600 permissions inside a 0o700 directory."""
    write_atomic_json(path, value, chmod_parent=True, file_mode=0o600)


class AuditLogger:
    """Append-only 0o600 JSONL security audit logger with automatic redaction."""

    def __init__(self, state_dir: Path, filename: str = "security-audit.jsonl") -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / filename

    def log(
        self,
        event: str,
        *,
        outcome: str = "ok",
        actor: str = "mac-app",
        target: str | None = None,
        details: dict[str, Any] | None = None,
        extra_secrets: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": str(event),
            "outcome": str(outcome),
            "actor": str(actor),
        }
        if target:
            entry["target"] = redact_secrets(target, extra_secrets)
        if details:
            entry["details"] = redact_structure(details, extra_secrets)
        line = json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
        with _AUDIT_LOCK:
            ensure_private_dir(self.state_dir)
            try:
                if self.path.is_file() and self.path.stat().st_size > _AUDIT_MAX_BYTES:
                    existing = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
                    kept = existing[-_AUDIT_KEEP_LINES:]
                    fd_rot, tmp_name = tempfile.mkstemp(dir=self.state_dir, prefix=".audit.", suffix=".tmp")
                    tmp_rot = Path(tmp_name)
                    try:
                        with os.fdopen(fd_rot, "w", encoding="utf-8") as handle:
                            handle.write("\n".join(kept) + ("\n" if kept else ""))
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.chmod(tmp_rot, 0o600)
                        os.replace(tmp_rot, self.path)
                    except BaseException:
                        tmp_rot.unlink(missing_ok=True)
            except OSError:
                pass
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            fd = os.open(self.path, flags, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        return entry

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        items: list[dict[str, Any]] = []
        for raw in reversed(lines[-max(1, min(limit, 500)):]):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    items.append(redact_structure(parsed))
            except ValueError:
                continue
        return items
