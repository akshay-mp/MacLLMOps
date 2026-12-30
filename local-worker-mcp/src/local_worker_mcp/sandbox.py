"""Path sandboxing, immutable-test guard, per-repo locking, and crash-safe rollback."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from local_worker_mcp.db import LocalWorkerDB

logger = logging.getLogger(__name__)

_SECRET_PATTERNS = (
    re.compile(r"(^|/)\.git(/|$)"),
    re.compile(r"(^|/)\.env(\.|$)"),
    re.compile(r"\.(pem|key|p12|pfx)$", re.IGNORECASE),
    re.compile(r"(^|/)id_(rsa|ed25519|ecdsa)(\.pub)?$"),
)

_TEST_PATH_PATTERNS = (
    re.compile(r"(^|/)tests?(/|$)"),
    re.compile(r"(^|/)test_[^/]+\.py$"),
    re.compile(r"_test\.py$"),
)


class SandboxViolationError(ValueError):
    """Raised when a file path violates containment, secret, or test-edit rules."""


class RollbackConflictError(RuntimeError):
    """Raised when an external edit modified a file before rollback."""


def sha256_bytes(data: bytes) -> str:
    """Compute hex SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str | None) -> str | None:
    """Compute hex SHA-256 of UTF-8 text or return None."""
    if text is None:
        return None
    return sha256_bytes(text.encode("utf-8"))


def is_test_path(rel_path: str) -> bool:
    """Return True if relative path looks like a test file."""
    norm = rel_path.replace("\\", "/")
    return any(p.search(norm) for p in _TEST_PATH_PATTERNS)


def _check_secret_path(rel_path: str) -> None:
    norm = rel_path.replace("\\", "/")
    if any(p.search(norm) for p in _SECRET_PATTERNS):
        raise SandboxViolationError(f"Access denied to protected/secret path: {rel_path}")


def resolve_safe_path(root: Path, rel_path: str) -> tuple[str, Path]:
    """Validate relative path against canonical `root`, rejecting traversal and symlinks."""
    if not rel_path or os.path.isabs(rel_path):
        raise SandboxViolationError(f"Path must be non-empty relative path: {rel_path!r}")
    root_resolved = root.resolve()
    raw_parts = Path(rel_path).parts
    if ".." in raw_parts:
        raise SandboxViolationError(f"Path traversal ('..') denied: {rel_path}")

    # Check symlink components from root down to target
    cursor = root_resolved
    for part in raw_parts:
        if part in ("", "."):
            continue
        cursor = cursor / part
        if cursor.is_symlink():
            raise SandboxViolationError(f"Symlink escape denied at component: {cursor}")

    candidate = (root_resolved / rel_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise SandboxViolationError(f"Path escapes working_dir: {rel_path}")

    canonical_rel = candidate.relative_to(root_resolved).as_posix()
    _check_secret_path(canonical_rel)
    return canonical_rel, candidate


def validate_task_paths(
    *,
    working_dir: Path,
    files: list[str],
    read_only_files: list[str],
    allow_test_edits: bool,
) -> tuple[Path, list[str], list[str]]:
    """Validate working_dir, editable files, read-only files, and test-edit guard."""
    if not working_dir.exists() or not working_dir.is_dir():
        raise SandboxViolationError(f"working_dir does not exist or is not a dir: {working_dir}")
    root_resolved = working_dir.resolve()

    resolved_editable: list[str] = []
    seen: set[str] = set()
    for rel in files:
        norm, _ = resolve_safe_path(root_resolved, rel)
        if not allow_test_edits and is_test_path(norm):
            raise SandboxViolationError(
                f"Immutable-test guard blocked edit to test path '{norm}' "
                "(pass allow_test_edits=True to permit)."
            )
        if norm not in seen:
            seen.add(norm)
            resolved_editable.append(norm)

    resolved_ro: list[str] = []
    seen_ro: set[str] = set()
    for rel in read_only_files:
        norm, full = resolve_safe_path(root_resolved, rel)
        if not full.exists() or not full.is_file():
            raise SandboxViolationError(f"read_only_file does not exist: {rel}")
        if norm not in seen_ro and norm not in seen:
            seen_ro.add(norm)
            resolved_ro.append(norm)

    return root_resolved, resolved_editable, resolved_ro


@contextmanager
def repo_lock(working_dir: Path, lock_dir: Path) -> Iterator[None]:
    """Acquire an exclusive per-repo flock to prevent concurrent snapshot corruption."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(working_dir.resolve()).encode("utf-8")).hexdigest()[:16]
    lock_file = lock_dir / f"{digest}.lock"
    with lock_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def snapshot_files(
    root: Path, rel_paths: list[str]
) -> tuple[dict[str, str | None], dict[str, str | None], dict[str, int | None]]:
    """Read target files into memory with sha256 digests and POSIX file modes."""
    contents: dict[str, str | None] = {}
    hashes: dict[str, str | None] = {}
    modes: dict[str, int | None] = {}
    for rel in rel_paths:
        target = root / rel
        if target.exists():
            raw = target.read_bytes()
            text = raw.decode("utf-8")
            contents[rel] = text
            hashes[rel] = sha256_bytes(raw)
            modes[rel] = target.stat().st_mode & 0o777
        else:
            contents[rel] = None
            hashes[rel] = None
            modes[rel] = None
    return contents, hashes, modes


def _atomic_write_bytes(target: Path, data: bytes, mode: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".lw_tmp_")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_files(
    root: Path,
    new_contents: dict[str, str],
    modes: dict[str, int | None] | None = None,
) -> dict[str, str | None]:
    """Atomically write updated contents and return resulting sha256 digests."""
    written_hashes: dict[str, str | None] = {}
    for rel, content in new_contents.items():
        target = root / rel
        raw = content.encode("utf-8")
        mode = modes.get(rel) if modes else None
        _atomic_write_bytes(target, raw, mode=mode)
        written_hashes[rel] = sha256_bytes(raw)
    return written_hashes


def rollback_files(
    *,
    root: Path,
    base_snapshot: dict[str, str | None],
    expected_written_sha256: dict[str, str | None] | None = None,
    base_modes: dict[str, int | None] | None = None,
) -> None:
    """Restore base snapshot atomically after verifying no external edits occurred."""
    conflicts: list[str] = []
    if expected_written_sha256:
        for rel, expected_hash in expected_written_sha256.items():
            target = root / rel
            current_hash = sha256_bytes(target.read_bytes()) if target.exists() else None
            if current_hash != expected_hash:
                conflicts.append(
                    f"{rel} (expected sha={expected_hash}, found sha={current_hash})"
                )
    if conflicts:
        raise RollbackConflictError(
            "Refusing to clobber externally modified files during rollback: "
            + "; ".join(conflicts)
        )

    for rel, original_text in base_snapshot.items():
        target = root / rel
        if original_text is None:
            if target.exists():
                target.unlink()
        else:
            mode = base_modes.get(rel) if base_modes else None
            _atomic_write_bytes(target, original_text.encode("utf-8"), mode=mode)


def recover_dirty_tasks(db: LocalWorkerDB) -> list[str]:
    """Recover any orphaned tasks with dirty_rollback_pending=1 on startup."""
    recovered: list[str] = []
    for task in db.get_dirty_tasks():
        task_id = str(task["task_id"])
        root = Path(str(task["repo_path"]))
        base_snapshot = json.loads(str(task["base_files_snapshot_json"]))
        written_raw = task.get("worker_written_sha256_json")
        expected_written = json.loads(str(written_raw)) if written_raw else None
        try:
            if root.exists():
                rollback_files(
                    root=root,
                    base_snapshot=base_snapshot,
                    expected_written_sha256=expected_written,
                )
            db.clear_dirty_rollback(task_id)
            recovered.append(task_id)
        except RollbackConflictError as exc:
            logger.warning("Startup dirty-task recovery conflict for %s: %s", task_id, exc)
            db.clear_dirty_rollback(task_id)
    return recovered
