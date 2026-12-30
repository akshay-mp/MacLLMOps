"""Local records used by CLI and operator tooling."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from contextlib import contextmanager

MODEL_LOCK_DIR = Path.home() / ".local/state/mac-agent-harness"


def run_path(state, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id):
        raise ValueError("Run ID must be a single name of at most 96 characters")
    path = state / "runs" / run_id
    if path.is_symlink():
        raise ValueError("A run directory cannot be a symbolic link")
    return path


def write_record(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, default=str, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def exclusive_runtime(state):
    # All run directories on this machine share the same local GPU.
    lock_dir = MODEL_LOCK_DIR
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (lock_dir / "model.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another local harness owns the GPU. Use status to inspect its run.") from None
        try:
            from .runtime import wait_for_supervised_children
            wait_for_supervised_children(MODEL_LOCK_DIR)
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def app_digest(root):
    """Fingerprint the code and static inputs used by a PDF verification."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(s in {"data", ".git", "__pycache__", ".opencode"} for s in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in a PDF candidate: {relative}")
        if path.is_file() and path.suffix not in {".log", ".pyc"}:
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
