"""Stage exact source snapshots without editing the source checkout."""

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from . import tasks


def _git_source(source: Path, revision: str, destination: Path) -> None:
    revision = revision.lower()
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode or Path(result.stdout.strip()).resolve() != source:
        raise ValueError("A commit-pinned task requires a local Git repository root.")
    resolved = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--verify", f"{revision}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode or resolved.stdout.strip() != revision:
        raise ValueError("The task's pinned commit is unavailable in the source repository.")

    with tempfile.TemporaryFile() as archive:
        result = subprocess.run(
            ["git", "-C", str(source), "archive", "--format=tar", revision],
            stdout=archive,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode:
            raise RuntimeError("Git could not archive the pinned commit.")
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as tree:
            members = tree.getmembers()
            for member in members:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
                    raise ValueError(f"Unsafe archived path: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Only files and directories can be staged: {member.name}")
            tree.extractall(destination, members=members, filter="data")


def stage_snapshot(source: Path, revision: dict, destination: Path) -> Path:
    """Return a new writable checkout tied to an immutable task revision."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"Task source must be a directory: {source}")
    source = source.resolve(strict=True)
    destination = destination.absolute()
    if destination.resolve().is_relative_to(source):
        raise ValueError("The staged checkout must be outside the source snapshot.")
    if "commit" in revision:
        destination.mkdir()
        try:
            _git_source(source, revision["commit"], destination)
        except BaseException:
            shutil.rmtree(destination)
            raise
    else:
        expected = revision["content_sha256"].lower()
        if tasks.workspace_digest(source) != expected:
            raise ValueError("The source snapshot does not match the frozen content digest.")
        try:
            shutil.copytree(source, destination, symlinks=True,
                            ignore=shutil.ignore_patterns(*tasks.SNAPSHOT_IGNORED_DIRS))
        except FileExistsError:
            raise
        except BaseException:
            if destination.is_dir():
                shutil.rmtree(destination)
            raise
        try:
            if tasks.workspace_digest(destination) != expected:
                raise ValueError("The staged snapshot does not match the frozen content digest.")
        except BaseException:
            shutil.rmtree(destination)
            raise
    return destination
