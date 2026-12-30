"""Tests for path sandboxing, immutable-test guard, atomic rollback, and crash recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.sandbox import (
    RollbackConflictError,
    SandboxViolationError,
    atomic_write_files,
    recover_dirty_tasks,
    rollback_files,
    snapshot_files,
    validate_task_paths,
)


def test_sandbox_denies_traversal_symlinks_secrets_and_tests(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text("assert True\n", encoding="utf-8")

    outside = tmp_path.parent / "outside_secret.py"
    outside.write_text("y = 2\n", encoding="utf-8")
    symlink_path = tmp_path / "link.py"
    symlink_path.symlink_to(outside)

    with pytest.raises(SandboxViolationError, match="traversal"):
        validate_task_paths(
            working_dir=tmp_path,
            files=["../outside_secret.py"],
            read_only_files=[],
            allow_test_edits=False,
        )

    with pytest.raises(SandboxViolationError, match="Symlink escape"):
        validate_task_paths(
            working_dir=tmp_path, files=["link.py"], read_only_files=[], allow_test_edits=False
        )

    with pytest.raises(SandboxViolationError, match="protected/secret"):
        validate_task_paths(
            working_dir=tmp_path, files=[".env"], read_only_files=[], allow_test_edits=False
        )

    with pytest.raises(SandboxViolationError, match="Immutable-test guard"):
        validate_task_paths(
            working_dir=tmp_path,
            files=["tests/test_app.py"],
            read_only_files=[],
            allow_test_edits=False,
        )

    # Allowed when allow_test_edits=True
    _, ed, _ = validate_task_paths(
        working_dir=tmp_path,
        files=["tests/test_app.py"],
        read_only_files=[],
        allow_test_edits=True,
    )
    assert ed == ["tests/test_app.py"]


def test_atomic_rollback_and_external_edit_conflict(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("val = 1\n", encoding="utf-8")

    snap, _, modes = snapshot_files(tmp_path, ["mod.py", "new_file.py"])
    written_hashes = atomic_write_files(
        tmp_path,
        {"mod.py": "val = 2\n", "new_file.py": "created = True\n"},
        modes=modes,
    )
    assert target.read_text(encoding="utf-8") == "val = 2\n"
    assert (tmp_path / "new_file.py").exists()

    # Clean rollback restores mod.py and deletes new_file.py
    rollback_files(
        root=tmp_path,
        base_snapshot=snap,
        expected_written_sha256=written_hashes,
        base_modes=modes,
    )
    assert target.read_text(encoding="utf-8") == "val = 1\n"
    assert not (tmp_path / "new_file.py").exists()

    # External modification after worker write triggers RollbackConflictError
    written_hashes2 = atomic_write_files(tmp_path, {"mod.py": "val = 3\n"}, modes=modes)
    target.write_text("val = 999  # user edit\n", encoding="utf-8")
    with pytest.raises(RollbackConflictError, match="externally modified"):
        rollback_files(
            root=tmp_path,
            base_snapshot={"mod.py": "val = 1\n"},
            expected_written_sha256=written_hashes2,
            base_modes=modes,
        )
    assert "user edit" in target.read_text(encoding="utf-8")


def test_startup_crash_recovery_rolls_back_dirty_task(tmp_path: Path) -> None:
    db = LocalWorkerDB(tmp_path / "state.db")
    repo = tmp_path / "repo"
    repo.mkdir()
    mod = repo / "app.py"
    mod.write_text("orig = 1\n", encoding="utf-8")

    snap, sha, modes = snapshot_files(repo, ["app.py"])
    db.create_task(
        task_id="tsk_crash",
        repo_path=str(repo),
        git_head_sha="NO_GIT",
        files=["app.py"],
        read_only_files=[],
        base_files_snapshot=snap,
        base_files_sha256=sha,
        instruction="fix",
        verify_cmd="pytest",
        outer_verify_cmd=None,
        allow_test_edits=False,
        expect_green_baseline=False,
        local_model="m",
        prompt_template_version="v1",
        retrieval_enabled=True,
        retrieved_rescue_ids=[],
        status="running",
        dirty_rollback_pending=1,
    )
    written = atomic_write_files(repo, {"app.py": "broken = 2\n"}, modes=modes)
    db.update_worker_written_hashes("tsk_crash", written)

    recovered = recover_dirty_tasks(db)
    assert recovered == ["tsk_crash"]
    assert mod.read_text(encoding="utf-8") == "orig = 1\n"
    assert db.get_dirty_tasks() == []
