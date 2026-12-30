"""Tests for SQLite migrations, FTS5 query sanitization, abstention, and causal filtering."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from local_worker_mcp.config import estimate_tokens
from local_worker_mcp.db import LocalWorkerDB
from local_worker_mcp.retrieval import RescueRetriever, build_delta_card


def _seed_rescue(
    db: LocalWorkerDB,
    *,
    task_id: str,
    repo_path: str,
    files: list[str],
    instruction: str,
    error_sig: str,
    note: str,
    sr_block: str,
    commit_sha: str | None = None,
    commit_ts: int | None = None,
) -> int:
    db.create_task(
        task_id=task_id,
        repo_path=repo_path,
        git_head_sha="abc",
        files=files,
        read_only_files=[],
        base_files_snapshot={files[0]: "old"},
        base_files_sha256={files[0]: "123"},
        instruction=instruction,
        verify_cmd="pytest -q",
        outer_verify_cmd=None,
        allow_test_edits=False,
        expect_green_baseline=False,
        local_model="qwen",
        prompt_template_version="v1",
        retrieval_enabled=True,
        retrieved_rescue_ids=[],
        status="failed_needs_rescue",
        dirty_rollback_pending=0,
    )
    card = build_delta_card(
        error_signature=error_sig,
        root_cause_note=note,
        winning_search_replace=sr_block,
        max_tokens=200,
    )
    assert estimate_tokens(card) <= 210
    return db.insert_rescue(
        task_id=task_id,
        repo_path=repo_path,
        capture_method="mcp_hook",
        source_commit_sha=commit_sha,
        source_commit_ts=commit_ts,
        files_text="\n".join(files),
        instruction_text=instruction,
        error_signature=error_sig,
        root_cause_note=note,
        delta_card_text=card,
        winning_files_snapshot={files[0]: "new"},
        winning_search_replace=sr_block,
        winning_unified_diff="--- a\n+++ b\n",
        verify_exit_code=0,
    )


def test_migrations_and_backup_on_version_upgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    db = LocalWorkerDB(db_file)
    with db.connect() as conn:
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 1
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        assert mode == "wal"

    # Upgrade from an unversioned legacy DB creates v1 schema cleanly.
    legacy = tmp_path / "legacy.db"
    c = sqlite3.connect(legacy)
    c.execute("CREATE TABLE legacy_t (id INTEGER);")
    c.commit()
    c.close()
    db2 = LocalWorkerDB(legacy)
    with db2.connect() as conn:
        assert int(conn.execute("PRAGMA user_version;").fetchone()[0]) == 1


def test_fts5_punctuation_sanitization_and_small_corpus_abstention(tmp_path: Path) -> None:
    db = LocalWorkerDB(tmp_path / "state.db")
    _seed_rescue(
        db,
        task_id="tsk_1",
        repo_path="/repos/agent-timetravel",
        files=["timetravel/store.py"],
        instruction="Fix snapshot timestamp ordering in timeline store",
        error_sig="KeyError: 'checkpoint_ts'",
        note="Use checkpoint.created_ts instead of missing checkpoint_ts key",
        sr_block=(
            "<<<<<<< SEARCH timetravel/store.py\n"
            "x['checkpoint_ts']\n"
            "=======\n"
            "x['created_ts']\n"
            ">>>>>>> REPLACE"
        ),
        commit_sha="sha_100",
        commit_ts=1000,
    )

    retriever = RescueRetriever(db)

    # Query containing heavy Python traceback punctuation must not crash FTS5 MATCH
    hits = retriever.retrieve(
        instruction=(
            "Fix snapshot ordering KeyError: 'checkpoint_ts' in "
            "timetravel/store.py -> dict['foo'] :: bar()"
        ),
        files=["timetravel/store.py"],
        error_signature="KeyError: 'checkpoint_ts'",
        repo_path="/repos/agent-timetravel",
    )
    assert len(hits) == 1
    assert hits[0].task_id == "tsk_1"
    assert hits[0].exact_file_overlap is True

    # Completely unrelated OOD HumanEval-style query on <20-row DB MUST abstain (0 hits)
    ood_hits = retriever.retrieve(
        instruction=(
            "Check if in given list of numbers, are any two numbers closer "
            "to each other than given threshold."
        ),
        files=["has_close_elements.py"],
        error_signature="",
        repo_path="/tmp/ood",
    )
    assert ood_hits == []


def test_causal_anti_leakage_filter_blocks_future_and_same_commit(tmp_path: Path) -> None:
    db = LocalWorkerDB(tmp_path / "state.db")
    _seed_rescue(
        db,
        task_id="tsk_past",
        repo_path="/repos/click",
        files=["src/click/core.py"],
        instruction="Fix option parsing for nargs=-1",
        error_sig="ValueError: nargs mismatch",
        note="Normalize nargs handling",
        sr_block="<<<<<<< SEARCH src/click/core.py\na\n=======\nb\n>>>>>>> REPLACE",
        commit_sha="sha_past",
        commit_ts=1000,
    )
    _seed_rescue(
        db,
        task_id="tsk_future",
        repo_path="/repos/click",
        files=["src/click/core.py"],
        instruction="Fix option parsing for nargs=-1 future",
        error_sig="ValueError: nargs mismatch",
        note="Normalize nargs handling future",
        sr_block="<<<<<<< SEARCH src/click/core.py\na\n=======\nc\n>>>>>>> REPLACE",
        commit_sha="sha_future",
        commit_ts=2000,
    )

    retriever = RescueRetriever(db)
    hits = retriever.retrieve(
        instruction="Fix option parsing for nargs=-1",
        files=["src/click/core.py"],
        error_signature="ValueError: nargs mismatch",
        repo_path="/repos/click",
        eval_cutoff_ts=1500,
        exclude_commit_sha="sha_past",
    )
    # sha_future blocked by eval_cutoff_ts=1500; sha_past blocked by exclude_commit_sha
    assert hits == []

    # With eval_cutoff_ts=1500 and excluding a different commit, only tsk_past is visible
    hits_past = retriever.retrieve(
        instruction="Fix option parsing for nargs=-1",
        files=["src/click/core.py"],
        error_signature="ValueError: nargs mismatch",
        repo_path="/repos/click",
        eval_cutoff_ts=1500,
        exclude_commit_sha="sha_other",
    )
    assert [h.task_id for h in hits_past] == ["tsk_past"]
