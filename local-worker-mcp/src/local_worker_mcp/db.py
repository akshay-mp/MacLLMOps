"""SQLite telemetry, rescue store, and forward-only schema migrations."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    repo_path TEXT NOT NULL,
    git_head_sha TEXT NOT NULL,
    files_json TEXT NOT NULL,
    read_only_files_json TEXT NOT NULL,
    base_files_snapshot_json TEXT NOT NULL,
    base_files_sha256_json TEXT NOT NULL,
    worker_written_sha256_json TEXT,
    instruction TEXT NOT NULL,
    verify_cmd TEXT NOT NULL,
    outer_verify_cmd TEXT,
    allow_test_edits INTEGER NOT NULL DEFAULT 0,
    expect_green_baseline INTEGER NOT NULL DEFAULT 0,
    local_model TEXT NOT NULL,
    prompt_template_version TEXT NOT NULL,
    retrieval_enabled INTEGER NOT NULL DEFAULT 1,
    retrieved_rescue_ids_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    attempts_used INTEGER NOT NULL DEFAULT 0,
    total_prompt_tokens INTEGER,
    total_completion_tokens INTEGER,
    wall_clock_sec REAL NOT NULL DEFAULT 0.0,
    dirty_rollback_pending INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_repo ON tasks(repo_path);
CREATE INDEX IF NOT EXISTS idx_tasks_dirty ON tasks(dirty_rollback_pending);

CREATE TABLE IF NOT EXISTS attempts (
    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
    attempt_num INTEGER NOT NULL,
    rendered_user_prompt TEXT NOT NULL,
    raw_model_output TEXT NOT NULL,
    finish_reason TEXT,
    parsed_edits_json TEXT,
    patch_apply_ok INTEGER NOT NULL,
    patch_error TEXT,
    verify_exit_code INTEGER,
    verify_status TEXT,
    verify_output_tail TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    ttft_ms REAL,
    latency_sec REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attempts_task_id ON attempts(task_id);

CREATE TABLE IF NOT EXISTS rescues (
    rescue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL UNIQUE REFERENCES tasks(task_id) ON DELETE CASCADE,
    repo_path TEXT NOT NULL,
    capture_method TEXT NOT NULL,
    source_commit_sha TEXT,
    source_commit_ts INTEGER,
    files_text TEXT NOT NULL,
    instruction_text TEXT NOT NULL,
    error_signature TEXT NOT NULL,
    root_cause_note TEXT NOT NULL,
    delta_card_text TEXT NOT NULL,
    winning_files_snapshot_json TEXT NOT NULL,
    winning_search_replace TEXT NOT NULL,
    winning_unified_diff TEXT NOT NULL,
    verify_exit_code INTEGER NOT NULL,
    frontier_model_tag TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rescues_commit_ts ON rescues(source_commit_ts);
CREATE INDEX IF NOT EXISTS idx_rescues_commit_sha ON rescues(source_commit_sha);

CREATE VIRTUAL TABLE IF NOT EXISTS rescues_fts USING fts5(
    error_signature,
    root_cause_note,
    files_text,
    instruction_text,
    delta_card_text,
    content='rescues',
    content_rowid='rescue_id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS rescues_ai AFTER INSERT ON rescues BEGIN
    INSERT INTO rescues_fts(
        rowid, error_signature, root_cause_note, files_text, instruction_text, delta_card_text
    ) VALUES (
        new.rescue_id, new.error_signature, new.root_cause_note,
        new.files_text, new.instruction_text, new.delta_card_text
    );
END;

CREATE TRIGGER IF NOT EXISTS rescues_ad AFTER DELETE ON rescues BEGIN
    INSERT INTO rescues_fts(
        rescues_fts, rowid, error_signature, root_cause_note,
        files_text, instruction_text, delta_card_text
    ) VALUES (
        'delete', old.rescue_id, old.error_signature, old.root_cause_note,
        old.files_text, old.instruction_text, old.delta_card_text
    );
END;

CREATE TRIGGER IF NOT EXISTS rescues_au AFTER UPDATE ON rescues BEGIN
    INSERT INTO rescues_fts(
        rescues_fts, rowid, error_signature, root_cause_note,
        files_text, instruction_text, delta_card_text
    ) VALUES (
        'delete', old.rescue_id, old.error_signature, old.root_cause_note,
        old.files_text, old.instruction_text, old.delta_card_text
    );
    INSERT INTO rescues_fts(
        rowid, error_signature, root_cause_note, files_text, instruction_text, delta_card_text
    ) VALUES (
        new.rescue_id, new.error_signature, new.root_cause_note,
        new.files_text, new.instruction_text, new.delta_card_text
    );
END;

CREATE TABLE IF NOT EXISTS rescue_embeddings (
    rescue_id INTEGER PRIMARY KEY REFERENCES rescues(rescue_id) ON DELETE CASCADE,
    embedding_model_id TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id TEXT PRIMARY KEY,
    manifest_sha256 TEXT NOT NULL,
    arm TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    retrieval_config_hash TEXT NOT NULL,
    total_tasks INTEGER NOT NULL,
    passed_tasks INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    false_positive_triggers INTEGER NOT NULL DEFAULT 0,
    median_latency_sec REAL NOT NULL,
    net_frontier_tokens_saved INTEGER,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


class LocalWorkerDB:
    """SQLite persistence layer with WAL mode and forward-only migrations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate_if_needed()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _migrate_if_needed(self) -> None:
        existed = self.db_path.exists() and self.db_path.stat().st_size > 0
        with self.connect() as conn:
            current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            if current_version >= SCHEMA_VERSION:
                return
            if existed and current_version > 0:
                backup_path = self.db_path.with_name(
                    f"{self.db_path.name}.bak.v{current_version}"
                )
                shutil.copy2(self.db_path, backup_path)
            if current_version < 1:
                conn.executescript(MIGRATION_V1_SQL)
                conn.execute("PRAGMA user_version = 1;")
            conn.commit()

    def create_task(
        self,
        *,
        task_id: str,
        repo_path: str,
        git_head_sha: str,
        files: list[str],
        read_only_files: list[str],
        base_files_snapshot: dict[str, str | None],
        base_files_sha256: dict[str, str | None],
        instruction: str,
        verify_cmd: str,
        outer_verify_cmd: str | None,
        allow_test_edits: bool,
        expect_green_baseline: bool,
        local_model: str,
        prompt_template_version: str,
        retrieval_enabled: bool,
        retrieved_rescue_ids: list[int],
        status: str = "running",
        dirty_rollback_pending: int = 0,
    ) -> None:
        """Insert a new task row."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, repo_path, git_head_sha, files_json, read_only_files_json,
                    base_files_snapshot_json, base_files_sha256_json,
                    worker_written_sha256_json, instruction, verify_cmd, outer_verify_cmd,
                    allow_test_edits, expect_green_baseline, local_model,
                    prompt_template_version, retrieval_enabled, retrieved_rescue_ids_json,
                    status, attempts_used, total_prompt_tokens, total_completion_tokens,
                    wall_clock_sec, dirty_rollback_pending, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    0, NULL, NULL, 0.0, ?, ?
                )
                """,
                (
                    task_id,
                    repo_path,
                    git_head_sha,
                    json.dumps(files),
                    json.dumps(read_only_files),
                    json.dumps(base_files_snapshot),
                    json.dumps(base_files_sha256),
                    instruction,
                    verify_cmd,
                    outer_verify_cmd,
                    int(allow_test_edits),
                    int(expect_green_baseline),
                    local_model,
                    prompt_template_version,
                    int(retrieval_enabled),
                    json.dumps(retrieved_rescue_ids),
                    status,
                    dirty_rollback_pending,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def update_worker_written_hashes(
        self, task_id: str, written_sha256: dict[str, str | None]
    ) -> None:
        """Record hashes of files written by the worker for safe conflict-checked rollback."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE tasks SET worker_written_sha256_json = ? WHERE task_id = ?",
                (json.dumps(written_sha256), task_id),
            )
            conn.commit()

    def update_task_completion(
        self,
        *,
        task_id: str,
        status: str,
        attempts_used: int,
        total_prompt_tokens: int | None,
        total_completion_tokens: int | None,
        wall_clock_sec: float,
        dirty_rollback_pending: int,
        retrieved_rescue_ids: list[int] | None = None,
    ) -> None:
        """Finalize task outcome and post-drain token aggregates."""
        with self.connect() as conn:
            if retrieved_rescue_ids is not None:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, attempts_used = ?, total_prompt_tokens = ?,
                        total_completion_tokens = ?, wall_clock_sec = ?,
                        dirty_rollback_pending = ?, retrieved_rescue_ids_json = ?
                    WHERE task_id = ?
                    """,
                    (
                        status,
                        attempts_used,
                        total_prompt_tokens,
                        total_completion_tokens,
                        wall_clock_sec,
                        dirty_rollback_pending,
                        json.dumps(retrieved_rescue_ids),
                        task_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, attempts_used = ?, total_prompt_tokens = ?,
                        total_completion_tokens = ?, wall_clock_sec = ?,
                        dirty_rollback_pending = ?
                    WHERE task_id = ?
                    """,
                    (
                        status,
                        attempts_used,
                        total_prompt_tokens,
                        total_completion_tokens,
                        wall_clock_sec,
                        dirty_rollback_pending,
                        task_id,
                    ),
                )
            conn.commit()

    def clear_dirty_rollback(self, task_id: str) -> None:
        """Mark task workspace clean after rollback or successful completion."""
        with self.connect() as conn:
            conn.execute(
                "UPDATE tasks SET dirty_rollback_pending = 0 WHERE task_id = ?",
                (task_id,),
            )
            conn.commit()

    def record_attempt(
        self,
        *,
        task_id: str,
        attempt_num: int,
        rendered_user_prompt: str,
        raw_model_output: str,
        finish_reason: str | None,
        parsed_edits: list[dict[str, Any]] | None,
        patch_apply_ok: bool,
        patch_error: str | None,
        verify_exit_code: int | None,
        verify_status: str | None,
        verify_output_tail: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        ttft_ms: float | None,
        latency_sec: float,
    ) -> int:
        """Persist an individual worker attempt."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO attempts (
                    task_id, attempt_num, rendered_user_prompt, raw_model_output,
                    finish_reason, parsed_edits_json, patch_apply_ok, patch_error,
                    verify_exit_code, verify_status, verify_output_tail,
                    prompt_tokens, completion_tokens, ttft_ms, latency_sec, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    attempt_num,
                    rendered_user_prompt,
                    raw_model_output,
                    finish_reason,
                    json.dumps(parsed_edits) if parsed_edits is not None else None,
                    int(patch_apply_ok),
                    patch_error,
                    verify_exit_code,
                    verify_status,
                    verify_output_tail,
                    prompt_tokens,
                    completion_tokens,
                    ttft_ms,
                    latency_sec,
                    utc_now_iso(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        """Fetch a task row as a dictionary."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_attempts(self, task_id: str) -> list[dict[str, Any]]:
        """Fetch attempts for a task ordered by attempt_num."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE task_id = ? ORDER BY attempt_num ASC",
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_dirty_tasks(self) -> list[dict[str, Any]]:
        """Return tasks with unrecovered dirty_rollback_pending=1."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE dirty_rollback_pending = 1 ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_unrescued_failed_tasks(self, repo_path: str | None = None) -> list[dict[str, Any]]:
        """Return failed tasks that do not yet have a row in rescues."""
        sql = """
            SELECT t.*
            FROM tasks t
            LEFT JOIN rescues r ON r.task_id = t.task_id
            WHERE t.status = 'failed_needs_rescue' AND r.rescue_id IS NULL
        """
        params: list[Any] = []
        if repo_path is not None:
            sql += " AND t.repo_path = ?"
            params.append(repo_path)
        sql += " ORDER BY t.created_at ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def insert_rescue(
        self,
        *,
        task_id: str,
        repo_path: str,
        capture_method: str,
        source_commit_sha: str | None,
        source_commit_ts: int | None,
        files_text: str,
        instruction_text: str,
        error_signature: str,
        root_cause_note: str,
        delta_card_text: str,
        winning_files_snapshot: dict[str, str | None],
        winning_search_replace: str,
        winning_unified_diff: str,
        verify_exit_code: int,
        frontier_model_tag: str | None = None,
    ) -> int:
        """Insert or update a verified rescue record."""
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT rescue_id FROM rescues WHERE task_id = ?", (task_id,)
            ).fetchone()
            if existing is not None:
                return int(existing["rescue_id"])
            cur = conn.execute(
                """
                INSERT INTO rescues (
                    task_id, repo_path, capture_method, source_commit_sha, source_commit_ts,
                    files_text, instruction_text, error_signature, root_cause_note,
                    delta_card_text, winning_files_snapshot_json, winning_search_replace,
                    winning_unified_diff, verify_exit_code, frontier_model_tag, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    repo_path,
                    capture_method,
                    source_commit_sha,
                    source_commit_ts,
                    files_text,
                    instruction_text,
                    error_signature,
                    root_cause_note,
                    delta_card_text,
                    json.dumps(winning_files_snapshot),
                    winning_search_replace,
                    winning_unified_diff,
                    verify_exit_code,
                    frontier_model_tag,
                    utc_now_iso(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def record_eval_run(
        self,
        *,
        eval_run_id: str,
        manifest_sha256: str,
        arm: str,
        model_id: str,
        prompt_hash: str,
        retrieval_config_hash: str,
        total_tasks: int,
        passed_tasks: int,
        pass_rate: float,
        false_positive_triggers: int,
        median_latency_sec: float,
        net_frontier_tokens_saved: int | None,
        results: list[dict[str, Any]],
    ) -> None:
        """Persist an evaluation arm summary."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs (
                    eval_run_id, manifest_sha256, arm, model_id, prompt_hash,
                    retrieval_config_hash, total_tasks, passed_tasks, pass_rate,
                    false_positive_triggers, median_latency_sec,
                    net_frontier_tokens_saved, results_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_run_id,
                    manifest_sha256,
                    arm,
                    model_id,
                    prompt_hash,
                    retrieval_config_hash,
                    total_tasks,
                    passed_tasks,
                    pass_rate,
                    false_positive_triggers,
                    median_latency_sec,
                    net_frontier_tokens_saved,
                    json.dumps(results),
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def get_status_summary(
        self, *, phase2_min_rescues: int = 200, plateau_pp: float = 2.0
    ) -> dict[str, Any]:
        """Compute telemetry summary and Phase 2 MLX LoRA gate status."""
        with self.connect() as conn:
            task_counts = {
                row["status"]: int(row["cnt"])
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status"
                ).fetchall()
            }
            total_tasks = sum(task_counts.values())
            passed_tasks = task_counts.get("passed", 0)
            verified_rescues = int(
                conn.execute(
                    "SELECT COUNT(*) FROM rescues WHERE verify_exit_code = 0"
                ).fetchone()[0]
            )
            eval_rows = conn.execute(
                """
                SELECT eval_run_id, manifest_sha256, arm, pass_rate, created_at
                FROM eval_runs
                ORDER BY created_at DESC
                LIMIT 20
                """
            ).fetchall()

        # Check consecutive paired Arm 0 vs Arm 1 plateau on the same manifest
        by_manifest: dict[str, dict[str, float]] = {}
        for r in eval_rows:
            m = str(r["manifest_sha256"])
            by_manifest.setdefault(m, {})[str(r["arm"])] = float(r["pass_rate"])
        paired_deltas_pp = [
            (arms["arm1_retrieval"] - arms["arm0_raw"]) * 100.0
            for arms in by_manifest.values()
            if "arm0_raw" in arms and "arm1_retrieval" in arms
        ]
        plateau_met = (
            len(paired_deltas_pp) >= 2
            and abs(paired_deltas_pp[0]) < plateau_pp
            and abs(paired_deltas_pp[1]) < plateau_pp
        )
        phase2_unlocked = verified_rescues >= phase2_min_rescues and plateau_met

        return {
            "total_tasks": total_tasks,
            "passed_tasks": passed_tasks,
            "task_counts": task_counts,
            "verified_rescues": verified_rescues,
            "phase2_min_rescues": phase2_min_rescues,
            "phase2_plateau_met": plateau_met,
            "phase2_lora_unlocked": phase2_unlocked,
            "recent_eval_runs": [dict(r) for r in eval_rows[:6]],
        }
