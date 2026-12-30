#!/usr/bin/env python3
"""Run one stockroom-v1 harness trial and preserve its evidence.

This deliberately passes only the public goal to the normal harness. The frozen
grader stays outside the project presented to the worker.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
TRIAL_ROOT = ROOT / ".state" / "benchmarks" / "stockroom-v1"
STATE_DIR = ROOT / ".state" / "live"
FIXTURE_DIR = ROOT / "benchmarks" / "stockroom-v1"
GOAL_PATH = FIXTURE_DIR / "goal.txt"
GRADE_PATH = FIXTURE_DIR / "grade.py"
# Keep the composed `stockroom-v1-{trial_id}-{model}` under the harness's
# 96-character run-ID ceiling.
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,70}\Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fixtures() -> dict:
    """Validate frozen task inputs without creating or changing files."""
    if not GOAL_PATH.is_file() or GOAL_PATH.is_symlink():
        raise ValueError(f"Public goal is missing or is a symlink: {GOAL_PATH}")
    if not GRADE_PATH.is_file() or GRADE_PATH.is_symlink():
        raise ValueError(f"Frozen grader is missing or is a symlink: {GRADE_PATH}")
    goal = GOAL_PATH.read_text(encoding="utf-8")
    grade = GRADE_PATH.read_text(encoding="utf-8")
    if not goal.strip():
        raise ValueError("Public goal is empty")
    if not grade.strip():
        raise ValueError("Frozen grader is empty")
    compile(grade, str(GRADE_PATH), "exec")
    return {
        "goal": {"path": GOAL_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(GOAL_PATH)},
        "grade": {"path": GRADE_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(GRADE_PATH)},
    }


def _json_file(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None


def _runtime_session_ids(sessions_dir: Path) -> set[str]:
    if not sessions_dir.is_dir():
        return set()
    return {path.name for path in sessions_dir.iterdir() if path.is_dir()}


def _runtime_sessions(sessions_dir: Path, before: set[str]) -> list[dict]:
    """Return new runtime session summaries, retaining unavailable values as null."""
    summaries = []
    if not sessions_dir.is_dir():
        return summaries
    for directory in sorted(sessions_dir.iterdir()):
        if not directory.is_dir() or directory.name in before:
            continue
        result_path = directory / "session-result.json"
        result = _json_file(result_path)
        if not isinstance(result, dict):
            summaries.append({"session_id": directory.name, "result_available": False})
            continue
        requests = result.get("requests")
        observed_requests = result.get("model_calls")
        if not isinstance(observed_requests, int):
            observed_requests = result.get("model_requests_observed")
        summaries.append({
            "session_id": result.get("session_id", directory.name),
            "role": result.get("role"),
            "status": result.get("status"),
            "model_requests": observed_requests if isinstance(observed_requests, int) else None,
            "model_requests_observed": isinstance(observed_requests, int),
            "request_rows": len(requests) if isinstance(requests, list) else None,
            "request_rows_observed": isinstance(requests, list),
            "tool_calls": result.get("tool_calls") if isinstance(result.get("tool_calls"), int) else None,
            "tool_calls_observed": isinstance(result.get("tool_calls"), int),
            "tool_errors": result.get("tool_errors") if isinstance(result.get("tool_errors"), int) else None,
            "tool_errors_observed": isinstance(result.get("tool_errors"), int),
            "agent_seconds": result.get("agent_seconds")
            if isinstance(result.get("agent_seconds"), (int, float)) else None,
            "result_available": True,
        })
    return summaries


def _sum_observed(sessions: list[dict], key: str) -> tuple[int | float | None, bool]:
    known = [item[key] for item in sessions if isinstance(item.get(key), (int, float))]
    # Do not report zero for a missing or incomplete telemetry source.
    if not sessions or len(known) != len(sessions):
        return None, False
    return sum(known), True


def _model_session_rows(path: Path) -> tuple[list[dict], bool]:
    if not path.is_file():
        return [], False
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    except (OSError, UnicodeError):
        return [], False
    return rows, True


def _sum_rows(rows: list[dict], key: str) -> tuple[int | float | None, bool]:
    values = [row.get(key) for row in rows]
    if not rows or any(not isinstance(value, (int, float)) for value in values):
        return None, False
    return sum(values), True


def _metric(value, available: bool | None = None) -> dict:
    if available is None:
        available = value is not None
    return {"value": value if available else None, "observed": bool(available)}


def collect_run_evidence(run_dir: Path, sessions_dir: Path, before_ids: set[str]) -> dict:
    request = _json_file(run_dir / "request.json")
    error = _json_file(run_dir / "result.err")
    result = _json_file(run_dir / "result.json")
    checkpoint = _json_file(run_dir / "checkpoint.json")
    rows, rows_file_available = _model_session_rows(run_dir / "model-sessions.jsonl")
    new_sessions = _runtime_sessions(sessions_dir, before_ids)

    attempts_count, attempts_observed = _sum_rows(rows, "model_calls")
    tools_count, tools_observed = _sum_rows(rows, "tool_calls")
    tool_errors, tool_errors_observed = _sum_rows(rows, "tool_errors")
    role_attempts: dict[str, int] = {}
    for row in rows:
        role = row.get("role")
        if isinstance(role, str):
            role_attempts[role] = role_attempts.get(role, 0) + 1

    result_metrics = result.get("end_to_end_metrics") if isinstance(result, dict) else None
    if not isinstance(result_metrics, dict):
        result_metrics = {}
    worker_metrics = result.get("worker_only_metrics") if isinstance(result, dict) else None
    if not isinstance(worker_metrics, dict):
        worker_metrics = (checkpoint or {}).get("metrics", {}) if isinstance(checkpoint, dict) else {}
    if not isinstance(worker_metrics, dict):
        worker_metrics = {}

    accepted_snapshot = None
    if isinstance(checkpoint, dict):
        accepted_snapshot = checkpoint.get("accepted_snapshot")
    snapshots = run_dir / "snapshots"
    snapshot_path = snapshots / accepted_snapshot if isinstance(accepted_snapshot, str) else None
    snapshot_exists = bool(snapshot_path and snapshot_path.is_dir())

    auto_retries = result_metrics.get("automatic_retries", worker_metrics.get("automatic_retries"))
    planner_retries = result_metrics.get("planning_retries")
    if not isinstance(planner_retries, int) and rows:
        planning_roles = [row.get("role") for row in rows if row.get("role") in {"planner", "critic"}]
        if planning_roles:
            counts: dict[str, int] = {}
            for role in planning_roles:
                counts[role] = counts.get(role, 0) + 1
            planner_retries = sum(max(0, count - 1) for count in counts.values())
    intervention_count = result_metrics.get("human_interventions", worker_metrics.get("human_interventions"))
    invocation_wall = result_metrics.get("invocation_wall_seconds", result_metrics.get("wall_seconds"))

    runtime_request_count, runtime_requests_observed = _sum_observed(new_sessions, "model_requests")
    runtime_tool_count, runtime_tools_observed = _sum_observed(new_sessions, "tool_calls")

    return {
        "request": request,
        "result_error": error,
        "result_error_file_available": (run_dir / "result.err").is_file(),
        "result": result,
        "checkpoint": {
            "available": isinstance(checkpoint, dict),
            "status": checkpoint.get("status") if isinstance(checkpoint, dict) else None,
            "accepted_snapshot": accepted_snapshot,
            "accepted_snapshot_exists": snapshot_exists,
            "accepted_snapshot_path": str(snapshot_path) if snapshot_exists else None,
            "metrics": worker_metrics if worker_metrics else None,
        },
        "model_sessions": {
            "file_available": rows_file_available,
            "sessions": rows,
            "session_count": len(rows) if rows_file_available else None,
            "role_attempts": role_attempts if rows_file_available else None,
            "model_requests": _metric(attempts_count, attempts_observed),
            "tool_calls": _metric(tools_count, tools_observed),
            "tool_errors": _metric(tool_errors, tool_errors_observed),
        },
        "runtime_sessions": {
            "before_ids": sorted(before_ids),
            "new_sessions": new_sessions,
            "new_session_count": len(new_sessions),
            "model_requests": _metric(runtime_request_count, runtime_requests_observed),
            "tool_calls": _metric(runtime_tool_count, runtime_tools_observed),
        },
        "metrics": {
            "invocation_wall_seconds": _metric(invocation_wall),
            "scheduler_worker_elapsed_seconds": _metric(worker_metrics.get("elapsed_seconds")),
            "scheduler_worker_attempts": _metric(worker_metrics.get("attempts")),
            "scheduler_worker_model_calls": _metric(worker_metrics.get("model_calls")),
            "scheduler_worker_tool_calls": _metric(worker_metrics.get("tool_calls")),
            "scheduler_worker_tool_errors": _metric(worker_metrics.get("tool_errors")),
            "scheduler_automatic_retries": _metric(auto_retries),
            "planner_critic_retries": _metric(planner_retries),
            "human_interventions": _metric(intervention_count),
            "lifetime_agent_model_calls": _metric(result_metrics.get("model_calls")),
            "lifetime_agent_tool_calls": _metric(result_metrics.get("tool_calls")),
            "lifetime_agent_model_session_seconds": _metric(result_metrics.get("model_session_seconds")),
            "source_scope": {
                "invocation_wall_seconds": result_metrics.get("wall_scope"),
                "lifetime_agent_metrics": "result.end_to_end_metrics; may span resumed CLI invocations",
                "worker_metrics": "result.worker_only_metrics or latest checkpoint.metrics",
                "runtime_session_counts": "new runtime session-result.json files absent from before_ids",
            },
        },
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one normal mac-agent-harness trial on an empty stockroom-v1 project.",
        epilog="The frozen grader is hashed into the receipt but never copied into the worker project.",
    )
    parser.add_argument("--model", choices=("qwen", "inkling"), default="qwen")
    parser.add_argument("--trial-id", help="unique artifact/run prefix; generated if omitted")
    parser.add_argument("--timeout-seconds", type=float, default=3600,
                        help="wall timeout for the harness subprocess (default: 3600)")
    parser.add_argument("--validate-only", action="store_true",
                        help="validate frozen goal/grader and print their hashes without writing")
    return parser


def run_trial(model: str, trial_id: str, timeout_seconds: float) -> int:
    frozen = validate_fixtures()
    if not RUN_ID_RE.fullmatch(trial_id):
        raise ValueError("trial ID must be a CLI-safe name of at most 71 characters")
    if timeout_seconds <= 0:
        raise ValueError("timeout must be positive")

    trial_dir = TRIAL_ROOT / trial_id
    run_id = f"stockroom-v1-{trial_id}-{model}"
    run_dir = STATE_DIR / "runs" / run_id
    if trial_dir.exists() or trial_dir.is_symlink():
        raise FileExistsError(f"Trial output already exists: {trial_dir}")
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(f"Harness run already exists: {run_dir}")
    project_dir = trial_dir / "project"

    # Exclusive creation rejects stale/colliding trial paths. The worker's project
    # is made empty and the grader is never placed inside it.
    TRIAL_ROOT.mkdir(parents=True, exist_ok=True)
    trial_dir.mkdir()
    project_dir.mkdir()
    if any(project_dir.iterdir()):
        raise RuntimeError("Trial project must be empty immediately before launch")

    sessions_dir = STATE_DIR / "sessions"
    before_ids = _runtime_session_ids(sessions_dir)
    goal = GOAL_PATH.read_text(encoding="utf-8").strip()
    command = [
        sys.executable, "-B", "-m", "harness", "run", goal,
        "--project", str(project_dir),
        "--state-dir", str(STATE_DIR),
        "--model", model,
        "--run-id", run_id,
    ]
    receipt = {
        "schema_version": 1,
        "trial_id": trial_id,
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frozen_inputs": frozen,
        "command": command,
        "cwd": str(ROOT),
        "run_id": run_id,
        "run_directory": str(run_dir),
        "trial_directory": str(trial_dir),
        "project_directory": str(project_dir),
        "project_empty_before_launch": True,
        "grader_exposed_to_worker": False,
        "status": "starting",
        "return_code": None,
        "timed_out": False,
        "wall_seconds": None,
        "stdout_file": "stdout.txt",
        "stderr_file": "stderr.txt",
        "run_request_copy": None,
        "result_error_copy": None,
    }
    started_wall = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    stdout = ""
    stderr = ""
    failure: str | None = None
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
        stdout, stderr = completed.stdout, completed.stderr
        receipt["return_code"] = completed.returncode
        receipt["status"] = "completed" if completed.returncode == 0 else "cli_failed"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        receipt["status"] = "timed_out"
        receipt["timed_out"] = True
        failure = f"Harness subprocess exceeded {timeout_seconds} seconds"
    except OSError as exc:
        receipt["status"] = "launch_failed"
        failure = f"Unable to launch harness: {exc}"
    except KeyboardInterrupt:
        receipt["status"] = "interrupted"
        failure = "Trial runner interrupted"
        raise
    finally:
        receipt["started_at"] = started_wall
        receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
        receipt["wall_seconds"] = round(time.monotonic() - started, 6)
        receipt["failure"] = failure
        (trial_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
        (trial_dir / "stderr.txt").write_text(stderr, encoding="utf-8")

        # Capture exact fixture identities again to reveal concurrent edits.
        try:
            after_frozen = validate_fixtures()
            receipt["frozen_inputs_after"] = after_frozen
            receipt["frozen_inputs_unchanged"] = after_frozen == frozen
        except (OSError, ValueError, SyntaxError) as exc:
            receipt["frozen_inputs_after"] = None
            receipt["frozen_inputs_unchanged"] = False
            receipt["fixture_validation_error"] = str(exc)

        if run_dir.is_dir():
            for source, target in ((run_dir / "request.json", "request.json"),
                                   (run_dir / "result.err", "result.err")):
                if source.is_file():
                    shutil.copy2(source, trial_dir / target)
                    receipt["run_request_copy" if target == "request.json" else "result_error_copy"] = target
        receipt["run_evidence"] = collect_run_evidence(run_dir, sessions_dir, before_ids)
        receipt["runtime_session_ids_after"] = sorted(_runtime_session_ids(sessions_dir))
        receipt["runtime_session_ids_before"] = sorted(before_ids)
        _write_json(trial_dir / "receipt.json", receipt)

    print(json.dumps({
        "trial_id": trial_id,
        "model": model,
        "status": receipt["status"],
        "return_code": receipt["return_code"],
        "wall_seconds": receipt["wall_seconds"],
        "receipt": str(trial_dir / "receipt.json"),
    }, sort_keys=True))
    return 0 if receipt["status"] == "completed" and receipt["return_code"] == 0 else 1


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        frozen = validate_fixtures()
        if args.validate_only:
            print(json.dumps({"valid": True, "frozen_inputs": frozen}, indent=2, sort_keys=True))
            return 0
        trial_id = args.trial_id or (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        )
        return run_trial(args.model, trial_id, args.timeout_seconds)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"stockroom trial: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
