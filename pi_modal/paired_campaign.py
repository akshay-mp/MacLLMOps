"""Deploy one frozen adapter pair, run the held-out comparison, and stop it."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event, Thread
from urllib.parse import urlsplit

from harness.records import read_record, write_record

from .modal_serving import ServingConfig, issue_inference_lease
from .training import BASE_MODEL_REVISION, RELEASED_ADAPTER_REVISION


BASELINE = "qwen38-pi-baseline"
CANDIDATE = "qwen38-pi-candidate"
APP_NAME = "pi-frozen-inference"
SERVING_ATTEMPT_BUDGET_USD = 8.50
SERVING_ATTEMPT_TIMEOUT = timedelta(minutes=135)
INFRASTRUCTURE_RECOVERY_SERVING_BUDGET_USD = 3.00
INFRASTRUCTURE_RECOVERY_SERVING_TIMEOUT = timedelta(minutes=45)
INFRASTRUCTURE_RETRY_RESERVE_USD = 0.63
INFRASTRUCTURE_RECOVERY_WORKER_RESERVE_USD = 0.76
MAX_INFRASTRUCTURE_RECOVERY_PAIRS = 4
MAX_PAIRED_RESUMES = 5
RETRYABLE_PAIRED_ERRORS = frozenset({
    "rpc_timeout", "rpc_error", "provider_error", "coach_timeout", "coach_unavailable",
})
INFRASTRUCTURE_STATUSES = frozenset({
    "failed", "infrastructure_error", "infrastructure_failure", "timed_out", "error",
})
INFRASTRUCTURE_KINDS = frozenset({
    "configuration_error", "worker_error", "public_check_error", "verifier_error",
    "timeout", "rpc_error", "runner_exception",
})


def _is_infrastructure_result(result: dict) -> bool:
    return (str(result.get("status", "")).lower() in INFRASTRUCTURE_STATUSES
            or str(result.get("error_kind", "")).lower() in INFRASTRUCTURE_KINDS)


@contextmanager
def _campaign_lock(directory: Path):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".campaign-deployment.lock").open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _stop_prior_attempts(directory: Path, App, *, not_found_error: type[Exception]) -> None:
    attempts = sorted(directory.glob("paired-deployment-*.json"))
    if not attempts:
        return
    records = [(path, read_record(path)) for path in attempts]
    expected_serving_ids = {
        record.get("app_id") for _, record in records
        if record.get("app_id") and record.get("serving_stop_status") not in {"stopped", "already_absent"}
    }
    if expected_serving_ids:
        try:
            serving = App.lookup(APP_NAME)
        except not_found_error:
            for path, record in records:
                if record.get("app_id") in expected_serving_ids:
                    record["serving_stop_status"] = "already_absent"
                    write_record(path, record)
        else:
            matching_records = [(path, record) for path, record in records
                                if record.get("app_id") == serving.app_id
                                and record.get("app_id") in expected_serving_ids]
            if matching_records:
                try:
                    serving.stop()
                except not_found_error:
                    stop_status = "already_absent"
                else:
                    stop_status = "stopped"
                for path, record in matching_records:
                    record["serving_stop_status"] = stop_status
                    write_record(path, record)
            else:
                raise RuntimeError("A different Modal serving app occupies the campaign's frozen app name.")
    for path in attempts:
        record = read_record(path)
        worker_name, expected_id = record.get("worker_app_name"), record.get("worker_app_id")
        if (not worker_name or not expected_id
                or record.get("worker_stop_status") in {"stopped", "already_absent"}):
            continue
        try:
            worker = App.lookup(worker_name)
        except not_found_error:
            record["worker_stop_status"] = "already_absent"
            write_record(path, record)
        else:
            if worker.app_id == expected_id:
                try:
                    worker.stop()
                except not_found_error:
                    record["worker_stop_status"] = "already_absent"
                else:
                    record["worker_stop_status"] = "stopped"
            else:
                record["worker_stop_status"] = "different_app_present"
            write_record(path, record)
            if record["worker_stop_status"] == "different_app_present":
                raise RuntimeError(f"A different Modal worker app occupies the recorded name {worker_name!r}.")


def _cleanup_prior_campaign(directory: Path, App, *, not_found_error: type[Exception],
                            journal_identity_sha256: str, report_path: Path,
                            max_attempts: int = 2) -> None:
    attempts = sorted(directory.glob("paired-deployment-*.json"))
    for path in attempts:
        record = read_record(path)
        if record.get("journal_identity_sha256") != journal_identity_sha256:
            raise ValueError("A prior Modal attempt belongs to a different frozen paired identity.")
    _stop_prior_attempts(directory, App, not_found_error=not_found_error)
    if report_path.is_file() and read_record(report_path).get("status") == "complete":
        raise ValueError("A completed paired report already exists for this campaign directory.")
    if len(attempts) >= max_attempts:
        raise ValueError("The paired serving envelope is limited to two deployment attempts.")


def _validate_infrastructure_only_third_attempt(
    directory: Path,
    *,
    report_path: Path,
    journal_path: Path,
    journal_identity_sha256: str,
    caller_identity: dict,
    task_ids: list[str],
    pair_concurrency: int,
    episode_timeout: int,
    App,
    not_found_error: type[Exception],
) -> tuple[dict, list[str]]:
    """Fail closed unless this is the one bounded infrastructure-only recovery."""
    if not report_path.is_file():
        raise ValueError("Infrastructure-only third attempt requires an existing stopped partial report")
    report = read_record(report_path)
    _validate_report_journal(report, journal_path, caller_identity=caller_identity,
                             task_ids=task_ids, pair_concurrency=pair_concurrency,
                             episode_timeout=episode_timeout, strict=True)
    if (report.get("status") != "budget_blocked"
            or report.get("stop_reason") != "budget_reservation_blocked"
            or report.get("budget_usd") != 18
            or report.get("selected_cohort") != "target"
            or report.get("selected_task_count") != 40
            or report.get("selected_task_ids") != task_ids):
        raise ValueError("Third attempt requires the exact incomplete 40-task budget-stopped report")

    pairs = report.get("pairs")
    if not isinstance(pairs, list) or len(pairs) > len(task_ids):
        raise ValueError("Third attempt report contains more rows than the frozen task cohort")
    row_ids = [row.get("task_id") for row in pairs if isinstance(row, dict)]
    if len(row_ids) != len(pairs) or len(set(row_ids)) != len(row_ids) or not set(row_ids).issubset(task_ids):
        raise ValueError("Third attempt report contains duplicate or out-of-cohort task rows")
    valid_pairs = {row["task_id"] for row in pairs if (
        row.get("pair_complete") is True and row.get("infrastructure_failure") is False
    )}
    unfinished_ids = [task_id for task_id in task_ids if task_id not in valid_pairs]
    if not unfinished_ids or len(unfinished_ids) > MAX_INFRASTRUCTURE_RECOVERY_PAIRS:
        raise ValueError("Infrastructure-only recovery is limited to one through four unfinished pairs")

    journal = read_record(journal_path)
    pair_by_id = {row["task_id"]: row for row in pairs}
    for task_id in unfinished_ids:
        pair = pair_by_id.get(task_id)
        if pair is None:
            journal_pair = journal.get("pairs", {}).get(task_id)
            if journal_pair is not None and any(journal_pair.get("attempts", {}).get(model, [])
                                                for model in (BASELINE, CANDIDATE)):
                raise ValueError("An undispatched tail task has journal arm records and cannot be inferred absent")
            continue
        if pair.get("infrastructure_failure") is not True:
            raise ValueError("Third attempt cannot retry a quality-incomplete pair")
        retryable_failure = False
        for arm in ("base", "candidate"):
            result = pair.get(arm)
            if result is None:
                continue
            if not isinstance(result, dict):
                raise ValueError("Third attempt report contains a malformed model arm")
            if _is_infrastructure_result(result):
                if str(result.get("error_kind", "")).lower() not in RETRYABLE_PAIRED_ERRORS:
                    raise ValueError("Third attempt cannot retry a non-retryable infrastructure error")
                retryable_failure = True
        if not retryable_failure:
            raise ValueError("Every unfinished pair must contain a bounded retryable infrastructure failure")

    # Existing repeat attempts are permitted only after retryable infrastructure
    # failures. A completed quality result can never be re-run in this attempt.
    historical_retry_reserve = 0.0
    explicit_retry_reserve = 0.0
    explicit_retry_records = 0
    historical_retries = 0
    row_order = {row["task_id"]: row.get("order") for row in pairs}
    for task_id, pair in journal.get("pairs", {}).items():
        attempts_by_model = pair.get("attempts", {})
        if task_id not in task_ids or not isinstance(attempts_by_model, dict):
            raise ValueError("Third attempt journal contains an arm outside the frozen cohort")
        for model in (BASELINE, CANDIDATE):
            history = attempts_by_model.get(model, [])
            if not isinstance(history, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("result"), dict)
                for item in history
            ):
                raise ValueError("Third attempt requires settled journal receipts with no in-flight quality work")
            for prior in history[:-1]:
                result = prior["result"]
                if (not _is_infrastructure_result(result)
                        or str(result.get("error_kind", "")).lower() not in RETRYABLE_PAIRED_ERRORS):
                    raise ValueError("Third attempt cannot replay an arm with a prior quality outcome")
            for index, attempt in enumerate(history[1:], start=1):
                prior_result = history[index - 1]["result"]
                if (not _is_infrastructure_result(prior_result)
                        or str(prior_result.get("error_kind", "")).lower() not in RETRYABLE_PAIRED_ERRORS):
                    raise ValueError("Historical retry reservation was not triggered by retryable infrastructure")
                order = row_order.get(task_id)
                if order not in {"AB", "BA"}:
                    raise ValueError("Historical retry has no canonical AB/BA task order")
                role_letter = "A" if (model == BASELINE) == (order[0] == "A") else "B"
                task_position = task_ids.index(task_id) + 1
                expected_run_id = (
                    f"{report['report_id']}-target-{task_position:03d}-{task_id}-"
                    f"{role_letter}-r{index + 1:02d}"
                )
                if (attempt.get("run_id") != expected_run_id
                        or attempt.get("reserved_cost_usd") != 0.21):
                    raise ValueError("Legacy retry must match its canonical run ID and exact $0.21 reservation")
                reservation_kind = attempt.get("reservation_kind")
                retry_reserve = attempt.get("retry_reserve_usd")
                if reservation_kind is None and retry_reserve is None:
                    pass  # Valid journal written before the explicit retry metadata fields existed.
                elif (reservation_kind != "infrastructure_retry"
                      or not isinstance(retry_reserve, (int, float))
                      or isinstance(retry_reserve, bool)
                      or not 0 <= float(retry_reserve) <= 0.21):
                    raise ValueError("Explicit historical retry metadata is forged or conflicting")
                else:
                    explicit_retry_reserve += float(retry_reserve)
                    explicit_retry_records += 1
                historical_retry_reserve += 0.21
                historical_retries += 1
    reserved_cost = journal.get("reserved_cost_usd")
    budget = journal.get("identity", {}).get("budget_usd")
    initial_reserved = sum(
        float(value.get("initial_reservation_usd", 0.0))
        for value in journal.get("reserved_pairs", {}).values()
        if isinstance(value, dict)
    )
    projected_complete_reservation = len(task_ids) * 2 * 0.21 + historical_retry_reserve
    retry_reserve_used = projected_complete_reservation - 18.0
    expected_retry_excess = max(0.0, projected_complete_reservation - 18.0)
    recorded_retry_used = journal.get("infrastructure_retry_reserve_used_usd")
    explicit_retry_used_matches = (
        recorded_retry_used is None or (
            isinstance(recorded_retry_used, (int, float))
            and abs(float(recorded_retry_used) - max(0.0, float(reserved_cost) - 18.0)) <= 1e-8
        )
    )
    if (historical_retries < 1 or not isinstance(reserved_cost, (int, float))
            or not isinstance(budget, (int, float)) or float(budget) != 18.0
            or abs(float(reserved_cost) - initial_reserved - historical_retry_reserve) > 1e-8
            or not explicit_retry_used_matches
            or retry_reserve_used <= 0
            or retry_reserve_used > INFRASTRUCTURE_RETRY_RESERVE_USD + 1e-9
            or explicit_retry_reserve > expected_retry_excess + 1e-9
            or (explicit_retry_records == historical_retries
                and abs(explicit_retry_reserve - expected_retry_excess) > 1e-8)
            or not isinstance(report.get("reserved_cost_for_dispatched_pairs_usd"), (int, float))
            or abs(float(report["reserved_cost_for_dispatched_pairs_usd"])
                   - float(reserved_cost)) > 1e-8):
        raise ValueError("Settled retryable infrastructure receipts do not explain the bounded reserve excess")

    receipts = sorted(directory.glob("paired-deployment-*.json"))
    if len(receipts) != 2:
        raise ValueError("Infrastructure-only third attempt requires exactly two prior deployment receipts")
    for path in receipts:
        receipt = read_record(path)
        try:
            attempt_started = datetime.fromisoformat(receipt.get("started_at", "").replace("Z", "+00:00"))
            attempt_finished = datetime.fromisoformat(receipt.get("finished_at", "").replace("Z", "+00:00"))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError("Prior deployment receipt has invalid terminal timestamps") from error
        if (receipt.get("journal_identity_sha256") != journal_identity_sha256
                or receipt.get("status") != "incomplete"
                or receipt.get("serving_stop_status") not in {"stopped", "already_absent"}
                or receipt.get("worker_stop_status") not in {"stopped", "already_absent"}
                or not isinstance(receipt.get("app_id"), str)
                or not isinstance(receipt.get("worker_app_name"), str)
                or not isinstance(receipt.get("worker_app_id"), str)
                or attempt_started.tzinfo is None or attempt_finished.tzinfo is None
                or attempt_finished < attempt_started
                or attempt_finished > datetime.now(timezone.utc)):
            raise ValueError("Prior deployment receipts must be two matching stopped terminal attempts")
        candidate_pin = caller_identity.get("candidate_adapter_sha256")
        if receipt.get("candidate_sha256") != candidate_pin:
            raise ValueError("A prior deployment used a different frozen candidate adapter")
    try:
        App.lookup(APP_NAME)
    except not_found_error:
        pass
    else:
        raise ValueError("A serving app is still present; refusing to touch a running paired deployment")
    for path in receipts:
        worker_name = read_record(path)["worker_app_name"]
        try:
            App.lookup(worker_name)
        except not_found_error:
            continue
        raise ValueError("A prior paired worker app is still present; refusing to touch paid workers")
    return report, unfinished_ids


def _paired_report_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _journal_attempts(journal: dict) -> dict[str, dict]:
    attempts = {}
    pairs = journal.get("pairs")
    if not isinstance(pairs, dict):
        raise ValueError("The paired journal has no durable attempt map.")
    for task_attempts in pairs.values():
        if not isinstance(task_attempts, dict) or not isinstance(task_attempts.get("attempts"), dict):
            raise ValueError("The paired journal contains a malformed task attempt record.")
        if set(task_attempts["attempts"]) != {BASELINE, CANDIDATE}:
            raise ValueError("The paired journal contains an unexpected model arm.")
        for arm_attempts in task_attempts["attempts"].values():
            if not isinstance(arm_attempts, list):
                raise ValueError("The paired journal contains a malformed arm attempt list.")
            for attempt in arm_attempts:
                if not isinstance(attempt, dict) or not isinstance(attempt.get("run_id"), str):
                    raise ValueError("The paired journal contains an attempt without a run ID.")
                run_id = attempt["run_id"]
                if run_id in attempts:
                    raise ValueError("The paired journal contains a duplicate attempt run ID.")
                attempts[run_id] = attempt
    return attempts


def _report_attempts(report: dict) -> dict[str, dict]:
    attempts = {}
    for pair in report.get("pairs", []):
        for attempt in pair.get("attempt_history") or []:
            if not isinstance(attempt, dict) or not isinstance(attempt.get("run_id"), str):
                raise ValueError("The paired report contains an attempt without a run ID.")
            run_id = attempt["run_id"]
            if run_id in attempts:
                raise ValueError("The paired report contains a duplicate attempt run ID.")
            attempts[run_id] = attempt
    return attempts


def _validate_report_journal(report: dict, journal_path: Path, *, caller_identity: dict,
                             task_ids: list[str], pair_concurrency: int,
                             episode_timeout: int, strict: bool = True) -> dict:
    if not journal_path.is_file():
        raise ValueError("A prior paired report has no durable journal.")
    journal = read_record(journal_path)
    identity = journal.get("identity")
    if (journal.get("schema_version") != 2 or not isinstance(identity, dict)
            or identity.get("caller") != caller_identity
            or identity.get("base_model") != BASELINE
            or identity.get("candidate_model") != CANDIDATE
            or identity.get("budget_usd") != caller_identity.get("benchmark_budget_usd", 18)
            or identity.get("episode_cost_bound_usd") != caller_identity.get("episode_cost_bound_usd", 0.21)
            or identity.get("timeout_seconds") != episode_timeout
            or identity.get("pair_concurrency") != pair_concurrency
            or identity.get("selected_cohort") != "target"
            or identity.get("selected_task_ids") != task_ids
            or report.get("report_id") != journal.get("report_id")
            or report.get("selected_task_ids") != task_ids
            or report.get("pair_concurrency") != pair_concurrency):
        raise ValueError("The partial paired report and durable journal do not match this frozen run.")
    if caller_identity.get("combined_compute_budget_usd") is not None:
        from .benchmark import _compute_envelope
        expected_envelope = _compute_envelope(caller_identity, identity["budget_usd"])
        if report.get("combined_compute_envelope") != expected_envelope:
            raise ValueError("The paired report lost its frozen combined compute envelope")
    journal_attempts = _journal_attempts(journal)
    if not set(journal.get("pairs", {})).issubset(task_ids):
        raise ValueError("The paired journal contains attempts outside the frozen task cohort.")
    report_attempts = _report_attempts(report)
    report_run_ids = report.get("episode_run_ids")
    report_ids_match = (
        isinstance(report_run_ids, list)
        and all(isinstance(run_id, str) for run_id in report_run_ids)
        and len(report_run_ids) == len(set(report_run_ids))
        and set(report_run_ids) == set(report_attempts)
    )
    if not report_ids_match:
        raise ValueError("The paired report is stale or omits durable attempt receipts from its journal.")
    for run_id, report_attempt in report_attempts.items():
        journal_attempt = journal_attempts.get(run_id)
        if journal_attempt is None:
            raise ValueError("The durable journal is missing a reported attempt receipt.")
        report_result = report_attempt.get("result")
        if report_result is None:
            if (report_attempt.get("reserved_cost_usd") != journal_attempt.get("reserved_cost_usd")
                    or (journal_attempt.get("result") is None and report_attempt != journal_attempt)):
                raise ValueError("A prior in-flight attempt no longer matches its journal receipt.")
        elif report_attempt != journal_attempt:
            raise ValueError("A settled report attempt differs from its durable journal receipt.")
    if strict and (set(report_attempts) != set(journal_attempts) or report_attempts != journal_attempts):
        raise ValueError("The paired report is stale or omits durable attempt receipts from its journal.")
    return journal


def _prior_attempts_retained(previous: dict | None, current: dict) -> bool:
    if previous is None:
        return True
    if previous.get("report_id") != current.get("report_id"):
        return False
    previous_attempts = _report_attempts(previous)
    current_attempts = _report_attempts(current)
    if not set(previous_attempts).issubset(current_attempts):
        return False
    for run_id, previous_attempt in previous_attempts.items():
        current_attempt = current_attempts[run_id]
        previous_result = previous_attempt.get("result")
        if previous_result is None:
            if (current_attempt.get("reserved_cost_usd") != previous_attempt.get("reserved_cost_usd")
                    or current_attempt.get("run_id") != run_id):
                return False
        elif current_attempt != previous_attempt:
            return False
    return True


def _eligible_pair_count(report: dict) -> int:
    return sum(
        pair.get("pair_complete") is True and pair.get("infrastructure_failure") is False
        for pair in report.get("pairs", [])
    )


def _current_failures_are_retryable(report: dict) -> bool:
    observed_failures = []
    for pair in report.get("pairs", []):
        if pair.get("infrastructure_failure") is not True:
            continue
        pair_failures = []
        for arm_name in ("base", "candidate"):
            result = pair.get(arm_name)
            if not isinstance(result, dict):
                continue
            error_kind = str(result.get("error_kind", "")).lower()
            if _is_infrastructure_result(result):
                pair_failures.append(error_kind)
        if not pair_failures:
            return False
        observed_failures.extend(pair_failures)
    return bool(observed_failures) and all(kind in RETRYABLE_PAIRED_ERRORS for kind in observed_failures)


def _pair_attempts(report: dict) -> dict[tuple[str, str], list[dict]]:
    arms = {}
    for pair in report.get("pairs", []):
        for attempt in pair.get("attempt_history") or []:
            result = attempt.get("result")
            if not isinstance(result, dict):
                continue
            model = result.get("model")
            if isinstance(model, str):
                arms.setdefault((pair.get("task_id"), model), []).append(attempt)
    return arms


def _preserves_valid_arms(previous: dict, current: dict) -> bool:
    old_arms = _pair_attempts(previous)
    new_arms = _pair_attempts(current)
    retry_progress = False
    tail_progress = False
    previous_pairs = {pair.get("task_id"): pair for pair in previous.get("pairs", [])
                       if isinstance(pair, dict)}
    frozen_task_ids = previous.get("selected_task_ids")
    new_keys = set(new_arms) - set(old_arms)
    if new_keys:
        budget_to_tail_phase = (
            previous.get("status") == "budget_blocked"
            and previous.get("stop_reason") == "budget_reservation_blocked"
            and current.get("status") == "infrastructure_stopped"
            and current.get("stop_reason") == "infrastructure_failure"
        )
        tail_tasks_allowed = isinstance(frozen_task_ids, list)
        for key in new_keys:
            task_id, model = key
            history = new_arms[key]
            if len(history) != 1 or not isinstance(history[0].get("result"), dict):
                return False
            if task_id not in frozen_task_ids:
                tail_tasks_allowed = False
                break
            prior_pair = previous_pairs.get(task_id)
            if prior_pair is None:
                if not budget_to_tail_phase:
                    tail_tasks_allowed = False
                    break
                tail_progress = True
                continue
            # A pair may have stopped after an infrastructure-failed first arm.
            # Once that same arm is retried successfully, its never-run mate is
            # a legitimate first attempt, not a quality retry.
            mate = CANDIDATE if model == BASELINE else BASELINE
            old_mate_history = old_arms.get((task_id, mate), [])
            current_mate_history = new_arms.get((task_id, mate), [])
            prior_result = (old_mate_history[-1].get("result") if old_mate_history else None)
            current_result = (current_mate_history[-1].get("result") if current_mate_history else None)
            if not (
                previous.get("status") in {"budget_blocked", "infrastructure_stopped"}
                and current.get("status") == "infrastructure_stopped"
                and current.get("stop_reason") == "infrastructure_failure"
                and prior_pair.get("infrastructure_failure") is True
                and _is_infrastructure_result(prior_result or {})
                and str((prior_result or {}).get("error_kind", "")).lower() in RETRYABLE_PAIRED_ERRORS
                and current_mate_history
                and len(current_mate_history) > len(old_mate_history)
                and isinstance(current_result, dict)
                and not _is_infrastructure_result(current_result)
            ):
                tail_tasks_allowed = False
                break
            tail_progress = True
        if not tail_tasks_allowed:
            return False
    for key, old_attempts in old_arms.items():
        new_attempts = new_arms.get(key, [])
        if new_attempts[:len(old_attempts)] != old_attempts:
            return False
        last_result = old_attempts[-1].get("result") if old_attempts else None
        if isinstance(last_result, dict):
            if _is_infrastructure_result(last_result):
                if last_result.get("error_kind") not in RETRYABLE_PAIRED_ERRORS:
                    if new_attempts != old_attempts:
                        return False
                elif len(new_attempts) > len(old_attempts):
                    retry_progress = True
            elif new_attempts != old_attempts:
                return False
        elif len(new_attempts) > len(old_attempts):
            retry_progress = True
    if old_arms and not (retry_progress or tail_progress):
        return False
    return True


def _should_resume_paired_run(
    previous: dict | None,
    current: dict,
    *,
    previous_digest: str | None,
    current_digest: str | None,
    completed_invocations: int,
    remaining_seconds: float,
    episode_timeout: int,
) -> bool:
    if (current_digest is None or current_digest == previous_digest
            or (previous is None) != (previous_digest is None)
            or current.get("status") != "infrastructure_stopped"
            or current.get("stop_reason") != "infrastructure_failure"
            or completed_invocations >= MAX_PAIRED_RESUMES
            or remaining_seconds < episode_timeout + 60):
        return False
    if previous is not None:
        if current.get("report_id") != previous.get("report_id") or not _preserves_valid_arms(previous, current):
            return False
    return _current_failures_are_retryable(current) and _eligible_pair_count(current) < 40


def _checkpoint(record: dict) -> tuple[str, str]:
    evidence = ("passed", "finite_first_update", "adapter_changed", "adapter_roundtrip", "base_unchanged")
    if (record.get("phase") != "main" or int(record.get("global_step", 0)) < 1
            or not all(record.get(field) is True for field in evidence)
            or record.get("base_model_revision") != BASE_MODEL_REVISION
            or record.get("released_adapter_revision") != RELEASED_ADAPTER_REVISION):
        raise ValueError("Use a passed continuation receipt from the frozen base and released adapter.")
    path = PurePosixPath(record["adapter_path"])
    checksum = record["adapter_sha256"]
    if (path.is_absolute() or ".." in path.parts or not path.parts
            or not isinstance(checksum, str) or re.fullmatch(r"[a-f0-9]{64}", checksum) is None):
        raise ValueError("The training receipt needs a relative volume path and its exact adapter digest.")
    return path.as_posix(), checksum


def _validate_predeclaration(args, checkpoint: dict) -> tuple[dict, dict]:
    declaration = read_record(args.predeclaration)
    manifest_bytes = args.manifest.read_bytes()
    manifest = read_record(args.manifest)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    expected_ids = declaration.get("regression_task_ids")
    final_ids = [task["task_id"] for task in manifest.get("tasks", []) if task.get("split") == "final"]
    if (declaration.get("tasks") != 40 or declaration.get("base_revision") != BASE_MODEL_REVISION
            or declaration.get("released_adapter_revision") != RELEASED_ADAPTER_REVISION
            or declaration.get("manifest_file_sha256") != manifest_sha256
            or declaration.get("manifest_frozen_hash") != manifest.get("frozen_hash")
            or len(final_ids) != 40 or len(set(final_ids)) != 40
            or not isinstance(expected_ids, list) or len(expected_ids) != 8
            or len(set(expected_ids)) != 8 or not set(expected_ids).issubset(final_ids)
            or sorted(args.regression_task_id) != sorted(expected_ids)):
        raise ValueError("The manifest, checkpoint, or regression tasks do not match the frozen predeclaration.")
    if (checkpoint.get("phase") != "main" or checkpoint.get("base_model") != declaration.get("base")
            or checkpoint.get("released_adapter") != declaration.get("released_adapter")
            or checkpoint.get("base_model_revision") != declaration.get("base_revision")
            or checkpoint.get("released_adapter_revision") != declaration.get("released_adapter_revision")):
        raise ValueError("The checkpoint receipt does not match the predeclared main continuation.")
    return declaration, {"manifest_file_sha256": manifest_sha256,
                         "manifest_frozen_hash": manifest["frozen_hash"]}


def _write_frozen_identity(path: Path, identity: dict) -> None:
    if path.exists():
        if read_record(path) != identity:
            raise ValueError("The existing paired journal belongs to a different frozen run identity.")
        return
    write_record(path, identity)


def _lease_file(path: Path, token: str) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="ascii") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(token + "\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _warm(gpu, alias: str) -> None:
    request = {"model": alias, "messages": [{"role": "user", "content": "Reply with READY."}],
               "stream": True, "max_tokens": 16}
    metadata = None
    output = bytearray()
    for item in gpu.completions.remote_gen(request):
        if isinstance(item, dict):
            metadata = item
        elif isinstance(item, bytes):
            output.extend(item)
    if not metadata or metadata.get("status") != 200 or b"[DONE]" not in output:
        raise RuntimeError(f"The predeclared warm-up did not complete for {alias}.")


def _run_campaign(args) -> None:
    if not 1 <= args.episode_timeout <= 600:
        raise ValueError("--episode-timeout must be between 1 and 600 seconds")

    from modal import App, Cls, Function

    sandbox_budget = getattr(args, "sandbox_budget_usd", 18.0)
    episode_bound = getattr(args, "estimated_episode_usd", 0.21)
    serving_cap = getattr(args, "serving_attempt_budget_usd", SERVING_ATTEMPT_BUDGET_USD)
    serving_seconds = getattr(args, "serving_attempt_timeout_seconds", int(SERVING_ATTEMPT_TIMEOUT.total_seconds()))
    combined_cap = getattr(args, "combined_compute_budget_usd", None)
    if combined_cap is not None:
        from math import isfinite
        if (not all(isfinite(x) and x > 0 for x in (sandbox_budget, episode_bound, serving_cap, combined_cap))
                or sandbox_budget > 18 or 80 * episode_bound > sandbox_budget + 1e-9
                or 2 * serving_cap + sandbox_budget > combined_cap + 1e-9
                or combined_cap > 18 or not 1 <= serving_seconds <= 8100
                or getattr(args, "allow_infrastructure_only_third_attempt", False)):
            raise ValueError("Combined final envelope must cover two serving attempts and all worker attempts within $18")

    checkpoint = read_record(args.checkpoint)
    declaration, manifest_identity = _validate_predeclaration(args, checkpoint)
    adapter, checksum = _checkpoint(checkpoint)
    report_path = args.directory / "paired.json"
    capacity = read_record(args.capacity_report)
    width = capacity.get("selected_width") or 1
    if width not in (1, 2, 4, 8) or (width > 1 and capacity.get("cloud_qualified") is not True):
        raise ValueError("The capacity report does not qualify the requested width.")
    args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal_identity = {
        **manifest_identity, "base_model": declaration["base"],
        "base_revision": declaration["base_revision"],
        "released_adapter": declaration["released_adapter"],
        "released_adapter_revision": declaration["released_adapter_revision"],
        "candidate_adapter_sha256": checksum,
        "candidate_training_step": checkpoint["global_step"],
        "released_alias": BASELINE, "candidate_alias": CANDIDATE,
        "coach": {"enabled": True, "provider": "Codex CLI", "model": "gpt-6.1-sol",
                  "tool_contract": "no shell tool, bounded post-check task hint"},
        "episode_timeout_seconds": args.episode_timeout,
        "pair_concurrency": width, "episode_cost_bound_usd": episode_bound,
        "benchmark_budget_usd": sandbox_budget,
        "serving_attempt_budget_usd": serving_cap,
        "serving_attempt_timeout_seconds": serving_seconds,
        "regression_task_ids": sorted(declaration["regression_task_ids"]),
    }
    if combined_cap is not None:
        journal_identity["combined_compute_budget_usd"] = combined_cap
        journal_identity["serving_attempt_count_limit"] = 2
    identity_path = args.directory / "paired-journal-identity.json"
    _write_frozen_identity(identity_path, journal_identity)
    journal_path = args.directory / "paired-journal" / "paired-journal.json"
    expected_task_ids = [task["task_id"] for task in read_record(args.manifest)["tasks"]
                         if task["split"] == "final"]
    if report_path.is_file() and not getattr(args, "allow_infrastructure_only_third_attempt", False):
        prior_report = read_record(report_path)
        _validate_report_journal(prior_report, journal_path, caller_identity=journal_identity,
                                 task_ids=expected_task_ids, pair_concurrency=width,
                                 episode_timeout=args.episode_timeout, strict=False)
    journal_identity_sha256 = hashlib.sha256(
        json.dumps(journal_identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    from modal.exception import NotFoundError
    infrastructure_recovery = getattr(args, "allow_infrastructure_only_third_attempt", False)
    recovery_pairs: list[str] = []
    if infrastructure_recovery:
        _, recovery_pairs = _validate_infrastructure_only_third_attempt(
            args.directory, report_path=report_path, journal_path=journal_path,
            journal_identity_sha256=journal_identity_sha256, caller_identity=journal_identity,
            task_ids=expected_task_ids, pair_concurrency=width,
            episode_timeout=args.episode_timeout, App=App,
            not_found_error=NotFoundError,
        )
    else:
        _cleanup_prior_campaign(args.directory, App, not_found_error=NotFoundError,
                                journal_identity_sha256=journal_identity_sha256, report_path=report_path)
    started = datetime.now(timezone.utc)
    serving_budget = (INFRASTRUCTURE_RECOVERY_SERVING_BUDGET_USD if infrastructure_recovery
                      else serving_cap)
    serving_timeout = (INFRASTRUCTURE_RECOVERY_SERVING_TIMEOUT if infrastructure_recovery
                       else timedelta(seconds=serving_seconds))
    deadline = started + serving_timeout
    attempt_path = args.directory / f"paired-deployment-{started.strftime('%Y%m%dT%H%M%S%fZ')}-reserved.json"
    deployment = {
        "attempt_id": started.strftime("%Y%m%dT%H%M%S%fZ"), "status": "reserved",
        "started_at": started.isoformat(), "deadline": deadline.isoformat(),
        "candidate_sha256": checksum,
        "known_serving_compute_envelope_usd": serving_budget,
        "serving_attempt_budget_usd": serving_budget,
        "serving_attempt_timeout_seconds": int(serving_timeout.total_seconds()),
        "episode_timeout_seconds": args.episode_timeout,
        "serving_stop_status": "not_acquired", "worker_stop_status": "not_acquired",
        "journal_identity_sha256": journal_identity_sha256,
    }
    if infrastructure_recovery:
        deployment.update({
            "infrastructure_only_recovery": True,
            "infrastructure_only_recovery_reason": (
                "The frozen 18-dollar report stopped at the reservation boundary with only "
                "retryable infrastructure failures in at most four unfinished pairs."
            ),
            "original_benchmark_budget_usd": 18.0,
            "infrastructure_retry_reserve_usd": INFRASTRUCTURE_RETRY_RESERVE_USD,
            "infrastructure_recovery_task_ids": recovery_pairs,
            "worker_sandbox_compute_reserve_usd": INFRASTRUCTURE_RECOVERY_WORKER_RESERVE_USD,
            "total_known_recovery_envelope_usd": (
                serving_budget + INFRASTRUCTURE_RECOVERY_WORKER_RESERVE_USD
            ),
        })
    write_record(attempt_path, deployment)
    secret = secrets.token_urlsafe(48)
    env = {**os.environ, "PI_MODAL_GPU": "A100-80GB",
           "PI_MODAL_BUDGET_USD": str(serving_budget),
           "PI_MODAL_BASE_REVISION": BASE_MODEL_REVISION, "PI_MODAL_BASELINE_REVISION": RELEASED_ADAPTER_REVISION,
           "PI_MODAL_RUN_DEADLINE_UTC": deadline.isoformat(), "PI_MODAL_LEASE_SECRET": secret,
           "PI_MODAL_ENFORCE_EAGER": "1", "PI_MODAL_MAX_NUM_SEQS": "8",
           "PI_MODAL_CANDIDATE_ADAPTER_PATH": adapter, "PI_MODAL_CANDIDATE_ADAPTER_SHA256": checksum}
    if combined_cap is not None:
        env["PI_MODAL_STRICT_RESOURCE_CAPS"] = "1"
    ServingConfig.from_env(env)
    app = None
    worker_app = None
    try:
        deploy_command = [sys.executable, "-m", "modal", "deploy", "-m", "pi_modal.modal_serving"]
        deploy_options = {"env": env, "check": True, "timeout": serving_seconds}
        if infrastructure_recovery:
            deploy_options["timeout"] = int(serving_timeout.total_seconds())
        subprocess.run(deploy_command, **deploy_options)
        app = App.lookup(APP_NAME)
        deployment.update({"app_id": app.app_id, "status": "serving_acquired",
                           "serving_stop_status": "pending"})
        write_record(attempt_path, deployment)
        url = Function.from_name(APP_NAME, "inference").get_web_url().rstrip("/") + "/v1"
        worker_name = f"pi-paired-workers-{started.strftime('%Y%m%d-%H%M%S%f')}"
        worker_app = App.lookup(worker_name, create_if_missing=True)
        deployment.update({"base_url": url, "worker_app_name": worker_name,
                           "worker_app_id": worker_app.app_id, "status": "deployed",
                           "worker_stop_status": "pending"})
        write_record(attempt_path, deployment)
        gpu = Cls.from_name(APP_NAME, "GPUInference")()
        for alias in (BASELINE, CANDIDATE):
            _warm(gpu, alias)
        with TemporaryDirectory(prefix="pi-paired-leases-") as temp:
            paths = {alias: Path(temp) / f"{alias}.token" for alias in (BASELINE, CANDIDATE)}
            stopped = Event()

            def renew() -> None:
                expiry = min(deadline, datetime.now(timezone.utc) + timedelta(minutes=45))
                if expiry <= datetime.now(timezone.utc):
                    return
                for alias, path in paths.items():
                    _lease_file(path, issue_inference_lease(secret, expiry, [alias], deadline).token)

            def renew_periodically() -> None:
                while not stopped.wait(15 * 60):
                    renew()

            renew()
            thread = Thread(target=renew_periodically, daemon=True)
            thread.start()
            try:
                command = [sys.executable, "-B", "-m", "pi_modal", "paired", "--manifest", str(args.manifest),
                           "--snapshots", str(args.snapshots), "--base-url", url, "--endpoint-domain", urlsplit(url).hostname,
                           "--modal-app", worker_name, "--released", BASELINE, "--candidate", CANDIDATE,
                           "--lease-file", str(paths[BASELINE]), "--candidate-lease-file", str(paths[CANDIDATE]),
                           "--candidate-adapter-sha256", checksum, "--pair-concurrency", str(width),
                           "--timeout", str(args.episode_timeout),
                           "--estimated-episode-usd", str(episode_bound), "--sandbox-budget-usd", str(sandbox_budget), "--codex-coach", "--output", str(args.directory / "paired.json")]
                command.extend(("--journal-directory", str(args.directory / "paired-journal"),
                                "--journal-identity-file", str(identity_path)))
                if infrastructure_recovery:
                    command.extend(("--infrastructure-retry-reserve-usd",
                                    str(INFRASTRUCTURE_RETRY_RESERVE_USD)))
                for task_id in args.regression_task_id:
                    command.extend(("--regression-task-id", task_id))
                report_path = args.directory / "paired.json"
                previous_report = read_record(report_path) if report_path.is_file() else None
                previous_digest = _paired_report_digest(report_path)
                resume_count = 0
                while True:
                    if report_path.is_file():
                        previous_report = read_record(report_path)
                        _validate_report_journal(previous_report, journal_path, caller_identity=journal_identity,
                                                 task_ids=expected_task_ids, pair_concurrency=width,
                                                 episode_timeout=args.episode_timeout,
                                                 strict=resume_count > 0)
                        previous_digest = _paired_report_digest(report_path)
                    subprocess.run(command, check=True, timeout=max(1, (deadline - datetime.now(timezone.utc)).total_seconds()))
                    if not report_path.is_file():
                        raise RuntimeError("The paired CLI did not save its report.")
                    report_digest = _paired_report_digest(report_path)
                    report = read_record(report_path)
                    _validate_report_journal(report, journal_path, caller_identity=journal_identity,
                                             task_ids=expected_task_ids, pair_concurrency=width,
                                             episode_timeout=args.episode_timeout)
                    if not _prior_attempts_retained(previous_report, report):
                        raise RuntimeError("The resumed paired report dropped or changed a prior attempt receipt.")
                    eligible = _eligible_pair_count(report)
                    if (report.get("status") == "complete" and report.get("selected_cohort") == "target"
                            and report.get("selected_task_count") == 40 and eligible == 40):
                        deployment["status"] = "report_complete"
                        break
                    remaining_seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
                    if not _should_resume_paired_run(
                        previous_report, report,
                        previous_digest=previous_digest, current_digest=report_digest,
                        completed_invocations=resume_count, remaining_seconds=remaining_seconds,
                        episode_timeout=args.episode_timeout,
                    ):
                        raise RuntimeError(
                            f"The held-out run is incomplete ({report.get('status')}, {eligible}/40 eligible pairs). "
                            "The journal and partial report are preserved for a matching resume."
                        )
                    previous_report = report
                    previous_digest = report_digest
                    resume_count += 1
            finally:
                stopped.set()
                thread.join(5)
    finally:
        try:
            if worker_app is not None:
                try:
                    worker_app.stop()
                except Exception as error:
                    from modal.exception import NotFoundError
                    if isinstance(error, NotFoundError):
                        deployment["worker_stop_status"] = "already_absent"
                    else:
                        deployment["worker_stop_status"] = "stop_failed"
                        deployment["worker_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                        raise
                else:
                    deployment["worker_stop_status"] = "stopped"
        finally:
            try:
                if app is not None:
                    try:
                        app.stop()
                    except Exception as error:
                        from modal.exception import NotFoundError
                        if isinstance(error, NotFoundError):
                            deployment["serving_stop_status"] = "already_absent"
                        else:
                            deployment["serving_stop_status"] = "stop_failed"
                            deployment["serving_stop_error"] = f"{type(error).__name__}: {str(error)[:200]}"
                            raise
                    else:
                        deployment["serving_stop_status"] = "stopped"
            finally:
                deployment["finished_at"] = datetime.now(timezone.utc).isoformat()
                if deployment.get("status") == "report_complete":
                    deployment["status"] = "complete"
                else:
                    deployment["status"] = "incomplete"
                write_record(attempt_path, deployment)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--capacity-report", type=Path, required=True)
    parser.add_argument("--predeclaration", type=Path, required=True)
    parser.add_argument("--regression-task-id", action="append", required=True)
    parser.add_argument("--episode-timeout", type=int, metavar="SECONDS", default=300,
                        help="Per-episode timeout in seconds (1-600; default 300).")
    parser.add_argument("--sandbox-budget-usd", type=float, default=18.0)
    parser.add_argument("--estimated-episode-usd", type=float, default=0.21)
    parser.add_argument("--serving-attempt-budget-usd", type=float, default=SERVING_ATTEMPT_BUDGET_USD)
    parser.add_argument("--serving-attempt-timeout-seconds", type=int, default=int(SERVING_ATTEMPT_TIMEOUT.total_seconds()))
    parser.add_argument("--combined-compute-budget-usd", type=float)
    parser.add_argument("--allow-infrastructure-only-third-attempt", action="store_true",
                        help=("Opt in to one third deployment only for a matching budget-stopped report "
                              "with at most four retryable infrastructure-only unfinished pairs."))
    args = parser.parse_args()
    if not 1 <= args.episode_timeout <= 600:
        parser.error("--episode-timeout must be between 1 and 600 seconds")
    with _campaign_lock(args.directory):
        _run_campaign(args)


if __name__ == "__main__":
    main()
