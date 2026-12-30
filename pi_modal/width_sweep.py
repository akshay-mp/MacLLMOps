"""Round-two, train-only Pi concurrency calibration for widths 8/12/16.

This is intentionally separate from :mod:`pi_modal.benchmark`: each frozen
task is repeated as a GRPO-style group at every width, and partial receipts are
written after every completed episode so an interrupted cloud run is auditable.
The caller supplies the endpoint and episode runner; importing this module has
no Modal side effects.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from harness.records import write_record


WIDTHS = (8, 12, 16)
TOOL_EFFICIENCY_WEIGHT = 0.1
TOOL_EFFICIENCY_BUDGET = 15
EpisodeRunner = Callable[..., Mapping[str, Any]]
WorkspaceFactory = Callable[[Mapping[str, Any], str, str], Any]
COACH_TRACE_MAX_CHARS = 600
INFRASTRUCTURE_STATUSES = {
    "failed", "infrastructure_error", "infrastructure_failure", "timed_out", "error",
    "budget_exhausted",
}
INFRASTRUCTURE_KINDS = {
    "configuration_error", "worker_error", "public_check_error", "verifier_error",
    "timeout", "rpc_timeout", "rpc_error", "provider_error", "runner_exception",
    "coach_timeout", "coach_unavailable",
}


def _operationally_invalid(result: Mapping[str, Any]) -> bool:
    return (str(result.get("status", "")).lower() in INFRASTRUCTURE_STATUSES
            or str(result.get("error_kind", "")).lower() in INFRASTRUCTURE_KINDS)


def _sanitize_coach_hint(value: Any) -> str | None:
    """Keep only short prose guidance; drop code, paths, quotes, and credentials."""
    if not isinstance(value, str):
        return None
    text = re.sub(r"```.*?```|~~~.*?~~~", " ", value, flags=re.S)
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", " ", text)
    text = re.sub(r"(?i)\b(?:bearer\s+\S+|(?:api[_ -]?key|token|password)\s*[:=]\s*\S+|hf_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9]{8,})", "[redacted]", text)
    text = re.sub(r"\b[A-Fa-f0-9]{32,}\b|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[redacted]", text)
    text = re.sub(r"(?<!\w)(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+", "[path]", text)
    text = re.sub(r"`[^`]*`|\"[^\"]{1,160}\"|'[^']{1,160}'", "[detail]", text)
    kept = []
    for line in text.splitlines():
        line = line.strip()
        if (not line or len(line) > 180 or any(mark in line for mark in ("=", "{", "}", ";"))
                or line.startswith(("+", "-", "diff ", "@@"))):
            continue
        kept.append(line)
    normalized = re.sub(r"\s+", " ", " ".join(kept)).strip()
    normalized = normalized[:COACH_TRACE_MAX_CHARS].strip()
    return normalized if len(normalized) >= 20 else None


def _public_failure_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    feedback = result.get("public_feedback")
    if isinstance(feedback, Mapping):
        return {
            "check_count": 1,
            "last_check_passed": feedback.get("passed") is True,
            "exit_code": feedback.get("exit_code") if isinstance(feedback.get("exit_code"), int) else None,
            "timed_out": feedback.get("timed_out") is True,
            "execution_error": feedback.get("execution_error") is True,
        }
    checks = result.get("public_check_outcomes", result.get("public_checks", []))
    rows = [row for row in checks if isinstance(row, Mapping)] if isinstance(checks, list) else []
    last = rows[-1] if rows else {}
    return {
        "check_count": len(rows),
        "last_check_passed": last.get("passed") is True,
        "exit_code": last.get("exit_code") if isinstance(last.get("exit_code"), int) else None,
        "timed_out": last.get("timed_out") is True,
        "execution_error": last.get("execution_error") is True,
    }


def append_verified_coaching_trace(path: Path, *, task: Mapping[str, Any], result: Mapping[str, Any],
                                   run_id: str, repeat_index: int, width: int,
                                   captured: Mapping[str, Any]) -> bool:
    """Append a minimized, train-only hint receipt after independent success."""
    if (task.get("split") != "train" or result.get("verified") is not True
            or result.get("coach_used") is not True):
        return False
    hint = _sanitize_coach_hint(captured.get("hint"))
    if hint is None:
        return False
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        return False
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        record = {
            "schema_version": 1,
            "task_id": _task_id(task),
            "split": "train",
            "run_id": run_id,
            "repeat_index": repeat_index,
            "width": width,
            "verified": True,
            "status": str(result.get("status", "verified"))[:40],
            "public_failure": _public_failure_summary(captured.get("coach_context", {})),
            "sol_guidance": hint,
        }
        with path.open("a", encoding="utf-8") as stream:
            os.chmod(path, 0o600)
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return True


def _task_id(task: Mapping[str, Any]) -> str:
    value = task.get("task_id")
    if value is None or not str(value):
        raise ValueError("each task must include a non-empty task_id")
    return str(value)


def _tool_count(result: Mapping[str, Any]) -> int | None:
    value = result.get("tool_call_count")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    # ModalEpisodeRunner preserves the Pi event type and one row per event.
    # Count starts only: start/end pairs represent one tool invocation.
    outcomes = result.get("tool_outcomes")
    if isinstance(outcomes, list):
        starts = [row for row in outcomes if isinstance(row, Mapping)
                  and row.get("type") == "tool_execution_start"]
        return len(starts)
    return None


def mixed_reward(result: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the main-phase reward; unknown tool counts remain unscored."""
    if _operationally_invalid(result):
        return {"correctness": None, "tool_call_count": _tool_count(result),
                "efficiency_bonus": None, "reward": None,
                "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1",
                "excluded_reason": "operationally_invalid"}
    if result.get("verified") is not True:
        # Only a completed, negative independent verifier result is a known
        # correctness zero. Missing verification is not a quality reward.
        if result.get("error_kind") != "verification_failed" and result.get("status") not in {"rejected", "verified"}:
            return {"correctness": None, "tool_call_count": _tool_count(result),
                    "efficiency_bonus": None, "reward": None,
                    "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1",
                    "excluded_reason": "verification_unavailable"}
        return {"correctness": 0.0, "tool_call_count": _tool_count(result),
                "efficiency_bonus": 0.0, "reward": 0.0,
                "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1"}
    count = _tool_count(result)
    if count is None:
        return {"correctness": 1.0, "tool_call_count": None,
                "efficiency_bonus": None, "reward": None,
                "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1"}
    bonus = (TOOL_EFFICIENCY_WEIGHT * max(0.0, min(1.0, 1 - count / TOOL_EFFICIENCY_BUDGET))
             if count > 0 else 0.0)
    return {"correctness": 1.0, "tool_call_count": count,
            "efficiency_bonus": bonus, "reward": 1.0 + bonus,
            "reward_rule": "verifier_plus_tool_efficiency_0.1_budget_15_v1"}


def _provider_intervals(result: Mapping[str, Any]) -> list[tuple[float, float]]:
    intervals = []
    for row in result.get("provider_request_intervals", ()):
        if not isinstance(row, Mapping):
            continue
        start = row.get("start_monotonic", row.get("start"))
        end = row.get("end_monotonic", row.get("end"))
        if (isinstance(start, (int, float)) and not isinstance(start, bool)
                and isinstance(end, (int, float)) and not isinstance(end, bool)
                and math.isfinite(start) and math.isfinite(end) and end > start):
            intervals.append((float(start), float(end)))
    return intervals


def _stream_overlap(results: Sequence[Mapping[str, Any]], width: int) -> tuple[bool, int | None]:
    if width <= 1:
        return False, None
    events: list[tuple[float, int, str]] = []
    for row in results:
        run_id = row.get("run_id")
        if not isinstance(run_id, str):
            continue
        for start, end in _provider_intervals(row):
            events.extend(((start, 1, run_id), (end, -1, run_id)))
    if not events:
        return False, None
    # End events sort before starts at an identical timestamp: touching streams
    # are not concurrent. Count distinct run IDs, not concurrent requests from
    # one episode.
    active: dict[str, int] = {}
    peak = 0
    overlap = False
    for _, change, run_id in sorted(events, key=lambda item: (item[0], item[1])):
        count = active.get(run_id, 0) + change
        if count:
            active[run_id] = count
        else:
            active.pop(run_id, None)
        peak = max(peak, len(active))
        overlap |= len(active) >= 2
    return overlap, peak


def _width_summary(width: int, results: Sequence[Mapping[str, Any]], elapsed: float,
                   group_size: int, task_ids: Sequence[str]) -> dict[str, Any]:
    rewards = [mixed_reward(row) for row in results]
    by_group: dict[str, list[float]] = {task_id: [] for task_id in task_ids}
    unknown_rewards = 0
    operational_invalid = 0
    for row, reward in zip(results, rewards):
        operational_invalid += int(_operationally_invalid(row))
        if reward["reward"] is None:
            unknown_rewards += 1
            continue
        by_group.setdefault(str(row["task_id"]), []).append(float(reward["reward"]))
    scored_groups = []
    for task_id, values in by_group.items():
        if len(values) != group_size:
            continue
        variance = statistics.pvariance(values)
        scored_groups.append({"task_id": task_id, "sample_count": len(values),
                              "mean_reward": statistics.fmean(values),
                              "reward_variance": variance,
                              "has_policy_signal": variance > 0})
    overlap, peak = _stream_overlap(results, width)
    verified = sum(row.get("verified") is True for row in results)
    planned_groups = len(task_ids)
    minimum_complete_groups = math.ceil(planned_groups * 0.75)
    complete_group_coverage = len(scored_groups) / max(planned_groups, 1)
    complete_signal_throughput = sum(group["has_policy_signal"] for group in scored_groups) / max(elapsed, 1e-9)
    return {
        "width": width,
        "attempted": len(results),
        "scheduled": planned_groups * group_size,
        "not_run": max(0, planned_groups * group_size - len(results)),
        "completed_scheduled_episodes": len(results) == planned_groups * group_size,
        "verified_fixes": verified,
        "elapsed_seconds": elapsed,
        "verified_fixes_per_second": verified / max(elapsed, 1e-9),
        "provider_stream_overlap_verified": overlap,
        "peak_client_observed_streams": peak,
        "group_size": group_size,
        "groups": scored_groups,
        "complete_scored_groups": len(scored_groups),
        "planned_groups": planned_groups,
        "complete_group_coverage": complete_group_coverage,
        "minimum_complete_groups_for_qualification": minimum_complete_groups,
        "policy_signal_groups": sum(group["has_policy_signal"] for group in scored_groups),
        "policy_signal_groups_per_second": complete_signal_throughput,
        "complete_signal_groups_per_second": complete_signal_throughput,
        "reward_variance_sum_per_second": sum(group["reward_variance"] for group in scored_groups) / max(elapsed, 1e-9),
        "unknown_reward_episodes": unknown_rewards,
        "generated_tokens": (sum(row["generated_tokens"] for row in results)
                              if all(isinstance(row.get("generated_tokens"), (int, float))
                                     and not isinstance(row.get("generated_tokens"), bool)
                                     and math.isfinite(row["generated_tokens"])
                                     and row["generated_tokens"] >= 0 for row in results)
                              else None),
        "generated_tokens_coverage": (
            "complete" if all(isinstance(row.get("generated_tokens"), (int, float))
                              and not isinstance(row.get("generated_tokens"), bool)
                              and math.isfinite(row["generated_tokens"])
                              and row["generated_tokens"] >= 0 for row in results)
            else "unmeasured" if not any(row.get("generated_tokens") is not None for row in results)
            else "partial_unaggregated"
        ),
        "coach_used": sum(row.get("coach_used") is True for row in results),
        "failure_count": sum(row.get("verified") is not True for row in results),
        "infrastructure_failures": operational_invalid,
        "operational_invalid_rate": operational_invalid / max(len(results), 1),
        "qualified": (
            operational_invalid / max(len(results), 1) < 0.25
            and len(results) == planned_groups * group_size
            and len(scored_groups) >= minimum_complete_groups
            and any(group["has_policy_signal"] for group in scored_groups)
            and overlap
        ),
        "unqualified_reasons": [reason for condition, reason in (
            (operational_invalid / max(len(results), 1) >= 0.25, "operational_failure_rate_at_least_25_percent"),
            (len(results) != planned_groups * group_size, "scheduled_episodes_not_completed"),
            (len(scored_groups) < minimum_complete_groups, "complete_reward_groups_below_75_percent"),
            (not any(group["has_policy_signal"] for group in scored_groups), "no_positive_policy_signal_groups"),
            (not overlap, "provider_stream_overlap_not_measured"),
        ) if condition],
        "episodes": list(results),
    }


def run_width_sweep(*, tasks: Sequence[Mapping[str, Any]], model: str,
                    episode_runner: EpisodeRunner,
                    workspace_factory: WorkspaceFactory,
                    group_size: int = 4,
                    widths: Sequence[int] = WIDTHS,
                    timeout_seconds: float = 300,
                    episode_cost_bound_usd: float,
                    budget_usd: float = 12.0,
                    receipt_path: Path | None = None,
                    coaching_trace_callback: Callable[..., Any] | None = None,
                    run_id: str | None = None) -> dict[str, Any]:
    """Run identical task/repeat groups at widths 8, 12, and 16.

    A task is repeated ``group_size`` times at each width. The full sweep is
    reserved before the first request, and a durable receipt is atomically
    updated after every completed episode. The caller's runner must execute
    real Pi episodes and return trusted verifier results and streamed usage.
    """
    if not tasks:
        raise ValueError("tasks must be non-empty")
    normalized_widths = tuple(widths)
    if normalized_widths != WIDTHS:
        raise ValueError("round-two sweep widths are fixed at 8, 12, and 16")
    if group_size not in (4, 8):
        raise ValueError("group_size must be 4 or 8")
    if timeout_seconds <= 0 or not math.isfinite(timeout_seconds):
        raise ValueError("timeout_seconds must be finite and positive")
    if episode_cost_bound_usd <= 0 or not math.isfinite(episode_cost_bound_usd):
        raise ValueError("episode_cost_bound_usd must be finite and positive")
    if budget_usd < 0 or not math.isfinite(budget_usd):
        raise ValueError("budget_usd must be finite and non-negative")
    frozen = tuple(deepcopy(dict(task)) for task in tasks)
    ids = [_task_id(task) for task in frozen]
    if len(set(ids)) != len(ids):
        raise ValueError("task IDs must be unique")
    if len(frozen) * group_size < max(WIDTHS):
        raise ValueError("task_count * group_size must be at least the maximum width")
    reservation = len(frozen) * group_size * len(WIDTHS) * episode_cost_bound_usd
    if reservation > budget_usd + 1e-9:
        raise ValueError(f"sweep reservation ${reservation:.2f} exceeds budget ${budget_usd:.2f}")

    sweep_id = run_id or f"pi-width-{uuid4().hex}"
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "run_id": sweep_id,
        "model": model,
        "widths": list(WIDTHS),
        "task_ids": ids,
        "task_count": len(frozen),
        "group_size": group_size,
        "timeout_seconds": timeout_seconds,
        "episode_cost_bound_usd": episode_cost_bound_usd,
        "budget_usd": budget_usd,
        "estimated_cost_reservation_usd": reservation,
        "measurements": [],
        "created_at_unix": time.time(),
    }
    lock = threading.Lock()

    def persist() -> None:
        if receipt_path is not None:
            write_record(receipt_path, deepcopy(report))

    persist()
    for width in WIDTHS:
        jobs = [(task, repeat) for task in frozen for repeat in range(group_size)]
        # Stable per-width ordering prevents the same task always occupying the
        # earliest slots; each width still receives the identical task/repeat set.
        jobs.sort(key=lambda item: hashlib.sha256(
            f"{sweep_id}:{width}:{item[0]['task_id']}:{item[1]}".encode()).digest())
        started = time.monotonic()
        rows: list[dict[str, Any]] = []

        def execute(task: Mapping[str, Any], repeat: int) -> dict[str, Any]:
            task_id = _task_id(task)
            episode_id = f"{sweep_id}-w{width}-{task_id}-r{repeat + 1}"
            try:
                workspace = workspace_factory(task, episode_id, model)
                value = episode_runner(task=deepcopy(dict(task)), workspace=workspace,
                                       model=model, run_id=episode_id,
                                       concurrency_width=width,
                                       timeout_seconds=timeout_seconds,
                                       max_cost_usd=episode_cost_bound_usd)
                if not isinstance(value, Mapping):
                    raise TypeError("episode_runner must return a mapping")
                row = dict(value)
                row.update({"task_id": task_id, "repeat_index": repeat,
                            "run_id": episode_id, "model": model, "width": width})
                row["verified"] = row.get("verified") is True
                row["reward_receipt"] = mixed_reward(row)
                if coaching_trace_callback is not None:
                    coaching_trace_callback(task=task, result=row, run_id=episode_id,
                                            repeat_index=repeat, width=width)
                return row
            except Exception as error:
                return {"task_id": task_id, "repeat_index": repeat,
                        "run_id": episode_id, "model": model, "width": width,
                        "verified": False, "status": "infrastructure_error",
                        "error_kind": "runner_exception",
                        "error": f"{type(error).__name__}: {str(error)[:300]}",
                        "generated_tokens": None, "provider_request_intervals": [],
                        "coach_used": False, "reward_receipt": mixed_reward({})}

        stopped_early = False
        next_job = 0
        admitting = True
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix=f"pi-width-{width}") as pool:
            pending = set()
            while next_job < len(jobs) and len(pending) < width:
                task, repeat = jobs[next_job]
                pending.add(pool.submit(execute, task, repeat))
                next_job += 1
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    row = future.result()
                    with lock:
                        rows.append(row)
                        report["in_progress_width"] = width
                        report["in_progress_episodes"] = len(rows)
                        report["partial_episodes"] = rows.copy()
                        persist()
                invalid_count = sum(_operationally_invalid(row) for row in rows)
                if (admitting and len(rows) >= width
                        and invalid_count / len(rows) >= 0.25):
                    admitting = False
                    stopped_early = next_job < len(jobs)
                while admitting and next_job < len(jobs) and len(pending) < width:
                    task, repeat = jobs[next_job]
                    pending.add(pool.submit(execute, task, repeat))
                    next_job += 1
        elapsed = max(time.monotonic() - started, 1e-9)
        rows.sort(key=lambda row: (row["task_id"], row["repeat_index"]))
        measurement = _width_summary(width, rows, elapsed, group_size, ids)
        measurement["stopped_early_for_operational_failures"] = stopped_early
        if stopped_early:
            measurement["qualified"] = False
            if "operational_failure_rate_at_least_25_percent" not in measurement["unqualified_reasons"]:
                measurement["unqualified_reasons"].append("operational_failure_rate_at_least_25_percent")
        report["measurements"].append(measurement)
        report.pop("in_progress_width", None)
        report.pop("in_progress_episodes", None)
        report.pop("partial_episodes", None)
        persist()
    eligible = [row for row in report["measurements"] if row["qualified"]]
    selected = max(eligible, key=lambda row: row["policy_signal_groups_per_second"]) if eligible else None
    report.update({"status": "complete" if len(report["measurements"]) == len(WIDTHS) else "incomplete",
                   "selected_width": selected["width"] if selected else None,
                   "selection_basis": "measured_policy_signal_groups_per_second" if selected else None,
                   "selection_status": "qualified_width_selected" if selected else "no_qualified_width",
                   "completed_widths": [row["width"] for row in report["measurements"]],
                   "max_operational_invalid_rate": 0.25,
                   "provider_overlap_measured": any(row["provider_stream_overlap_verified"]
                                                    for row in report["measurements"]),
                   "completed_at_unix": time.time()})
    persist()
    return report


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Calibrate Pi GRPO sample widths 8, 12, and 16.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--verifier-root", type=Path,
                        help="Trusted private verifier directory when it is separate from the manifest")
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--endpoint-domain", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default="PI_MODAL_API_KEY")
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--modal-app", default="sol-guided-pi-workers")
    parser.add_argument("--codex-coach", action="store_true")
    parser.add_argument("--group-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--episode-cost-bound-usd", type=float, required=True)
    parser.add_argument("--budget-usd", type=float, default=12.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _load_selected_tasks(args) -> list[dict[str, Any]]:
    """Load the frozen cohort with snapshots as its agent-visible workspace."""
    from . import tasks

    manifest = tasks.load_manifest(
        args.manifest,
        agent_workspace=args.snapshots,
        verifier_root=args.verifier_root,
    )
    selected = [tasks.get_task(manifest, task_id) for task_id in args.task_id]
    if len({task["task_id"] for task in selected}) != len(selected):
        raise ValueError("Select each width-sweep task only once")
    if any(task.get("split") == "final" for task in selected):
        raise ValueError("Width calibration accepts training/development tasks only")
    if len(selected) * args.group_size < max(WIDTHS):
        raise ValueError("Select enough tasks to fill all 16 concurrent lanes")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    args.command = "width-sweep"
    # Defer Modal imports and endpoint credential validation until after all
    # local frozen-task and budget checks have passed.
    from . import staging
    from .__main__ import _runner

    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing width-sweep receipt; choose a new output path")
    selected = _load_selected_tasks(args)
    reservation = len(selected) * args.group_size * len(WIDTHS) * args.episode_cost_bound_usd
    if reservation > args.budget_usd + 1e-9:
        raise ValueError(f"sweep reservation ${reservation:.2f} exceeds budget ${args.budget_usd:.2f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    coach_metrics = {"calls": 0, "wait_seconds": [], "unavailable": 0}
    coach_lock = threading.Lock()
    coach_gate = threading.BoundedSemaphore(4)
    coach_state = threading.local()
    coach_captures: dict[str, dict[str, Any]] = {}
    trace_count = 0
    trace_path = args.output.parent / f".{args.output.name}.coaching" / "coaching-trace.jsonl"
    if args.codex_coach:
        if trace_path.parent.exists():
            raise ValueError("Refusing to append to an existing coaching trace; choose a new output path")
        trace_path.parent.mkdir(mode=0o700)
        trace_path.parent.chmod(0o700)

    def coach_factory():
        from .coach import make_codex_coach

        def bounded_coach(*call_args, **call_kwargs):
            queued = time.monotonic()
            coach_deadline = queued + 55
            acquired = coach_gate.acquire(timeout=55)
            waited = time.monotonic() - queued
            with coach_lock:
                coach_metrics["calls"] += 1
                coach_metrics["wait_seconds"].append(waited)
            if not acquired:
                with coach_lock:
                    coach_metrics["unavailable"] += 1
                return None
            try:
                remaining = coach_deadline - time.monotonic()
                if remaining <= 0.05:
                    with coach_lock:
                        coach_metrics["unavailable"] += 1
                    return None
                coach = make_codex_coach(timeout_seconds=min(40, remaining))
                payload = call_args[0] if call_args and isinstance(call_args[0], Mapping) else call_kwargs
                answer = coach(*call_args, **call_kwargs)
                if answer is None:
                    with coach_lock:
                        coach_metrics["unavailable"] += 1
                elif getattr(coach_state, "current", None) is not None:
                    feedback = payload.get("public_feedback", {}) if isinstance(payload, Mapping) else {}
                    coach_state.current["hint"] = answer
                    coach_state.current["coach_context"] = {
                        "public_feedback": {
                            key: feedback.get(key) for key in (
                                "passed", "exit_code", "timed_out", "execution_error"
                            ) if isinstance(feedback, Mapping)
                        }
                    }
                return answer
            finally:
                coach_gate.release()
        return bounded_coach

    args._coach_factory = coach_factory if args.codex_coach else None
    runner = _runner(args)
    def workspace_factory(task, run_id, _model):
        root = Path(tempfile.mkdtemp(prefix="width-job-", dir=args.output.parent))
        return staging.stage_snapshot(args.snapshots / task["task_id"], task["revision"], root / "checkout")

    def execute(**kwargs):
        coach_state.current = {"hint": None, "coach_context": {}}
        try:
            return runner(task=kwargs["task"],
                          workspace=kwargs["workspace"], model=kwargs["model"],
                          run_id=kwargs["run_id"], timeout_seconds=kwargs["timeout_seconds"],
                          max_cost_usd=kwargs["max_cost_usd"])
        finally:
            with coach_lock:
                coach_captures[kwargs["run_id"]] = dict(coach_state.current)
            del coach_state.current
            shutil.rmtree(kwargs["workspace"].parent, ignore_errors=True)

    def persist_coaching_trace(*, task, result, run_id, repeat_index, width):
        nonlocal trace_count
        with coach_lock:
            captured = coach_captures.pop(run_id, {})
        if append_verified_coaching_trace(
            trace_path, task=task, result=result, run_id=run_id,
            repeat_index=repeat_index, width=width, captured=captured,
        ):
            trace_count += 1

    execute.modal_app_id = getattr(runner, "modal_app_id", None)
    try:
        result = run_width_sweep(tasks=selected, model=args.model, episode_runner=execute,
                                 workspace_factory=workspace_factory,
                                 group_size=args.group_size,
                                 timeout_seconds=args.timeout,
                                 episode_cost_bound_usd=args.episode_cost_bound_usd,
                                 budget_usd=args.budget_usd,
                                 receipt_path=args.output,
                                 coaching_trace_callback=persist_coaching_trace)
        result["modal_worker_app_id"] = execute.modal_app_id
        result["coaching_trace"] = {
            "file": str(trace_path) if trace_count else None,
            "records": trace_count,
            "scope": "train_split_only_independently_verified_coached_repairs",
            "stored_fields": ["task_id", "run_id", "repeat_index", "width", "public_failure_summary", "sanitized_sol_guidance"],
        }
        coach_waits = coach_metrics["wait_seconds"]
        result["coach_capacity"] = {
            "max_concurrent_coaches": 4,
            "calls": coach_metrics["calls"],
            "unavailable": coach_metrics["unavailable"],
            "mean_queue_wait_seconds": (sum(coach_waits) / len(coach_waits) if coach_waits else None),
            "max_queue_wait_seconds": max(coach_waits) if coach_waits else None,
        }
        write_record(args.output, result)
    finally:
        # Modal Apps are named resources and only stop when the caller requests
        # it; this worker app owns CPU actors, not the independently managed GPU
        # inference endpoint. The endpoint's deployment receipt controls teardown.
        pass
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if (result.get("status") == "complete"
                 and result.get("selection_status") == "qualified_width_selected") else 2


if __name__ == "__main__":
    raise SystemExit(main())
