"""Offline-friendly capacity and paired-promotion evaluation helpers.

All model execution and workspace creation are injected. This module never
starts Modal resources; a caller can bind ``workflow.run_episode`` (and its
endpoint credentials) in ``episode_runner``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from math import comb, isfinite
import fcntl
import functools
from pathlib import Path
from statistics import median
from threading import Lock
from time import monotonic
from typing import Any, Callable, Iterable, Mapping, Sequence
import inspect
import hashlib
import json
from uuid import uuid4

from harness.records import read_record, write_record


MAX_INFRASTRUCTURE_RETRY_RESERVE_USD = 0.63


def _journal_locked(function):
    """Hold a process lock for the full lifetime of a resumable paired run."""
    @functools.wraps(function)
    def wrapped(*args, journal_directory=None, journal_identity=None, **kwargs):
        if journal_directory is None:
            if journal_identity is not None:
                raise ValueError("journal_identity requires journal_directory")
            return function(*args, journal_directory=None, journal_identity=None, **kwargs)
        if journal_identity is None or not isinstance(journal_identity, Mapping) or not journal_identity:
            raise ValueError("a non-empty journal_identity is required with journal_directory")
        directory = Path(journal_directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = directory / ".paired.lock"
        with lock_path.open("a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                return function(*args, journal_directory=directory,
                                journal_identity=journal_identity, **kwargs)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return wrapped


EpisodeRunner = Callable[..., Mapping[str, Any]]
WorkspaceFactory = Callable[[Mapping[str, Any], str, str], Any]


def _task_id(task: Mapping[str, Any]) -> str:
    value = task.get("task_id")
    if value is None or str(value) == "":
        raise ValueError("each task must include a non-empty task_id")
    return str(value)


def _call_episode(
    episode_runner: EpisodeRunner,
    workspace_factory: WorkspaceFactory,
    task: Mapping[str, Any],
    model: str,
    run_id: str,
    **extra: Any,
) -> dict[str, Any]:
    task_copy = deepcopy(dict(task))
    workspace = workspace_factory(task_copy, run_id, model)
    kwargs = {"task": task_copy, "workspace": workspace, "model": model, "run_id": run_id, **extra}
    try:
        signature = inspect.signature(episode_runner)
    except (TypeError, ValueError):
        signature = None
    accepts_arbitrary_kwargs = signature is not None and any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    max_cost_forwarded = accepts_arbitrary_kwargs or (signature is not None and "max_cost_usd" in signature.parameters)
    if signature is not None and not accepts_arbitrary_kwargs:
        kwargs = {key: value for key, value in kwargs.items() if key in signature.parameters}
    result = episode_runner(**kwargs)
    if not isinstance(result, Mapping):
        raise TypeError("episode_runner must return a mapping")
    normalized = dict(result)
    normalized.setdefault("task_id", _task_id(task))
    normalized["task_id"] = str(normalized["task_id"])
    normalized["model"] = model
    normalized["run_id"] = run_id
    normalized["verified"] = bool(normalized.get("verified", False))
    normalized["first_pass"] = bool(normalized.get("first_pass", False))
    normalized["coach_used"] = bool(normalized.get("coach_used", False))
    normalized["generated_tokens"] = _number_or_none(normalized.get("generated_tokens"))
    normalized["wall_seconds"] = _number_or_none(normalized.get("wall_seconds"))
    normalized["cost_usd"] = _episode_cost(normalized)
    normalized["_max_cost_forwarded"] = max_cost_forwarded
    normalized["_cost_cap_enforced"] = normalized.get("cost_cap_enforced") is True
    normalized["provider_intervals"] = [
        {"start_monotonic": start, "end_monotonic": end, "duration_seconds": end - start}
        for start, end in _provider_intervals(result)
    ]
    return normalized


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not isfinite(float(value)) or value < 0:
        return None
    return float(value)


def _episode_cost(result: Mapping[str, Any]) -> float | None:
    # A numeric estimate is not spend. Only an explicit measured-cost flag counts.
    if result.get("cost_measured") is not True:
        return None
    # cost_usd is canonical; cost is accepted for runners with a generic field.
    value = result.get("cost_usd", result.get("cost"))
    return _number_or_none(value)


def _median(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return float(median(present)) if present else None


def _wilson(successes: int, trials: int, z: float = 1.959963984540054) -> dict[str, float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    margin = z * ((p * (1 - p) / trials + z * z / (4 * trials * trials)) ** 0.5) / denom
    return {"low": max(0.0, center - margin), "high": min(1.0, center + margin)}


def _interval(value: Any) -> tuple[float, float] | None:
    """Read an explicitly measured provider inference interval, if present."""
    if not isinstance(value, Mapping):
        return None
    for start_key, end_key in (
        ("provider_inference_started_at", "provider_inference_finished_at"),
        ("start_monotonic", "end_monotonic"),
        ("start", "end"),
        ("inference_started_at", "inference_finished_at"),
    ):
        start = _number_or_none(value.get(start_key))
        end = _number_or_none(value.get(end_key))
        if start is not None and end is not None and end >= start:
            return start, end
    return None


def _provider_intervals(value: Any) -> list[tuple[float, float]]:
    """Extract absolute provider request intervals from workflow or runner receipts."""
    if not isinstance(value, Mapping):
        return []
    canonical = value.get("provider_intervals")
    keys = ("provider_intervals",) if isinstance(canonical, (list, tuple)) else (
        "provider_request_intervals", "provider_intervals_seconds"
    )
    direct = _interval(value) if keys[0] != "provider_intervals" else None
    intervals = [direct] if direct is not None else []
    for key in keys:
        records = value.get(key)
        if not isinstance(records, (list, tuple)):
            continue
        for record in records:
            parsed = _interval(record)
            if parsed is None and isinstance(record, (list, tuple)) and len(record) == 2:
                start, end = (_number_or_none(part) for part in record)
                if start is not None and end is not None and end >= start:
                    parsed = (start, end)
            if parsed is not None:
                intervals.append(parsed)
    return intervals


def _has_measured_overlap(results: Sequence[Mapping[str, Any]], *, width: int) -> bool:
    """Return true only for client-observed intervals overlapping across run IDs."""
    if width <= 1:
        return False
    by_run: dict[str, list[tuple[float, float]]] = {}
    for result in results:
        run_id = result.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            continue
        by_run.setdefault(run_id, []).extend(_provider_intervals(result))
    runs = list(by_run.items())
    for index, (run_id, intervals) in enumerate(runs):
        for other_run_id, other_intervals in runs[index + 1 :]:
            if other_run_id == run_id:
                continue
            if any(max(start, other_start) < min(end, other_end)
                   for start, end in intervals
                   for other_start, other_end in other_intervals):
                return True
    # A controller may summarize streamed events, but it must name at least two
    # distinct run IDs so a same-run overlap cannot qualify task concurrency.
    result_run_ids = set(by_run)
    for result in results:
        overlap_runs = result.get("provider_overlap_run_ids")
        if (result.get("provider_overlap_verified") is True
                and result.get("provider_overlap_evidence") == "stream"
                and isinstance(overlap_runs, (list, tuple))
                and len(set(item for item in overlap_runs if isinstance(item, str))) >= 2
                and set(overlap_runs).issubset(result_run_ids)):
            return True
    return False


def _peak_observed_streams(results: Sequence[Mapping[str, Any]]) -> int | None:
    events = []
    for result in results:
        run_id = result.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            continue
        for started, ended in _provider_intervals(result):
            if started < ended:
                events.extend([(started, 1, run_id), (ended, -1, run_id)])
    if not events:
        return None
    active: dict[str, int] = {}
    peak = 0
    for _, change, run_id in sorted(events):
        count = active.get(run_id, 0) + change
        if count:
            active[run_id] = count
        else:
            active.pop(run_id, None)
        peak = max(peak, len(active))
    return peak


def _is_infrastructure_failure(result: Mapping[str, Any]) -> bool:
    status = str(result.get("status", "")).lower()
    error_kind = str(result.get("error_kind", "")).lower()
    return status in {"failed", "infrastructure_error", "infrastructure_failure", "timed_out", "error"} or error_kind in {
        "configuration_error", "worker_error", "public_check_error", "verifier_error", "timeout", "rpc_error", "runner_exception",
    }


def run_capacity(
    *,
    tasks: Sequence[Mapping[str, Any]],
    episode_runner: EpisodeRunner,
    workspace_factory: WorkspaceFactory,
    model: str,
    widths: Sequence[int] = (1, 2, 4, 8),
    waves: int = 2,
    goodput_target_gain: float = 0.10,
    budget_usd: float | None = None,
    episode_cost_bound_usd: float | None = None,
    allow_partial_token_aggregation: bool = False,
) -> dict[str, Any]:
    """Measure serially increasing concurrency using frozen tasks and isolated workspaces.

    ``episode_runner`` is called with ``task``, ``workspace``, ``model``,
    ``run_id``, and ``concurrency_width``. Results must report ``verified``.
    Client observed stream timestamps qualify overlap only when intervals from
    distinct task run IDs intersect. Optional cost bounds reserve budget before
    a width is scheduled; estimates are reported as reservations, never spend.
    """
    if not tasks:
        raise ValueError("tasks must be non-empty")
    if waves < 1:
        raise ValueError("waves must be at least 1")
    if (budget_usd is None) != (episode_cost_bound_usd is None):
        raise ValueError("budget_usd and episode_cost_bound_usd must be supplied together")
    if budget_usd is not None and (
        not isfinite(budget_usd) or not isfinite(episode_cost_bound_usd)
        or budget_usd < 0 or episode_cost_bound_usd <= 0
    ):
        raise ValueError("capacity budget must be non-negative and episode cost bound positive")
    if not isfinite(goodput_target_gain):
        raise ValueError("goodput_target_gain must be finite")
    normalized_widths = tuple(dict.fromkeys(int(width) for width in widths))
    if not normalized_widths or normalized_widths[0] != 1 or any(width < 1 for width in normalized_widths):
        raise ValueError("widths must start with 1 and contain positive integers")
    if normalized_widths != tuple(sorted(normalized_widths)):
        raise ValueError("widths must be in ascending order")
    frozen_tasks = tuple(deepcopy(dict(task)) for task in tasks)
    for task in frozen_tasks:
        _task_id(task)

    measurements: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    stopped_for_gain = False
    stop_reason: str | None = None
    reserved_cost = 0.0
    capacity_id = f"pi-capacity-{uuid4().hex}"
    for width in normalized_widths:
        jobs = [(task, wave) for wave in range(waves) for task in frozen_tasks]
        width_reservation = len(jobs) * float(episode_cost_bound_usd) if episode_cost_bound_usd is not None else None
        if budget_usd is not None and width_reservation is not None and reserved_cost + width_reservation > budget_usd + 1e-9:
            stop_reason = "budget_blocked"
            break
        if width_reservation is not None:
            reserved_cost += width_reservation
        started = monotonic()

        def execute(job: tuple[Mapping[str, Any], int]) -> dict[str, Any]:
            task, wave = job
            run_id = f"{capacity_id}-w{width}-{wave + 1}-{_task_id(task)}"
            try:
                return _call_episode(
                    episode_runner,
                    workspace_factory,
                    task,
                    model,
                    run_id,
                    concurrency_width=width,
                    max_cost_usd=episode_cost_bound_usd,
                )
            except Exception as error:
                return {
                    "task_id": _task_id(task), "model": model, "run_id": run_id,
                    "verified": False, "first_pass": False, "coach_used": False,
                    "generated_tokens": None, "wall_seconds": None, "cost_usd": None,
                    "status": "infrastructure_error", "error_kind": "runner_exception",
                    "error": f"{type(error).__name__}: {str(error)[:300]}",
                    "provider_intervals": [], "_max_cost_forwarded": False,
                    "_cost_cap_enforced": False,
                }

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix=f"pi-capacity-{width}") as pool:
            futures = [pool.submit(execute, job) for job in jobs]
            for future in as_completed(futures):
                results.append(future.result())
        elapsed = max(monotonic() - started, 1e-9)
        completed = sum(1 for result in results if result["verified"])
        goodput = completed / elapsed
        previous_goodput = measurements[-1]["verified_tasks_per_second"] if measurements else None
        gain_previous = None if not previous_goodput else goodput / previous_goodput - 1
        baseline_goodput = measurements[0]["verified_tasks_per_second"] if measurements else None
        gain_baseline = None if not baseline_goodput else goodput / baseline_goodput - 1
        measured_overlap = _has_measured_overlap(results, width=width)
        infrastructure_failures = sum(1 for result in results if _is_infrastructure_failure(result))
        token_results = [r for r in results if r["generated_tokens"] is not None]
        usage_coverage = (
            "complete" if len(token_results) == len(results)
            else "partial" if token_results else "unmeasured"
        )
        token_metrics_allowed = usage_coverage == "complete" or (
            usage_coverage == "partial" and allow_partial_token_aggregation
        )
        measured_tokens = sum(r["generated_tokens"] for r in token_results) if token_metrics_allowed else None
        tokens_per_second = (
            measured_tokens / elapsed
            if measured_tokens is not None and elapsed > 0
            else None
        )
        measured_costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
        measured_width_cost = sum(measured_costs) if measured_costs else None
        cost_bound_violations = (
            sum(cost > episode_cost_bound_usd for cost in measured_costs)
            if episode_cost_bound_usd is not None else 0
        )
        selection_eligible = not infrastructure_failures and (width == 1 or (
            len(jobs) >= width and measured_overlap and gain_previous is not None
            and gain_previous >= goodput_target_gain
        ))
        measurement = {
            "width": width,
            "waves": waves,
            "attempted": len(jobs),
            "verified": completed,
            "elapsed_seconds": elapsed,
            "verified_tasks_per_second": goodput,
            "gain_vs_width_1": gain_baseline,
            "gain_vs_previous_width": gain_previous,
            "measured_provider_overlap": measured_overlap,
            "client_observed_stream_overlap": measured_overlap,
            "peak_client_observed_streams": _peak_observed_streams(results),
            "selection_eligible": selection_eligible,
            "infrastructure_failures": infrastructure_failures,
            "generated_tokens": measured_tokens,
            "generated_tokens_per_second": tokens_per_second,
            "generated_tokens_scope": (
                "measured_episodes_lower_bound_over_full_width"
                if usage_coverage == "partial" and token_metrics_allowed else usage_coverage
            ),
            "generated_tokens_coverage": usage_coverage,
            "generated_tokens_measured_episodes": len(token_results),
            "unknown_token_episodes": len(results) - len(token_results),
            "measured_cost_usd": measured_width_cost,
            "episode_cost_bound_violations": cost_bound_violations,
            "estimated_cost_reservation_usd": width_reservation,
            "runner_enforced_episode_cost_caps": sum(1 for r in results if r["_cost_cap_enforced"]),
            "cost_usd": measured_width_cost,
            "unknown_cost_episodes": sum(1 for r in results if r["cost_usd"] is None),
            "episodes": results,
        }
        measurements.append(measurement)
        all_results.extend(results)
        if infrastructure_failures:
            stop_reason = "infrastructure_failure"
            break
        if cost_bound_violations:
            stop_reason = "measured_episode_bound_overrun"
            break
        measured_total = sum(r["cost_usd"] for r in all_results if r["cost_usd"] is not None)
        if budget_usd is not None and measured_total > budget_usd + 1e-9:
            stop_reason = "measured_cost_overrun"
            break
        # Compare adjacent goodput. A width below the gain target is a plateau;
        # retain the prior eligible peak instead of promoting the plateau width.
        if width != 1 and gain_previous is not None and gain_previous < goodput_target_gain:
            stopped_for_gain = True
            stop_reason = "goodput_plateau"
            break

    eligible = [row for row in measurements if row["selection_eligible"]]
    peak = max(eligible, key=lambda row: row["verified_tasks_per_second"]) if eligible else None
    total_measured_costs = [r["cost_usd"] for r in all_results if r["cost_usd"] is not None]
    if stop_reason == "infrastructure_failure":
        status = "infrastructure_failure"
    elif stop_reason in {"measured_cost_overrun", "measured_episode_bound_overrun"}:
        status = "cost_overrun"
    elif stop_reason == "budget_blocked":
        status = "budget_blocked"
    else:
        status = "complete"
    return {
        "status": status,
        "model": model,
        "task_count": len(frozen_tasks),
        "waves": waves,
        "measurements": measurements,
        "selected_width": peak["width"] if peak else None,
        "selected_goodput_tasks_per_second": peak["verified_tasks_per_second"] if peak else None,
        "stopped_after_below_target_gain": stopped_for_gain,
        "stop_reason": stop_reason,
        "provider_overlap_measured": any(row["client_observed_stream_overlap"] for row in measurements),
        "cloud_qualified": bool(peak and peak["width"] > 1),
        "budget_usd": budget_usd,
        "estimated_cost_reservation_usd": reserved_cost if episode_cost_bound_usd is not None else None,
        "measured_cost_usd": sum(total_measured_costs) if total_measured_costs else None,
        "total_cost_usd": sum(total_measured_costs) if total_measured_costs else None,
        "runner_enforced_episode_cost_caps": sum(1 for r in all_results if r["_cost_cap_enforced"]),
        "unknown_cost_episodes": sum(1 for r in all_results if r["cost_usd"] is None),
    }


def _binomial_improvement_p(wins: int, losses: int) -> float | None:
    discordant = wins + losses
    if discordant == 0:
        return None
    # One-sided exact sign test: probability of this many or more wins under p=.5.
    return sum(comb(discordant, k) for k in range(wins, discordant + 1)) / (2**discordant)


def _qwen_success(result: Mapping[str, Any]) -> bool:
    # Falls back are a separate outcome and never count as Qwen-authored fixes.
    provenance = str(result.get("adapter_provenance", result.get("solution_provenance", ""))).lower()
    fallback = result.get("sol_authored_fallback") is True or provenance in {"sol", "sol_fallback", "fallback"}
    valid_qwen_provenance = {
        "qwen", "qwen_adapter", "pi_adapter", "candidate_adapter", "trained_adapter", "adapter"
    }
    provenance_valid = not provenance or provenance in valid_qwen_provenance
    return bool(result.get("verified")) and not fallback and provenance_valid


def _category(task: Mapping[str, Any]) -> str:
    return str(task.get("category", task.get("difficulty", task.get("task_type", "")))).strip().lower()


@_journal_locked
def run_paired(
    *,
    target_tasks: Sequence[Mapping[str, Any]],
    episode_runner: EpisodeRunner,
    workspace_factory: WorkspaceFactory,
    base_model: str,
    candidate_model: str,
    budget_usd: float,
    episode_cost_bound_usd: float,
    fallback_tasks: Sequence[Mapping[str, Any]] | None = None,
    timeout_seconds: float = 300.0,
    target_count: int = 40,
    fallback_count: int = 24,
    everyday_count: int = 32,
    long_count: int = 8,
    fallback_everyday_count: int = 20,
    fallback_long_count: int = 4,
    token_ratio_limit: float = 1.10,
    time_ratio_limit: float = 1.10,
    minimum_net_fixes: int = 2,
    require_regression_evidence: bool = True,
    pair_concurrency: int = 1,
    infrastructure_retry_reserve_usd: float = 0.0,
    journal_directory: Path | None = None,
    journal_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full target cohort or its predeclared, stratified fallback subset.

    Every pair is run AB or BA (alternating over a deterministic, frozen list),
    with distinct workspaces. ``episode_cost_bound_usd`` is reserved twice
    before each pair and forwarded to capable runners as ``max_cost_usd``. If
    the budget cannot reserve the full target cohort, the function selects the
    supplied fallback cohort before running any jobs. Unknown costs remain
    unknown; actual cost above the declared bound blocks promotion. At most
    ``pair_concurrency`` pairs run in one reserved wave; each pair's two arms
    stay sequential, and failures stop dispatch of subsequent waves.
    """
    if not isfinite(budget_usd) or not isfinite(episode_cost_bound_usd) or budget_usd < 0 or episode_cost_bound_usd <= 0:
        raise ValueError("budget_usd must be non-negative and episode_cost_bound_usd positive")
    if base_model == candidate_model:
        raise ValueError("base_model and candidate_model must differ")
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if pair_concurrency not in {1, 2, 4, 8}:
        raise ValueError("pair_concurrency must be one of 1, 2, 4, or 8")
    if (not isfinite(infrastructure_retry_reserve_usd)
            or not 0 <= infrastructure_retry_reserve_usd <= MAX_INFRASTRUCTURE_RETRY_RESERVE_USD):
        raise ValueError(
            "infrastructure_retry_reserve_usd must be between $0 and "
            f"${MAX_INFRASTRUCTURE_RETRY_RESERVE_USD:.2f}"
        )
    if infrastructure_retry_reserve_usd > 0 and journal_directory is None:
        raise ValueError("infrastructure retry reserve requires a durable paired journal")
    if len(target_tasks) != target_count:
        raise ValueError(f"target_tasks must contain exactly {target_count} frozen tasks")
    target = tuple(deepcopy(dict(task)) for task in target_tasks)
    target_ids = [_task_id(task) for task in target]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("target task_id values must be unique")
    full_everyday = sum(_category(task) in {"everyday", "standard", "short", "bounded"} for task in target)
    full_long = sum(_category(task) in {"long", "long_horizon", "long-horizon"} for task in target)
    if full_everyday != everyday_count or full_long != long_count:
        raise ValueError(f"target cohort must contain {everyday_count} everyday/bounded and {long_count} long tasks")

    reserved_per_pair = 2 * episode_cost_bound_usd
    max_affordable_pairs = int((budget_usd + 1e-9) // reserved_per_pair)
    budget_blocked = False
    if max_affordable_pairs >= target_count:
        selected = target
        selected_cohort = "target"
        required_pairs = target_count
        expected_count = target_count
    else:
        if fallback_tasks is None or len(fallback_tasks) != fallback_count:
            raise ValueError("budget cannot cover target cohort; provide the predeclared fallback_tasks cohort")
        fallback = tuple(deepcopy(dict(task)) for task in fallback_tasks)
        fallback_ids = [_task_id(task) for task in fallback]
        if len(set(fallback_ids)) != len(fallback_ids):
            raise ValueError("fallback task_id values must be unique")
        if not set(fallback_ids).issubset(set(target_ids)):
            raise ValueError("fallback_tasks must be a predeclared subset of target_tasks")
        if max_affordable_pairs < fallback_count:
            selected = ()
            budget_blocked = True
        else:
            selected = fallback
            budget_blocked = False
        selected_cohort = "fallback"
        required_pairs = fallback_count
        expected_count = fallback_count
    # For fallback runs, report stratum makeup and reject a misdeclared subset.
    if selected_cohort == "fallback":
        everyday = sum(_category(task) in {"everyday", "standard", "short", "bounded"} for task in selected)
        long = sum(_category(task) in {"long", "long_horizon", "long-horizon"} for task in selected)
        if (everyday, long) != (fallback_everyday_count, fallback_long_count):
            raise ValueError(
                "fallback cohort must contain "
                f"{fallback_everyday_count} everyday/bounded and {fallback_long_count} long tasks"
            )
    else:
        everyday, long = full_everyday, full_long

    combined_compute_envelope = _compute_envelope(journal_identity or {}, budget_usd)
    rows: list[dict[str, Any]] = []
    spent_known = 0.0
    known_cost_count = 0
    unknown_costs = 0
    cost_bound_violations = 0
    max_cost_forwarded_count = 0
    cost_cap_enforced_count = 0
    stop_reason: str | None = None
    journal_path = journal_directory / "paired-journal.json" if journal_directory is not None else None
    journal_mutex = Lock()
    journal = None
    if journal_path is not None:
        identity = {
            "caller": deepcopy(dict(journal_identity or {})),
            "base_model": base_model,
            "candidate_model": candidate_model,
            "budget_usd": budget_usd,
            "episode_cost_bound_usd": episode_cost_bound_usd,
            "timeout_seconds": timeout_seconds,
            "target_tasks": list(target),
            "fallback_tasks": [deepcopy(dict(task)) for task in fallback_tasks] if fallback_tasks is not None else None,
            "selected_cohort": selected_cohort,
            "selected_task_ids": [_task_id(task) for task in selected],
            "pair_order": [
                {"task_id": _task_id(task), "order": "AB" if index % 2 == 0 else "BA"}
                for index, task in enumerate(selected)
            ],
            "pair_concurrency": pair_concurrency,
            "target_count": target_count,
            "fallback_count": fallback_count,
            "everyday_count": everyday_count,
            "long_count": long_count,
            "fallback_everyday_count": fallback_everyday_count,
            "fallback_long_count": fallback_long_count,
            "token_ratio_limit": token_ratio_limit,
            "time_ratio_limit": time_ratio_limit,
            "minimum_net_fixes": minimum_net_fixes,
            "require_regression_evidence": require_regression_evidence,
        }
        if journal_path.exists():
            journal = read_record(journal_path)
            if journal.get("identity") != identity:
                raise ValueError("The paired journal identity does not match this benchmark request.")
        else:
            journal = {
                "schema_version": 2,
                "identity": identity,
                "report_id": f"pi-paired-{uuid4().hex}",
                "reserved_cost_usd": 0.0,
                "reserved_pairs": {},
                "pairs": {},
            }
            write_record(journal_path, journal)
        journal.setdefault("reserved_pairs", {})
        if journal.get("schema_version") != 2:
            raise ValueError("The paired journal schema is incompatible with resumable budgeting.")
        reserved_cost = float(journal.get("reserved_cost_usd", 0.0))
        # Overlay usage is derived from aggregate durable reservations. This
        # migrates legacy journals without changing their attempt history.
        derived_retry_usage = max(0.0, reserved_cost - budget_usd)
        recorded_retry_usage = journal.get("infrastructure_retry_reserve_used_usd")
        infrastructure_retry_reserve_used = (
            derived_retry_usage if recorded_retry_usage is None else float(recorded_retry_usage)
        )
        if abs(infrastructure_retry_reserve_used - derived_retry_usage) > 1e-8:
            raise ValueError("The paired journal's retry reserve usage does not match its attempt history")
        prior_retry_limit = float(journal.get(
            "infrastructure_retry_reserve_limit_usd", 0.0,
        ))
        infrastructure_retry_reserve_limit = max(
            prior_retry_limit, infrastructure_retry_reserve_usd,
        )
        if infrastructure_retry_reserve_limit > MAX_INFRASTRUCTURE_RETRY_RESERVE_USD + 1e-9:
            raise ValueError("The paired journal retry reserve exceeds the $0.63 hard cap")
        if infrastructure_retry_reserve_used > infrastructure_retry_reserve_limit + 1e-9:
            raise ValueError("The requested retry reserve is below already reserved retry attempts")
        journal["infrastructure_retry_reserve_limit_usd"] = infrastructure_retry_reserve_limit
        journal["infrastructure_retry_reserve_used_usd"] = infrastructure_retry_reserve_used
        write_record(journal_path, journal)
        report_id = journal["report_id"]
    else:
        report_id = f"pi-paired-{uuid4().hex}"
        infrastructure_retry_reserve_limit = 0.0
        infrastructure_retry_reserve_used = 0.0
    started = monotonic()
    if journal is None:
        reserved_cost = 0.0

    def journal_attempt_results() -> list[Mapping[str, Any]]:
        if journal is None:
            return []
        return [
            attempt["result"]
            for task_id in [_task_id(task) for task in selected]
            for model in (base_model, candidate_model)
            for attempt in journal["pairs"].get(task_id, {}).get("attempts", {}).get(model, [])
            if isinstance(attempt.get("result"), Mapping)
        ]

    def execute_pair(index: int, task: Mapping[str, Any], cohort: str) -> dict[str, Any]:
        task_id = _task_id(task)
        order = (base_model, candidate_model) if index % 2 == 0 else (candidate_model, base_model)
        arms: dict[str, dict[str, Any]] = {}
        pair_stop_reason: str | None = None
        pair_record = None
        if journal is not None:
            with journal_mutex:
                pair_record = journal["pairs"].setdefault(task_id, {"attempts": {base_model: [], candidate_model: []}})
        for arm_index, model in enumerate(order):
            history = pair_record["attempts"][model] if pair_record is not None else []
            if history and isinstance(history[-1].get("result"), Mapping) and not _is_infrastructure_failure(history[-1]["result"]):
                run_result = history[-1]["result"]
            else:
                attempt_number = len(history) + 1
                run_id = f"{report_id}-{cohort}-{index + 1:03d}-{task_id}-{('A' if arm_index == 0 else 'B')}"
                if attempt_number > 1:
                    run_id += f"-r{attempt_number:02d}"
                attempt = {"run_id": run_id, "status": "in_flight", "result": None}
                if pair_record is not None:
                    with journal_mutex:
                        if attempt_number > 1:
                            reserve = episode_cost_bound_usd
                            retry_used = float(journal.get("infrastructure_retry_reserve_used_usd", 0.0))
                            initial_reserved = sum(
                                float(value.get("initial_reservation_usd", 0.0))
                                for value in journal["reserved_pairs"].values()
                                if isinstance(value, Mapping)
                            )
                            extra_before = max(0.0, journal["reserved_cost_usd"] - budget_usd)
                            extra_after = max(0.0, journal["reserved_cost_usd"] + reserve - budget_usd)
                            extra_reserve = extra_after - extra_before
                            if (retry_used + extra_reserve > infrastructure_retry_reserve_limit + 1e-9
                                    or initial_reserved > budget_usd + 1e-9
                                    or journal["reserved_cost_usd"] + reserve
                                    > budget_usd + infrastructure_retry_reserve_limit + 1e-9):
                                pair_stop_reason = "budget_reservation_blocked"
                                break
                            journal["reserved_cost_usd"] += reserve
                            journal["infrastructure_retry_reserve_used_usd"] = retry_used + extra_reserve
                            attempt["reservation_kind"] = "infrastructure_retry"
                            attempt["reserved_cost_usd"] = reserve
                            attempt["retry_reserve_usd"] = extra_reserve
                        pair_record["attempts"][model].append(attempt)
                        write_record(journal_path, journal)
                try:
                    run_result = _call_episode(
                        episode_runner,
                        workspace_factory,
                        task,
                        model,
                        run_id,
                        timeout_seconds=timeout_seconds,
                        max_cost_usd=episode_cost_bound_usd,
                    )
                except Exception as error:
                    run_result = {
                        "task_id": task_id, "model": model, "run_id": run_id,
                        "verified": False, "first_pass": False, "coach_used": False,
                        "generated_tokens": None, "wall_seconds": None,
                        "cost_usd": None, "status": "infrastructure_error",
                        "error_kind": "runner_exception",
                        "error": f"{type(error).__name__}: {str(error)[:300]}",
                        "_max_cost_forwarded": False, "_cost_cap_enforced": False,
                    }
                if pair_record is not None:
                    with journal_mutex:
                        attempt.update({"status": str(run_result.get("status", "completed")), "result": run_result})
                        write_record(journal_path, journal)
            arms[model] = run_result
            if _is_infrastructure_failure(run_result):
                pair_stop_reason = "infrastructure_failure"
                break
            if run_result["cost_usd"] is not None and run_result["cost_usd"] > episode_cost_bound_usd:
                pair_stop_reason = "measured_episode_bound_overrun"
                break
        baseline = arms.get(base_model)
        candidate = arms.get(candidate_model)
        return {
            "index": index,
            "task_id": task_id,
            "cohort": cohort,
            "family": str(task.get("family", "unspecified")),
            "difficulty": _category(task),
            "order": "AB" if order[0] == base_model else "BA",
            "regression_sensitive": bool(task.get("regression_sensitive", task.get("regression", False))),
            "pair_complete": baseline is not None and candidate is not None,
            "infrastructure_failure": any(_is_infrastructure_failure(result) for result in arms.values()),
            "pair_stop_reason": pair_stop_reason,
            "base": baseline,
            "candidate": candidate,
            "base_qwen_success": _qwen_success(baseline) if baseline else False,
            "candidate_qwen_success": _qwen_success(candidate) if candidate else False,
            "base_verified": baseline["verified"] if baseline else False,
            "candidate_verified": candidate["verified"] if candidate else False,
            "base_sol_fallback": bool(baseline and (baseline.get("sol_authored_fallback") or str(baseline.get("adapter_provenance", "")).lower() in {"sol", "sol_fallback", "fallback"})),
            "candidate_sol_fallback": bool(candidate and (candidate.get("sol_authored_fallback") or str(candidate.get("adapter_provenance", "")).lower() in {"sol", "sol_fallback", "fallback"})),
            "attempt_history": (
                [attempt for model in (base_model, candidate_model) for attempt in pair_record["attempts"][model]]
                if pair_record is not None else None
            ),
        }

    ordered = [(index, task, selected_cohort) for index, task in enumerate(selected)]
    for batch_start in range(0, len(ordered), pair_concurrency):
        batch = ordered[batch_start : batch_start + pair_concurrency]
        if journal is not None:
            previous_results = journal_attempt_results()
            previous_known_spend = sum(
                result["cost_usd"] for result in previous_results if result.get("cost_usd") is not None
            )
            if previous_known_spend > budget_usd + 1e-9:
                stop_reason = "measured_cost_overrun"
                break
            if any(
                result.get("cost_usd") is not None and result["cost_usd"] > episode_cost_bound_usd
                for result in previous_results
            ):
                stop_reason = "measured_episode_bound_overrun"
                break
        if journal is not None:
            with journal_mutex:
                new_pairs = sum(
                    _task_id(task) not in journal["reserved_pairs"]
                    for _, task, _ in batch
                )
                wave_reservation = new_pairs * reserved_per_pair
                initial_reserved = sum(
                    float(value.get("initial_reservation_usd", 0.0))
                    for value in journal["reserved_pairs"].values()
                    if isinstance(value, Mapping)
                )
        else:
            wave_reservation = len(batch) * reserved_per_pair
            initial_reserved = reserved_cost
        # Reserve every in-flight pair before dispatching the wave. The full
        # selected-cohort preflight above is the global all-in ceiling.
        if (initial_reserved + wave_reservation > budget_usd + 1e-9
                or reserved_cost + wave_reservation
                > budget_usd + infrastructure_retry_reserve_limit + 1e-9):
            budget_blocked = True
            stop_reason = "budget_reservation_blocked"
            break
        reserved_cost += wave_reservation
        if journal is not None:
            with journal_mutex:
                for _, task, _ in batch:
                    task_id = _task_id(task)
                    if task_id not in journal["reserved_pairs"]:
                        journal["reserved_pairs"][task_id] = {
                            "initial_reservation_usd": reserved_per_pair,
                            "wave_index": batch_start // pair_concurrency,
                        }
                journal["reserved_cost_usd"] = reserved_cost
                journal["infrastructure_retry_reserve_used_usd"] = max(
                    0.0, reserved_cost - budget_usd,
                )
                write_record(journal_path, journal)
        wave_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="pi-paired") as pool:
            futures = [pool.submit(execute_pair, index, task, cohort) for index, task, cohort in batch]
            for future in as_completed(futures):
                wave_rows.append(future.result())
        wave_rows.sort(key=lambda row: row["index"])
        rows.extend(wave_rows)
        if journal is not None:
            reserved_cost = float(journal["reserved_cost_usd"])
        for row in wave_rows:
            for result in (row.get("base"), row.get("candidate")):
                if result is None:
                    continue
                if result["cost_usd"] is None:
                    unknown_costs += 1
                else:
                    known_cost_count += 1
                    spent_known += result["cost_usd"]
                    if result["cost_usd"] > episode_cost_bound_usd:
                        cost_bound_violations += 1
                max_cost_forwarded_count += int(result["_max_cost_forwarded"])
                cost_cap_enforced_count += int(result["_cost_cap_enforced"])
                if _is_infrastructure_failure(result):
                    stop_reason = "infrastructure_failure"
        if journal is not None:
            journal_results = journal_attempt_results()
            known_cost_count = sum(result.get("cost_usd") is not None for result in journal_results)
            spent_known = sum(
                result["cost_usd"] for result in journal_results if result.get("cost_usd") is not None
            )
            cost_bound_violations = sum(
                result.get("cost_usd") is not None and result["cost_usd"] > episode_cost_bound_usd
                for result in journal_results
            )
        if stop_reason == "infrastructure_failure":
            break
        if any(row.get("pair_stop_reason") == "budget_reservation_blocked" for row in wave_rows):
            stop_reason = "budget_reservation_blocked"
            budget_blocked = True
            break
        if cost_bound_violations:
            stop_reason = "measured_episode_bound_overrun"
            break
        if known_cost_count and spent_known > budget_usd:
            stop_reason = "measured_cost_overrun"
            break

    if journal is not None:
        all_attempts = [
            attempt
            for task_id in [_task_id(task) for task in selected]
            for model in (base_model, candidate_model)
            for attempt in journal["pairs"].get(task_id, {}).get("attempts", {}).get(model, [])
        ]
        attempt_results = [attempt["result"] for attempt in all_attempts if attempt.get("result") is not None]
        spent_known = sum(result["cost_usd"] for result in attempt_results if result.get("cost_usd") is not None)
        known_cost_count = sum(result.get("cost_usd") is not None for result in attempt_results)
        unknown_costs = len(all_attempts) - known_cost_count
        cost_bound_violations = sum(
            result["cost_usd"] > episode_cost_bound_usd
            for result in attempt_results if result.get("cost_usd") is not None
        )
        max_cost_forwarded_count = sum(bool(result.get("_max_cost_forwarded")) for result in attempt_results)
        cost_cap_enforced_count = sum(bool(result.get("_cost_cap_enforced")) for result in attempt_results)
        reserved_cost = float(journal.get("reserved_cost_usd", reserved_cost))
        infrastructure_retry_reserve_used = max(0.0, reserved_cost - budget_usd)
        if cost_bound_violations:
            stop_reason = "measured_episode_bound_overrun"
        elif known_cost_count and spent_known > budget_usd:
            stop_reason = "measured_cost_overrun"
    else:
        all_attempts = [
            attempt
            for row in rows
            for attempt in (row.get("attempt_history") or [])
            if attempt.get("result") is not None
        ]

    selected_rows = rows
    analysis_rows = [row for row in selected_rows if row["pair_complete"] and not row["infrastructure_failure"]]
    candidate_wins = sum(row["candidate_qwen_success"] and not row["base_qwen_success"] for row in analysis_rows)
    base_wins = sum(row["base_qwen_success"] and not row["candidate_qwen_success"] for row in analysis_rows)
    net_fixes = candidate_wins - base_wins
    regression_losses = [
        row["task_id"] for row in analysis_rows
        if row["regression_sensitive"] and row["base_qwen_success"] and not row["candidate_qwen_success"]
    ]
    shared_successes = [
        row for row in analysis_rows
        if row["base_qwen_success"] and row["candidate_qwen_success"]
    ]
    token_ratios = [row["candidate"]["generated_tokens"] / max(row["base"]["generated_tokens"], 1.0)
                    for row in shared_successes if row["base"]["generated_tokens"] is not None
                    and row["candidate"]["generated_tokens"] is not None]
    workflow_ratios = []
    for row in analysis_rows:
        base_time = row["base"].get("wall_seconds")
        candidate_time = row["candidate"].get("wall_seconds")
        if base_time is not None and base_time > 0 and candidate_time is not None and candidate_time > 0:
            workflow_ratios.append(min(candidate_time, timeout_seconds) / min(base_time, timeout_seconds))
    token_ratio = _median(token_ratios)
    time_ratio = _median(workflow_ratios)
    all_complete = (
        len(selected_rows) == expected_count
        and all(row["pair_complete"] and not row["infrastructure_failure"] for row in selected_rows)
        and not budget_blocked
        and stop_reason is None
    )
    bound_reservation_complete = required_pairs * reserved_per_pair <= budget_usd
    attempted_episodes = len(all_attempts) if journal is not None else sum(
        int(row["base"] is not None) + int(row["candidate"] is not None) for row in selected_rows
    )
    cost_cap_enforced = attempted_episodes > 0 and cost_cap_enforced_count == attempted_episodes
    baseline_passing_regressions = sum(
        row["regression_sensitive"] and row["base_qwen_success"] for row in analysis_rows
    )
    promotion_checks = {
        "complete_selected_cohort": all_complete,
        "full_target_cohort_selected": selected_cohort == "target",
        "predeclared_bound_fits_budget": bound_reservation_complete,
        "aggregate_cost_reconciled_within_budget": False,
        "no_measured_episode_cost_bound_overrun": cost_bound_violations == 0,
        "no_infrastructure_failures": not any(row["infrastructure_failure"] for row in selected_rows),
        "at_least_minimum_net_qwen_fixes": net_fixes >= minimum_net_fixes,
        "no_passing_regression_loss": not regression_losses,
        "complete_token_comparison": bool(shared_successes) and len(token_ratios) == len(shared_successes),
        "complete_time_comparison": bool(analysis_rows) and len(workflow_ratios) == len(analysis_rows),
        "shared_success_token_ratio_within_limit": token_ratio is not None and token_ratio <= token_ratio_limit,
        "capped_median_workflow_time_ratio_within_limit": time_ratio is not None and time_ratio <= time_ratio_limit,
        "baseline_passing_regression_evidence": (baseline_passing_regressions > 0) if require_regression_evidence else True,
    }
    promotion_eligible = all(promotion_checks.values())
    def cohort_summary(cohort_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        complete = [row for row in cohort_rows if row["pair_complete"]]
        passed = sum(bool(row["candidate_verified"]) for row in complete)
        return {
            "attempted_pairs": len(cohort_rows),
            "complete_pairs": len(complete),
            "infrastructure_failed_pairs": sum(bool(row["infrastructure_failure"]) for row in cohort_rows),
            "candidate_verified": passed,
            "candidate_verified_rate": passed / len(complete) if complete else None,
            "candidate_verified_rate_wilson_95": _wilson(passed, len(complete)),
            "candidate_sol_fallbacks": sum(bool(row["candidate_sol_fallback"]) for row in complete),
            "candidate_qwen_successes": sum(bool(row["candidate_qwen_success"]) for row in complete),
        }

    if stop_reason == "infrastructure_failure":
        report_status = "infrastructure_stopped"
    elif stop_reason in {"measured_cost_overrun", "measured_episode_bound_overrun"}:
        report_status = "cost_overrun"
    elif budget_blocked:
        report_status = "budget_blocked"
    else:
        report_status = "complete" if all_complete else "incomplete"
    for row in rows:
        row.pop("index", None)
    if journal is not None:
        episode_run_ids = [attempt["run_id"] for attempt in all_attempts]
    else:
        episode_run_ids = [
            result["run_id"]
            for row in rows
            for result in (row.get("base"), row.get("candidate"))
            if result is not None
        ]
    def quality_by(field: str) -> dict:
        grouped: dict[str, dict[str, int]] = {}
        for row in analysis_rows:
            result = grouped.setdefault(row[field], {"complete_pairs": 0, "baseline_verified": 0,
                                                     "candidate_verified": 0, "candidate_only": 0, "baseline_only": 0})
            base, candidate = row["base_qwen_success"], row["candidate_qwen_success"]
            result["complete_pairs"] += 1
            result["baseline_verified"] += int(base)
            result["candidate_verified"] += int(candidate)
            result["candidate_only"] += int(candidate and not base)
            result["baseline_only"] += int(base and not candidate)
        return dict(sorted(grouped.items()))

    return {
        "report_id": report_id,
        "status": report_status,
        **({"combined_compute_envelope":combined_compute_envelope} if combined_compute_envelope else {}),
        "base_model": base_model,
        "candidate_model": candidate_model,
        "budget_usd": budget_usd,
        "episode_cost_bound_usd": episode_cost_bound_usd,
        "selected_cohort": selected_cohort,
        "selected_task_ids": [_task_id(task) for task in selected],
        "selected_task_count": len(selected),
        "pair_concurrency": pair_concurrency,
        "episode_run_ids": episode_run_ids,
        "target_strata": {"everyday_or_bounded": everyday, "long": long},
        "reserved_cost_for_selected_cohort_usd": required_pairs * reserved_per_pair,
        "initial_cohort_reservation_budget_usd": budget_usd,
        "infrastructure_retry_reserve_limit_usd": infrastructure_retry_reserve_limit,
        "infrastructure_retry_reserve_used_usd": infrastructure_retry_reserve_used,
        "gross_infrastructure_retry_reservations_usd": (
            sum(
                float(attempt.get("reserved_cost_usd", 0.0))
                for pair in journal.get("pairs", {}).values()
                if isinstance(pair, Mapping)
                for attempts in pair.get("attempts", {}).values()
                if isinstance(attempts, list)
                for attempt in attempts[1:]
                if isinstance(attempt, Mapping)
            ) if journal is not None else 0.0
        ),
        "combined_reservation_ceiling_usd": budget_usd + infrastructure_retry_reserve_limit,
        "reserved_cost_for_dispatched_pairs_usd": reserved_cost,
        "known_episode_cost_usd": spent_known if known_cost_count else None,
        "known_episode_cost_count": known_cost_count,
        "unknown_cost_episodes": unknown_costs,
        "episode_cost_bound_violations": cost_bound_violations,
        "runner_received_per_episode_cost_bound": max_cost_forwarded_count == attempted_episodes,
        "runner_enforced_per_episode_cost_cap": cost_cap_enforced,
        "actual_cost_usd": None,
        "actual_cost_within_budget": None,
        "cost_reconciliation": {"status": "pending", "reason": "No trusted aggregate receipt attached."},
        "stop_reason": stop_reason,
        "elapsed_seconds": max(monotonic() - started, 0.0),
        "selected": cohort_summary(selected_rows),
        "quality_by_task_family": quality_by("family"),
        "quality_by_difficulty": quality_by("difficulty"),
        "paired_target": {
            "verified_baseline_fixes": sum(row["base_qwen_success"] for row in analysis_rows),
            "verified_candidate_fixes": sum(row["candidate_qwen_success"] for row in analysis_rows),
            "candidate_only_qwen_wins": candidate_wins,
            "base_only_qwen_wins": base_wins,
            "net_candidate_qwen_fixes": net_fixes,
            "one_sided_exact_sign_test_p": _binomial_improvement_p(candidate_wins, base_wins),
            "passing_regression_losses": regression_losses,
            "shared_qwen_success_pairs_with_token_measurement": len(token_ratios),
            "median_candidate_to_base_generated_token_ratio": token_ratio,
            "workflow_time_pairs_with_measurement": len(workflow_ratios),
            "capped_median_candidate_to_base_workflow_time_ratio": time_ratio,
        },
        "promotion_checks": promotion_checks,
        "promotion_eligible": promotion_eligible,
        "pairs": rows,
    }


def _compute_envelope(caller: Mapping[str, Any], worker_budget: float) -> dict | None:
    """The screened launch's immutable joint cap; legacy callers keep their cap."""
    if caller.get("combined_compute_budget_usd") is None:
        return None
    if (caller.get("combined_compute_budget_usd") != 18
            or caller.get("benchmark_budget_usd") != 8 or worker_budget != 8
            or caller.get("serving_attempt_budget_usd") != 5
            or caller.get("serving_attempt_count_limit") != 2):
        raise ValueError("Screened combined envelope must preserve $8 workers and two $5 endpoints")
    identity = deepcopy(dict(caller))
    digest = hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    return {"caller_identity":identity, "caller_identity_sha256":digest,
            "combined_compute_cap_usd":18, "worker_compute_cap_usd":8, "endpoint_compute_cap_usd":10}


def reconcile_aggregate_cost(
    report: Mapping[str, Any],
    receipt: Mapping[str, Any],
    *,
    trusted_sources: Sequence[str] = (),
) -> dict[str, Any]:
    """Attach an exclusively attributed, report-wide actual cost receipt.

    The receipt must reference this exact report and the exact executed run ID
    set. This deliberately records only aggregate spend; it never fabricates
    per-episode allocations from a shared Modal serving bill. A malformed,
    partial, or untrusted receipt leaves the promotion cost gate closed.
    """
    reconciled = deepcopy(dict(report))
    expected_report_id = str(report.get("report_id", ""))
    expected_run_ids = report.get("episode_run_ids")
    reasons: list[str] = []
    if not expected_report_id:
        reasons.append("report has no report_id")
    if not isinstance(expected_run_ids, list) or any(not isinstance(item, str) for item in expected_run_ids):
        reasons.append("report has no canonical episode_run_ids")
        expected_run_ids = []
    if not isinstance(receipt, Mapping):
        reasons.append("receipt is not a mapping")
        receipt = {}
    if receipt.get("report_id") != expected_report_id:
        reasons.append("receipt report_id does not match")
    receipt_run_ids = receipt.get("run_ids")
    if not isinstance(receipt_run_ids, (list, tuple)) or any(not isinstance(item, str) for item in receipt_run_ids):
        reasons.append("receipt must list the complete run_ids scope")
    elif len(receipt_run_ids) != len(expected_run_ids) or set(receipt_run_ids) != set(expected_run_ids):
        reasons.append("receipt run_ids do not exactly match report scope")
    if receipt.get("scope") != "entire_report":
        reasons.append("receipt scope must be entire_report")
    if receipt.get("attribution") != "exclusive_report":
        reasons.append("receipt must attest exclusive_report attribution")
    if receipt.get("coverage_complete") is not True:
        reasons.append("receipt must attest complete coverage")
    if receipt.get("currency") != "USD":
        reasons.append("receipt currency must be USD")
    receipt_id = receipt.get("receipt_id")
    source = receipt.get("source")
    if not isinstance(receipt_id, str) or not receipt_id.strip():
        reasons.append("receipt_id is missing")
    if not isinstance(source, str) or source not in set(trusted_sources):
        reasons.append("receipt source is not in trusted_sources")
    aggregate_budget = _number_or_none(report.get("budget_usd"))
    envelope = report.get("combined_compute_envelope")
    if envelope is not None:
        try:
            expected_envelope = _compute_envelope(envelope.get("caller_identity", {}), report.get("budget_usd"))
        except (AttributeError, TypeError, ValueError):
            expected_envelope = None
        if expected_envelope is None or envelope != expected_envelope:
            reasons.append("report combined compute envelope is invalid")
        elif receipt.get("caller_identity_sha256") != envelope["caller_identity_sha256"]:
            reasons.append("receipt does not bind the frozen combined compute identity")
        else:
            aggregate_budget = envelope["combined_compute_cap_usd"]
    amount = _number_or_none(receipt.get("actual_cost_usd"))
    if amount is None:
        reasons.append("actual_cost_usd must be a non-negative number")

    existing_cost = _number_or_none(report.get("known_episode_cost_usd"))
    if amount is not None and existing_cost is not None and amount + 1e-9 < existing_cost:
        reasons.append("aggregate receipt is below the already measured episode cost subtotal")

    if reasons:
        reconciled["cost_reconciliation"] = {
            "status": "rejected",
            "reasons": reasons,
            "receipt_id": receipt_id if isinstance(receipt_id, str) else None,
            "source": source if isinstance(source, str) else None,
        }
        reconciled["actual_cost_usd"] = None
        reconciled["actual_cost_within_budget"] = None
        reconciled.setdefault("promotion_checks", {})["aggregate_cost_reconciled_within_budget"] = False
    else:
        assert amount is not None
        within_budget = aggregate_budget is not None and amount <= aggregate_budget
        reconciled["cost_reconciliation"] = {
            "status": "reconciled",
            "receipt_id": receipt_id,
            "source": source,
            "scope": "entire_report",
            "attribution": "exclusive_report",
            "coverage_complete": True,
            "actual_cost_usd": amount,
            "aggregate_compute_budget_usd": aggregate_budget,
            "currency": "USD",
            "run_ids": list(expected_run_ids),
            "per_episode_allocation": None,
        }
        reconciled["actual_cost_usd"] = amount
        reconciled["actual_cost_within_budget"] = within_budget
        reconciled.setdefault("promotion_checks", {})["aggregate_cost_reconciled_within_budget"] = within_budget

    checks = reconciled.get("promotion_checks")
    if isinstance(checks, Mapping):
        reconciled["promotion_eligible"] = bool(checks) and all(checks.values())
    return reconciled

