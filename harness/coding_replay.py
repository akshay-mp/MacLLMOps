"""Fixed coding tasks for comparing serial and concurrent worker capacity.

The worker edits only a temporary capsule. Acceptance checks run in trusted
parent code and are never placed in that capsule.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import marshal
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Mapping

from .check_runner import run_frozen_check


PROBE_VERSION = "coding-replay-v2"
DEFAULT_REPEATS = 2
MAX_ATTEMPTS = 2
VERIFY_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class ReplayJob:
    id: str
    prompt: str
    files: Mapping[str, str]
    writable_paths: tuple[str, ...]
    verify: Callable[[Path], Mapping[str, Any] | bool]


def _run_python_check(capsule: Path, package: str, assertions: str) -> dict[str, Any]:
    """Run fixed assertions with the same offline sandbox used by the scheduler."""
    check_program = (
        "import sys\n"
        "import os\n"
        "sys.path.insert(0, os.getcwd())\n"
        f"from {package} import *\n"
        + assertions
    )
    return run_frozen_check(
        {
            "argv": [sys.executable, "-I", "-c", check_program],
            "cwd": ".",
            "timeout_seconds": VERIFY_TIMEOUT_SECONDS,
        },
        capsule,
        capsule.parent / "frozen-checks",
    )


def default_replay_jobs() -> list[ReplayJob]:
    """Return eight distinct two-file Python tasks with frozen behavior checks."""
    stubs = {
        "duration": (
            "format_duration(seconds)",
            """assert format_duration(0) == "0s"
assert format_duration(61) == "1m 1s"
assert format_duration(3661) == "1h 1m 1s"
try:
    format_duration(-1)
except ValueError:
    pass
else:
    raise AssertionError("negative seconds must be rejected")
""",
            "Implement `format_duration(seconds)` for nonnegative integer "
            "seconds. Use whole h, m, and s units with zero-sized units "
            "omitted, separated by one space, except return `0s` for zero. "
            "Reject negatives. Export "
            "it from `duration/__init__.py`.",
        ),
        "bytes": (
            "format_bytes(value)",
            """assert format_bytes(0) == "0 B"
assert format_bytes(1536) == "1.5 KiB"
assert format_bytes(1048576) == "1 MiB"
try:
    format_bytes(-1)
except ValueError:
    pass
else:
    raise AssertionError("negative sizes must be rejected")
""",
            "Implement `format_bytes(value)` for nonnegative integer byte "
            "counts using binary 1024-based units. Format converted values "
            "to at most one decimal place and trim a trailing `.0`. Reject "
            "negative values. Export it from `bytes/__init__.py`.",
        ),
        "slug": (
            "slugify(value)",
            """assert slugify(" Hello, World! ") == "hello-world"
assert slugify("A__B / C") == "a-b-c"
assert slugify("") == ""
""",
            "Implement `slugify(value)` by trimming and lowercasing, replacing "
            "each run of characters outside ASCII A–Z, a–z, and 0–9 with one "
            "hyphen, then stripping edge hyphens. Export it from `slug/__init__.py`.",
        ),
        "csv": (
            "column_totals(text)",
            """assert column_totals("item,qty\\npen,2\\nbook,3") == {"qty": 5}
assert column_totals("item,qty\\n") == {"qty": 0}
""",
            "Implement `column_totals(text)` for CSV text. Treat the first "
            "column as labels and every later column as an integer-valued "
            "measure. Return each measure header with its integer sum, "
            "including zero for a header with no data rows. Export it from "
            "`csv_totals/__init__.py`.",
        ),
        "progress": (
            "clamp_progress(value)",
            """assert clamp_progress(-2) == 0.0
assert clamp_progress(0.25) == 0.25
assert clamp_progress(2) == 1.0
""",
            "Implement `clamp_progress(value)` to return a float between 0.0 "
            "and 1.0, clamping values below or above the range. Export it "
            "from `progress/__init__.py`.",
        ),
        "pairs": (
            "parse_pairs(text)",
            """assert parse_pairs("a=1&b=x=y") == {"a": "1", "b": "x=y"}
assert parse_pairs("") == {}
try:
    parse_pairs("missing")
except ValueError:
    pass
else:
    raise AssertionError("pairs without equals must be rejected")
""",
            "Implement `parse_pairs(text)` for literal ampersand-separated "
            "key=value pairs. Empty input returns `{}`. Preserve characters "
            "as written and split each pair only at its first equals sign. "
            "Reject nonempty pairs without an equals sign with ValueError. "
            "Export it from `pairs/__init__.py`.",
        ),
        "extension": (
            "normalize_extension(path)",
            """assert normalize_extension("Report.PDF") == ".pdf"
assert normalize_extension("archive.tar.gz") == ".gz"
assert normalize_extension("README") == ""
""",
            "Implement `normalize_extension(path)` to return the final "
            "suffix in lowercase, including its leading dot. A name with no "
            "suffix or only a leading dot has an empty extension. Export it from "
            "`extension/__init__.py`.",
        ),
        "status": (
            "classify_status(code)",
            """assert classify_status(200) == "success"
assert classify_status(302) == "redirect"
assert classify_status(404) == "client_error"
assert classify_status(503) == "server_error"
""",
            "Implement `classify_status(code)` for integer HTTP status codes "
            "from 100 through 599. Return `success` for 200–299, `redirect` "
            "for 300–399, `client_error` for 400–499, and `server_error` "
            "for 500–599. Reject other codes. Export it from "
            "`status/__init__.py`.",
        ),
    }
    jobs: list[ReplayJob] = []
    for name, (symbol, assertions, task) in stubs.items():
        # Do not shadow Python's standard-library csv module in the frozen
        # verifier's import path. Keep the stable replay job id as `csv`.
        package = "csv_totals" if name == "csv" else name
        files = {
            f"{package}/__init__.py": (
                f"from .core import {symbol.split('(')[0]}\n"
                f"__all__ = [{symbol.split('(')[0]!r}]\n"
            ),
            f"{package}/core.py": (
                f"def {symbol}:\n"
                "    raise NotImplementedError\n"
            ),
        }

        def verify(capsule: Path, package: str = package,
                   assertions: str = assertions) -> dict[str, Any]:
            return _run_python_check(capsule, package, assertions)

        jobs.append(
            ReplayJob(
                id=name,
                prompt=(
                    "Complete this small coding task. Inspect the two owned "
                    "Python files and make the public import work.\n\n"
                    f"{task}\n"
                    "Keep the change focused. The operator runs independent "
                    "functional checks after this session."
                ),
                files=files,
                writable_paths=tuple(files),
                verify=verify,
            )
        )
    return jobs


def _normalise_job(value: ReplayJob | Mapping[str, Any]) -> ReplayJob:
    if isinstance(value, ReplayJob):
        job = value
    else:
        job = ReplayJob(
            id=str(value["id"]),
            prompt=str(value["prompt"]),
            files=value["files"],
            writable_paths=tuple(value["writable_paths"]),
            verify=value["verify"],
        )
    if not job.id or not job.files or not callable(job.verify):
        raise ValueError("each replay job needs an id, seeded files, and a trusted verifier")
    for relpath in (*job.files.keys(), *job.writable_paths):
        path = PurePosixPath(relpath)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError(f"unsafe replay path: {relpath!r}")
    if not set(job.files).issubset(set(job.writable_paths)):
        raise ValueError(f"seed files for {job.id} must be inside its writable allowlist")
    return job


def _verify_result(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"passed": value}
    if isinstance(value, Mapping):
        return dict(value, passed=bool(value.get("passed")))
    return {"passed": False, "error": "trusted verifier returned an invalid result"}


def _tree_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            result[path.relative_to(root).as_posix()] = "SYMLINK"
        elif path.is_file():
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _seed_capsule(job: ReplayJob, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for relpath, contents in job.files.items():
        target = destination / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")


def _call_verify(job: ReplayJob, capsule: Path) -> dict[str, Any]:
    try:
        return _verify_result(job.verify(capsule))
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def _changed_paths(before: Mapping[str, str], after: Mapping[str, str]) -> set[str]:
    return {
        path for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }


def _run_attempt(
    session: Callable[..., Mapping[str, Any]],
    job: ReplayJob,
    capsule: Path,
    prior_diagnostic: str | None,
) -> dict[str, Any]:
    prompt = job.prompt
    if prior_diagnostic:
        prompt += (
            "\n\nYour previous attempt did not pass its independent check. "
            "Use this diagnostic to repair the task in this fresh capsule:\n"
            + prior_diagnostic[:1800]
        )
    started = time.monotonic()
    result = session("worker", prompt, capsule)
    if not isinstance(result, Mapping):
        result = {"error": "session adapter returned an invalid result"}
    return {
        "result": dict(result),
        "duration_seconds": max(0.0, time.monotonic() - started),
    }


def _request_metrics(result: Mapping[str, Any], duration: float) -> list[dict[str, Any]]:
    rows = result.get("requests")
    if isinstance(rows, list):
        generation_rows = result.get("generation_intervals")
        interval_by_id = {
            row.get("request_id"): row
            for row in generation_rows
            if isinstance(row, Mapping) and row.get("request_id") is not None
        } if isinstance(generation_rows, list) else {}
        metrics = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            started = row.get("started_at")
            ended = row.get("ended_at")
            interval = interval_by_id.get(row.get("request_id"), {})
            streamed = row.get("streamed", row.get("streamed_interval"))
            first_byte = row.get(
                "stream_start_monotonic",
                row.get("first_byte_at", interval.get("stream_start_monotonic")),
            )
            if streamed is not False and first_byte is None and isinstance(started, (int, float)):
                ttft = row.get("observed_first_byte_seconds")
                if isinstance(ttft, (int, float)):
                    first_byte = started + ttft
            stream_end = row.get(
                "stream_end_monotonic",
                row.get("ended_at", interval.get("stream_end_monotonic")),
            )
            metrics.append({
                "request_id": row.get("request_id"),
                "status": row.get("status"),
                "input_tokens": (
                    row.get("reported_input_tokens")
                    if isinstance(row.get("reported_input_tokens"), int)
                    else row.get("estimated_input_tokens")
                ),
                "output_tokens": row.get("reported_output_tokens"),
                "requested_output_tokens": row.get("requested_output_tokens"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "stream_start_monotonic": first_byte,
                "stream_end_monotonic": stream_end,
                "streamed": streamed is True,
            })
        return metrics

    # Small injected test adapters may return one aggregate request. Production
    # OpenCode sessions provide per-upstream records above.
    start = result.get("generation_start_monotonic")
    end = result.get("generation_end_monotonic")
    return [{
        "request_id": None,
        "status": "completed",
        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "requested_output_tokens": result.get("requested_output_tokens"),
        "elapsed_seconds": duration,
        "stream_start_monotonic": start,
        "stream_end_monotonic": end,
        "streamed": (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and end > start
        ),
    }]


def _generation_overlap(records: Iterable[Mapping[str, Any]], required: int) -> bool:
    """Require a shared streamed interval across all real worker request windows."""
    events = []
    for worker_index, record in enumerate(records):
        requests = record.get("requests")
        if not isinstance(requests, list):
            requests = [record]
        for request in requests:
            if not isinstance(request, Mapping):
                continue
            if request.get("streamed") is not True:
                continue
            start = request.get(
                "stream_start_monotonic", request.get("generation_start_monotonic")
            )
            end = request.get(
                "stream_end_monotonic", request.get("generation_end_monotonic")
            )
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
                events.append((float(start), 1, worker_index))
                events.append((float(end), -1, worker_index))
    events.sort(key=lambda event: (event[0], event[1]))
    active_counts: dict[int, int] = {}
    for _, delta, worker_index in events:
        if delta == 1:
            active_counts[worker_index] = active_counts.get(worker_index, 0) + 1
            if len(active_counts) >= required:
                return True
        else:
            count = active_counts.get(worker_index, 0) - 1
            if count <= 0:
                active_counts.pop(worker_index, None)
            else:
                active_counts[worker_index] = count
    return required == 1 and bool(events)


def _worker(
    session: Callable[..., Mapping[str, Any]],
    job: ReplayJob,
    attempt_root: Path,
    repeat: int,
    width: int,
    max_attempts: int,
    gate: threading.Barrier | None,
    budgets: Mapping[str, Any],
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    diagnostic: str | None = None
    for number in range(1, max_attempts + 1):
        capsule = attempt_root / f"repeat-{repeat}" / f"width-{width}" / job.id / f"attempt-{number}"
        _seed_capsule(job, capsule)
        if gate is not None and number == 1:
            try:
                gate.wait(timeout=90)
            except threading.BrokenBarrierError:
                return {
                    "job": job.id, "accepted": False, "attempts": attempts,
                    "error": "worker start barrier failed",
                }

        before = _tree_hashes(capsule)
        attempt_started = time.monotonic()
        try:
            call = _call_session_with_budgets(
                session, job, capsule, diagnostic, budgets, attempt=number
            )
        except Exception as exc:
            attempts.append({
                "attempt": number, "accepted": False,
                "error": f"{type(exc).__name__}: {exc}",
                "duration_seconds": max(0.0, time.monotonic() - attempt_started),
                "model_requests": None,
                "tool_calls": None,
                "requests": [],
            })
            diagnostic = attempts[-1]["error"]
            continue

        after = _tree_hashes(capsule)
        changed = _changed_paths(before, after)
        outside = changed - set(job.writable_paths)
        symlinks = {path for path, digest in after.items() if digest == "SYMLINK"}
        check = _call_verify(job, capsule)
        result = call["result"]
        requests = _request_metrics(result, call["duration_seconds"])
        input_limit = budgets.get("verified_input_budget")
        output_limit = budgets.get("verified_output_budget", budgets.get("output_cap"))
        budget_violations = []
        for request in requests:
            input_tokens = request.get("input_tokens")
            output_tokens = request.get("output_tokens")
            requested_output = request.get("requested_output_tokens")
            if isinstance(input_limit, int) and isinstance(input_tokens, int) and input_tokens > input_limit:
                budget_violations.append("verified_input_budget_exceeded")
            if (
                isinstance(output_limit, int)
                and isinstance(requested_output, int)
                and requested_output > output_limit
            ):
                budget_violations.append("verified_output_budget_exceeded")
            if isinstance(output_limit, int) and isinstance(output_tokens, int) and output_tokens > output_limit:
                budget_violations.append("verified_output_budget_exceeded")
        model_requests = sum(
            request.get("status") in {"completed", "upstream_error"}
            for request in requests
        )
        input_tokens = sum(
            request["input_tokens"] for request in requests
            if isinstance(request.get("input_tokens"), int)
        )
        output_tokens = sum(
            request["output_tokens"] for request in requests
            if isinstance(request.get("output_tokens"), int)
        )
        accepted = (
            not outside and not symlinks and not budget_violations
            and all(request.get("status") == "completed" for request in requests)
            and check.get("passed", False)
        )
        attempts.append({
            "attempt": number,
            "accepted": accepted,
            "verification": check,
            "changed_paths": sorted(changed),
            "outside_allowlist": sorted(outside),
            "symlinks": sorted(symlinks),
            "budget_violations": budget_violations,
            "duration_seconds": call["duration_seconds"],
            "model_requests": result.get("model_requests", result.get("model_calls", model_requests)),
            "tool_calls": result.get("tool_calls"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "requests": requests,
            "error": result.get("error"),
        })
        if accepted:
            break
        diagnostic = json.dumps({
            "verification": check,
            "outside_allowlist": sorted(outside),
            "session_error": result.get("error"),
        }, ensure_ascii=False)
    return {
        "job": job.id,
        "accepted": bool(attempts and attempts[-1].get("accepted")),
        "attempts": attempts,
    }


def _call_session_with_budgets(
    session: Callable[..., Mapping[str, Any]],
    job: ReplayJob,
    capsule: Path,
    diagnostic: str | None,
    budgets: Mapping[str, Any],
    attempt: int = 1,
) -> dict[str, Any]:
    prompt = job.prompt
    if diagnostic:
        prompt += "\n\nIndependent check from the previous attempt:\n" + diagnostic[:1800]
    context = budgets.get("context_limit")
    input_limit = budgets.get("verified_input_budget")
    output_cap = budgets.get("output_cap")
    prompt += (
        "\n\nMeasured profile for this run:\n"
        f"- Total context limit: {context if context is not None else 'unknown'} tokens.\n"
        f"- Verified input budget for this workload: "
        f"{input_limit if input_limit is not None else 'unknown'} tokens.\n"
        f"- Maximum output: {output_cap if output_cap is not None else 'unknown'} tokens.\n"
        "Keep the request within those limits. If input size is unknown, "
        "work only from the files and task text shown in this session."
    )
    started = time.monotonic()
    parameters = inspect.signature(session).parameters
    accepts_owned_paths = (
        "owned_paths" in parameters
        or any(value.kind == inspect.Parameter.VAR_KEYWORD for value in parameters.values())
    )
    accepts_attempt = (
        "attempt" in parameters
        or any(value.kind == inspect.Parameter.VAR_KEYWORD for value in parameters.values())
    )
    session_options = {}
    if accepts_owned_paths:
        session_options["owned_paths"] = list(job.writable_paths)
    if accepts_attempt:
        session_options["attempt"] = attempt
    result = session("worker", prompt, capsule, **session_options)
    if not isinstance(result, Mapping):
        raise TypeError("session adapter must return a mapping")
    return {
        "result": dict(result),
        "duration_seconds": max(0.0, time.monotonic() - started),
    }


def _run_cohort(
    session: Callable[..., Mapping[str, Any]],
    jobs: list[ReplayJob],
    root: Path,
    repeat: int,
    width: int,
    max_attempts: int,
    budgets: Mapping[str, Any],
) -> dict[str, Any]:
    cohort_started = time.monotonic()
    records: list[dict[str, Any]] = []
    overlapped_batch = width == 1
    for batch_start in range(0, len(jobs), width):
        batch = jobs[batch_start:batch_start + width]
        barrier = threading.Barrier(len(batch)) if len(batch) > 1 else None
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            futures = [
                executor.submit(
                    _worker, session, job, root, repeat, width, max_attempts,
                    barrier, budgets,
                )
                for job in batch
            ]
            batch_records = [future.result() for future in as_completed(futures)]
            records.extend(batch_records)
        completed_attempts = [
            attempt
            for record in batch_records if record.get("accepted")
            for attempt in record["attempts"] if attempt.get("accepted")
        ]
        if len(batch) == width and _generation_overlap(completed_attempts, width):
            overlapped_batch = True
    elapsed = max(0.0, time.monotonic() - cohort_started)
    accepted = sum(record["accepted"] for record in records)
    attempts = [attempt for record in records for attempt in record["attempts"]]
    output_tokens = sum(
        value for attempt in attempts
        if attempt.get("accepted")
        for value in [attempt.get("output_tokens")]
        if isinstance(value, int) and value >= 0
    )
    request_limit = budgets.get("latency_target_seconds")
    qualifying_requests = [
        request
        for attempt in attempts if attempt.get("accepted")
        for request in attempt.get("requests", [])
        if request.get("status") == "completed"
        and isinstance(request.get("elapsed_seconds"), (int, float))
        and (request_limit is None or request["elapsed_seconds"] <= request_limit)
    ]
    goodput = len(qualifying_requests) / elapsed if elapsed > 0 else 0.0
    accepted_per_hour = accepted * 3600 / elapsed if elapsed > 0 else 0.0
    return {
        "width": width,
        "repeat": repeat,
        "elapsed_seconds": elapsed,
        "attempted_jobs": len(jobs),
        "accepted_jobs": accepted,
        "all_jobs_accepted": accepted == len(jobs),
        "coding_goodput_jobs_per_hour": accepted_per_hour,
        "request_goodput_jobs_per_minute": goodput * 60,
        "qualifying_output_tokens_per_second": (
            sum(
                request.get("output_tokens", 0)
                for request in qualifying_requests
                if isinstance(request.get("output_tokens", 0), int)
            ) / elapsed if elapsed > 0 else 0.0
        ),
        "streamed_generation_overlap_verified": overlapped_batch,
        "attempts": records,
    }


def _fingerprint(profile: Mapping[str, Any]) -> str:
    stable_keys = (
        "model", "model_hash", "runtime", "runtime_version", "draft_model",
        "draft_model_hash", "context_limit", "output_cap", "max_slots",
        "verified_input_budget", "verified_output_budget", "calibration_profile_id",
        "server_args", "quantization", "hardware", "probe_version", "replay_version",
        "reasoning_effort",
    )
    material = {
        key: profile.get(key)
        for key in stable_keys
        if key in profile
    }
    material["probe_version"] = PROBE_VERSION
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _profile_summary(profile: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "model", "model_hash", "runtime", "runtime_version", "draft_model",
        "draft_model_hash", "context_limit", "output_cap", "max_slots",
        "verified_input_budget", "verified_output_budget", "calibration_profile_id",
        "server_args", "quantization", "hardware", "probe_version", "replay_version",
        "reasoning_effort",
    )
    return {key: profile[key] for key in keys if key in profile}


def _verifier_fingerprint(verifier: Callable[..., Any]) -> str:
    function = getattr(verifier, "__func__", verifier)
    code = getattr(function, "__code__", None)
    payload: dict[str, Any] = {
        "module": getattr(function, "__module__", None),
        "qualname": getattr(function, "__qualname__", None),
    }
    if code is not None:
        payload["bytecode"] = marshal.dumps(code).hex()
        payload["defaults"] = repr(getattr(function, "__defaults__", None))
        payload["kwdefaults"] = repr(getattr(function, "__kwdefaults__", None))
        closure = getattr(function, "__closure__", None) or ()
        payload["closure"] = [repr(cell.cell_contents) for cell in closure]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _jobs_fingerprint(jobs: list[ReplayJob], replay_version: str = "") -> str:
    if not replay_version and any(getattr(job.verify, "__code__", None) is None for job in jobs):
        raise ValueError(
            "Opaque replay verifiers require an explicit profile replay_version"
        )
    material = [
        {
            "id": job.id,
            "prompt": job.prompt,
            "files": dict(sorted(job.files.items())),
            "writable_paths": sorted(job.writable_paths),
            "verifier": _verifier_fingerprint(job.verify),
        }
        for job in jobs
    ]
    encoded = json.dumps(
        {"replay_version": replay_version, "jobs": material},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _select_width(stable: Mapping[int, float]) -> int:
    if 1 not in stable:
        raise RuntimeError("serial coding replay failed, so no worker width can be selected")
    best_rate = max(stable.values())
    serial_rate = stable[1]
    eligible = [
        width for width, rate in stable.items()
        if rate >= best_rate * 0.90 and rate >= serial_rate
    ]
    return min(eligible) if eligible else 1


def _capacity_fingerprint(
    profile: Mapping[str, Any],
    jobs: list[ReplayJob],
    repeats: int,
    attempts: int,
    proposed_width_cap: int,
) -> tuple[str, str]:
    jobs_fingerprint = _jobs_fingerprint(
        jobs, str(profile.get("replay_version", ""))
    )
    material = {
        "profile": _fingerprint(profile),
        "jobs": jobs_fingerprint,
        "repeats": repeats,
        "attempts": attempts,
        "proposed_width_cap": proposed_width_cap,
    }
    fingerprint = hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return fingerprint, jobs_fingerprint


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _cache_path(profile: Mapping[str, Any], run_dir: Path, fingerprint: str) -> Path:
    cache_dir = Path(profile.get("capacity_cache_dir", run_dir.parent / "profiles"))
    return cache_dir / f"coding-capacity-{fingerprint[:16]}.json"


def _current_budgets(profile: Mapping[str, Any]) -> dict[str, Any]:
    verified_output = profile.get("verified_output_budget")
    configured_output = profile.get("output_cap")
    output_cap = configured_output
    if isinstance(verified_output, int) and verified_output > 0:
        output_cap = min(
            verified_output,
            configured_output if isinstance(configured_output, int) else verified_output,
        )
    return {
        "context_limit": profile.get("context_limit"),
        "verified_input_budget": profile.get("verified_input_budget"),
        "verified_output_budget": verified_output,
        "output_cap": output_cap,
        "latency_target_seconds": profile.get("coding_latency_target_seconds"),
    }


def _cached_requests_fit(
    cache: Mapping[str, Any], width: int, budgets: Mapping[str, Any]
) -> bool:
    """Require usage evidence for every request in the cached selected width."""
    widths = cache.get("widths")
    cohorts = widths.get(str(width)) if isinstance(widths, Mapping) else None
    if not isinstance(cohorts, list) or not cohorts:
        return False
    input_limit = budgets.get("verified_input_budget")
    output_limit = budgets.get("verified_output_budget", budgets.get("output_cap"))
    observed = 0
    for cohort in cohorts:
        workers = cohort.get("attempts") if isinstance(cohort, Mapping) else None
        if not isinstance(workers, list):
            return False
        for worker in workers:
            if not isinstance(worker, Mapping) or not worker.get("accepted"):
                return False
            attempts = worker.get("attempts")
            if not isinstance(attempts, list):
                return False
            accepted_attempts = [a for a in attempts if isinstance(a, Mapping) and a.get("accepted")]
            if len(accepted_attempts) != 1:
                return False
            requests = accepted_attempts[0].get("requests")
            if not isinstance(requests, list) or not requests:
                return False
            for request in requests:
                if not isinstance(request, Mapping) or request.get("status") != "completed":
                    return False
                input_tokens = request.get("input_tokens")
                output_tokens = request.get("output_tokens")
                if isinstance(input_limit, int) and (
                    not isinstance(input_tokens, int) or input_tokens > input_limit
                ):
                    return False
                if isinstance(output_limit, int) and (
                    not isinstance(output_tokens, int) or output_tokens > output_limit
                ):
                    return False
                observed += 1
    return observed > 0


def _compatible_budget_cache(
    profile: Mapping[str, Any], cache_path: Path, jobs: list[ReplayJob],
    repeats: int, attempts: int, width_cap: int,
) -> tuple[Path, str] | None:
    """Find prior evidence with identical model/workload identity and usage rows."""
    cache_dir = cache_path.parent
    if not cache_dir.exists():
        return None
    for candidate_path in sorted(cache_dir.glob("coding-capacity-*.json")):
        try:
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        prior_budgets = candidate.get("budgets")
        if not isinstance(prior_budgets, Mapping):
            continue
        prior_profile = dict(profile)
        recorded_profile = candidate.get("profile")
        if isinstance(recorded_profile, Mapping):
            for key in ("context_limit", "verified_input_budget", "output_cap"):
                if key in recorded_profile:
                    prior_profile[key] = recorded_profile[key]
        prior_profile["verified_output_budget"] = prior_budgets.get(
            "verified_output_budget"
        )
        prior_fingerprint, jobs_fingerprint = _capacity_fingerprint(
            prior_profile, jobs, repeats, attempts, width_cap
        )
        if (
            candidate.get("profile_fingerprint") != prior_fingerprint
            or candidate.get("jobs_fingerprint") != jobs_fingerprint
            or candidate.get("repeats") != repeats
            or candidate.get("max_attempts") != attempts
            or candidate.get("proposed_width_cap") != width_cap
        ):
            continue
        return candidate_path, prior_fingerprint
    return None


def _warm_probe_evidence(
    cohort: Mapping[str, Any], passed: bool, failure_reason: str | None = None
) -> dict[str, Any]:
    elapsed = cohort.get("elapsed_seconds", 0.0)
    elapsed = elapsed if isinstance(elapsed, (int, float)) else 0.0
    metrics = _replay_metrics({"cache_warm": [dict(cohort)]}, float(elapsed))
    return {
        "scope": "current_invocation_cache_warm_probe",
        "status": "passed" if passed else "failed",
        "failure_reason": failure_reason,
        "width": cohort.get("width"),
        "accepted_jobs": cohort.get("accepted_jobs"),
        "attempted_jobs": cohort.get("attempted_jobs"),
        "elapsed_seconds": elapsed,
        "metrics": metrics,
        # Retain attempt-level checks, request rows and diagnostics if a warm
        # probe fails before the caller falls back to a cold full replay.
        "cohort": dict(cohort),
    }


def _warm_cache(
    session: Callable[..., Mapping[str, Any]],
    profile: Mapping[str, Any],
    path: Path,
    run_dir: Path,
    jobs: list[ReplayJob],
    max_attempts: int,
    cached_fingerprint: str,
    current_fingerprint: str,
    repeats: int,
    proposed_width_cap: int,
    probe_evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    width = cache.get("effective_worker_count")
    if (
        not isinstance(width, int) or width < 1
        or width > len(jobs) or width > int(profile.get("max_slots", 1))
    ):
        return None
    if cache.get("profile_fingerprint") != cached_fingerprint:
        return None
    if (
        cache.get("repeats") != repeats
        or cache.get("max_attempts") != max_attempts
        or cache.get("proposed_width_cap") != proposed_width_cap
        or cache.get("jobs_fingerprint") != _jobs_fingerprint(
            jobs, str(profile.get("replay_version", ""))
        )
    ):
        return None
    budgets = cache.get("budgets")
    if not isinstance(budgets, Mapping):
        return None
    current_budgets = _current_budgets(profile)
    if budgets.get("context_limit") != current_budgets.get("context_limit"):
        return None
    if not _cached_requests_fit(cache, int(width), current_budgets):
        return None
    warm_jobs = jobs[:width]
    warm = _run_cohort(
        session, warm_jobs, run_dir / "cache-warm", 0, width, max_attempts,
        current_budgets,
    )
    accepted = bool(warm["all_jobs_accepted"])
    overlap_ok = width == 1 or bool(warm["streamed_generation_overlap_verified"])
    failure_reason = None
    if not accepted:
        failure_reason = "warm_probe_jobs_not_all_accepted"
    elif not overlap_ok:
        failure_reason = "warm_probe_streamed_overlap_missing"
    warm_evidence = _warm_probe_evidence(
        warm, passed=accepted and overlap_ok, failure_reason=failure_reason
    )
    if probe_evidence is not None:
        probe_evidence.append(warm_evidence)
    if not accepted or not overlap_ok:
        return None
    cache["cache_status"] = "reused_after_warm_probe"
    if cached_fingerprint != current_fingerprint:
        cache["prior_profile_fingerprint"] = cached_fingerprint
    cache["profile_fingerprint"] = current_fingerprint
    cache["profile"] = _profile_summary(profile)
    cache["budgets"] = current_budgets
    cache["metrics_scope"] = "historical_full_capacity_replay"
    cache["cache_validation_probe"] = warm_evidence
    return cache


def verify_coding_capacity(
    session: Callable[..., Mapping[str, Any]],
    profile: Mapping[str, Any],
    run_dir: str | Path,
    jobs: Iterable[ReplayJob | Mapping[str, Any]] | None = None,
    proposed_width: int | None = None,
    repeats: int = DEFAULT_REPEATS,
) -> dict[str, Any]:
    """Benchmark identical fixed coding jobs at serial and concurrent widths.

    The session callback has the agreed interface:
    ``session(role, prompt, capsule) -> telemetry mapping``.

    Every worker gets a clean capsule. Acceptance checks remain in trusted
    Python callables. A width is selectable only when every job passes in every
    repeat and, for widths above one, model-generation intervals overlap. The
    selected width is the smallest full-pass width within ten percent of the
    best measured accepted-milestone goodput, provided it does not regress
    against the serial replay.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    normalised = [
        _normalise_job(job)
        for job in (jobs if jobs is not None else default_replay_jobs())
    ]
    job_ids = [job.id for job in normalised]
    if len(set(job_ids)) != len(job_ids):
        raise ValueError("coding replay job ids must be unique")
    run_path = Path(run_dir).resolve()
    run_path.mkdir(parents=True, exist_ok=True)
    attempts = int(profile.get("coding_replay_attempts", MAX_ATTEMPTS))
    if attempts < 1:
        raise ValueError("coding_replay_attempts must be positive")
    max_slots = int(profile.get("max_slots", 1))
    width_cap = proposed_width if proposed_width is not None else max_slots
    width_cap = max(1, min(int(width_cap), max_slots, len(normalised)))
    widths = [1] + [width for width in range(2, width_cap + 1)]
    fingerprint, jobs_fingerprint = _capacity_fingerprint(
        profile, normalised, repeats, attempts, width_cap
    )
    cache = _cache_path(profile, run_path, fingerprint)
    invocation_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:10]}"
    invocation_path = run_path / "invocations" / invocation_id
    invocation_path.mkdir(parents=True, exist_ok=False)
    invocation_started = time.monotonic()

    cache_source = cache
    cached_fingerprint = fingerprint
    cache_probe_evidence: list[dict[str, Any]] = []
    if not cache.exists():
        compatible = _compatible_budget_cache(
            profile, cache, normalised, repeats, attempts, width_cap
        )
        if compatible is not None:
            cache_source, cached_fingerprint = compatible
    cached = _warm_cache(
        session, profile, cache_source, invocation_path, normalised, attempts,
        cached_fingerprint, fingerprint, repeats, width_cap, cache_probe_evidence,
    )
    if cached is not None:
        if cache_source != cache:
            _atomic_write(cache, cached)
        cached["invocation_id"] = invocation_id
        cached["invocation_directory"] = str(invocation_path)
        _atomic_write(invocation_path / "summary.json", cached)
        return cached

    baseline_results = {
        job.id: _call_verify(job, _baseline_capsule(job, invocation_path))
        for job in normalised
    }
    if any(result.get("execution_error") for result in baseline_results.values()):
        failure = {
            "status": "failed",
            "stage": "frozen_check_preflight",
            "baseline_checks": baseline_results,
            "invocation_id": invocation_id,
        }
        _atomic_write(invocation_path / "failure.json", failure)
        raise RuntimeError(
            "Coding replay could not start because the frozen check runner failed. "
            f"See {invocation_path / 'failure.json'} for diagnostics."
        )
    already_passing = [job_id for job_id, result in baseline_results.items()
                       if result.get("passed")]
    if already_passing:
        _atomic_write(invocation_path / "failure.json", {
            "status": "failed",
            "stage": "fixture_preflight",
            "already_passing_jobs": already_passing,
            "baseline_checks": baseline_results,
            "invocation_id": invocation_id,
        })
        raise ValueError(
            "coding replay fixtures must fail before implementation; "
            f"already passing: {already_passing}"
        )

    evidence: dict[str, list[dict[str, Any]]] = {str(width): [] for width in widths}
    budgets = _current_budgets(profile)
    for repeat in range(1, repeats + 1):
        for width in widths:
            evidence[str(width)].append(
                _run_cohort(
                    session, normalised, invocation_path / "replays", repeat, width,
                    attempts, budgets,
                )
            )

    stable: dict[int, float] = {}
    for width in widths:
        cohorts = evidence[str(width)]
        valid = all(cohort["all_jobs_accepted"] for cohort in cohorts)
        if width > 1:
            valid = valid and all(
                cohort["streamed_generation_overlap_verified"]
                for cohort in cohorts
            )
        if valid:
            stable[width] = sum(
                cohort["coding_goodput_jobs_per_hour"] for cohort in cohorts
            ) / len(cohorts)

    if 1 not in stable:
        failed_jobs = sorted({
            record.get("job")
            for cohort in evidence.get("1", [])
            for record in cohort.get("attempts", [])
            if not record.get("accepted")
        })
        failure = {
            "probe_version": PROBE_VERSION,
            "profile_fingerprint": fingerprint,
            "jobs_fingerprint": jobs_fingerprint,
            "invocation_id": invocation_id,
            "invocation_directory": str(invocation_path),
            "status": "failed",
            "failure": "serial coding replay did not pass every job and repeat",
            "failed_jobs": failed_jobs,
            "repeats": repeats,
            "max_attempts": attempts,
            "proposed_width_cap": width_cap,
            "budgets": budgets,
            "baseline_checks": baseline_results,
            "widths": evidence,
            "metrics": _replay_metrics(evidence, time.monotonic() - invocation_started),
            "metrics_scope": "current_invocation_full_capacity_replay",
        }
        if cache_probe_evidence:
            failure["cache_validation_probe"] = cache_probe_evidence[-1]
        _atomic_write(invocation_path / "failure.json", failure)
        raise RuntimeError(
            "serial coding replay failed for "
            f"{', '.join(failed_jobs) or 'one or more jobs'}. "
            f"No worker width was selected. See {invocation_path / 'failure.json'} "
            "for per-job checks and telemetry."
        )
    chosen = _select_width(stable)

    result = {
        "probe_version": PROBE_VERSION,
        "profile_fingerprint": fingerprint,
        "jobs_fingerprint": jobs_fingerprint,
        "profile": _profile_summary(profile),
        "jobs": [job.id for job in normalised],
        "repeats": repeats,
        "max_attempts": attempts,
        "proposed_width_cap": width_cap,
        "budgets": budgets,
        "baseline_checks": baseline_results,
        "widths": evidence,
        "highest_verified_width": max(stable, default=1),
        "effective_worker_count": chosen,
        "selection_policy": (
            "smallest stable width within 10% of best accepted coding "
            "goodput, and no slower than the serial cohort"
        ),
        "cache_status": "new_profile",
        "invocation_id": invocation_id,
        "invocation_directory": str(invocation_path),
        "metrics": _replay_metrics(evidence, time.monotonic() - invocation_started),
        "metrics_scope": "current_invocation_full_capacity_replay",
    }
    if cache_probe_evidence:
        result["cache_validation_probe"] = cache_probe_evidence[-1]
    _atomic_write(cache, result)
    _atomic_write(invocation_path / "summary.json", result)
    return result


def _replay_metrics(evidence: Mapping[str, list[dict[str, Any]]], elapsed: float) -> dict[str, Any]:
    cohorts = [cohort for runs in evidence.values() for cohort in runs]
    attempts = [
        attempt
        for cohort in cohorts
        for worker in cohort.get("attempts", [])
        for attempt in worker.get("attempts", [])
    ]
    return {
        "elapsed_seconds": max(0.0, elapsed),
        "model_requests": sum(
            attempt.get("model_requests", 0)
            for attempt in attempts if isinstance(attempt.get("model_requests", 0), int)
        ),
        "tool_calls": sum(
            attempt.get("tool_calls", 0)
            for attempt in attempts if isinstance(attempt.get("tool_calls", 0), int)
        ),
        "retries": sum(
            max(0, len(worker.get("attempts", [])) - 1)
            for cohort in cohorts for worker in cohort.get("attempts", [])
        ),
        "human_interventions": 0,
        "attempts_with_unavailable_tool_counts": sum(
            attempt.get("tool_calls") is None for attempt in attempts
        ),
    }


def _baseline_capsule(job: ReplayJob, run_dir: Path) -> Path:
    capsule = run_dir / "baseline" / job.id
    _seed_capsule(job, capsule)
    return capsule
