"""Coordinate CLI operations, model experiments and persisted run state."""
from datetime import datetime, timezone
from contextlib import contextmanager
import ctypes
import errno
import hashlib
from pathlib import Path
import json
import os
import shutil
import sys
import subprocess
import tempfile
import time
from uuid import uuid4

from .records import MODEL_LOCK_DIR, app_digest, exclusive_runtime, read_record, run_path, write_record
from .pool import ModelPool
from .runtime import ModelServer, OpenCodeRuntime, load_profile
from .calibration import calibrate
from .coding_replay import verify_coding_capacity
from .scheduler import Scheduler
from .agents import AgentBridge

PACKAGE = Path(__file__).resolve().parents[1]
WORKSPACE = PACKAGE / "lab"
PDF_RUN = WORKSPACE / "gbench-reference/pdf-chat-benchmark/runs/20261125-160821-bounded-handoff-retry"
PDF_GOAL = ("Complete the PDF app's chart grounding and trace, abstention, and browser verification. "
            "Preserve all previously passing upload, API and persisted-workspace checks.")
PROFILE_DIR = PACKAGE / "profiles"
PROFILE_NAMES = {"qwen": "qwen38-dflash2", "inkling": "inkling2-mini-splash"}
GUIDANCE_NOTE_MAX_BYTES = 1200
GUIDANCE_SETTINGS_SCHEMA = 1


def _guidance_note(value: object, *, label: str = "guidance") -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty natural-language note")
    if len(value.encode("utf-8")) > GUIDANCE_NOTE_MAX_BYTES:
        raise ValueError(f"{label} must be at most {GUIDANCE_NOTE_MAX_BYTES} UTF-8 bytes")
    return value


def _saved_guidance_settings(saved: dict) -> tuple[str | None, bool]:
    """Read immutable guidance settings; legacy requests keep historical behavior."""
    note = _guidance_note(saved.get("guidance_note"))
    coaching = saved.get("coaching", False)
    if type(coaching) is not bool:
        raise ValueError("Saved coaching mode must be a boolean")
    return note, coaching


def _guidance_digest(settings: dict) -> str:
    canonical = json.dumps(
        settings, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_guidance_pin(directory: Path, note: str | None, coaching: bool) -> None:
    path = directory / "guidance-pin.json"
    if path.exists() or path.is_symlink():
        raise ValueError("Run guidance settings pin already exists")
    settings = {"guidance_note": note, "coaching": coaching}
    write_record(path, {
        "version": GUIDANCE_SETTINGS_SCHEMA,
        "settings": settings,
        "sha256": _guidance_digest(settings),
    })


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a populated run directory without replacing an existing ID."""
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        if rename is None:
            raise RuntimeError("Atomic no-replace run publication is unavailable")
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        rename.restype = ctypes.c_int
        result = rename(source_bytes, destination_bytes, 0x00000004)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            raise RuntimeError("Atomic no-replace run publication is unavailable")
        rename.argtypes = (
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint
        )
        rename.restype = ctypes.c_int
        result = rename(-100, source_bytes, -100, destination_bytes, 0x1)  # RENAME_NOREPLACE
    else:
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(destination))
        os.rename(source, destination)
        return
    if result == 0:
        return
    error = ctypes.get_errno()
    if error == errno.EEXIST:
        raise FileExistsError(error, os.strerror(error), str(destination))
    raise OSError(error, os.strerror(error), str(destination))


def _load_guidance_settings(saved: dict, directory: Path) -> tuple[str | None, bool]:
    schema = saved.get("guidance_settings_schema")
    if schema is None:
        # Requests created before settings pinning retain their original settings.
        pin_path = directory / "guidance-pin.json"
        if pin_path.exists() or pin_path.is_symlink():
            raise ValueError("Guidance settings schema is missing while its pin exists")
        return _saved_guidance_settings(saved)
    if type(schema) is not int or schema != GUIDANCE_SETTINGS_SCHEMA:
        raise ValueError("Saved guidance settings schema is unsupported")
    path = directory / "guidance-pin.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("New-format run is missing its guidance settings pin")
    pin = read_record(path)
    if not isinstance(pin, dict) or set(pin) != {"version", "settings", "sha256"}:
        raise ValueError("Guidance settings pin has an invalid schema")
    if type(pin.get("version")) is not int or pin["version"] != GUIDANCE_SETTINGS_SCHEMA:
        raise ValueError("Guidance settings pin version is unsupported")
    settings = pin.get("settings")
    if not isinstance(settings, dict) or set(settings) != {"guidance_note", "coaching"}:
        raise ValueError("Guidance settings pin has invalid settings")
    note, coaching = _saved_guidance_settings(settings)
    canonical_settings = {"guidance_note": note, "coaching": coaching}
    if pin.get("sha256") != _guidance_digest(canonical_settings):
        raise ValueError("Guidance settings pin digest does not match")
    request_note, request_coaching = _saved_guidance_settings(saved)
    if (request_note, request_coaching) != (note, coaching):
        raise ValueError("Saved request guidance settings differ from the pinned settings")
    return note, coaching


def _correction_spec(correction: dict | None, *, resume: bool, directory: Path) -> dict | None:
    if correction is None:
        return None
    if not resume:
        raise ValueError("Targeted guidance is only valid when resuming a run")
    if not isinstance(correction, dict) or set(correction) != {"milestone", "note"}:
        raise ValueError("Guided resume requires a milestone ID and guidance note")
    milestone = correction.get("milestone")
    if not isinstance(milestone, str) or not milestone.strip() or milestone != milestone.strip():
        raise ValueError("Guided resume requires a nonempty milestone ID")
    if not (directory / "checkpoint.json").is_file():
        raise ValueError("Targeted guidance requires an existing milestone checkpoint")
    note = _guidance_note(correction.get("note"), label="resume guidance")
    return {"milestone": milestone, "note": note}


def _profile(name: str, state: Path, run_dir: Path, slots: int | None = None) -> dict:
    profile = load_profile(PROFILE_NAMES.get(name, name), workspace=PACKAGE, run_dir=run_dir,
                        profile_dir=PROFILE_DIR, max_slots=slots)
    profile["name"] = name
    return profile


def _resume_server_slots(run_dir: Path, capacity_profile: dict) -> int | None:
    """Reuse the physical server launch profile, never the narrower worker cap."""
    requested = capacity_profile.get("model_requested_slots")
    if isinstance(requested, int) and requested > 0:
        return requested
    startup_path = run_dir / "model-startup-attempts.json"
    if startup_path.is_file():
        try:
            startup = read_record(startup_path)
        except (OSError, ValueError):
            startup = {}
        # Older checkpoint formats did not persist requested physical slots.
        # Reusing the actual selected launch width avoids re-triggering a known
        # memory downshift while retaining the same capacity-cache fingerprint.
        selected = startup.get("selected_slots")
        if isinstance(selected, int) and selected > 0:
            return selected
    return None


def _server(profile: dict, run_dir: Path):
    return ModelServer(profile, run_dir, lifecycle_lock=MODEL_LOCK_DIR / "runtime-children.lock")


def _profile_limits(profile: dict, measurements: dict, state: Path) -> dict:
    calibrated = dict(profile)
    calibrated["max_slots"] = int(measurements["recommended_concurrency"])
    input_budget = measurements.get("verified_input_budget", measurements.get("input_budget_tokens"))
    if input_budget is not None:
        calibrated["verified_input_budget"] = int(input_budget)
    output_budget = measurements.get("verified_output_budget")
    if output_budget is not None:
        calibrated["verified_output_budget"] = int(output_budget)
    profile_id = measurements.get("calibration_profile_id", measurements.get("profile_id"))
    if profile_id is not None:
        calibrated["calibration_profile_id"] = str(profile_id)
    calibrated["capacity_cache_dir"] = str(state / "coding-capacity-cache")
    return calibrated


def _calibrated_runtime(name: str, state: Path, run_dir: Path, refresh: bool = False,
                        slots: int | None = None, backend: str = "opencode"):
    profile = _profile(name, state, run_dir, slots)
    server = _server(profile, run_dir)
    server.start()
    try:
        measurements = calibrate(profile, state / "calibration", refresh=refresh)
        effective_profile = _profile_limits(profile, measurements, state)
        if backend == "pi":
            from .pi_runtime import PiLocalRuntime
            runtime = PiLocalRuntime(effective_profile, measurements, state / "sessions")
        else:
            runtime = OpenCodeRuntime(
                effective_profile, measurements, state / "sessions",
                lifecycle_lock=MODEL_LOCK_DIR / "runtime-children.lock",
            )
        return server, effective_profile, measurements, runtime
    except BaseException:
        server.stop()
        raise


@contextmanager
def _model_bundle(name: str, state: Path, run_dir: Path, slots: int | None = None,
                  backend: str = "opencode"):
    server, profile, measurements, runtime = _calibrated_runtime(
        name, state, run_dir, slots=slots, backend=backend
    )
    try:
        yield profile, measurements, runtime, server
    finally:
        server.stop()


def _call(runtime: OpenCodeRuntime, result_log: Path):
    def call(role, prompt, capsule, attempt=1, owned_paths=None):
        owned = list(owned_paths or [])
        if role == "worker" and not owned:
            owned = [path.relative_to(capsule).as_posix()
                     for path in capsule.rglob("*") if path.is_file()]
        # The model adapter only edits worker-owned paths. The scheduler validates these
        # paths again when applying the isolated capsule.
        return runtime.session(role, prompt, capsule, owned_paths=owned,
                               title=f"{role}-attempt-{attempt}")
    return call


def _pooled_call(pool: ModelPool, name: str, result_log: Path):
    def call(role, prompt, capsule, attempt=1, owned_paths=None):
        with pool.use(name) as bundle:
            runtime = bundle[2]
            return _call(runtime, result_log)(
                role, prompt, capsule, attempt=attempt, owned_paths=owned_paths
            )
    return call


def _model_session_offset(run_dir: Path) -> int:
    path = run_dir / "model-sessions.jsonl"
    return path.stat().st_size if path.is_file() else 0


def _runtime_session_ids(session_dir: Path) -> set[str]:
    return {path.name for path in session_dir.iterdir() if path.is_dir()} if session_dir.is_dir() else set()


def _runtime_session_totals(session_dir: Path, before: set[str]) -> dict:
    rows = []
    if session_dir.is_dir():
        for directory in session_dir.iterdir():
            if directory.name in before or not directory.is_dir():
                continue
            result_path = directory / "session-result.json"
            if not result_path.is_file():
                continue
            try:
                value = read_record(result_path)
            except (OSError, ValueError):
                continue
            if isinstance(value, dict):
                rows.append(value)

    def total(key, fallback=None):
        values = [row.get(key, row.get(fallback) if fallback else None) for row in rows]
        values = [value for value in values if isinstance(value, (int, float))]
        return sum(values) if values else None

    def usage_total(key):
        values = []
        for row in rows:
            usage = row.get("usage")
            value = usage.get(key) if isinstance(usage, dict) else None
            if value is None:
                value = row.get(key)
            if isinstance(value, (int, float)):
                values.append(value)
        return sum(values) if values else None

    input_tokens = usage_total("input_tokens")
    output_tokens = usage_total("output_tokens")
    return {
        "session_count": len(rows),
        "model_requests": total("model_calls", "model_requests_observed"),
        "model_requests_observed": total("model_calls", "model_requests_observed") is not None,
        "tool_calls": total("tool_calls"),
        "tool_calls_observed": total("tool_calls") is not None,
        "tool_errors": total("tool_errors"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "token_usage_observed": input_tokens is not None or output_tokens is not None,
        "agent_seconds": total("elapsed_seconds", "agent_seconds"),
    }


def _calibration_request_count(measurements: dict) -> tuple[int | None, str | None]:
    validation = measurements.get("validation_probe")
    if isinstance(validation, dict) and isinstance(validation.get("requests"), int):
        return validation["requests"], "validation_probe.requests"
    trials = measurements.get("capacity_trials")
    if not isinstance(trials, list):
        return None, None
    unique = set()

    def collect(value):
        if isinstance(value, dict):
            if "request_id" in value:
                unique.add(("id", str(value["request_id"])))
            elif "request_started_monotonic" in value:
                unique.add(("time", value.get("request_started_monotonic"),
                            value.get("request_ended_monotonic")))
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(trials)
    return (len(unique), "capacity_trials.request_rows") if unique else (None, None)


def _session_totals(
    run_dir: Path,
    wall_seconds: float,
    scheduler_result: dict,
    *,
    model_session_offset: int = 0,
    scheduler_before: dict | None = None,
    phase_metrics: dict | None = None,
) -> dict:
    records_path = run_dir / "model-sessions.jsonl"
    sessions = []
    if records_path.is_file():
        data = records_path.read_bytes()
        lifetime_lines = data.splitlines()
        invocation_lines = data[max(0, model_session_offset):].splitlines()

        def parse_lines(lines):
            result = []
            for line in lines:
                try:
                    value = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(value, dict):
                    result.append(value)
            return result

        sessions = parse_lines(lifetime_lines)
        invocation_sessions = parse_lines(invocation_lines)
    else:
        invocation_sessions = []

    def sum_values(rows, getter):
        observed = [value for row in rows if (value := getter(row)) is not None]
        return sum(observed) if observed else None

    def agent_summary(rows):
        attempts_by_role: dict[str, int] = {}
        for row in rows:
            role = str(row.get("role", "unknown"))
            attempts_by_role[role] = attempts_by_role.get(role, 0) + 1
        model_calls = sum_values(rows, lambda row: row.get("model_calls", row.get("model_requests_observed")))
        tool_calls = sum_values(rows, lambda row: (row.get("event_metrics") or {}).get("tool_calls"))
        tool_errors = sum_values(rows, lambda row: (row.get("event_metrics") or {}).get("tool_errors"))
        elapsed = sum_values(rows, lambda row: row.get("elapsed_seconds", row.get("agent_seconds")))
        input_tokens = sum_values(rows, lambda row: (row.get("usage") or {}).get("input_tokens"))
        output_tokens = sum_values(rows, lambda row: (row.get("usage") or {}).get("output_tokens"))
        planning_rows = [row for row in rows if row.get("role") in {"planner", "critic"}]
        coach_sessions = sum(
            row.get("role") == "coach" and row.get("purpose") == "diagnostic-coach"
            for row in rows
        )
        legacy_planning_rows = [row for row in planning_rows if not row.get("purpose")]
        tagged_planning_rows = [row for row in planning_rows if row.get("purpose")]
        planning_retries = 0
        retry_count_known = True
        for row in tagged_planning_rows:
            attempt = row.get("attempt")
            if type(attempt) is not int or attempt < 1:
                retry_count_known = False
                break
            if attempt > 1:
                planning_retries += attempt - 1
        if retry_count_known and legacy_planning_rows:
            legacy_counts: dict[str, int] = {}
            for row in legacy_planning_rows:
                legacy_counts[row["role"]] = legacy_counts.get(row["role"], 0) + 1
            # Older AgentBridge versions made one combined critic request, so
            # role-count deltas remain meaningful only inside untagged legacy rows.
            planning_retries += sum(max(0, count - 1) for count in legacy_counts.values())
        if retry_count_known:
            planning_retries += sum(1 for row in rows if row.get("purpose") == "task-breaker")
        else:
            planning_retries = None
        return {
            "session_count": len(rows), "role_attempts": attempts_by_role,
            "model_calls": model_calls, "model_calls_observed": model_calls is not None,
            "tool_calls": tool_calls, "tool_calls_observed": tool_calls is not None,
            "tool_errors": tool_errors, "model_session_seconds": elapsed,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "token_usage_observed": input_tokens is not None or output_tokens is not None,
            "planning_retries": planning_retries if rows else None,
            "automated_coach_sessions": coach_sessions if records_path.is_file() else None,
            "automated_coach_sessions_observed": records_path.is_file(),
        }

    lifetime_agent = agent_summary(sessions)
    invocation_agent = agent_summary(invocation_sessions)
    schedule_metrics = scheduler_result.get("metrics", {})
    scheduler_before = scheduler_before or {}

    def metric_delta(key):
        current, previous = schedule_metrics.get(key), scheduler_before.get(key, 0)
        if isinstance(current, (int, float)) and isinstance(previous, (int, float)):
            return max(0, current - previous)
        return None

    automatic_retries = schedule_metrics.get("automatic_retries")
    interventions = schedule_metrics.get("human_interventions")
    invocation_retries = metric_delta("automatic_retries")
    invocation_planning_retries = invocation_agent["planning_retries"]
    retries_total = automatic_retries + lifetime_agent["planning_retries"] \
        if isinstance(automatic_retries, int) and lifetime_agent["planning_retries"] is not None else None
    invocation_retries_total = invocation_retries + invocation_planning_retries \
        if isinstance(invocation_retries, int) and invocation_planning_retries is not None else None
    phase_metrics = phase_metrics or {}
    worker_only_invocation = {
        key: metric_delta(key) for key in (
            "elapsed_seconds", "attempts", "model_calls", "tool_calls", "tool_errors",
            "automatic_retries", "human_interventions",
        )
    }
    calibration_requests = phase_metrics.get("calibration_requests")
    return {
        "wall_seconds": round(wall_seconds, 4),
        "wall_scope": "current_cli_invocation_including_pool_cleanup",
        "model_session_seconds": lifetime_agent["model_session_seconds"],
        "model_calls": lifetime_agent["model_calls"],
        "model_calls_observed": lifetime_agent["model_calls_observed"],
        "tool_calls": lifetime_agent["tool_calls"],
        "tool_calls_observed": lifetime_agent["tool_calls_observed"],
        "tool_errors": lifetime_agent["tool_errors"],
        "input_tokens": lifetime_agent["input_tokens"],
        "output_tokens": lifetime_agent["output_tokens"],
        "token_usage_observed": lifetime_agent["token_usage_observed"],
        "automatic_retries": automatic_retries,
        "planning_retries": lifetime_agent["planning_retries"],
        "retries_total": retries_total,
        "retry_count_observed": automatic_retries is not None or bool(sessions),
        "human_interventions": interventions,
        "human_interventions_observed": interventions is not None,
        "human_interventions_scope": (
            "scheduler-recorded interventions; CLI guidance inputs are counted separately"
        ),
        "automated_coach_sessions": lifetime_agent["automated_coach_sessions"],
        "automated_coach_sessions_observed": lifetime_agent["automated_coach_sessions_observed"],
        "invocation_automated_coach_sessions": invocation_agent["automated_coach_sessions"],
        "invocation_automated_coach_sessions_observed": invocation_agent[
            "automated_coach_sessions_observed"
        ],
        "session_count": lifetime_agent["session_count"],
        "role_attempts": lifetime_agent["role_attempts"],
        "worker_only": schedule_metrics,
        "worker_only_invocation": worker_only_invocation,
        "lifetime_agent": lifetime_agent,
        "invocation_agent": invocation_agent,
        "invocation_retries_total": invocation_retries_total,
        "invocation_wall_seconds": round(wall_seconds, 4),
        "startup_and_calibration_seconds": phase_metrics.get("startup_and_calibration_seconds"),
        "calibration": {
            "status": phase_metrics.get("calibration_status"),
            "elapsed_seconds": None,
            "elapsed_seconds_observed": False,
            "startup_and_calibration_seconds": phase_metrics.get("startup_and_calibration_seconds"),
            "model_requests": calibration_requests,
            "model_requests_observed": isinstance(calibration_requests, int),
            "request_count_source": phase_metrics.get("calibration_request_source"),
        },
        "coding_replay": phase_metrics.get("coding_replay", {
            "status": "not_run", "elapsed_seconds": None, "elapsed_seconds_observed": False,
            "model_requests": None, "model_requests_observed": False,
            "tool_calls": None, "tool_calls_observed": False,
        }),
    }


def calibrate_local(state: Path, name: str, refresh: bool = False) -> dict:
    run_dir = state / "calibration-runs" / f"{name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    profile = _profile(name, state, run_dir)
    with _server(profile, run_dir):
        result = calibrate(profile, state / "calibration", refresh=refresh)
        runtime_profile = _profile_limits(profile, result, state)
        runtime = OpenCodeRuntime(
            runtime_profile, result, state / "sessions",
            lifecycle_lock=MODEL_LOCK_DIR / "runtime-children.lock",
        )
        coding = verify_coding_capacity(
            _call(runtime, run_dir), runtime_profile,
            run_dir / "coding-replay",
            proposed_width=result["recommended_concurrency"],
        )
    write_record(run_dir / "calibration.json", result)
    write_record(run_dir / "coding-capacity.json", coding)
    return {"ok": True, "model": name, "directory": str(run_dir),
            "calibration": result, "coding_capacity": coding}


def execute(
    state: Path,
    run_id: str,
    request: dict | None = None,
    resume: bool = False,
    correction: dict | None = None,
) -> dict:
    from . import learning
    started = time.monotonic()
    directory = run_path(state, run_id)
    correction = _correction_spec(correction, resume=resume, directory=directory)
    if resume:
        saved = read_record(directory / "request.json")
        request = saved
        guidance_note, coaching = _load_guidance_settings(saved, directory)
    else:
        if request is None:
            raise ValueError("A new run requires a request")
        saved = new_request(state, directory, request)
        guidance_note = saved["guidance_note"]
        coaching = saved["coaching"]
    model_session_offset = _model_session_offset(directory)
    previous_checkpoint = directory / "checkpoint.json"
    scheduler_before = read_record(previous_checkpoint).get("metrics", {}) \
        if previous_checkpoint.is_file() else {}
    name = saved["model"]
    learning.initialize(state, learning.shipped_defaults(WORKSPACE))
    pinned_version = learning.pin_run(state, run_id)
    artifacts = learning.load_run_artifacts(state, run_id)
    project = Path(saved["project"]).resolve(strict=True)
    if resume:
        checkpoint_path = directory / "checkpoint.json"
        pre_checkpoint_resume = not checkpoint_path.is_file()
        if not pre_checkpoint_resume:
            previous = read_record(checkpoint_path)
            capacity = previous.get("capacity_profile", {})
            slots = _resume_server_slots(directory, capacity)
        else:
            capacity_path = directory / "coding-capacity.json"
            capacity_result = read_record(capacity_path) if capacity_path.is_file() else None
            selected = capacity_result.get("effective_worker_count") if capacity_result else None
            capacity = {"selected_concurrency": selected} if selected else {}
            slots = _resume_server_slots(directory, capacity)
    else:
        pre_checkpoint_resume = False
        slots = None
    role_skill_pin = directory / "role-skills.json"
    if resume and not pre_checkpoint_resume and not role_skill_pin.is_file():
        # Established checkpoints created before role-skill pinning keep their
        # original prompt context rather than silently acquiring new guidance.
        role_skills = {}
    else:
        from .role_skills import pin_role_skills
        role_skills = pin_role_skills(directory)
    attempt_file = directory / "attempts.jsonl"
    with attempt_file.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"time": time.time(), "event": "attempt_started",
                              "resume": resume, "pre_checkpoint_recovery": pre_checkpoint_resume}) + "\n")

    backend = str(saved.get("backend") or "opencode")
    if backend not in {"opencode", "pi"}:
        raise ValueError(f"Unsupported agent backend: {backend!r}")
    pool = ModelPool(lambda model_name: _model_bundle(model_name, state, directory, slots, backend=backend))
    phase_metrics = {"coding_replay": {
        "status": "not_run", "elapsed_seconds": None, "elapsed_seconds_observed": False,
        "model_requests": None, "model_requests_observed": False,
        "tool_calls": None, "tool_calls_observed": False,
    }}
    try:
        startup_calibration_started = time.monotonic()
        with pool.use(name) as bundle:
            profile, measurements, runtime, _server = bundle
            profile = _profile_limits(profile, measurements, state)
            runtime.profile = profile
        phase_metrics["startup_and_calibration_seconds"] = max(
            0.0, time.monotonic() - startup_calibration_started
        )
        phase_metrics["calibration_status"] = measurements.get("cache_status", "measured")
        (phase_metrics["calibration_requests"],
         phase_metrics["calibration_request_source"]) = _calibration_request_count(measurements)

        worker_call = _pooled_call(pool, name, directory)
        if not resume or pre_checkpoint_resume:
            replay_dir = directory / "coding-replay"
            coding_sessions_before = _runtime_session_ids(state / "sessions")
            coding_replay_started = time.monotonic()
            replay = verify_coding_capacity(worker_call, profile, replay_dir)
            coding_replay_seconds = max(0.0, time.monotonic() - coding_replay_started)
            coding_session_counts = _runtime_session_totals(
                state / "sessions", coding_sessions_before
            )
            phase_metrics["coding_replay"] = {
                "status": replay.get("cache_status", "measured"),
                "elapsed_seconds": round(coding_replay_seconds, 4),
                "elapsed_seconds_observed": True,
                "model_requests": coding_session_counts["model_requests"],
                "model_requests_observed": coding_session_counts["model_requests_observed"],
                "tool_calls": coding_session_counts["tool_calls"],
                "tool_calls_observed": coding_session_counts["tool_calls_observed"],
                "tool_errors": coding_session_counts["tool_errors"],
                "runtime_session_count": coding_session_counts["session_count"],
                "token_usage_observed": coding_session_counts["token_usage_observed"],
                "profile_replay_metrics": replay.get("metrics"),
                "profile_replay_metrics_scope": "cached_profile" if "reused" in str(
                    replay.get("cache_status", "")
                ) else "current_profile_evidence",
            }
            write_record(directory / "calibration.json", measurements)
            write_record(directory / "coding-capacity.json", replay)
            profile = dict(profile)
            verified_workers = min(
                int(profile.get("max_slots", replay["effective_worker_count"])),
                int(replay["effective_worker_count"]),
            )
            profile["max_slots"] = verified_workers
            capacity = {"selected_concurrency": verified_workers,
                        "verified_concurrency": verified_workers,
                        "model_requested_slots": int(profile.get("requested_slots", profile.get("max_slots", 1))),
                        "model_started_slots": int(getattr(_server, "profile", {}).get(
                            "selected_startup_slots",
                            getattr(_server, "profile", {}).get("max_slots", profile.get("max_slots", 1)),
                        )),
                        "highest_verified_width": replay["highest_verified_width"],
                        "coding_goodput": replay.get("widths", {})}
        retry_policy = json.loads(artifacts.get("retry_policy.json", '{"max_retries": 2}'))
        routing = json.loads(artifacts.get("routing.json", "{}"))
        allowed_routes = {name, profile.get("model"), profile.get("model_id"),
                          profile.get("opencode_model_id")}
        selected_routes = {}
        for role in ("planner", "critic", "worker"):
            route = routing.get(role, "requested-model")
            if route == "requested-model":
                route = profile.get("model")
            if route not in allowed_routes:
                raise ValueError(
                    f"Pinned {role} route {route!r} is outside the run's calibrated model family"
                )
            selected_routes[role] = route
        requested_workers = int(capacity.get(
            "verified_concurrency", capacity.get("selected_concurrency", 1)
        ))
        if resume and not pre_checkpoint_resume:
            # The checkpoint already holds the policy-reduced choice. Re-running a
            # policy here could compound non-idempotent decisions on every resume.
            selected = capacity.get("policy_decision")
            if not isinstance(selected, dict) or type(selected.get("workers")) is not int:
                selected = {"workers": int(capacity.get("selected_concurrency", 1))}
            else:
                pinned_workers = int(capacity.get("selected_concurrency", 1))
                selected = {**selected, "workers": max(1, min(pinned_workers, selected["workers"]))}
        else:
            selected = learning.decide(
                artifacts.get("runner_policy.py", ""),
                {"requested_workers": requested_workers,
                 "estimated_input": int(profile.get("verified_input_budget", 0))},
                {"selected_workers": requested_workers,
                 "input_budget": int(profile.get("verified_input_budget", 0))},
            )
            if type(selected.get("workers")) is not int:
                raise ValueError("Pinned runner policy must return an integer worker count")
            selected = {**selected, "workers": max(1, min(requested_workers, selected["workers"]))}
            capacity["verified_concurrency"] = requested_workers
            capacity["selected_concurrency"] = int(selected["workers"])
            capacity["policy_decision"] = dict(selected)

        # This is a runtime safety bound, separate from the immutable learned
        # decision pinned in capacity_profile and applied to every gateway session.
        effective_concurrency_cap = min(
            int(profile.get("max_slots", selected["workers"])),
            int(selected["workers"]),
        )
        profile = dict(profile)
        profile["max_slots"] = effective_concurrency_cap
        runtime.profile = profile

        skill_name = "split-builds"
        bridge = AgentBridge(worker_call, directory, config={
            "max_attempts": int(retry_policy.get("max_retries", 2)),
            "worker_skill": skill_name,
            "worker_instructions": artifacts.get("worker_instructions.md", ""),
            "worker_skill_content": artifacts.get("skills/split-builds/SKILL.md", ""),
            "routing": selected_routes,
            "goal": saved["goal"],
            "role_skills": role_skills,
            "guidance_note": guidance_note,
            "coaching": coaching,
        })
        pdf_mode = saved.get("mode") == "pdf"
        verifier = _pdf_verifier(state, pool) if pdf_mode else None
        scheduler = Scheduler(directory, project, bridge, verifier=verifier,
                              capacity_profile=capacity,
                              effective_concurrency_cap=effective_concurrency_cap,
                              max_retries=int(retry_policy.get("max_retries", 2)))
        manifest = _pdf_manifest(saved["goal"]) if pdf_mode and not (resume and not pre_checkpoint_resume) else None
        schedule_args = {
            "goal": None if resume and not pre_checkpoint_resume else saved["goal"],
            "manifest": manifest,
            "resume": resume and not pre_checkpoint_resume,
        }
        if correction is not None:
            if pre_checkpoint_resume:
                raise ValueError("Targeted guidance cannot resume before a milestone checkpoint exists")
            result = scheduler.run(**schedule_args, correction=correction)
        else:
            result = scheduler.run(**schedule_args)
        result["worker_only_metrics"] = result.get("metrics")
        pool.close()
        result["end_to_end_metrics"] = _session_totals(
            directory, time.monotonic() - started, result,
            model_session_offset=model_session_offset,
            scheduler_before=scheduler_before,
            phase_metrics=phase_metrics,
        )
        guidance_hash = (
            hashlib.sha256(guidance_note.encode("utf-8")).hexdigest()
            if guidance_note is not None else None
        )
        result["end_to_end_metrics"]["operator_guidance"] = {
            "run_input_count": 1 if guidance_note is not None else 0,
            "run_input_count_observed": True,
            "run_input_source": "operator_cli" if guidance_note is not None else "none",
            "run_note_sha256": guidance_hash,
            "coaching_enabled": coaching,
            "targeted_resume_input_count": 1 if correction is not None else 0,
            "targeted_resume_input_count_observed": True,
            "targeted_resume_milestone": correction.get("milestone") if correction else None,
            "scope": "immutable run request plus separately audited resume corrections",
        }
        write_record(directory / "result.json", result)
        ok = result.get("status") == "completed"
        (directory / "result.err").unlink(missing_ok=True)
        with attempt_file.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"time": time.time(), "event": "attempt_finished",
                                  "ok": ok, "status": result.get("status")}) + "\n")
        return {"ok": ok, "run_id": run_id,
                "directory": str(directory), "calibration": measurements,
                "coding_capacity": read_record(directory / "coding-capacity.json") if (directory / "coding-capacity.json").is_file() else None,
                "learning_version": pinned_version, "worker_policy": selected,
                "retry_policy": retry_policy,
                "end_to_end_metrics": result["end_to_end_metrics"], "result": result}
    except (Exception, KeyboardInterrupt) as error:
        if directory.is_dir():
            write_record(directory / "result.err", {
                "run_id": run_id,
                "error_type": type(error).__name__,
                "error": str(error),
                "resume_available": _resume_available(state, directory),
            })
        with attempt_file.open("a", encoding="utf-8") as log:
            event = "attempt_interrupted" if isinstance(error, KeyboardInterrupt) else "attempt_failed"
            log.write(json.dumps({"time": time.time(), "event": event,
                                  "error_type": type(error).__name__, "error": str(error)}) + "\n")
        raise
    finally:
        pool.close()


def rollback_version(state: Path, version_id: str | None = None) -> dict:
    from . import learning
    if version_id is None:
        active = learning.active_version(state)
        candidates = sorted((state / "learning" / "versions").glob("v[0-9]*"))
        prior = [path.name for path in candidates if path.name != active]
        if not prior:
            raise ValueError("No prior verified learning version exists")
        version_id = prior[-1]
    result = learning.rollback(state, version_id)
    return {"ok": True, "active_version": result}


def improve(state: Path, run_id: str, name: str, replay_spec: Path) -> dict:
    """Propose, replay, and promote only a repeatable non-regressing improvement."""
    from . import learning
    from .learning_replay import load_replay_spec, make_scheduler_evaluator
    run_dir = run_path(state, run_id)
    history = read_record(run_dir / "checkpoint.json")
    frozen, held, repeats = load_replay_spec(replay_spec)
    learning.initialize(state, learning.shipped_defaults(WORKSPACE))
    active = learning.active_version(state)
    artifacts = learning.load_artifacts(state, active)
    learn_dir = state / "learning-runs" / f"{run_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    learn_dir.mkdir(parents=True, exist_ok=False)
    pool = ModelPool(lambda model_name: _model_bundle(model_name, state, learn_dir))
    try:
        with pool.use(name) as bundle:
            profile, measurements, runtime, _server = bundle
            runtime_profile = dict(profile)
            runtime_profile["max_slots"] = int(measurements["recommended_concurrency"])
            runtime_profile["verified_input_budget"] = int(measurements.get("verified_input_budget", measurements.get("input_budget_tokens")) or 1)
            runtime.profile = runtime_profile
            replay_capacity = verify_coding_capacity(
                _call(runtime, learn_dir), runtime_profile, learn_dir / "capacity-replay",
                proposed_width=int(measurements["recommended_concurrency"]),
            )
            capacity = {
                "selected_concurrency": int(replay_capacity["effective_worker_count"]),
                "verified_input_budget": runtime_profile["verified_input_budget"],
            }
            prompt_dir = learn_dir / "proposal"
            prompt_dir.mkdir()
            proposal_session: dict[str, Any] = {}

            def proposer(prompt: str) -> str:
                response = runtime.session(
                    "critic", prompt, prompt_dir, owned_paths=[], title="learning-proposal"
                )
                proposal_session.update(response)
                return response.get("text") or (response.get("event_metrics") or {}).get("text", "")

            proposal = learning.propose_change(proposer, [history], artifacts)
            request_rows = proposal_session.get("requests", [])
            request_count = len(request_rows) if isinstance(request_rows, list) else 0
            observed_input = [
                row.get("reported_input_tokens") for row in request_rows
                if isinstance(row, dict) and row.get("reported_input_tokens") is not None
            ] if isinstance(request_rows, list) else []
            observed_output = [
                row.get("reported_output_tokens") for row in request_rows
                if isinstance(row, dict) and row.get("reported_output_tokens") is not None
            ] if isinstance(request_rows, list) else []
            event_metrics = proposal_session.get("event_metrics", {})
            metrics = {
                "role": "critic",
                "model": proposal_session.get("model"),
                "model_id": proposal_session.get("model_id"),
                "session_id": proposal_session.get("session_id"),
                "exit_code": proposal_session.get("exit_code"),
                "timed_out": proposal_session.get("timed_out", False),
                "agent_seconds": proposal_session.get("agent_seconds"),
                "model_calls": proposal_session.get("model_calls"),
                "model_requests_observed": proposal_session.get("model_requests_observed", request_count),
                "tool_calls": proposal_session.get("tool_calls"),
                "tool_errors": proposal_session.get("tool_errors"),
                "input_tokens": sum(observed_input) if observed_input else event_metrics.get("reported_input_tokens"),
                "output_tokens": sum(observed_output) if observed_output else event_metrics.get("reported_output_tokens"),
                "token_usage_observed": bool(observed_input or observed_output)
                or event_metrics.get("reported_input_tokens") is not None
                or event_metrics.get("reported_output_tokens") is not None,
            }
            write_record(learn_dir / "proposal-session.json", metrics)
            candidate = learning.stage_candidate(state, proposal, baseline_version=active)
            evaluator = make_scheduler_evaluator(
                _call(runtime, learn_dir), capacity, learn_dir / "paired-replays",
                allowed_routes=[name, profile.get("model"), profile.get("model_id"),
                                profile.get("opencode_model_id")],
                default_route=profile.get("model"),
            )
            report = learning.evaluate_candidate(
                state, candidate, frozen, held, evaluator, repeats=repeats
            )
            promoted = None
            if report["decision"] == "accept":
                promoted = learning.promote_candidate(state, candidate, report)
        result = {"ok": promoted is not None, "candidate": str(candidate),
                  "baseline_version": active, "promoted_version": promoted,
                  "decision": report["decision"], "report": report,
                  "directory": str(learn_dir)}
        write_record(learn_dir / "result.json", result)
        return result
    finally:
        pool.close()


def status(state, run_id):
    directory = run_path(state, run_id)
    if not (directory / "request.json").is_file():
        raise ValueError(f"Run {run_id!r} does not exist")
    request = read_record(directory / "request.json")
    checkpoint = directory / "checkpoint.json"
    result = directory / "result.json"
    return {"run_id": run_id, "request": request, "directory": str(directory),
            "checkpoint": read_record(checkpoint) if checkpoint.is_file() else None,
            "resume_available": _resume_available(state, directory),
            "last_result": read_record(result) if result.is_file() else None,
            "last_error": read_record(directory / "result.err")
            if (directory / "result.err").is_file() else None,
            "attempts": [json.loads(line) for line in (directory / "attempts.jsonl").read_text().splitlines()]
            if (directory / "attempts.jsonl").is_file() else []}


def _resume_available(state: Path, directory: Path) -> bool:
    """Report whether durable request and any saved checkpoint can be resumed."""
    try:
        request = read_record(directory / "request.json")
        if not isinstance(request, dict) or not all(
            isinstance(request.get(key), str) and request[key].strip()
            for key in ("mode", "project", "goal", "model")
        ):
            return False
        if request["mode"] not in {"run", "pdf"}:
            return False
        _load_guidance_settings(request, directory)
        project = Path(request["project"]).expanduser().resolve(strict=True)
        if not project.is_dir():
            return False

        from . import learning
        pin_path = directory / "version.json"
        if pin_path.is_file():
            learning.load_run_artifacts(state, directory.name)
        elif (state / "learning/active.json").is_file():
            learning.load_artifacts(state, learning.active_version(state))
        elif not (WORKSPACE / ".opencode/skills/split-builds/SKILL.md").is_file():
            return False

        checkpoint_path = directory / "checkpoint.json"
        if checkpoint_path.is_file():
            from .scheduler import _manifest_hash, _tree_hash
            checkpoint = read_record(checkpoint_path)
            manifest = checkpoint.get("manifest")
            if (checkpoint.get("schema_version") != 1 or not isinstance(manifest, dict)
                    or checkpoint.get("manifest_sha256") != _manifest_hash(manifest)):
                return False
            snapshot_key = checkpoint.get("accepted_snapshot")
            if not isinstance(snapshot_key, str) or not snapshot_key:
                return False
            snapshot_root = (directory / "snapshots" / snapshot_key).resolve(strict=True)
            snapshots_root = (directory / "snapshots").resolve(strict=True)
            if not snapshot_root.is_relative_to(snapshots_root) or not snapshot_root.is_dir():
                return False
            if _tree_hash(snapshot_root) != checkpoint.get("accepted_snapshot_hash"):
                return False
        return True
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return False


def new_request(state, directory, options):
    mode = options["command"]
    if mode == "pdf":
        path = (PACKAGE / read_record(WORKSPACE / "migration.json")["accepted_snapshot"]).resolve(strict=True)
        goal = PDF_GOAL
    else:
        path = Path(options["project"]).expanduser().resolve(strict=True)
        goal = options["goal"].strip()
    if not path.is_dir() or not goal:
        raise ValueError("Supply a project directory and a nonempty feature request")
    guidance_note = _guidance_note(options.get("guidance_note"))
    coaching = options.get("coaching", True)
    if type(coaching) is not bool:
        raise ValueError("Coaching mode must be a boolean")
    if directory.is_relative_to(path) or path.is_relative_to(directory):
        raise ValueError("Run storage and the target project must be separate directories")
    if directory.exists() or directory.is_symlink():
        raise ValueError("This run ID already exists; use resume to continue")
    directory.parent.mkdir(parents=True, exist_ok=True)
    backend = str(options.get("backend") or "opencode")
    if backend not in {"opencode", "pi"}:
        raise ValueError(f"Unsupported agent backend: {backend!r}")
    request = {"mode": mode, "project": str(path), "goal": goal, "model": options["model"],
               "backend": backend,
               "guidance_note": guidance_note, "coaching": coaching,
               "guidance_settings_schema": GUIDANCE_SETTINGS_SCHEMA,
               "created": datetime.now(timezone.utc).isoformat()}
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.init-", dir=directory.parent))
    published = False
    try:
        write_record(staging / "request.json", request)
        _write_guidance_pin(staging, guidance_note, coaching)
        _rename_directory_noreplace(staging, directory)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
    return request


def _progress(message):
    print(message, file=sys.stderr, flush=True)


def verify_pdf(state, snapshot):
    from .pdf_benchmark import verify_snapshot
    digest = app_digest(snapshot)
    directory = state / "pdf-verifications" / f"manual-{digest}-{uuid4().hex[:8]}"
    python, node, playwright_module = _pdf_runtime_options()
    with _pdf_pythonpath(python):
        result = verify_snapshot(snapshot, directory, python=python, node=node,
                                 playwright_module=playwright_module)
    return {**result, "snapshot_sha256": digest, "directory": str(directory),
            "ok": result.get("passed") is True}


def _pdf_manifest(goal: str) -> dict:
    from .pdf_benchmark import API_CHECK_IDS, WORKSPACE_CHECK_IDS, milestone_specs
    checks = [{"id": check_id} for check_id in (*API_CHECK_IDS, *WORKSPACE_CHECK_IDS, "browser_flow")]
    milestones = []
    for spec in milestone_specs():
        check_ids = list(spec["check_ids"])
        if spec["id"] == "pdf-browser-flow":
            check_ids = [*API_CHECK_IDS, *WORKSPACE_CHECK_IDS, "browser_flow"]
        milestones.append({
            "id": spec["id"], "description": spec["description"],
            "owns": spec["owns"], "depends_on": spec["depends_on"],
            "check_ids": check_ids, "task": spec["task"],
        })
    return {"version": 1, "goal": goal, "checks": checks, "milestones": milestones}


def _pdf_runtime_options() -> tuple[str, str, str | None]:
    python = _find_pdf_python()
    configured_module = os.environ.get("PLAYWRIGHT_MODULE")
    if configured_module and Path(configured_module).is_dir():
        playwright_module = configured_module
    else:
        install_root = Path.home() / "Library/Caches/com.openai.codex/org.sparkle-project.Sparkle/Installation"
        candidates = sorted(install_root.glob(
            "*/*/ChatGPT.app/Contents/Resources/cua_node/lib/node_modules/playwright"
        ), key=lambda path: path.stat().st_mtime_ns) if install_root.is_dir() else []
        playwright_module = str(candidates[-1]) if candidates else None
    return str(python), shutil.which("node") or "node", playwright_module


def _find_pdf_python() -> Path:
    """Find an offline interpreter with the PDF verifier's runtime dependencies."""
    configured = os.environ.get("PDF_BENCHMARK_PYTHON")
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend((
        PACKAGE / ".venv/bin/python",
        Path.home() / "Personal/inference/inkling-2-mini/.venv/bin/python",
        Path(sys.executable),
    ))
    unique_candidates = []
    seen = set()
    for candidate in candidates:
        absolute = candidate.absolute()
        if absolute not in seen:
            seen.add(absolute)
            unique_candidates.append(absolute)

    for candidate in unique_candidates:
        if not candidate.is_file():
            continue
        probe_env = os.environ.copy()
        extra_pythonpath = _pdf_pypdf_site()
        if extra_pythonpath and extra_pythonpath.is_dir():
            previous = probe_env.get("PYTHONPATH")
            probe_env["PYTHONPATH"] = os.pathsep.join(
                value for value in (str(extra_pythonpath), previous) if value
            )
        try:
            result = subprocess.run(
                [str(candidate), "-c", "import fastapi, uvicorn, httpx, pypdf"],
                env=probe_env, capture_output=True, text=True, timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    raise RuntimeError(
        "PDF verification needs an interpreter with fastapi, uvicorn, httpx, and pypdf. "
        "Set PDF_BENCHMARK_PYTHON to its executable path."
    )


def _pdf_pypdf_site() -> Path | None:
    """Locate the installed pypdf package without adding unrelated user packages."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import pathlib, pypdf; print(pathlib.Path(pypdf.__file__).parent.parent)"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return Path(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _pdf_verifier_identity() -> str:
    from .pdf_benchmark import DEFAULT_GEMMA_COMMAND_FILE, FIXTURE_DIR
    material = {
        "mode": "full-live-v1",
        "verifier_sha256": hashlib.sha256(Path(__file__).with_name("pdf_benchmark.py").read_bytes()).hexdigest(),
        "fixtures": {},
        "gemma_command_sha256": hashlib.sha256(DEFAULT_GEMMA_COMMAND_FILE.read_bytes()).hexdigest(),
    }
    for fixture in sorted(path for path in FIXTURE_DIR.rglob("*") if path.is_file()):
        material["fixtures"][fixture.relative_to(FIXTURE_DIR).as_posix()] = hashlib.sha256(
            fixture.read_bytes()
        ).hexdigest()
    command = json.loads(DEFAULT_GEMMA_COMMAND_FILE.read_text(encoding="utf-8"))
    runtime_paths = []
    for value in command:
        candidate = Path(value)
        if candidate.is_file():
            runtime_paths.append((str(candidate), hashlib.sha256(candidate.read_bytes()).hexdigest()))
    python, node, playwright = _pdf_runtime_options()
    material["runtime"] = {"python": python, "node": node, "playwright": playwright,
                           "gemma_files": runtime_paths}
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _run_pdf_snapshot(snapshot: Path, report_dir: Path) -> dict:
    from .pdf_benchmark import verify_snapshot
    python, node, playwright_module = _pdf_runtime_options()
    with _pdf_pythonpath(python):
        return verify_snapshot(
            snapshot, report_dir, python=python, node=node,
            playwright_module=playwright_module,
        )


@contextmanager
def _pdf_pythonpath(python: str | Path | None = None):
    python_library = _pdf_pypdf_site()
    previous = os.environ.get("PYTHONPATH")
    if python_library is not None and python_library.is_dir():
        os.environ["PYTHONPATH"] = os.pathsep.join(
            value for value in (str(python_library), previous) if value
        )
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous


def _pdf_verifier(state: Path, pool: ModelPool):
    from .pdf_benchmark import verify_check
    mode = "full-live-v1"
    reports: dict[tuple[str, str], tuple[dict, Path]] = {}
    identity = _pdf_verifier_identity()

    def verify(spec: dict, snapshot: Path) -> dict:
        digest = app_digest(snapshot)
        key = (digest, identity)
        if key not in reports:
            pool.close()
            report_dir = state / "runs" / "pdf-live" / f"{digest}-{identity[:12]}"
            report = _run_pdf_snapshot(snapshot, report_dir)
            reports[key] = (report, report_dir)
        report, report_dir = reports[key]

        check_id = spec.get("id")
        try:
            observed = verify_check(check_id, report)
        except KeyError:
            observed = {"passed": False}
        passed = observed.get("passed") is True
        return {
            "passed": passed,
            "exit_code": 0 if passed else 1,
            "stdout": "",
            "stderr": "" if passed else f"Frozen PDF check {check_id} failed.",
            "evidence": {
                "check": check_id,
                "snapshot_sha256": digest,
                "verification_mode": mode,
                "report": str(report_dir / "result.json"),
                "gemma_calls": report.get("gemma_calls", 0),
            },
            "execution_error": False,
        }

    return verify
