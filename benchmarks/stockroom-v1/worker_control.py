#!/usr/bin/env python3
"""Run a separate, one-session worker control for Stockroom v1.

This diagnostic is not part of a normal scheduler run or its score. Invoke it
only after a normal run fails before accepting a milestone. It requires that
run's successful cached coding-capacity gate and calibration record, then uses
the ordinary controller model bundle and runtime budgets.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from harness import controller
from harness.coding_replay import (
    DEFAULT_REPEATS,
    MAX_ATTEMPTS,
    _capacity_fingerprint,
    default_replay_jobs,
)
from harness.records import read_record, run_path, write_record


BENCHMARK = Path(__file__).resolve().parent
PROMPT_PATH = BENCHMARK / "goal.txt"
CONTROL_ROOT = "worker-controls/stockroom-v1"
DIAGNOSTIC_INSTRUCTION = (
    "Implement the requested command-line entrypoint in the owned file "
    "stockroom.py in this empty workspace. This is one diagnostic worker "
    "session. Do not create tests or additional files."
)


class ControlError(RuntimeError):
    pass


def _normal_run(
    state: Path, run_id: str, model: str, public_prompt: str
) -> tuple[Path, dict[str, Any], str]:
    directory = run_path(state, run_id)
    request_path = directory / "request.json"
    if not request_path.is_file():
        raise ControlError(f"Normal run has no request record: {request_path}")
    request = read_record(request_path)
    if request.get("model") != model:
        raise ControlError("Diagnostic model must match the failed normal run.")
    normal_prompt = request.get("goal")
    if normal_prompt not in {public_prompt, public_prompt.removesuffix("\n")}:
        raise ControlError("Normal run goal does not match the held-out public prompt.")

    result_path = directory / "result.json"
    result = read_record(result_path) if result_path.is_file() else {}
    if result.get("status") == "completed":
        raise ControlError("Normal run completed; the optional worker control is not eligible.")
    checkpoint_path = directory / "checkpoint.json"
    checkpoint = read_record(checkpoint_path) if checkpoint_path.is_file() else {}
    accepted = checkpoint.get("accepted_snapshot", result.get("accepted_snapshot"))
    if accepted not in {None, "initial"}:
        raise ControlError(
            f"Normal run accepted {accepted!r}; diagnostic controls are only for zero-deliverable failures."
        )
    attempts_path = directory / "attempts.jsonl"
    events = []
    if attempts_path.is_file():
        for line in attempts_path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    last_event = events[-1] if events else None
    if (last_event is None or
            last_event.get("event") not in {"attempt_failed", "attempt_interrupted"}):
        last_failure = None
    else:
        last_failure = last_event
    if last_failure is None and result.get("status") != "failed":
        raise ControlError("Normal run has no recorded failure before a deliverable.")
    return directory, {
        "normal_run_id": run_id,
        "normal_run_status": result.get("status", "failed"),
        "normal_failure": last_failure or result.get("error"),
        "last_accepted_snapshot": accepted,
    }, normal_prompt


def _cached_gate(normal_dir: Path, profile: dict[str, Any]) -> dict[str, Any]:
    gate_path = normal_dir / "coding-capacity.json"
    if not gate_path.is_file():
        raise ControlError("Normal run has no cached coding-capacity admission gate.")
    gate = read_record(gate_path)
    if int(gate.get("effective_worker_count", 0) or 0) < 1:
        raise ControlError("Normal run's coding-capacity gate did not admit a worker.")
    if gate.get("status") == "failed":
        raise ControlError("Normal run's coding-capacity gate failed.")

    jobs = default_replay_jobs()
    attempts = int(profile.get("coding_replay_attempts", MAX_ATTEMPTS))
    width = max(1, min(int(profile.get("max_slots", 1)), len(jobs)))
    expected, _jobs_fingerprint = _capacity_fingerprint(
        profile, jobs, DEFAULT_REPEATS, attempts, width
    )
    if gate.get("profile_fingerprint") != expected:
        raise ControlError("Cached coding-capacity gate does not match the calibrated profile.")

    calibration_path = normal_dir / "calibration.json"
    if not calibration_path.is_file():
        raise ControlError("Normal run has no cached calibration record.")
    calibration = read_record(calibration_path)
    expected_profile_id = profile.get("calibration_profile_id")
    observed_profile_id = calibration.get("profile_id")
    if expected_profile_id and observed_profile_id != expected_profile_id:
        raise ControlError("Normal run calibration profile differs from this model bundle.")
    return {
        "status": gate.get("cache_status", "passed"),
        "profile_fingerprint": expected,
        "calibration_profile_id": observed_profile_id,
        "effective_worker_count": int(gate["effective_worker_count"]),
        "budgets": gate.get("budgets"),
    }


def run_control(state: Path, model: str, normal_run_id: str) -> dict[str, Any]:
    state = state.expanduser().resolve()
    public_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    normal_dir, normal_context, prompt_text = _normal_run(
        state, normal_run_id, model, public_prompt
    )

    invocation = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    )
    control_dir = state / CONTROL_ROOT / normal_run_id / invocation
    capsule = control_dir / "capsule"
    capsule.mkdir(parents=True, exist_ok=False)
    prompt = prompt_text + "\n\n" + DIAGNOSTIC_INSTRUCTION
    result: dict[str, Any] = {
        "control_type": "stockroom-worker-control",
        "scoring_scope": "separate diagnostic; excluded from normal run score",
        "model": model,
        "normal_run": normal_context,
        "prompt_source": str(PROMPT_PATH),
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "prompt_text_preserved_verbatim": True,
        "task_session_limit": 1,
        "task_retry_limit": 0,
        "capsule": str(capsule),
        "owned_paths": ["stockroom.py"],
    }

    started = __import__("time").monotonic()
    with controller.exclusive_runtime(state):
        with controller._model_bundle(model, state, control_dir) as (
            profile, measurements, runtime, _server
        ):
            gate = _cached_gate(normal_dir, profile)
            session = runtime.session(
                "worker",
                prompt,
                capsule,
                owned_paths=["stockroom.py"],
                title="stockroom-worker-control",
                timeout_seconds=600,
                step_limit=10,
            )
            result["capacity_gate"] = gate
            result["calibration_status"] = measurements.get("cache_status", "measured")
            result["session"] = session
    elapsed = __import__("time").monotonic() - started
    result["elapsed_seconds"] = elapsed
    result["wall_seconds"] = elapsed
    result["worker_session_elapsed_seconds"] = session.get("elapsed_seconds")
    result["model_requests"] = len(session.get("requests", []))
    result["model_calls"] = session.get("model_calls")
    result["tool_calls"] = session.get("tool_calls")
    result["tool_errors"] = session.get("tool_errors")
    result["status"] = session.get("status", "failed")
    result["artifact_path"] = None
    result["artifact_sha256"] = None
    artifact = capsule / "stockroom.py"
    if artifact.is_file():
        saved_artifact = control_dir / "artifact" / "stockroom.py"
        saved_artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifact, saved_artifact)
        result["artifact_path"] = str(saved_artifact)
        result["artifact_sha256"] = hashlib.sha256(saved_artifact.read_bytes()).hexdigest()
    result_path = control_dir / "control-result.json"
    result["control_result_path"] = str(result_path)
    write_record(result_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a separate, single-worker Stockroom diagnostic after a normal "
            "zero-deliverable failure. It reuses the normal calibrated model "
            "bundle and requires that run's cached coding-capacity gate."
        )
    )
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--normal-run-id", required=True)
    parser.add_argument("--model", choices=("qwen", "inkling"), required=True)
    args = parser.parse_args(argv)
    try:
        result = run_control(args.state_dir, args.model, args.normal_run_id)
    except (ControlError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"worker-control: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
