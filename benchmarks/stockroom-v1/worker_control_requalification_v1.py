#!/usr/bin/env python3
"""Versioned worker control with production coding-capacity requalification."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

BENCHMARK = Path(__file__).resolve().parent
PROJECT_ROOT = BENCHMARK.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BENCHMARK))

from harness import controller
from harness.coding_replay import (
    DEFAULT_REPEATS,
    MAX_ATTEMPTS,
    _capacity_fingerprint,
    _current_budgets,
    default_replay_jobs,
    verify_coding_capacity,
)
from harness.records import read_record, run_path, write_record
from worker_control import (
    DIAGNOSTIC_INSTRUCTION,
    PROMPT_PATH,
    _normal_run,
)


CONTROL_ROOT = "worker-controls/stockroom-v1/requalification-v1"


class RequalificationError(RuntimeError):
    pass


def _saved_gate(normal_dir: Path) -> dict[str, Any]:
    path = normal_dir / "coding-capacity.json"
    if not path.is_file():
        return {"path": str(path), "available": False}
    value = read_record(path)
    return {
        "path": str(path),
        "available": True,
        "cache_status": value.get("cache_status"),
        "profile_fingerprint": value.get("profile_fingerprint"),
        "effective_worker_count": value.get("effective_worker_count"),
        "budgets": value.get("budgets"),
    }


def _current_gate_key(profile: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    jobs = default_replay_jobs()
    attempts = int(profile.get("coding_replay_attempts", MAX_ATTEMPTS))
    width = max(1, min(int(profile.get("max_slots", 1)), len(jobs)))
    fingerprint, jobs_fingerprint = _capacity_fingerprint(
        profile, jobs, DEFAULT_REPEATS, attempts, width
    )
    return fingerprint, {
        "profile_fingerprint": fingerprint,
        "jobs_fingerprint": jobs_fingerprint,
        "repeats": DEFAULT_REPEATS,
        "max_attempts": attempts,
        "proposed_width_cap": width,
        "budgets": _current_budgets(profile),
    }


def _matching_saved_gate(
    saved: dict[str, Any], current_key: dict[str, Any]
) -> bool:
    if not saved.get("available"):
        return False
    if saved.get("profile_fingerprint") != current_key["profile_fingerprint"]:
        return False
    if not isinstance(saved.get("effective_worker_count"), int):
        return False
    if saved["effective_worker_count"] < 1:
        return False
    return saved.get("budgets") == current_key["budgets"]


def run_control(state: Path, model: str, normal_run_id: str) -> dict[str, Any]:
    state = state.expanduser().resolve()
    public_prompt = PROMPT_PATH.read_text(encoding="utf-8")
    normal_dir, normal_context, prompt_text = _normal_run(
        state, normal_run_id, model, public_prompt
    )
    saved_gate = _saved_gate(normal_dir)

    invocation = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
    )
    control_dir = state / CONTROL_ROOT / normal_run_id / invocation
    control_dir.mkdir(parents=True, exist_ok=False)
    task_capsule = control_dir / "task-capsule"
    prompt = prompt_text + "\n\n" + DIAGNOSTIC_INSTRUCTION
    started = time.monotonic()
    phases: dict[str, float] = {}
    task_worker_started = False
    bundle_started: float | None = None
    result: dict[str, Any] = {
        "control_type": "stockroom-worker-capacity-requalification-v1",
        "scoring_scope": "separate diagnostic; excluded from normal trial score",
        "model": model,
        "normal_run": normal_context,
        "normal_run_path": str(normal_dir),
        "prompt_source": str(PROMPT_PATH),
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "prompt_text_preserved_verbatim": True,
        "task_session_limit": 1,
        "task_retry_limit": 0,
        "task_step_limit": 10,
        "task_timeout_seconds": 600,
        "task_owned_paths": ["stockroom.py"],
        "tests_supplied": False,
        "grader_used": False,
        "saved_gate": saved_gate,
        "task_capsule": str(task_capsule),
        "status": "setup_pending",
    }
    session: dict[str, Any] | None = None
    try:
        with controller.exclusive_runtime(state):
            bundle_started = time.monotonic()
            with controller._model_bundle(
                model, state, control_dir
            ) as (profile, measurements, runtime, _server):
                phases["calibrated_bundle_seconds"] = time.monotonic() - bundle_started
                current_profile_fingerprint, current_key = _current_gate_key(profile)
                budgets = _current_budgets(profile)
                result["calibration"] = {
                    "status": measurements.get("cache_status", "measured"),
                    "profile_id": measurements.get("profile_id"),
                    "profile_name": measurements.get("name"),
                    "manifest": profile.get("profile_manifest"),
                    "profile_identity": profile.get("profile_identity"),
                    "recommended_concurrency": measurements.get("recommended_concurrency"),
                    "measured_budgets": {
                        "context_limit": profile.get("context_limit"),
                        "configured_output_cap": profile.get("output_cap"),
                        **budgets,
                    },
                }
                result["current_gate_key"] = current_key
                saved_matches = _matching_saved_gate(saved_gate, current_key)
                result["saved_gate_matches_current_profile"] = saved_matches

                if saved_matches:
                    admission = {
                        "cache_status": "reused_matching_normal_gate",
                        "effective_worker_count": saved_gate["effective_worker_count"],
                        "profile_fingerprint": current_profile_fingerprint,
                        "budgets": budgets,
                    }
                    result["admission_source"] = "matching_normal_run_gate"
                else:
                    gate_started = time.monotonic()
                    gate_run_dir = control_dir / "capacity-requalification"
                    gate_run_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        admission = verify_coding_capacity(
                            controller._call(runtime, gate_run_dir),
                            profile,
                            gate_run_dir,
                        )
                    finally:
                        phases["capacity_requalification_seconds"] = time.monotonic() - gate_started
                    result["admission_source"] = "production_verify_coding_capacity"

                result["current_capacity_admission"] = {
                    key: admission.get(key)
                    for key in (
                        "cache_status", "effective_worker_count", "highest_verified_width",
                        "profile_fingerprint", "jobs_fingerprint", "budgets", "invocation_id",
                        "invocation_directory", "metrics", "cache_validation_probe",
                    )
                    if key in admission
                }
                verified_width = admission.get("effective_worker_count")
                if not isinstance(verified_width, int) or verified_width < 1:
                    raise RequalificationError(
                        "Current coding-capacity admission did not verify a worker."
                    )
                selected_width = min(int(profile.get("max_slots", 1)), verified_width)
                if selected_width < 1:
                    raise RequalificationError("Current admission selected no worker slots.")
                result["admitted_worker_width"] = selected_width
                runtime.profile = dict(profile, max_slots=selected_width)

                task_capsule.mkdir(parents=True, exist_ok=False)
                worker_started = time.monotonic()
                task_worker_started = True
                try:
                    session = runtime.session(
                        "worker",
                        prompt,
                        task_capsule,
                        owned_paths=["stockroom.py"],
                        title="stockroom-worker-control-requalification-v1",
                        timeout_seconds=600,
                        step_limit=10,
                    )
                finally:
                    phases["task_worker_seconds"] = time.monotonic() - worker_started
                result["session"] = session
                result["status"] = session.get("status", "failed")
    except Exception as error:
        result["status"] = "task_failed" if task_worker_started else "setup_failed"
        result["error_type"] = type(error).__name__
        result["error"] = str(error)
    finally:
        if bundle_started is not None and "calibrated_bundle_seconds" not in phases:
            phases["calibrated_bundle_seconds"] = time.monotonic() - bundle_started
        phases["total_seconds"] = time.monotonic() - started
        result["phase_seconds"] = phases
        result["task_worker_started"] = task_worker_started

    result["model_requests"] = (
        len(session.get("requests", [])) if session is not None else 0
    )
    result["model_calls"] = session.get("model_calls") if session is not None else 0
    result["tool_calls"] = session.get("tool_calls") if session is not None else 0
    result["tool_errors"] = session.get("tool_errors") if session is not None else 0
    admission_metrics = (result.get("current_capacity_admission") or {}).get("metrics")
    result["capacity_gate_model_requests"] = (
        admission_metrics.get("model_requests")
        if isinstance(admission_metrics, dict) else None
    )
    result["capacity_gate_tool_calls"] = (
        admission_metrics.get("tool_calls")
        if isinstance(admission_metrics, dict) else None
    )
    result["artifact_path"] = None
    result["artifact_sha256"] = None
    artifact = task_capsule / "stockroom.py"
    if artifact.is_file():
        separate_artifact = control_dir / "artifact" / "stockroom.py"
        separate_artifact.parent.mkdir(parents=True, exist_ok=True)
        separate_artifact.write_bytes(artifact.read_bytes())
        result["artifact_path"] = str(separate_artifact)
        result["artifact_sha256"] = hashlib.sha256(
            separate_artifact.read_bytes()
        ).hexdigest()
    result_path = control_dir / "control-result.json"
    result["control_result_path"] = str(result_path)
    write_record(result_path, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run a versioned Stockroom worker control after a normal zero-deliverable "
            "failure. A mismatched cached capacity gate is requalified with the "
            "production coding replay before the task worker can start."
        )
    )
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--normal-run-id", required=True)
    parser.add_argument("--model", choices=("qwen", "inkling"), required=True)
    args = parser.parse_args(argv)
    try:
        result = run_control(args.state_dir, args.model, args.normal_run_id)
    except Exception as error:
        parser.exit(1, f"worker-control-requalification-v1: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
